extension JPEG.BandEncoder {
    /// Counts the symbols one block is coded in, without coding it.
    ///
    /// The symbols ``encode(_:mask:dc:ac:shortcuts:to:predictor:)`` writes
    /// for the same block, in the same order, and the bits of amplitude
    /// that follow them.
    ///
    /// -   Parameters:
    ///     -   dc: 256 counts, of the categories of DC differences.
    ///     -   ac: 256 counts, of the run and category symbols.
    ///     -   loose: The bits that are not codes: the amplitudes.
    ///
    /// -   Returns: False for a level no code can carry.
    @inline(__always)
    static func count(
        _ levels: UnsafePointer<Int16>,
        mask: UInt64,
        dc: UnsafeMutablePointer<Int>,
        ac: UnsafeMutablePointer<Int>,
        loose: inout Int,
        predictor: inout Int32
    ) -> Bool {
        let first: Int32 = .init(levels[0])
        let difference: Int = .init(first &- predictor)
        predictor = first

        let amplitude: (category: Int, bits: UInt16) =
            JPEG.BitstreamWriter.amplitude(of: difference)
        guard amplitude.category <= 15 else {
            return false
        }
        dc[amplitude.category] &+= 1
        loose &+= amplitude.category

        var mask: UInt64 = mask & ~1
        var next: Int = 1
        while mask != 0 {
            let z: Int = mask.trailingZeroBitCount
            mask &= mask &- 1
            var run: Int = z &- next
            next = z &+ 1
            if run >= 16 {
                ac[0xF0] &+= run &>> 4
                run &= 15
            }
            // The category of a level is the width of its magnitude.
            let value: Int = .init(levels[z])
            let magnitude: Int = value < 0 ? 0 &- value : value
            let category: Int = Int.bitWidth &- magnitude.leadingZeroBitCount
            guard category <= 15 else {
                return false
            }
            ac[run &<< 4 | category] &+= 1
            loose &+= category
        }
        if next < 64 {
            ac[0x00] &+= 1
        }
        return true
    }

    /// Encodes pixels to a baseline file whose Huffman tables are built
    /// for the image, if this is an image it takes.
    ///
    /// The file `Planar.compress(optimize: true)` writes for the same
    /// image. Tables made from the image's own symbols cannot be written
    /// until every symbol has been seen, so the blocks cannot be coded as
    /// they are transformed, which is what the baseline encoder beside
    /// this does. They are kept instead, as the progressive encoder keeps
    /// them: in zigzag order, each with the mask of its levels that are
    /// not zero. Their symbols are counted as they are made, the tables
    /// are built from the counts, and one pass over the kept blocks codes
    /// them.
    ///
    /// How long the scan will be is known exactly before any of it is
    /// written, since the counts and the lengths of the codes give it, so
    /// there is no guessing at the room it needs.
    ///
    /// -   Returns: Whether the file was written. If not, nothing was.
    static func encode<Destination>(
        optimized pixels: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        format: JPEG.PixelFormat,
        metadata: [JPEG.Metadata],
        options: JPEG.EncodeOptions,
        stream: inout Destination
    ) throws(JPEG.Failure) -> Bool where Destination: JPEG.Bytestream.Destination {
        let color: Bool = !format.isGray && options.subsampling != .gray
        let luma: (x: Int, y: Int)
        switch options.subsampling {
        case _ where !color:    luma = (1, 1)
        case .s444, .gray:      luma = (1, 1)
        case .s422:             luma = (2, 1)
        case .s420:             luma = (2, 2)
        }

        let unit: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let layout: JPEG.Layout<JPEG.Common> = color
            ? try .init(
                format: .ycc(1, 2, 3, precision: 8),
                process: .baseline,
                width: width,
                height: height,
                sampling: [options.subsampling.luma, unit, unit],
                selectors: [0, 1, 1]
            )
            : try .init(
                format: .y(1, precision: 8),
                process: .baseline,
                width: width,
                height: height,
                sampling: [unit],
                selectors: [0]
            )

        // The tables `Planar.compress` chooses.
        var quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization] = [:]
        let lumaQuanta: JPEG.Table.Quantization =
            .standard(.luminance, quality: options.quality, target: 0, baseline: true)
        let chromaQuanta: JPEG.Table.Quantization =
            .standard(.chrominance, quality: options.quality, target: 1, baseline: true)
        quanta[0] = lumaQuanta
        if color {
            quanta[1] = chromaQuanta
        }
        guard
        let lumaReciprocal: [UInt16] = lumaQuanta.scaled,
        let chromaReciprocal: [UInt16] = chromaQuanta.scaled
        else {
            return false
        }

        let restartInterval: Int = options.restartInterval
        let mcus: (x: Int, y: Int) = layout.mcus
        let lumaBlocks: Int = mcus.x * luma.x * mcus.y * luma.y
        let chromaBlocks: Int = color ? mcus.x * mcus.y : 0
        let count: Int = lumaBlocks + 2 * chromaBlocks
        let lumaAcross: Int = mcus.x * luma.x

        let forward: JPEG.Kernel.ForwardTransformQuantizeBytes =
            JPEG.Kernel.forwardTransformQuantizeBytes

        let levels: UnsafeMutablePointer<Int16> = .allocate(capacity: 64 * count)
        let masks: UnsafeMutablePointer<UInt64> = .allocate(capacity: count)
        // Four tables of counts: DC and AC of the luma, DC and AC of the
        // chroma.
        let frequencies: UnsafeMutablePointer<Int> = .allocate(capacity: 1024)
        frequencies.update(repeating: 0, count: 1024)
        defer {
            levels.deallocate()
            masks.deallocate()
            frequencies.deallocate()
        }

        // Every block of the image, transformed. The symbols are counted
        // here, in the order the blocks will be coded in, which is the
        // order they are made in: a DC difference is from the block of its
        // plane coded before it.
        var loose: Int = 0
        var codable: Bool = true
        lumaReciprocal.withUnsafeBufferPointer { lumaR in
        chromaReciprocal.withUnsafeBufferPointer { chromaR in
        withUnsafeTemporaryAllocation(
            of: UInt8.self,
            capacity: Bands.bytes(luma: luma, color: color, format: format, mcus: mcus)
        ) { storage in
            let bands: Bands = .init(
                storage: storage.baseAddress!, luma: luma, color: color, mcus: mcus,
                width: width, height: height, pixels: pixels, stride: stride, format: format
            )
            let lumaR: UnsafePointer<UInt16> = lumaR.baseAddress!
            let chromaR: UnsafePointer<UInt16> = chromaR.baseAddress!
            var predictors: (Int32, Int32, Int32) = (0, 0, 0)
            var index: Int = 0
            for row: Int in 0 ..< mcus.y {
                bands.load(row: row)
                for column: Int in 0 ..< mcus.x {
                    for v: Int in 0 ..< luma.y {
                        for h: Int in 0 ..< luma.x {
                            let at: Int = (row * luma.y + v) * lumaAcross + column * luma.x + h
                            masks[at] = forward(
                                bands.luma + (v * 8 * bands.lumaPitch + (column * luma.x + h) * 8),
                                bands.lumaPitch, lumaR, levels + 64 * at
                            )
                            codable = Self.count(
                                levels + 64 * at, mask: masks[at],
                                dc: frequencies, ac: frequencies + 256,
                                loose: &loose, predictor: &predictors.0
                            ) && codable
                        }
                    }
                    if color {
                        let cb: Int = lumaBlocks + row * mcus.x + column
                        masks[cb] = forward(
                            bands.cb + column * 8, bands.chromaPitch, chromaR, levels + 64 * cb
                        )
                        codable = Self.count(
                            levels + 64 * cb, mask: masks[cb],
                            dc: frequencies + 512, ac: frequencies + 768,
                            loose: &loose, predictor: &predictors.1
                        ) && codable
                        let cr: Int = cb + chromaBlocks
                        masks[cr] = forward(
                            bands.cr + column * 8, bands.chromaPitch, chromaR, levels + 64 * cr
                        )
                        codable = Self.count(
                            levels + 64 * cr, mask: masks[cr],
                            dc: frequencies + 512, ac: frequencies + 768,
                            loose: &loose, predictor: &predictors.2
                        ) && codable
                    }
                    index += 1
                    if restartInterval > 0, index % restartInterval == 0 {
                        predictors = (0, 0, 0)
                    }
                }
            }
        }
        }
        }
        guard codable else {
            return false
        }

        // The tables `Spectral.coded(given:scan:restartInterval:optimize:)`
        // builds: one for each the standard set has, from the counts of
        // what was coded with it.
        func table(
            _ slot: Int, _ target: JPEG.Table.Huffman.Key, _ type: JPEG.Table.Huffman.Class
        ) throws(JPEG.Failure) -> JPEG.Table.Huffman {
            try .optimal(
                frequencies: .init(UnsafeBufferPointer(start: frequencies + 256 * slot, count: 256)),
                target: target, class: type
            )
        }
        let lumaDC: JPEG.Table.Huffman = try table(0, 0, .dc)
        let lumaAC: JPEG.Table.Huffman = try table(1, 0, .ac)
        var tables: JPEG.Tables = .init()
        tables.push(lumaDC)
        tables.push(lumaAC)
        let chromaDC: JPEG.Table.Huffman
        let chromaAC: JPEG.Table.Huffman
        if color {
            chromaDC = try table(2, 1, .dc)
            chromaAC = try table(3, 1, .ac)
            tables.push(chromaDC)
            tables.push(chromaAC)
        } else {
            (chromaDC, chromaAC) = (lumaDC, lumaAC)
        }

        var head: [UInt8] = []
        try head.format(
            opening: try layout.frame(), quanta: quanta, metadata: metadata + options.metadata
        )
        try head.format(
            scan: layout.scan(), process: .baseline, tables: tables,
            restartInterval: restartInterval
        )

        let lumaDCEncoder: JPEG.Table.Huffman.Encoder = lumaDC.encoder()
        let lumaACEncoder: JPEG.Table.Huffman.Encoder = lumaAC.encoder()
        let chromaDCEncoder: JPEG.Table.Huffman.Encoder = chromaDC.encoder()
        let chromaACEncoder: JPEG.Table.Huffman.Encoder = chromaAC.encoder()

        // How long the scan is: the codes, the amplitudes, each stretch
        // between markers padded to a byte, and the markers. Every byte of
        // it may be stuffed, and the writer may hold eight at once.
        var bits: Int = loose
        var coded: Bool = true
        for (slot, encoder): (Int, JPEG.Table.Huffman.Encoder) in [
            (0, lumaDCEncoder), (1, lumaACEncoder), (2, chromaDCEncoder), (3, chromaACEncoder),
        ] {
            encoder.withUnsafeEntries {
                for symbol: Int in 0 ..< 256 where frequencies[256 * slot + symbol] > 0 {
                    let length: Int = .init($0[symbol] >> 16)
                    // Every symbol counted has a code in the table its
                    // count made.
                    coded = coded && length > 0
                    bits += frequencies[256 * slot + symbol] * length
                }
            }
        }
        guard coded else {
            return false
        }
        let units: Int = mcus.x * mcus.y
        let restarts: Int = restartInterval > 0 ? (units - 1) / restartInterval : 0
        let room: Int = 2 * ((bits + 7) / 8 + restarts + 1) + 2 * restarts + 16

        let lumaShortcuts: [UInt32] = lumaACEncoder.withUnsafeEntries {
            Self.shortcuts(of: $0)
        }
        let chromaShortcuts: [UInt32] = chromaACEncoder.withUnsafeEntries {
            Self.shortcuts(of: $0)
        }

        var failure: JPEG.Failure? = nil
        let file: [UInt8] = .init(unsafeUninitializedCapacity: head.count + room + 2) {
            (buffer: inout UnsafeMutableBufferPointer<UInt8>, initialized: inout Int) in
            let output: UnsafeMutablePointer<UInt8> = buffer.baseAddress!
            head.withUnsafeBufferPointer {
                output.update(from: $0.baseAddress!, count: $0.count)
            }
            initialized = head.count
            do throws(JPEG.Failure) {
            try lumaDCEncoder.withUnsafeEntries { (lumaDC) throws(JPEG.Failure) in
            try lumaACEncoder.withUnsafeEntries { (lumaAC) throws(JPEG.Failure) in
            try chromaDCEncoder.withUnsafeEntries { (chromaDC) throws(JPEG.Failure) in
            try chromaACEncoder.withUnsafeEntries { (chromaAC) throws(JPEG.Failure) in
            try lumaShortcuts.withUnsafeBufferPointer { (lumaS) throws(JPEG.Failure) in
            try chromaShortcuts.withUnsafeBufferPointer { (chromaS) throws(JPEG.Failure) in
                let lumaDC: UnsafePointer<UInt32> = lumaDC.baseAddress!
                let lumaAC: UnsafePointer<UInt32> = lumaAC.baseAddress!
                let chromaDC: UnsafePointer<UInt32> = chromaDC.baseAddress!
                let chromaAC: UnsafePointer<UInt32> = chromaAC.baseAddress!
                let lumaS: UnsafePointer<UInt32> = lumaS.baseAddress!
                let chromaS: UnsafePointer<UInt32> = chromaS.baseAddress!

                var sink: Self.Bits = .init(cursor: output + head.count)
                var predictors: (Int32, Int32, Int32) = (0, 0, 0)
                var index: Int = 0
                var phase: Int = 0
                for row: Int in 0 ..< mcus.y {
                    for column: Int in 0 ..< mcus.x {
                        for v: Int in 0 ..< luma.y {
                            for h: Int in 0 ..< luma.x {
                                let at: Int =
                                    (row * luma.y + v) * lumaAcross + column * luma.x + h
                                try Self.encode(
                                    levels + 64 * at, mask: masks[at], dc: lumaDC, ac: lumaAC,
                                    shortcuts: lumaS, to: &sink, predictor: &predictors.0
                                )
                            }
                        }
                        if color {
                            let cb: Int = lumaBlocks + row * mcus.x + column
                            try Self.encode(
                                levels + 64 * cb, mask: masks[cb], dc: chromaDC, ac: chromaAC,
                                shortcuts: chromaS, to: &sink, predictor: &predictors.1
                            )
                            let cr: Int = cb + chromaBlocks
                            try Self.encode(
                                levels + 64 * cr, mask: masks[cr], dc: chromaDC, ac: chromaAC,
                                shortcuts: chromaS, to: &sink, predictor: &predictors.2
                            )
                        }
                        index += 1
                        if restartInterval > 0, index % restartInterval == 0, index < units {
                            sink.finish()
                            sink.cursor[0] = 0xFF
                            sink.cursor[1] = 0xD0 + .init(truncatingIfNeeded: phase)
                            sink.cursor += 2
                            phase = (phase + 1) & 7
                            predictors = (0, 0, 0)
                        }
                    }
                }
                sink.finish()
                // T.81 B.2.1: the end of the image.
                sink.cursor[0] = 0xFF
                sink.cursor[1] = 0xD9
                initialized = (sink.cursor + 2) - output
            }
            }
            }
            }
            }
            }
            } catch {
                failure = error
            }
        }
        if let failure: JPEG.Failure = failure {
            throw failure
        }
        guard stream.write(file) != nil else {
            throw .encoding(.unsupportedProcess(.baseline))
        }
        return true
    }
}
