extension JPEG {
    /// A decoder for the common case, which never holds the image in any
    /// form but the caller's pixels.
    ///
    /// The tiers decode an image in passes: every coefficient of the image,
    /// then every sample as sixteen bits, then every sample again at full
    /// resolution, then the pixels. Each pass reads and writes the whole
    /// image, and the image is several times larger than a cache. That is
    /// the right shape for an API that hands out each form, and the wrong
    /// one for a caller who wants pixels.
    ///
    /// This decodes one row of MCUs at a time. A block's coefficients live
    /// in 64 integers on the stack for as long as it takes to transform
    /// them; the samples of a row of MCUs live in a band of bytes that is
    /// reused for the next row; and the pixels are written from the band.
    /// Nothing the size of the image is allocated.
    ///
    /// It takes what a baseline file almost always is — eight bits, Huffman
    /// coded, one scan, gray or Y′CbCr at 4:4:4 or 4:2:0, ending in an EOI
    /// — and declines everything else by failing to initialize, which
    /// leaves the tiers to decode it or to say what is wrong with it. So
    /// the only errors this throws itself are those of the entropy coded
    /// data, and they are the tiers' errors, because the block decoder is
    /// the one the tiers use.
    ///
    /// The tiers remain the definition. Every pixel this writes is the pixel
    /// they would have written.
    struct BandDecoder {
        /// Whether ``init(_:)`` ever succeeds.
        ///
        /// True, always, outside the tests. They turn it off to decode
        /// through the tiers, which is how the two are compared.
        nonisolated(unsafe) static var isEnabled: Bool = true

        let width: Int
        let height: Int
        let metadata: [JPEG.Metadata]

        /// How many components: one or three.
        private let components: Int
        /// The sampling of the luma component: 1 by 1, or 2 by 2 with the
        /// chroma at 1 by 1.
        private let luma: Int
        private let mcus: (x: Int, y: Int)
        /// Where the entropy coded data lies in the file.
        private let ecs: Range<Int>
        private let restartInterval: Int
        /// The DC then the AC table of each component, flattened.
        private let tables: [Int32]
        /// The 64 quantization factors of each component.
        private let factors: [UInt16]
    }
}

extension JPEG.BandDecoder {
    /// Reads the headers of a file and decides whether this can decode it.
    ///
    /// Anything unexpected — a marker out of place, a header that does not
    /// parse, a table that is missing, more than one scan, a file that does
    /// not end where its scan does — is a `nil`, never an error. The tiers
    /// then read the same bytes and report whatever is wrong in their own
    /// words, so there is one account of a malformed file and not two.
    init?(_ bytes: [UInt8]) {
        guard Self.isEnabled, let plan: Self = try? Self.plan(bytes) else {
            return nil
        }
        self = plan
    }

    private static func plan(_ bytes: [UInt8]) throws(JPEG.Failure) -> Self? {
        var stream: JPEG.Bytestream.Cursor = .init(bytes)
        try stream.start()

        var huffman: JPEG.Tables = .init()
        var quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization] = [:]
        var restartInterval: Int = 0
        var frame: JPEG.Header.Frame?
        var metadata: [JPEG.Metadata] = []

        // The walk `Spectral.decompress` makes, as far as the first scan.
        while true {
            let (marker, data): (JPEG.Marker, [UInt8]) = try stream.segment()
            switch marker {
            case .frame(let process):
                guard frame == nil else {
                    return nil
                }
                frame = try .parse(data, process: process)

            case .quantization:
                for table: JPEG.Table.Quantization in try JPEG.Table.Quantization.parse(data) {
                    quanta[table.target] = table
                }
            case .huffman:
                for table: JPEG.Table.Huffman in try JPEG.Table.Huffman.parse(data) {
                    huffman.push(table)
                }
            case .restartInterval:
                restartInterval = try JPEG.Header.RestartInterval.parse(data).interval

            case .application(let n):
                metadata.append(.parse(application: n, data: data))
            case .comment:
                metadata.append(.comment(data: data))

            case .end, .height, .arithmeticCodingCondition:
                return nil

            case .scan:
                guard let frame: JPEG.Header.Frame = frame else {
                    return nil
                }
                return try Self.plan(
                    bytes, frame: frame, scan: data, start: stream.offset,
                    huffman: huffman, quanta: quanta,
                    restartInterval: restartInterval, metadata: metadata
                )

            default:
                continue
            }
        }
    }

    private static func plan(
        _ bytes: [UInt8],
        frame: JPEG.Header.Frame,
        scan data: [UInt8],
        start: Int,
        huffman: JPEG.Tables,
        quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization],
        restartInterval: Int,
        metadata: [JPEG.Metadata]
    ) throws(JPEG.Failure) -> Self? {
        switch frame.process {
        case .baseline, .extended(coding: .huffman, differential: false):
            break
        default:
            return nil
        }
        guard frame.precision == 8, frame.width > 0, frame.height > 0 else {
            return nil
        }

        let layout: JPEG.Layout<JPEG.Common> = try .init(frame: frame)
        switch layout.format {
        case .y, .ycc:  break
        default:        return nil
        }

        // One scan carrying every component, in the order of the planes.
        let scan: JPEG.Header.Scan = try .parse(data, process: frame.process)
        guard scan.components.count == layout.planes.count else {
            return nil
        }
        for (key, component): (JPEG.Component.Key, JPEG.ScanComponent)
            in zip(layout.keys, scan.components)
        {
            guard component.component == key else {
                return nil
            }
        }

        let unit: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let luma: Int
        switch layout.planes.count {
        case 1:
            guard layout.planes[0].sampling == unit else {
                return nil
            }
            luma = 1
        case 3:
            guard layout.planes[1].sampling == unit, layout.planes[2].sampling == unit else {
                return nil
            }
            switch layout.planes[0].sampling {
            case unit:              luma = 1
            case .init(x: 2, y: 2): luma = 2
            default:                return nil
            }
        default:
            return nil
        }

        let flat: Int = JPEG.Table.Huffman.flatCount
        var tables: [Int32] = .init(repeating: 0, count: 2 * flat * scan.components.count)
        var factors: [UInt16] = []
        for (index, component): (Int, JPEG.ScanComponent) in scan.components.enumerated() {
            guard
            let dc: JPEG.Table.Huffman = huffman.dc[component.dc],
            let ac: JPEG.Table.Huffman = huffman.ac[component.ac],
            let table: JPEG.Table.Quantization = quanta[layout.planes[index].selector]
            else {
                return nil
            }
            tables.withUnsafeMutableBufferPointer {
                dc.flatten(into: $0.baseAddress! + 2 * flat * index)
                ac.flatten(into: $0.baseAddress! + 2 * flat * index + flat)
            }
            factors.append(contentsOf: table.factors)
        }

        // The scan must be the last thing in the file but its EOI. Where
        // the entropy coded data ends is where `segment(prefix:)` would
        // end it: at the first 0xFF that neither a zero nor a restart
        // marker follows.
        guard
        let end: Int = bytes.withUnsafeBufferPointer({ Self.terminator(of: $0, from: start) }),
            bytes[end + 1] == 0xD9
        else {
            return nil
        }

        return .init(
            width: frame.width,
            height: frame.height,
            metadata: metadata,
            components: layout.planes.count,
            luma: luma,
            mcus: layout.mcus,
            ecs: start ..< end,
            restartInterval: restartInterval,
            tables: tables,
            factors: factors
        )
    }

    /// The position of the `0xFF` that ends entropy coded data starting at
    /// `start`, or `nil` if the bytes run out first.
    private static func terminator(of bytes: UnsafeBufferPointer<UInt8>, from start: Int) -> Int? {
        let count: Int = bytes.count
        let base: UnsafeRawPointer = .init(bytes.baseAddress!)
        var i: Int = start
        while true {
            // Eight bytes at a time while none of them is 0xFF.
            while i + 8 <= count {
                let word: UInt64 = base.loadUnaligned(fromByteOffset: i, as: UInt64.self)
                guard (~word &- 0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080 == 0 else {
                    break
                }
                i += 8
            }
            while i < count, bytes[i] != 0xFF {
                i += 1
            }
            guard i + 1 < count else {
                return nil
            }
            switch bytes[i + 1] {
            case 0x00, 0xD0 ... 0xD7:
                i += 2
            default:
                return i
            }
        }
    }
}

extension JPEG.BandDecoder {
    /// Writes one block's samples into a band.
    ///
    /// A block with nothing but a DC term — a flat block, of which smooth
    /// images are mostly made — is eight rows of one value, and the value is
    /// what the transform would have produced for it: the first pass
    /// multiplies the term by four, exactly, and the second divides by 32
    /// with rounding, so the sample is `(dc + 4) >> 3` above the midpoint.
    /// That holds as long as nothing overflows on the way, which a term
    /// within sixteen bits cannot; anything larger takes the transform.
    @inline(__always)
    static func reconstruct(
        _ levels: UnsafePointer<Int16>,
        last: Int,
        factors: UnsafePointer<UInt16>,
        into rows: UnsafeMutablePointer<UInt8>,
        stride: Int,
        kernel: JPEG.Kernel.InverseTransformBytes
    ) {
        if last == 0 {
            let dc: Int32 = .init(levels[0]) &* .init(factors[0])
            if -32768 ..< 32768 ~= dc {
                let sample: Int32 = Swift.min(Swift.max(((dc &+ 4) &>> 3) &+ 128, 0), 255)
                let filled: UInt64 = .init(truncatingIfNeeded: sample) &* 0x0101_0101_0101_0101
                var row: UnsafeMutableRawPointer = .init(rows)
                for _: Int in 0 ..< 8 {
                    row.storeBytes(of: filled, as: UInt64.self)
                    row += stride
                }
                return
            }
        }
        kernel(levels, factors, rows, stride)
    }

    /// Raises one row of a plane sampled at half the rate in both
    /// directions to full width.
    ///
    /// The filter `Planar.fill` applies: each output sample is the four
    /// around it weighted nine, three, three and one, sixteenths, with the
    /// edges of the plane repeated outward.
    ///
    /// -   Parameters:
    ///     -   above: The upper of the two source rows.
    ///     -   below: The lower.
    ///     -   extent: The number of samples in each.
    ///     -   v: The weights of the two rows, which sum to four.
    ///     -   width: The number of samples to produce.
    private static func upsample(
        above: UnsafePointer<UInt8>,
        below: UnsafePointer<UInt8>,
        extent: Int,
        v: (Int32, Int32),
        into out: UnsafeMutablePointer<UInt8>,
        width: Int,
        kernel: JPEG.Kernel.UpsamplePairsBytes
    ) {
        @inline(__always)
        func column(_ k: Int) -> Int32 {
            let k: Int = Swift.min(Swift.max(k, 0), extent - 1)
            return v.0 * .init(above[k]) + v.1 * .init(below[k])
        }
        @inline(__always)
        func sample(_ x: Int) -> UInt8 {
            let k: Int = x >> 1
            let value: Int32 = x & 1 == 0
                ? column(k - 1) + 3 * column(k) + 8
                : 3 * column(k) + column(k + 1) + 8
            return .init(truncatingIfNeeded: value >> 4)
        }

        var x: Int = 0
        while x < Swift.min(2, width) {
            out[x] = sample(x)
            x += 1
        }
        // The kernel reads a column either side of those it is given, so it
        // gets the ones that have both.
        let pairs: Int = Swift.min(extent - 2, (width - 2) >> 1)
        if pairs > 0 {
            kernel(above + 1, below + 1, pairs, v.0, v.1, out + 2)
            x += 2 * pairs
        }
        while x < width {
            out[x] = sample(x)
            x += 1
        }
    }

    /// Decodes the image into rows of pixels.
    ///
    /// -   Parameters:
    ///     -   bytes: The file this was initialized with.
    ///     -   format: The layout of a pixel.
    ///     -   output: The first row of the image. Rows that follow lie
    ///         `stride` bytes on, and `stride` may be negative.
    ///
    /// -   Throws: The error the tiers throw for the same entropy coded
    ///     data. Rows decoded before it was met have been written.
    func decode(
        _ bytes: [UInt8],
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        let width: Int = self.width
        let height: Int = self.height
        let luma: Int = self.luma
        let mcus: (x: Int, y: Int) = self.mcus
        let color: Bool = self.components == 3
        // Chroma is decoded for its bits either way, and transformed only
        // if the caller wants colour.
        let chroma: Bool = color && !format.isGray

        // The bands. Luma holds a row of MCUs. Each chroma band holds one
        // more row than that, above: the last row of the band before, which
        // the first rows of this one are blended with.
        let lumaPitch: Int = mcus.x * 8 * luma
        let lumaRows: Int = 8 * luma
        let chromaPitch: Int = mcus.x * 8
        let lumaBytes: Int = lumaPitch * lumaRows
        let chromaBytes: Int = chroma ? chromaPitch * 9 : 0
        // With the chroma halved, a row of pixels needs the row of chroma
        // below it, which for the last row of a band is in the next. That
        // row of luma waits here until it arrives.
        let heldBytes: Int = chroma && luma == 2 ? lumaPitch : 0
        // Two rows of chroma at full width, and a row of packed RGB for the
        // pixel layouts that are not that.
        let raisedBytes: Int = chroma && luma == 2 ? width : 0
        let scratchBytes: Int = !format.isGray && !format.isPackedRGB ? 3 * width : 0
        let total: Int = lumaBytes + 2 * chromaBytes + heldBytes + 2 * raisedBytes + scratchBytes

        let inverse: JPEG.Kernel.InverseTransformBytes = JPEG.Kernel.inverseTransformBytes
        let pairs: JPEG.Kernel.UpsamplePairsBytes = JPEG.Kernel.upsamplePairsBytes
        let convert: JPEG.Kernel.ColorTransformBytes = JPEG.Kernel.colorTransformBytes

        let flat: Int = JPEG.Table.Huffman.flatCount
        let restartInterval: Int = self.restartInterval
        let units: Int = mcus.x * mcus.y

        try bytes.withUnsafeBufferPointer { (bytes) throws(JPEG.Failure) in
        try self.tables.withUnsafeBufferPointer { (tables) throws(JPEG.Failure) in
        try self.factors.withUnsafeBufferPointer { (factors) throws(JPEG.Failure) in
        try JPEG.zigzag.withUnsafeBufferPointer { (zigzag) throws(JPEG.Failure) in
        try withUnsafeTemporaryAllocation(of: UInt8.self, capacity: Swift.max(total, 1)) {
            (storage) throws(JPEG.Failure) in
        try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
            (block) throws(JPEG.Failure) in

            let lumaBand: UnsafeMutablePointer<UInt8> = storage.baseAddress!
            let cbBand: UnsafeMutablePointer<UInt8> = lumaBand + lumaBytes
            let crBand: UnsafeMutablePointer<UInt8> = cbBand + chromaBytes
            let held: UnsafeMutablePointer<UInt8> = crBand + chromaBytes
            let cbRaised: UnsafeMutablePointer<UInt8> = held + heldBytes
            let crRaised: UnsafeMutablePointer<UInt8> = cbRaised + raisedBytes
            let scratch: UnsafeMutablePointer<UInt8> = crRaised + raisedBytes

            let levels: UnsafeMutablePointer<Int16> = block.baseAddress!
            let cleared: UnsafeMutablePointer<UInt64> = UnsafeMutableRawPointer(levels)
                .assumingMemoryBound(to: UInt64.self)
            let zigzag: UnsafePointer<Int> = zigzag.baseAddress!
            let tables: UnsafePointer<Int32> = tables.baseAddress!
            let factors: UnsafePointer<UInt16> = factors.baseAddress!

            /// Writes row `y` of the image from a row of each plane at full
            /// width.
            func emit(
                _ y: Int,
                _ lumaRow: UnsafePointer<UInt8>,
                _ cbRow: UnsafePointer<UInt8>,
                _ crRow: UnsafePointer<UInt8>
            ) {
                let pixels: UnsafeMutablePointer<UInt8> = output + y * stride
                if format.isGray {
                    pixels.update(from: lumaRow, count: width)
                    return
                }
                let rgb: UnsafeMutablePointer<UInt8>
                if color {
                    if format.isPackedRGB {
                        convert(lumaRow, cbRow, crRow, width, pixels)
                        return
                    }
                    convert(lumaRow, cbRow, crRow, width, scratch)
                    rgb = scratch
                } else {
                    // A gray image as colour: each channel is the sample.
                    rgb = format.isPackedRGB ? pixels : scratch
                    for x: Int in 0 ..< width {
                        let value: UInt8 = lumaRow[x]
                        rgb[3 * x] = value
                        rgb[3 * x + 1] = value
                        rgb[3 * x + 2] = value
                    }
                    if format.isPackedRGB {
                        return
                    }
                }
                let size: Int = format.size
                let red: Int = format.red
                let green: Int = format.green
                let blue: Int = format.blue
                var pixel: UnsafeMutablePointer<UInt8> = pixels
                if let alpha: Int = format.alpha {
                    for x: Int in 0 ..< width {
                        pixel[red] = rgb[3 * x]
                        pixel[green] = rgb[3 * x + 1]
                        pixel[blue] = rgb[3 * x + 2]
                        pixel[alpha] = 0xFF
                        pixel += size
                    }
                } else {
                    for x: Int in 0 ..< width {
                        pixel[red] = rgb[3 * x]
                        pixel[green] = rgb[3 * x + 1]
                        pixel[blue] = rgb[3 * x + 2]
                        pixel += size
                    }
                }
            }

            /// Writes row `y` of the image from a row of luma and the two
            /// rows of halved chroma it lies between.
            func emit(
                _ y: Int,
                _ lumaRow: UnsafePointer<UInt8>,
                above: Int,
                below: Int,
                v: (Int32, Int32)
            ) {
                guard chroma else {
                    emit(y, lumaRow, lumaRow, lumaRow)
                    return
                }
                Self.upsample(
                    above: cbBand + above * chromaPitch, below: cbBand + below * chromaPitch,
                    extent: chromaPitch, v: v, into: cbRaised, width: width, kernel: pairs
                )
                Self.upsample(
                    above: crBand + above * chromaPitch, below: crBand + below * chromaPitch,
                    extent: chromaPitch, v: v, into: crRaised, width: width, kernel: pairs
                )
                emit(y, lumaRow, cbRaised, crRaised)
            }

            // The restart intervals, found before anything is decoded so
            // that a marker out of turn is reported whatever precedes it.
            let data: UnsafeBufferPointer<UInt8> = .init(
                start: bytes.baseAddress! + self.ecs.lowerBound, count: self.ecs.count
            )
            let intervals: [Range<Int>] = try Spectral.intervals(
                of: data, restartInterval: restartInterval
            )
            var interval: Int = -1
            var reader: JPEG.Bitstream.Direct = .init(.init(start: data.baseAddress!, count: 0))
            var predictors: (Int32, Int32, Int32) = (0, 0, 0)
            var decoded: Int = 0
            var end: Int = 0

            for row: Int in 0 ..< mcus.y {
                for column: Int in 0 ..< mcus.x {
                    if decoded == end {
                        // What the tiers' loop over the intervals comes to:
                        // running out of them with MCUs still owed is a
                        // truncated scan.
                        interval += 1
                        guard interval < intervals.count else {
                            throw .decoding(.truncatedEntropyCodedSegment(
                                decoded: decoded,
                                expected: units
                            ))
                        }
                        reader = .init(.init(
                            start: data.baseAddress! + intervals[interval].lowerBound,
                            count: intervals[interval].count
                        ))
                        predictors = (0, 0, 0)
                        end = restartInterval > 0
                            ? Swift.min(units, decoded + restartInterval)
                            : units
                    }

                    for v: Int in 0 ..< luma {
                        for h: Int in 0 ..< luma {
                            for i: Int in 0 ..< 16 {
                                cleared[i] = 0
                            }
                            let last: Int = try Spectral.decode(
                                block: levels, dc: tables, ac: tables + flat,
                                zigzag: zigzag, from: &reader, predictor: &predictors.0
                            )
                            Self.reconstruct(
                                levels, last: last, factors: factors,
                                into: lumaBand + (v * 8 * lumaPitch + (column * luma + h) * 8),
                                stride: lumaPitch, kernel: inverse
                            )
                        }
                    }
                    if color {
                        for i: Int in 0 ..< 16 {
                            cleared[i] = 0
                        }
                        let first: Int = try Spectral.decode(
                            block: levels, dc: tables + 2 * flat, ac: tables + 3 * flat,
                            zigzag: zigzag, from: &reader, predictor: &predictors.1
                        )
                        if chroma {
                            Self.reconstruct(
                                levels, last: first, factors: factors + 64,
                                into: cbBand + (chromaPitch + column * 8),
                                stride: chromaPitch, kernel: inverse
                            )
                        }
                        for i: Int in 0 ..< 16 {
                            cleared[i] = 0
                        }
                        let second: Int = try Spectral.decode(
                            block: levels, dc: tables + 4 * flat, ac: tables + 5 * flat,
                            zigzag: zigzag, from: &reader, predictor: &predictors.2
                        )
                        if chroma {
                            Self.reconstruct(
                                levels, last: second, factors: factors + 128,
                                into: crBand + (chromaPitch + column * 8),
                                stride: chromaPitch, kernel: inverse
                            )
                        }
                    }
                    decoded += 1
                }

                // The band is whole: write the rows of pixels it settles.
                let top: Int = row * lumaRows
                guard luma == 2 else {
                    for j: Int in 0 ..< 8 where top + j < height {
                        emit(
                            top + j,
                            lumaBand + j * lumaPitch,
                            cbBand + (j + 1) * chromaPitch,
                            crBand + (j + 1) * chromaPitch
                        )
                    }
                    continue
                }

                // Chroma row `c` of this band is at index `c + 1`, and the
                // last of the band before at index 0 — or, for the first
                // band, a copy of its own first row, which is the edge
                // repeated.
                if chroma, row == 0 {
                    cbBand.update(from: cbBand + chromaPitch, count: chromaPitch)
                    crBand.update(from: crBand + chromaPitch, count: chromaPitch)
                }
                // The row held over from the band before lies between its
                // last row of chroma and this band's first, nearer the
                // former.
                if chroma, row > 0, top - 1 < height {
                    emit(top - 1, held, above: 0, below: 1, v: (3, 1))
                }
                // An even row lies between the chroma row above its own
                // and its own, nearer its own; an odd row between its own
                // and the one below. The last row of the band needs the
                // next band, and waits.
                for j: Int in 0 ..< 15 where top + j < height {
                    let own: Int = (j >> 1) + 1
                    if j & 1 == 0 {
                        emit(top + j, lumaBand + j * lumaPitch, above: own - 1, below: own, v: (1, 3))
                    } else {
                        emit(top + j, lumaBand + j * lumaPitch, above: own, below: own + 1, v: (3, 1))
                    }
                }
                if chroma {
                    held.update(from: lumaBand + 15 * lumaPitch, count: lumaPitch)
                    cbBand.update(from: cbBand + 8 * chromaPitch, count: chromaPitch)
                    crBand.update(from: crBand + 8 * chromaPitch, count: chromaPitch)
                } else if top + 15 < height {
                    // Nothing to wait for without chroma.
                    emit(top + 15, lumaBand + 15 * lumaPitch, lumaBand, lumaBand)
                }
            }

            // The last row of the last band has no chroma below it but its
            // own, repeated.
            if chroma, luma == 2, mcus.y * 16 - 1 < height {
                emit(mcus.y * 16 - 1, held, above: 0, below: 0, v: (3, 1))
            }
        }
        }
        }
        }
        }
        }
    }
}
