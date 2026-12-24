extension JPEG.BandEncoder {
    /// What a progressive scan will write, before the codes it will write
    /// it in are known.
    ///
    /// A progressive scan is coded with tables made from its own symbols,
    /// so the symbols have to be counted before any can be written. The
    /// tiers walk the coefficients twice for that, once to count and once
    /// to write. This walks them once, and keeps what the walk found: each
    /// entry is a symbol and the bits that follow it, or bits alone, or a
    /// restart marker, in the order they go out. Writing the scan is then
    /// one pass over the entries with the tables that the counts gave.
    ///
    /// An entry is 32 bits. The top two say which kind it is:
    ///
    /// -   0, a symbol: which of the scan's two tables codes it in bit 29,
    ///     the symbol in the eight bits from 21, how many bits follow it
    ///     in the five from 16, and those bits below.
    /// -   1, bits alone: how many in the five bits from 16, up to
    ///     sixteen, and the bits below.
    /// -   2, a restart marker: its number in the low three bits.
    struct Tokens {
        private(set) var base: UnsafeMutablePointer<UInt32>
        private(set) var count: Int
        private var capacity: Int

        init(capacity: Int) {
            self.base = .allocate(capacity: capacity)
            self.count = 0
            self.capacity = capacity
        }

        func deallocate() {
            self.base.deallocate()
        }

        mutating func removeAll() {
            self.count = 0
        }

        @inline(never)
        private mutating func grow(to least: Int) {
            let capacity: Int = Swift.max(2 * self.capacity, least)
            let base: UnsafeMutablePointer<UInt32> = .allocate(capacity: capacity)
            base.update(from: self.base, count: self.count)
            self.base.deallocate()
            self.base = base
            self.capacity = capacity
        }

        @inline(__always)
        mutating func append(_ token: UInt32) {
            if self.count == self.capacity {
                self.grow(to: self.count + 1)
            }
            self.base[self.count] = token
            self.count &+= 1
        }

        mutating func append(contentsOf other: Tokens) {
            if self.count + other.count > self.capacity {
                self.grow(to: self.count + other.count)
            }
            (self.base + self.count).update(from: other.base, count: other.count)
            self.count += other.count
        }

        /// Appends the low `count` bits of `bits`, at most 64 of them, as
        /// entries of bits alone.
        @inline(__always)
        mutating func append(bits: UInt64, count: Int) {
            var left: Int = count
            while left > 16 {
                left &-= 16
                self.append(
                    1 << 30 | 16 << 16 | .init(truncatingIfNeeded: (bits &>> UInt64(left)) & 0xFFFF)
                )
            }
            if left > 0 {
                let low: UInt64 = bits & ((1 &<< UInt64(left)) &- 1)
                self.append(1 << 30 | UInt32(left) << 16 | .init(truncatingIfNeeded: low))
            }
        }
    }

    /// The state of a progressive scan being gathered into ``Tokens``.
    ///
    /// `JPEG.Progression` with its two queues of correction bits, and the
    /// counts a table is made from.
    struct Gathering {
        var tokens: Tokens
        /// The correction bits of the blocks in the run of finished blocks
        /// not yet written: `Progression.committed`.
        var held: Tokens
        /// How many blocks that run is.
        var eobrun: Int
        /// The correction bits of the block being coded, since its last
        /// symbol: `Progression.pending`. A block has at most 63.
        var pending: UInt64
        var pendingCount: Int
        /// How often each symbol was appended, for each of the two tables.
        let frequencies: UnsafeMutablePointer<Int>
        /// How many bits the entries hold besides their symbols' codes.
        var loose: Int
        /// How many restart markers.
        var restarts: Int

        @inline(__always)
        mutating func symbol(_ symbol: Int, table: Int = 0, bits: UInt32 = 0, count: Int = 0) {
            self.frequencies[table &<< 8 | symbol] &+= 1
            self.loose &+= count
            self.tokens.append(
                UInt32(truncatingIfNeeded: table) << 29
                    | UInt32(truncatingIfNeeded: symbol) << 21
                    | UInt32(truncatingIfNeeded: count) << 16
                    | bits
            )
        }

        /// `Progression.flush(to:using:)`: the run of finished blocks, if
        /// there is one, and the correction bits of the blocks in it.
        @inline(__always)
        mutating func flush(table: Int) {
            guard self.eobrun > 0 else {
                return
            }
            self.flushRun(table: table)
        }

        @inline(never)
        private mutating func flushRun(table: Int) {
            let category: Int = Int.bitWidth - self.eobrun.leadingZeroBitCount - 1
            self.symbol(
                category << 4, table: table,
                bits: .init(truncatingIfNeeded: self.eobrun - (1 << category)),
                count: category
            )
            self.eobrun = 0
            self.tokens.append(contentsOf: self.held)
            self.held.removeAll()
        }

        /// `Progression.flushPending(to:)`.
        @inline(__always)
        mutating func flushPending() {
            guard self.pendingCount > 0 else {
                return
            }
            self.loose &+= self.pendingCount
            self.tokens.append(bits: self.pending, count: self.pendingCount)
            self.pending = 0
            self.pendingCount = 0
        }

        /// `Progression.endOfBand()`, and the test its callers make of the
        /// longest run a symbol can carry.
        @inline(__always)
        mutating func endOfBand(table: Int) {
            self.eobrun &+= 1
            if self.pendingCount > 0 {
                self.loose &+= self.pendingCount
                self.held.append(bits: self.pending, count: self.pendingCount)
                self.pending = 0
                self.pendingCount = 0
            }
            if self.eobrun == 0x7FFF {
                self.flush(table: table)
            }
        }

        /// A restart marker, after whatever the scan was in the middle of.
        mutating func restart(_ phase: Int, table: Int?) {
            if let table: Int = table {
                self.flush(table: table)
            }
            self.restarts += 1
            self.tokens.append(2 << 30 | UInt32(truncatingIfNeeded: phase))
        }
    }

    /// One plane's blocks among those of the image.
    struct Blocks {
        /// The index of its first block.
        let first: Int
        /// How many blocks a row of it holds.
        let pitch: Int
        /// How many blocks of it one MCU holds, across and down.
        let sampling: (x: Int, y: Int)
        /// The blocks a scan of this plane alone covers.
        let alone: (x: Int, y: Int)
    }

    /// Gathers the first pass of an AC scan over one block.
    ///
    /// `Spectral.encode(acFirst:…)`, from levels in zigzag order and the
    /// mask of those that are not zero.
    ///
    /// -   Returns: False for a level no code can carry.
    @inline(__always)
    static func gather(
        acFirst block: UnsafePointer<Int16>,
        mask: UInt64,
        band: Range<Int>,
        approximation: Int,
        table: Int,
        into scan: inout Gathering
    ) -> Bool {
        var mask: UInt64 = mask
        var next: Int = band.lowerBound
        while mask != 0 {
            let k: Int = mask.trailingZeroBitCount
            mask &= mask &- 1
            let level: Int = .init(block[k])
            // Toward zero, as the tiers shift it.
            let magnitude: Int = (level < 0 ? 0 &- level : level) &>> approximation
            guard magnitude != 0 else {
                continue
            }

            scan.flush(table: table)

            var run: Int = k &- next
            next = k &+ 1
            while run >= 16 {
                scan.symbol(0xF0, table: table)
                run &-= 16
            }
            let amplitude: (category: Int, bits: UInt16) =
                JPEG.BitstreamWriter.amplitude(of: level < 0 ? 0 &- magnitude : magnitude)
            guard amplitude.category <= 15 else {
                return false
            }
            scan.symbol(
                run &<< 4 | amplitude.category, table: table,
                bits: .init(amplitude.bits), count: amplitude.category
            )
        }
        if next < band.upperBound {
            scan.endOfBand(table: table)
        }
        return true
    }

    /// Gathers a refinement of an AC scan over one block.
    ///
    /// `Spectral.encode(acRefining:…)`. That procedure reads every level
    /// of the band twice; this reads the ones that are not zero, once.
    @inline(__always)
    static func gather(
        acRefining block: UnsafePointer<Int16>,
        mask: UInt64,
        band: Range<Int>,
        approximation: Int,
        table: Int,
        into scan: inout Gathering
    ) {
        // Of the levels that are not zero: which come to nothing at this
        // bit, which come to one and so appear in this scan, which are
        // already there and owe a correction, and what the correction is.
        var appearing: UInt64 = 0
        var present: UInt64 = 0
        var corrections: UInt64 = 0
        var negative: UInt64 = 0
        var mask: UInt64 = mask
        while mask != 0 {
            let k: Int = mask.trailingZeroBitCount
            mask &= mask &- 1
            let level: Int = .init(block[k])
            let magnitude: Int = (level < 0 ? 0 &- level : level) &>> approximation
            let place: UInt64 = 1 &<< UInt64(k)
            if magnitude == 1 {
                appearing |= place
                if level < 0 {
                    negative |= place
                }
            } else if magnitude > 1 {
                present |= place
                if magnitude & 1 != 0 {
                    corrections |= place
                }
            }
        }

        // The last level to appear. Past it a run of zeros is not coded
        // sixteen at a time: it is the end of the band.
        let last: Int = appearing == 0 ? -1 : 63 &- appearing.leadingZeroBitCount

        var live: UInt64 = appearing | present
        var run: Int = 0
        var next: Int = band.lowerBound
        while live != 0 {
            let k: Int = live.trailingZeroBitCount
            live &= live &- 1
            let place: UInt64 = 1 &<< UInt64(k)
            run &+= k &- next
            next = k &+ 1

            while run > 15, k <= last {
                scan.flush(table: table)
                scan.symbol(0xF0, table: table)
                run &-= 16
                scan.flushPending()
            }

            guard appearing & place != 0 else {
                scan.pending = scan.pending &<< 1 | (corrections & place != 0 ? 1 : 0)
                scan.pendingCount &+= 1
                continue
            }

            scan.flush(table: table)
            // A level that appears is one or minus one, so only its sign
            // is sent.
            scan.symbol(
                run &<< 4 | 1, table: table, bits: negative & place != 0 ? 0 : 1, count: 1
            )
            scan.flushPending()
            run = 0
        }
        run &+= band.upperBound &- next

        if run > 0 || scan.pendingCount > 0 {
            scan.endOfBand(table: table)
        }
    }

    /// Writes what a scan gathered, in the codes of its tables.
    ///
    /// -   Parameters:
    ///     -   entries: The 256 entries of each of the scan's two tables,
    ///         as `Huffman.Encoder.withUnsafeEntries` gives them.
    ///     -   output: Room for all of it: see ``room(for:entries:)``.
    ///
    /// -   Returns: One past the last byte written.
    static func write(
        _ scan: Gathering,
        entries: UnsafePointer<UInt32>,
        to output: UnsafeMutablePointer<UInt8>
    ) -> UnsafeMutablePointer<UInt8> {
        var bits: Bits = .init(cursor: output)
        let tokens: UnsafeMutablePointer<UInt32> = scan.tokens.base
        for index: Int in 0 ..< scan.tokens.count {
            let token: UInt32 = tokens[index]
            let count: Int = .init(truncatingIfNeeded: (token &>> 16) & 31)
            switch token &>> 30 {
            case 0:
                // The table's bit and the symbol's eight, together, are an
                // index into the two tables end to end.
                let entry: UInt32 = entries[.init(truncatingIfNeeded: (token &>> 21) & 0x1FF)]
                bits.write(
                    UInt64(entry & 0xFFFF) &<< UInt64(count) | UInt64(token & 0xFFFF),
                    count: .init(truncatingIfNeeded: entry &>> 16) &+ count
                )
            case 1:
                bits.write(.init(token & 0xFFFF), count: count)
            default:
                bits.finish()
                bits.cursor[0] = 0xFF
                bits.cursor[1] = 0xD0 + .init(truncatingIfNeeded: token & 7)
                bits.cursor += 2
            }
        }
        bits.finish()
        return bits.cursor
    }

    /// The most bytes ``write(_:entries:to:)`` can come to: every bit the
    /// scan holds, each stretch between markers padded to a byte, every
    /// byte stuffed, and the eight the writer may hold at once.
    static func room(for scan: Gathering, entries: UnsafePointer<UInt32>) -> Int {
        var bits: Int = scan.loose
        for index: Int in 0 ..< 512 {
            bits += scan.frequencies[index] * .init(entries[index] >> 16)
        }
        return 2 * ((bits + 7) / 8 + scan.restarts + 1) + 2 * scan.restarts + 16
    }

    /// Encodes pixels to a progressive file, if this is an image it takes.
    ///
    /// The file `Spectral.compress(progressive:…)` writes for the same
    /// image: the same scans in the same order, each with the tables its
    /// own symbols give.
    ///
    /// The front of it is the baseline encoder's: a row of MCUs of pixels
    /// into a band, and each block of the band transformed. But a
    /// progressive file visits every block once for each scan, so the
    /// levels cannot be coded as they are made, and are kept — in zigzag
    /// order, as the kernel leaves them, with the mask it returns of those
    /// that are not zero. Each scan is then gathered from them into
    /// ``Tokens`` and written.
    ///
    /// -   Returns: Whether the file was written. If not, nothing was.
    static func encode<Destination>(
        progressive pixels: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        format: JPEG.PixelFormat,
        metadata: [JPEG.Metadata],
        options: JPEG.EncodeOptions,
        stream: inout Destination
    ) throws(JPEG.Failure) -> Bool where Destination: JPEG.Bytestream.Destination {
        // One component: the caller's samples if they are gray, and the
        // luma of its pixels if they are not and no chroma is wanted.
        let color: Bool = !format.isGray && options.subsampling != .gray
        let luma: (x: Int, y: Int)
        switch options.subsampling {
        case _ where !color:    luma = (1, 1)
        case .s444, .gray:      luma = (1, 1)
        case .s422:             luma = (2, 1)
        case .s420:             luma = (2, 2)
        }

        let process: JPEG.Process = .progressive(coding: .huffman, differential: false)
        let unit: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let layout: JPEG.Layout<JPEG.Common> = color
            ? try .init(
                format: .ycc(1, 2, 3, precision: 8),
                process: process,
                width: width,
                height: height,
                sampling: [options.subsampling.luma, unit, unit],
                selectors: [0, 1, 1]
            )
            : try .init(
                format: .y(1, precision: 8),
                process: process,
                width: width,
                height: height,
                sampling: [unit],
                selectors: [0]
            )
        let components: Int = color ? 3 : 1

        // The tables `Planar.compress` chooses for a process that is not
        // baseline, whose factors may pass 255. Tables with one that does
        // have no form the kernel divides by, and go to the tiers.
        var quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization] = [:]
        let lumaQuanta: JPEG.Table.Quantization =
            .standard(.luminance, quality: options.quality, target: 0, baseline: false)
        let chromaQuanta: JPEG.Table.Quantization =
            .standard(.chrominance, quality: options.quality, target: 1, baseline: false)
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
        var file: [UInt8] = []
        try file.format(
            opening: try layout.frame(), quanta: quanta, metadata: metadata + options.metadata
        )
        if restartInterval > 0 {
            try file.format(
                marker: .restartInterval,
                body: [
                    .init(truncatingIfNeeded: restartInterval >> 8),
                    .init(truncatingIfNeeded: restartInterval),
                ]
            )
        }

        // Where each plane's blocks are kept.
        let mcus: (x: Int, y: Int) = layout.mcus
        let single: JPEG.Header.Scan = .init(
            band: 0 ..< 1, bits: 0 ..< Int.max,
            components: [.init(component: layout.keys[0], dc: 0, ac: 0)]
        )
        var planes: [Blocks] = []
        var count: Int = 0
        for plane: Int in 0 ..< components {
            let blocks: (x: Int, y: Int) = layout.blocks(plane: plane)
            planes.append(.init(
                first: count,
                pitch: blocks.x,
                sampling: plane == 0 ? luma : (1, 1),
                alone: layout.blocks(plane: plane, scan: single)
            ))
            count += blocks.x * blocks.y
        }

        let forward: JPEG.Kernel.ForwardTransformQuantizeBytes =
            JPEG.Kernel.forwardTransformQuantizeBytes

        let levels: UnsafeMutablePointer<Int16> = .allocate(capacity: 64 * count)
        let masks: UnsafeMutablePointer<UInt64> = .allocate(capacity: count)
        let frequencies: UnsafeMutablePointer<Int> = .allocate(capacity: 512)
        var scan: Gathering = .init(
            tokens: .init(capacity: 1 << 16), held: .init(capacity: 1 << 10),
            eobrun: 0, pending: 0, pendingCount: 0,
            frequencies: frequencies, loose: 0, restarts: 0
        )
        defer {
            levels.deallocate()
            masks.deallocate()
            frequencies.deallocate()
            scan.tokens.deallocate()
            scan.held.deallocate()
        }

        // Every block of the image, transformed.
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
            for row: Int in 0 ..< mcus.y {
                bands.load(row: row)
                for column: Int in 0 ..< mcus.x {
                    for v: Int in 0 ..< luma.y {
                        for h: Int in 0 ..< luma.x {
                            let at: Int =
                                (row * luma.y + v) * planes[0].pitch + column * luma.x + h
                            masks[at] = forward(
                                bands.luma + (v * 8 * bands.lumaPitch + (column * luma.x + h) * 8),
                                bands.lumaPitch, lumaR, levels + 64 * at
                            )
                        }
                    }
                    guard color else {
                        continue
                    }
                    let cb: Int = planes[1].first + row * mcus.x + column
                    masks[cb] = forward(
                        bands.cb + column * 8, bands.chromaPitch, chromaR, levels + 64 * cb
                    )
                    let cr: Int = planes[2].first + row * mcus.x + column
                    masks[cr] = forward(
                        bands.cr + column * 8, bands.chromaPitch, chromaR, levels + 64 * cr
                    )
                }
            }
        }
        }
        }

        let zeros: [Int] = .init(repeating: 0, count: 256)
        var entries: [UInt32] = .init(repeating: 0, count: 512)

        for header: JPEG.Header.Scan in layout.progression() {
            guard let indices: [Int] = try? layout.validate(scan: header) else {
                return false
            }
            let kind: JPEG.Header.Scan.Kind = header.kind(process: process)
            let refining: Bool
            let dc: Bool
            switch kind {
            case .dc(refining: let r):  (dc, refining) = (true, r)
            case .ac(refining: let r):  (dc, refining) = (false, r)
            case .sequential:           return false
            }
            let interleaved: Bool = indices.count > 1
            guard interleaved ? dc && color && indices == [0, 1, 2] : true else {
                return false
            }
            // The scripts written here keep to two slots, the first plane
            // in one and the rest in the other, the same for both classes.
            for (index, component): (Int, JPEG.ScanComponent) in zip(indices, header.components) {
                let slot: JPEG.Table.Huffman.Key = .init(index == 0 ? 0 : 1)
                guard component.dc == slot, component.ac == slot else {
                    return false
                }
            }

            let approximation: Int = header.approximation
            let band: Range<Int> = header.band
            let within: UInt64 = (band.upperBound == 64 ? 0 : 1 &<< UInt64(band.upperBound))
                &- (1 &<< UInt64(band.lowerBound))
            let units: (x: Int, y: Int) = interleaved ? mcus : planes[indices[0]].alone
            let total: Int = units.x * units.y

            scan.tokens.removeAll()
            scan.held.removeAll()
            scan.eobrun = 0
            scan.pending = 0
            scan.pendingCount = 0
            scan.loose = 0
            scan.restarts = 0
            frequencies.update(repeating: 0, count: 512)

            var predictors: (Int32, Int32, Int32) = (0, 0, 0)
            var phase: Int = 0
            // The bits of a DC refinement, which is nothing else, sixteen
            // to an entry.
            var raw: UInt64 = 0
            var rawCount: Int = 0

            for index: Int in 0 ..< total {
                let x: Int = index % units.x
                let y: Int = index / units.x

                if dc {
                    for plane: Int in interleaved ? 0 ..< 3 : indices[0] ..< indices[0] + 1 {
                        let blocks: Blocks = planes[plane]
                        let sampling: (x: Int, y: Int) = interleaved ? blocks.sampling : (1, 1)
                        for v: Int in 0 ..< sampling.y {
                            for h: Int in 0 ..< sampling.x {
                                let at: Int = blocks.first
                                    + (y * sampling.y + v) * blocks.pitch + x * sampling.x + h
                                let level: Int32 = .init(levels[64 * at])
                                if refining {
                                    raw = raw &<< 1 | UInt64((level >> Int32(approximation)) & 1)
                                    rawCount &+= 1
                                    if rawCount == 16 {
                                        scan.loose &+= 16
                                        scan.tokens.append(bits: raw, count: 16)
                                        raw = 0
                                        rawCount = 0
                                    }
                                    continue
                                }
                                let value: Int32 = level >> Int32(approximation)
                                let difference: Int
                                switch plane {
                                case 0:
                                    difference = .init(value &- predictors.0)
                                    predictors.0 = value
                                case 1:
                                    difference = .init(value &- predictors.1)
                                    predictors.1 = value
                                default:
                                    difference = .init(value &- predictors.2)
                                    predictors.2 = value
                                }
                                let amplitude: (category: Int, bits: UInt16) =
                                    JPEG.BitstreamWriter.amplitude(of: difference)
                                guard amplitude.category <= 15 else {
                                    return false
                                }
                                scan.symbol(
                                    amplitude.category, table: plane == 0 ? 0 : 1,
                                    bits: .init(amplitude.bits), count: amplitude.category
                                )
                            }
                        }
                    }
                } else {
                    let blocks: Blocks = planes[indices[0]]
                    let at: Int = blocks.first + y * blocks.pitch + x
                    let table: Int = indices[0] == 0 ? 0 : 1
                    if refining {
                        Self.gather(
                            acRefining: levels + 64 * at, mask: masks[at] & within, band: band,
                            approximation: approximation, table: table, into: &scan
                        )
                    } else {
                        guard Self.gather(
                            acFirst: levels + 64 * at, mask: masks[at] & within, band: band,
                            approximation: approximation, table: table, into: &scan
                        ) else {
                            return false
                        }
                    }
                }

                if restartInterval > 0, (index + 1) % restartInterval == 0, index + 1 < total {
                    if rawCount > 0 {
                        scan.loose &+= rawCount
                        scan.tokens.append(bits: raw, count: rawCount)
                        raw = 0
                        rawCount = 0
                    }
                    scan.restart(phase, table: dc ? nil : (indices[0] == 0 ? 0 : 1))
                    phase = (phase + 1) & 7
                    predictors = (0, 0, 0)
                }
            }
            if rawCount > 0 {
                scan.loose &+= rawCount
                scan.tokens.append(bits: raw, count: rawCount)
            }
            if !dc {
                scan.flush(table: indices[0] == 0 ? 0 : 1)
            }

            // The tables `Spectral.tables(for:restartInterval:)` builds:
            // one of each class for every slot the scan names, from the
            // counts of the class it codes and from no counts at all for
            // the other. A DC refinement has no codes and no tables.
            var tables: JPEG.Tables = .init()
            if !(dc && refining) {
                for component: JPEG.ScanComponent in header.components {
                    let slot: Int = component.dc == .init(0) ? 0 : 1
                    let counted: [Int] = .init(
                        UnsafeBufferPointer(start: frequencies + 256 * slot, count: 256)
                    )
                    tables.push(
                        try .optimal(
                            frequencies: dc ? counted : zeros, target: component.dc, class: .dc
                        )
                    )
                    tables.push(
                        try .optimal(
                            frequencies: dc ? zeros : counted, target: component.ac, class: .ac
                        )
                    )
                }
            }
            for table: JPEG.Table.Huffman
                in tables.dc.values.sorted(by: { $0.target < $1.target })
                    + tables.ac.values.sorted(by: { $0.target < $1.target })
            {
                try file.format(marker: .huffman, body: table.serialized())
            }
            try file.format(marker: .scan, body: header.serialized(process: process))

            for slot: Int in 0 ..< 2 {
                let table: JPEG.Table.Huffman? = dc ? tables.dc[.init(slot)] : tables.ac[.init(slot)]
                let encoder: JPEG.Table.Huffman.Encoder? = table?.encoder()
                for symbol: Int in 0 ..< 256 {
                    entries[256 * slot + symbol] = 0
                }
                encoder?.withUnsafeEntries {
                    for symbol: Int in 0 ..< 256 {
                        entries[256 * slot + symbol] = $0[symbol]
                    }
                }
            }
            // Every symbol counted has a code in the table its count made.
            for index: Int in 0 ..< 512 where frequencies[index] > 0 {
                guard entries[index] >> 16 > 0 else {
                    return false
                }
            }

            let gathered: Gathering = scan
            let ecs: [UInt8] = entries.withUnsafeBufferPointer { entries in
                let room: Int = Self.room(for: gathered, entries: entries.baseAddress!)
                return .init(unsafeUninitializedCapacity: room) { buffer, initialized in
                    let end: UnsafeMutablePointer<UInt8> = Self.write(
                        gathered, entries: entries.baseAddress!, to: buffer.baseAddress!
                    )
                    initialized = end - buffer.baseAddress!
                }
            }
            file.append(contentsOf: ecs)
        }

        try file.format(marker: .end)
        guard stream.write(file) != nil else {
            throw .encoding(.unsupportedProcess(process))
        }
        return true
    }
}

extension JPEG.BandEncoder {
    /// Codes one AC scan of a progressive file from the levels of the plane
    /// it is a scan of, and builds the table it is coded with.
    ///
    /// For `Spectral.compress(progressive:…)`, which is what writes a
    /// progressive file `encode(progressive:…)` does not: one of
    /// twelve-bit samples, or made from coefficients and not from pixels.
    /// A scan is gathered once, as it is there, into the symbols it comes
    /// to and how often each occurs, the table is built from the counts,
    /// and the symbols are written with it. The scan loop of `Spectral`
    /// walks the blocks twice for the same bytes, once to count and once
    /// to write, and asks of each of a block's coefficients whether it is
    /// zero each time.
    ///
    /// The levels of a plane are in the order of a block's rows, and the
    /// gathering reads a block in the order of the scan, so the band of
    /// each block is first put in that order, with which of it is not zero.
    ///
    /// - Parameters:
    ///   - levels: The plane's coefficients, block after block.
    ///   - units: How many blocks the scan codes, across and down.
    ///   - pitch: How many blocks the plane holds across.
    /// - Returns: What `Spectral.tables(for:restartInterval:)` and
    ///   `Spectral.encode(scan:encoders:restartInterval:)` return for the
    ///   scan, or nil for a scan that is left to them, as one with a
    ///   coefficient that cannot be coded is, for them to say so.
    static func coded(
        ac levels: UnsafeBufferPointer<Int16>,
        refining: Bool,
        band: Range<Int>,
        approximation: Int,
        component: JPEG.ScanComponent,
        units: (x: Int, y: Int),
        pitch: Int,
        restartInterval: Int
    ) throws(JPEG.Failure) -> (tables: JPEG.Tables, ecs: [UInt8])? {
        let count: Int = levels.count / 64
        guard
        approximation <= 13,
        band.lowerBound >= 1, band.upperBound <= 64, !band.isEmpty,
        units.x > 0, units.y > 0, units.x <= pitch,
        (units.y - 1) * pitch + units.x <= count,
        let levels: UnsafePointer<Int16> = levels.baseAddress
        else {
            return nil
        }

        let frequencies: UnsafeMutablePointer<Int> = .allocate(capacity: 512)
        frequencies.initialize(repeating: 0, count: 512)
        var scan: Gathering = .init(
            tokens: .init(capacity: 1 << 16), held: .init(capacity: 1 << 10),
            eobrun: 0, pending: 0, pendingCount: 0,
            frequencies: frequencies, loose: 0, restarts: 0
        )
        defer {
            frequencies.deallocate()
            scan.tokens.deallocate()
            scan.held.deallocate()
        }

        let total: Int = units.x * units.y
        let whole: Bool = JPEG.zigzag.withUnsafeBufferPointer {
            (zigzag: UnsafeBufferPointer<Int>) -> Bool in
            withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
                (ordered: UnsafeMutableBufferPointer<Int16>) -> Bool in
                let zigzag: UnsafePointer<Int> = zigzag.baseAddress!
                let ordered: UnsafeMutablePointer<Int16> = ordered.baseAddress!
                ordered.initialize(repeating: 0, count: 64)
                var phase: Int = 0

                for index: Int in 0 ..< total {
                    let block: UnsafePointer<Int16> =
                        levels + 64 * ((index / units.x) * pitch + index % units.x)
                    var mask: UInt64 = 0
                    for k: Int in band {
                        let level: Int16 = block[zigzag[k]]
                        ordered[k] = level
                        mask |= (level != 0 ? 1 : 0) &<< UInt64(k)
                    }

                    if refining {
                        Self.gather(
                            acRefining: ordered, mask: mask, band: band,
                            approximation: approximation, table: 0, into: &scan
                        )
                    } else {
                        guard Self.gather(
                            acFirst: ordered, mask: mask, band: band,
                            approximation: approximation, table: 0, into: &scan
                        ) else {
                            return false
                        }
                    }

                    if restartInterval > 0, (index + 1) % restartInterval == 0, index + 1 < total {
                        scan.restart(phase, table: 0)
                        phase = (phase + 1) & 7
                    }
                }
                scan.flush(table: 0)
                return true
            }
        }
        guard whole else {
            return nil
        }

        // The tables `Spectral.tables(for:restartInterval:)` builds: one of
        // each class for the component, the DC one from no counts at all.
        var tables: JPEG.Tables = .init()
        let table: JPEG.Table.Huffman = try .optimal(
            frequencies: .init(UnsafeBufferPointer(start: frequencies, count: 256)),
            target: component.ac, class: .ac
        )
        tables.push(
            try .optimal(
                frequencies: .init(repeating: 0, count: 256), target: component.dc, class: .dc
            )
        )
        tables.push(table)

        var entries: [UInt32] = .init(repeating: 0, count: 512)
        table.encoder().withUnsafeEntries {
            for symbol: Int in 0 ..< 256 {
                entries[symbol] = $0[symbol]
            }
        }
        for symbol: Int in 0 ..< 256 where frequencies[symbol] > 0 {
            guard entries[symbol] >> 16 > 0 else {
                return nil
            }
        }

        let gathered: Gathering = scan
        let ecs: [UInt8] = entries.withUnsafeBufferPointer { entries in
            let room: Int = Self.room(for: gathered, entries: entries.baseAddress!)
            return .init(unsafeUninitializedCapacity: room) { buffer, initialized in
                let end: UnsafeMutablePointer<UInt8> = Self.write(
                    gathered, entries: entries.baseAddress!, to: buffer.baseAddress!
                )
                initialized = end - buffer.baseAddress!
            }
        }
        return (tables, ecs)
    }
}
