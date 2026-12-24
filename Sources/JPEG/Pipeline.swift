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
    /// coded, one scan, gray or Y′CbCr at 4:4:4, 4:2:2 or 4:2:0, ending in
    /// an EOI — and a progressive file of the same, and declines everything else by failing to initialize, which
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
        /// The sampling of the luma component: 1 by 1, or with the chroma
        /// at 1 by 1 and so halved, 2 by 1 or 2 by 2.
        private let luma: (x: Int, y: Int)
        private let mcus: (x: Int, y: Int)
        /// Where the entropy coded data lies in the file.
        private let ecs: Range<Int>
        private let restartInterval: Int
        /// The DC then the AC table of each component, flattened, and
        /// after all of those each component's AC table shortened.
        private let tables: [Int32]
        /// The 64 quantization factors of each component.
        private let factors: [UInt16]
        /// The coefficients of a progressive file, which are all read
        /// before any of it can be written; `nil` for a baseline one.
        private let stored: Stored?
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
        guard Self.isEnabled,
        let plan: Self = bytes.withUnsafeBufferPointer({ try? Self.plan(bytes, whole: $0) })
        else {
            return nil
        }
        self = plan
    }

    /// Plans the decoding of a file that is somebody else's memory, without
    /// copying it.
    ///
    /// The headers are read from an array, as everything that parses a
    /// header here expects, but the array holds only them: the file as far
    /// as ``JPEG/headerLength(of:)`` reckons its first scan's header to
    /// run. The entropy coded data, which is nearly all of a file, is read
    /// where it lies.
    ///
    /// A file whose headers that walk cannot follow is declined, as is one
    /// this would decline for any other reason. A caller with only a
    /// pointer then makes an array of the whole file and starts again, so
    /// that nothing is decided here that the array would decide otherwise.
    init?(_ bytes: UnsafeBufferPointer<UInt8>) {
        guard Self.isEnabled,
        let length: Int = JPEG.headerLength(of: bytes),
        let plan: Self = try? Self.plan(.init(bytes[..<length]), whole: bytes)
        else {
            return nil
        }
        self = plan
    }

    /// -   Parameters:
    ///     -   head: The file at least as far as the header of its first
    ///         scan.
    ///     -   whole: The file.
    private static func plan(
        _ head: [UInt8],
        whole: UnsafeBufferPointer<UInt8>
    ) throws(JPEG.Failure) -> Self? {
        var stream: JPEG.Bytestream.Cursor = .init(head)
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
                    whole, frame: frame, scan: data, start: stream.offset,
                    huffman: huffman, quanta: quanta,
                    restartInterval: restartInterval, metadata: metadata
                )

            default:
                continue
            }
        }
    }

    private static func plan(
        _ bytes: UnsafeBufferPointer<UInt8>,
        frame: JPEG.Header.Frame,
        scan data: [UInt8],
        start: Int,
        huffman: JPEG.Tables,
        quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization],
        restartInterval: Int,
        metadata: [JPEG.Metadata]
    ) throws(JPEG.Failure) -> Self? {
        let progressive: Bool
        switch frame.process {
        case .baseline, .extended(coding: .huffman, differential: false):
            progressive = false
        case .progressive(coding: .huffman, differential: false):
            progressive = true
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

        let unit: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let luma: (x: Int, y: Int)
        switch layout.planes.count {
        case 1:
            guard layout.planes[0].sampling == unit else {
                return nil
            }
            luma = (1, 1)
        case 3:
            guard layout.planes[1].sampling == unit, layout.planes[2].sampling == unit else {
                return nil
            }
            switch layout.planes[0].sampling {
            case unit:              luma = (1, 1)
            case .init(x: 2, y: 1): luma = (2, 1)
            case .init(x: 2, y: 2): luma = (2, 2)
            default:                return nil
            }
        default:
            return nil
        }

        if progressive {
            // Many scans, and every one of them read here, before there is
            // anything to hand back: see `gather`.
            var extents: [Extent] = []
            var factors: [UInt16] = []
            var count: Int = 0
            let single: JPEG.Header.Scan = .init(
                band: 0 ..< 1, bits: 0 ..< Int.max,
                components: [.init(component: layout.keys[0], dc: 0, ac: 0)]
            )
            for plane: Int in layout.planes.indices {
                guard let table: JPEG.Table.Quantization = quanta[layout.planes[plane].selector]
                else {
                    return nil
                }
                factors.append(contentsOf: table.factors)
                let blocks: (x: Int, y: Int) = layout.blocks(plane: plane)
                extents.append(.init(
                    first: count,
                    pitch: blocks.x,
                    sampling: plane == 0 ? luma : (1, 1),
                    alone: layout.blocks(plane: plane, scan: single)
                ))
                count += blocks.x * blocks.y
            }
            guard let stored: Stored = Self.gather(
                bytes, layout: layout, extents: extents, count: count,
                scan: data, start: start, huffman: huffman,
                restartInterval: restartInterval
            ) else {
                return nil
            }
            return .init(
                width: frame.width,
                height: frame.height,
                metadata: metadata,
                components: layout.planes.count,
                luma: luma,
                mcus: layout.mcus,
                ecs: start ..< start,
                restartInterval: 0,
                tables: [],
                factors: factors,
                stored: stored
            )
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

        let flat: Int = JPEG.Table.Huffman.flatCount
        let short: Int = JPEG.Data.Spectral<JPEG.Common>.shortCount
        let shorts: Int = 2 * flat * scan.components.count
        var tables: [Int32] = .init(
            repeating: 0, count: (2 * flat + short) * scan.components.count
        )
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
                JPEG.Data.Spectral<JPEG.Common>.shorten(
                    ac: $0.baseAddress! + 2 * flat * index + flat,
                    into: $0.baseAddress! + shorts + short * index
                )
            }
            factors.append(contentsOf: table.factors)
        }

        // The scan must be the last thing in the file but its EOI. Where
        // the entropy coded data ends is where `segment(prefix:)` would
        // end it: at the first 0xFF that neither a zero nor a restart
        // marker follows.
        guard
        let end: Int = Self.terminator(of: bytes, from: start),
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
            factors: factors,
            stored: nil
        )
    }

    /// The position of the `0xFF` that ends entropy coded data starting at
    /// `start`, or `nil` if the bytes run out first.
    static func terminator(of bytes: UnsafeBufferPointer<UInt8>, from start: Int) -> Int? {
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
        try bytes.withUnsafeBufferPointer { (bytes) throws(JPEG.Failure) in
            try self.decode(bytes, as: format, into: output, stride: stride)
        }
    }

    /// The coefficients the tiers have read of a file this did not read
    /// itself, to be written out as this writes a progressive file's.
    ///
    /// An arithmetic-coded file is read by the tiers, as is a Huffman-coded
    /// one whose headers or scans are of a shape this does not follow. What
    /// they read is the image's coefficients, and for an eight-bit image of
    /// the usual components and samplings those are what ``Stored`` holds:
    /// the tiers then made planes of sixteen-bit samples of the whole of
    /// it, and pixels of those, where this makes a band of bytes at a time.
    /// It is the same pixels, since it is the same blocks through the same
    /// transforms.
    ///
    /// `nil` for an image this would decline in any file.
    init?(_ spectral: JPEG.Data.Spectral<JPEG.Common>) {
        let layout: JPEG.Layout<JPEG.Common> = spectral.layout
        guard Self.isEnabled, layout.format.precision == 8,
            layout.width > 0, layout.height > 0
        else {
            return nil
        }
        switch layout.format {
        case .y, .ycc:  break
        default:        return nil
        }

        let unit: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let luma: (x: Int, y: Int)
        switch layout.planes.count {
        case 1:
            guard layout.planes[0].sampling == unit else {
                return nil
            }
            luma = (1, 1)
        case 3:
            guard layout.planes[1].sampling == unit, layout.planes[2].sampling == unit else {
                return nil
            }
            switch layout.planes[0].sampling {
            case unit:              luma = (1, 1)
            case .init(x: 2, y: 1): luma = (2, 1)
            case .init(x: 2, y: 2): luma = (2, 2)
            default:                return nil
            }
        default:
            return nil
        }

        var factors: [UInt16] = []
        var count: Int = 0
        for plane: Int in layout.planes.indices {
            guard let table: JPEG.Table.Quantization = spectral.quanta[layout.planes[plane].selector],
                spectral.planes[plane].blocks == layout.blocks(plane: plane)
            else {
                return nil
            }
            factors.append(contentsOf: table.factors)
            count += spectral.planes[plane].blocks.x * spectral.planes[plane].blocks.y
        }

        // The levels as they lie in the planes, one plane after another,
        // and of each block whether it has anything but a DC term, which is
        // all that is asked of a mask once the scans have been read.
        var stored: Stored = .init(levels: [], masks: .init(repeating: 0, count: count))
        stored.levels.reserveCapacity(64 * count)
        for plane: JPEG.Data.SpectralPlane in spectral.planes {
            plane.withLevels { (levels: UnsafeBufferPointer<Int16>) in
                stored.levels.append(contentsOf: levels)
            }
        }
        guard stored.levels.count == 64 * count else {
            return nil
        }
        let marks: JPEG.Kernel.NonzeroMask? = JPEG.Kernel.nonzeroMask
        stored.levels.withUnsafeBufferPointer { (levels: UnsafeBufferPointer<Int16>) in
            stored.masks.withUnsafeMutableBufferPointer {
                (masks: inout UnsafeMutableBufferPointer<UInt64>) in
                for block: Int in 0 ..< count {
                    let base: UnsafePointer<Int16> = levels.baseAddress! + 64 * block
                    if let marks: JPEG.Kernel.NonzeroMask = marks {
                        masks[block] = marks(base) & ~1
                    } else {
                        var any: Int16 = 0
                        for z: Int in 1 ..< 64 {
                            any |= base[z]
                        }
                        masks[block] = any == 0 ? 0 : 2
                    }
                }
            }
        }

        self.init(
            width: layout.width,
            height: layout.height,
            metadata: spectral.metadata,
            components: layout.planes.count,
            luma: luma,
            mcus: layout.mcus,
            ecs: 0 ..< 0,
            restartInterval: 0,
            tables: [],
            factors: factors,
            stored: stored
        )
    }

    /// Writes the pixels of an image made from the tiers' coefficients.
    func write(
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) {
        // No file is read when the coefficients are stored, and nothing
        // else of this can fail.
        let none: [UInt8] = [0]
        none.withUnsafeBufferPointer { (bytes: UnsafeBufferPointer<UInt8>) in
            try? self.decode(bytes, as: format, into: output, stride: stride)
        }
    }

    /// Decodes the file this was initialized with, read where it lies.
    func decode(
        _ bytes: UnsafeBufferPointer<UInt8>,
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) {
        guard let stored: Stored = self.stored else {
            return try self.decode(bytes, stored: nil, as: format, into: output, stride: stride)
        }
        try stored.levels.withUnsafeBufferPointer { (levels) throws(JPEG.Failure) in
            try stored.masks.withUnsafeBufferPointer { (masks) throws(JPEG.Failure) in
                try self.decode(
                    bytes, stored: (levels.baseAddress!, masks.baseAddress!),
                    as: format, into: output, stride: stride
                )
            }
        }
    }

    /// -   Parameter stored: The levels and masks of ``Stored``, for a
    ///     progressive file. Its blocks are then taken from there, and the
    ///     file is not read.
    private func decode(
        _ bytes: UnsafeBufferPointer<UInt8>,
        stored: (levels: UnsafePointer<Int16>, masks: UnsafePointer<UInt64>)?,
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        let width: Int = self.width
        let height: Int = self.height
        let luma: (x: Int, y: Int) = self.luma
        let mcus: (x: Int, y: Int) = self.mcus
        let color: Bool = self.components == 3
        // Chroma is decoded for its bits either way, and transformed only
        // if the caller wants colour.
        let chroma: Bool = color && !format.isGray

        // The bands. Luma holds a row of MCUs. Each chroma band holds one
        // more row than that, above: the last row of the band before, which
        // the first rows of this one are blended with.
        let lumaPitch: Int = mcus.x * 8 * luma.x
        let lumaRows: Int = 8 * luma.y
        let chromaPitch: Int = mcus.x * 8
        let lumaBytes: Int = lumaPitch * lumaRows
        let chromaBytes: Int = chroma ? chromaPitch * 9 : 0
        // With the chroma halved down as well as across, a row of pixels
        // needs the row of chroma below it, which for the last row of a
        // band is in the next. That row of luma waits here until it
        // arrives.
        let heldBytes: Int = chroma && luma.y == 2 ? lumaPitch : 0
        // Two rows of chroma at full width, and a row of packed RGB for the
        // pixel layouts that are not that.
        let raisedBytes: Int = chroma && luma.x == 2 ? width : 0
        let scratchBytes: Int = !format.isGray && !format.isPackedRGB ? 3 * width : 0
        let total: Int = lumaBytes + 2 * chromaBytes + heldBytes + 2 * raisedBytes + scratchBytes

        let inverse: JPEG.Kernel.InverseTransformBytes = JPEG.Kernel.inverseTransformBytes
        let pairs: JPEG.Kernel.UpsamplePairsBytes = JPEG.Kernel.upsamplePairsBytes
        let convert: JPEG.Kernel.ColorTransformBytes = JPEG.Kernel.colorTransformBytes

        let flat: Int = JPEG.Table.Huffman.flatCount
        let restartInterval: Int = self.restartInterval
        let units: Int = mcus.x * mcus.y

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
            let shorts: UnsafePointer<Int32> = tables + 2 * flat * self.components
            let short: Int = Spectral.shortCount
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
            let intervals: [Range<Int>] = stored == nil
                ? try Spectral.intervals(of: data, restartInterval: restartInterval)
                : []
            var interval: Int = -1
            var reader: JPEG.Bitstream.Direct = .init(.init(start: data.baseAddress!, count: 0))
            var predictors: (Int32, Int32, Int32) = (0, 0, 0)
            var decoded: Int = 0
            var end: Int = 0

            for row: Int in 0 ..< mcus.y {
                for column: Int in 0 ..< mcus.x {
                    if let stored: (levels: UnsafePointer<Int16>, masks: UnsafePointer<UInt64>) =
                        stored
                    {
                        // A block whose mask is empty has nothing but its DC
                        // term, which is all `reconstruct` asks about.
                        let across: Int = mcus.x * luma.x
                        for v: Int in 0 ..< luma.y {
                            for h: Int in 0 ..< luma.x {
                                let at: Int = (row * luma.y + v) * across + column * luma.x + h
                                Self.reconstruct(
                                    stored.levels + 64 * at,
                                    last: stored.masks[at] == 0 ? 0 : 1, factors: factors,
                                    into: lumaBand + (v * 8 * lumaPitch + (column * luma.x + h) * 8),
                                    stride: lumaPitch, kernel: inverse
                                )
                            }
                        }
                        if chroma {
                            let cb: Int = across * mcus.y * luma.y + row * mcus.x + column
                            let cr: Int = cb + units
                            Self.reconstruct(
                                stored.levels + 64 * cb,
                                last: stored.masks[cb] == 0 ? 0 : 1, factors: factors + 64,
                                into: cbBand + (chromaPitch + column * 8),
                                stride: chromaPitch, kernel: inverse
                            )
                            Self.reconstruct(
                                stored.levels + 64 * cr,
                                last: stored.masks[cr] == 0 ? 0 : 1, factors: factors + 128,
                                into: crBand + (chromaPitch + column * 8),
                                stride: chromaPitch, kernel: inverse
                            )
                        }
                        continue
                    }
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

                    for v: Int in 0 ..< luma.y {
                        for h: Int in 0 ..< luma.x {
                            for i: Int in 0 ..< 16 {
                                cleared[i] = 0
                            }
                            let last: Int = try Spectral.decode(
                                block: levels, dc: tables, ac: tables + flat,
                                zigzag: zigzag, from: &reader, predictor: &predictors.0,
                                short: shorts
                            )
                            Self.reconstruct(
                                levels, last: last, factors: factors,
                                into: lumaBand + (v * 8 * lumaPitch + (column * luma.x + h) * 8),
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
                            zigzag: zigzag, from: &reader, predictor: &predictors.1,
                            short: shorts + short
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
                            zigzag: zigzag, from: &reader, predictor: &predictors.2,
                            short: shorts + 2 * short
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
                guard luma.x == 2 else {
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
                guard luma.y == 2 else {
                    // Halved across and not down: each row of pixels has
                    // a row of chroma of its own, which is raised to full
                    // width. Blending a row with itself by the weights of
                    // the other case, which sum to four, is that row four
                    // times over, and the sixteenths the columns are then
                    // weighed in are the quarters `Planar.fill` weighs
                    // them in with nothing to blend down.
                    for j: Int in 0 ..< 8 where top + j < height {
                        emit(top + j, lumaBand + j * lumaPitch, above: j + 1, below: j + 1, v: (3, 1))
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
            if chroma, luma.y == 2, mcus.y * 16 - 1 < height {
                emit(mcus.y * 16 - 1, held, above: 0, below: 0, v: (3, 1))
            }
        }
        }
        }
        }
        }
    }
}

extension JPEG {
    /// How much of a file its headers are: the count of bytes through the
    /// header of its first scan, where the entropy coded data begins.
    ///
    /// For a caller that holds a file as memory and wants its headers as
    /// an array without copying the scans that follow them, which are
    /// nearly all of it.
    ///
    /// The walk is the plain one: a start of image, then segments that
    /// each begin with `0xFF`, a marker, and a length that counts itself.
    /// Anything else — fill bytes, a marker that takes no length, a length
    /// that runs off the end — is `nil`, and so is a file with no scan.
    /// That is not a judgement on the file, which whatever parses it may
    /// well accept; it says only that this could not vouch for where the
    /// headers end.
    public static func headerLength(of bytes: UnsafeBufferPointer<UInt8>) -> Int? {
        let count: Int = bytes.count
        guard count >= 4, bytes[0] == 0xFF, bytes[1] == 0xD8 else {
            return nil
        }
        var i: Int = 2
        while i + 4 <= count {
            guard bytes[i] == 0xFF else {
                return nil
            }
            let marker: UInt8 = bytes[i + 1]
            // Markers that stand alone, and the bytes that are not markers.
            guard marker != 0x00, marker != 0x01, marker != 0xFF, !(0xD0 ... 0xD9 ~= marker)
            else {
                return nil
            }
            let length: Int = .init(bytes[i + 2]) << 8 | .init(bytes[i + 3])
            guard length >= 2, i + 2 + length <= count else {
                return nil
            }
            i += 2 + length
            if marker == 0xDA {
                return i
            }
        }
        return nil
    }
}

extension JPEG {
    /// An encoder for the common case, which never holds the image in any
    /// form but the caller's pixels and the file.
    ///
    /// The mirror of ``BandDecoder``. The tiers convert every pixel to
    /// sixteen-bit samples, subsample every plane, transform every block
    /// into an image of coefficients, and only then code them. This takes a
    /// row of MCUs of the caller's pixels into a band of bytes, transforms
    /// each block of the band onto the stack, and codes it at once into the
    /// output.
    ///
    /// It takes eight-bit pixels to a baseline file at 4:4:4, 4:2:2 or
    /// 4:2:0, or of one component, with the standard Huffman tables, and to
    /// a progressive one of the same, and declines everything else
    /// — and anything that goes wrong while coding — by returning `false`,
    /// having written nothing, which leaves the tiers to encode the image
    /// or to report why they cannot.
    ///
    /// The tiers remain the definition. Every byte this writes is the byte
    /// they would have written.
    enum BandEncoder {
        /// Whether ``encode(pixels:width:height:stride:format:metadata:options:stream:)``
        /// ever takes an image.
        ///
        /// True, always, outside the tests. They turn it off to encode
        /// through the tiers, which is how the two are compared.
        nonisolated(unsafe) static var isEnabled: Bool = true
    }
}

extension JPEG.BandEncoder {
    /// Reduces a pair of full-width chroma rows, or the one row an image of
    /// odd height ends on, to a row at half width.
    ///
    /// The boxes `Rectangular.subsampled` takes: two by two where the image
    /// has all four samples, the samples there are where it does not — two
    /// at the right edge of an odd width or the bottom of an odd height,
    /// one in the corner of both — each mean rounded half up, and the last
    /// of them repeated out to the width of the plane.
    static func reduce(
        above: UnsafePointer<UInt8>,
        below: UnsafePointer<UInt8>?,
        width: Int,
        into out: UnsafeMutablePointer<UInt8>,
        pitch: Int,
        kernel: JPEG.Kernel.BoxPairsBytes
    ) {
        let pairs: Int = width >> 1
        if let below: UnsafePointer<UInt8> = below {
            if pairs > 0 {
                kernel(above, below, pairs, out)
            }
            if width & 1 == 1 {
                out[pairs] = .init(
                    truncatingIfNeeded: (Int32(above[width - 1]) + Int32(below[width - 1]) + 1) >> 1
                )
            }
        } else {
            // One row and not two: the kernel given the row twice. Its
            // mean of four, (2a + 2b + 2) >> 2, is the mean of two rounded
            // half up, (a + b + 1) >> 1, exactly.
            if pairs > 0 {
                kernel(above, above, pairs, out)
            }
            if width & 1 == 1 {
                out[pairs] = above[width - 1]
            }
        }
        let extent: Int = (width + 1) >> 1
        (out + extent).update(repeating: out[extent - 1], count: pitch - extent)
    }

    /// The samples of one row of MCUs, as bytes: the band the encoders
    /// transform their blocks from.
    ///
    /// A row of MCUs of the caller's pixels is converted here a row of
    /// pixels at a time, the chroma halved if it is to be or dropped if
    /// there is to be none, and every plane filled out to whole MCUs the
    /// way the tiers fill one out: rows below the image repeat its last,
    /// and columns past it its last column.
    ///
    /// The progressive encoder's. The baseline encoder fills its band with
    /// the same steps written out in its own loop, and not through this:
    /// made to share it, that loop — which codes each block as it is
    /// transformed, and is the whole of a baseline encode — came out 38
    /// instructions a block longer, 2.5% of the encode, for holding its
    /// pointers where a call could see them.
    struct Bands {
        /// The luma of the row of MCUs: eight rows of `lumaPitch` for each
        /// block of it an MCU holds down.
        let luma: UnsafeMutablePointer<UInt8>
        /// Each chroma plane of it: eight rows of `chromaPitch`. Nothing,
        /// without colour.
        let cb: UnsafeMutablePointer<UInt8>
        let cr: UnsafeMutablePointer<UInt8>
        let lumaPitch: Int
        let chromaPitch: Int

        /// With the chroma halved: the full-width rows a chroma row is
        /// made from, two if it is halved down as well and one if not.
        /// Without colour, and with pixels that have it: a row for their
        /// chroma to be converted into and left.
        private let cbPair: UnsafeMutablePointer<UInt8>
        private let crPair: UnsafeMutablePointer<UInt8>
        /// The blocks of luma an MCU holds: 1 by 1, or with the chroma
        /// halved 2 by 1 or 2 by 2.
        private let sampling: (x: Int, y: Int)
        /// Whether there is chroma.
        private let color: Bool
        /// Whether the pixels are samples of luma already.
        private let gray: Bool
        private let width: Int
        private let height: Int
        private let pixels: UnsafePointer<UInt8>
        private let stride: Int
        private let size: Int32
        private let red: Int32
        private let green: Int32
        private let blue: Int32
        private let convert: JPEG.Kernel.ForwardColorTransformBytes
        private let boxes: JPEG.Kernel.BoxPairsBytes

        /// How many bytes of the rows chroma is converted into, for each
        /// of the two.
        private static func pair(
            luma sampling: (x: Int, y: Int), color: Bool, format: JPEG.PixelFormat,
            lumaPitch: Int
        ) -> Int {
            color
                ? (sampling.x == 2 ? sampling.y * lumaPitch : 0)
                : (format.isGray ? 0 : lumaPitch)
        }

        /// How many bytes of storage a band takes.
        static func bytes(
            luma sampling: (x: Int, y: Int), color: Bool, format: JPEG.PixelFormat,
            mcus: (x: Int, y: Int)
        ) -> Int {
            let lumaPitch: Int = mcus.x * 8 * sampling.x
            let pairs: Int = 2 * Self.pair(
                luma: sampling, color: color, format: format, lumaPitch: lumaPitch
            )
            return lumaPitch * 8 * sampling.y + (color ? 2 * mcus.x * 8 * 8 : 0) + pairs
        }

        /// -   Parameter storage: ``bytes(luma:color:format:mcus:)`` bytes,
        ///     which need hold nothing.
        init(
            storage: UnsafeMutablePointer<UInt8>,
            luma sampling: (x: Int, y: Int),
            color: Bool,
            mcus: (x: Int, y: Int),
            width: Int,
            height: Int,
            pixels: UnsafePointer<UInt8>,
            stride: Int,
            format: JPEG.PixelFormat
        ) {
            self.lumaPitch = mcus.x * 8 * sampling.x
            self.chromaPitch = mcus.x * 8
            let chromaBytes: Int = color ? self.chromaPitch * 8 : 0
            self.luma = storage
            self.cb = self.luma + self.lumaPitch * 8 * sampling.y
            self.cr = self.cb + chromaBytes
            self.cbPair = self.cr + chromaBytes
            self.crPair = self.cbPair + Self.pair(
                luma: sampling, color: color, format: format, lumaPitch: self.lumaPitch
            )
            self.sampling = sampling
            self.color = color
            self.gray = format.isGray
            self.width = width
            self.height = height
            self.pixels = pixels
            self.stride = stride
            self.size = .init(format.size)
            self.red = .init(format.red)
            self.green = .init(format.green)
            self.blue = .init(format.blue)
            self.convert = JPEG.Kernel.forwardColorTransformBytes
            self.boxes = JPEG.Kernel.boxPairsBytes
        }

        /// Fills the band with row `row` of MCUs. The rows of MCUs must be
        /// loaded in order: a row below the image is a copy of the one
        /// above it in the band.
        @inline(__always)
        func load(row: Int) {
            let lumaBand: UnsafeMutablePointer<UInt8> = self.luma
            let cbBand: UnsafeMutablePointer<UInt8> = self.cb
            let crBand: UnsafeMutablePointer<UInt8> = self.cr
            let lumaPitch: Int = self.lumaPitch
            let chromaPitch: Int = self.chromaPitch
            let luma: (x: Int, y: Int) = self.sampling
            let color: Bool = self.color
            let width: Int = self.width
            let height: Int = self.height
            let lumaRows: Int = 8 * luma.y

            let top: Int = row * lumaRows
            for j: Int in 0 ..< lumaRows {
                let y: Int = top + j
                let lumaRow: UnsafeMutablePointer<UInt8> = lumaBand + j * lumaPitch
                guard y < height else {
                    lumaRow.update(from: lumaRow - lumaPitch, count: lumaPitch)
                    if !color {
                        continue
                    }
                    if luma.y == 1 {
                        let cb: UnsafeMutablePointer<UInt8> = cbBand + j * chromaPitch
                        let cr: UnsafeMutablePointer<UInt8> = crBand + j * chromaPitch
                        cb.update(from: cb - chromaPitch, count: chromaPitch)
                        cr.update(from: cr - chromaPitch, count: chromaPitch)
                    } else if j & 1 == 0 {
                        let cb: UnsafeMutablePointer<UInt8> = cbBand + (j >> 1) * chromaPitch
                        let cr: UnsafeMutablePointer<UInt8> = crBand + (j >> 1) * chromaPitch
                        cb.update(from: cb - chromaPitch, count: chromaPitch)
                        cr.update(from: cr - chromaPitch, count: chromaPitch)
                    }
                    continue
                }

                let source: UnsafePointer<UInt8> = self.pixels + y * self.stride
                if !color {
                    if self.gray {
                        lumaRow.update(from: source, count: width)
                    } else {
                        self.convert(
                            source, self.size, self.red, self.green, self.blue, width,
                            lumaRow, self.cbPair, self.crPair
                        )
                    }
                } else if luma.x == 1 {
                    let cb: UnsafeMutablePointer<UInt8> = cbBand + j * chromaPitch
                    let cr: UnsafeMutablePointer<UInt8> = crBand + j * chromaPitch
                    self.convert(
                        source, self.size, self.red, self.green, self.blue, width, lumaRow, cb, cr
                    )
                    (cb + width).update(repeating: cb[width - 1], count: chromaPitch - width)
                    (cr + width).update(repeating: cr[width - 1], count: chromaPitch - width)
                } else if luma.y == 1 {
                    // Halved across and not down: a chroma row from each
                    // row of pixels, alone.
                    self.convert(
                        source, self.size, self.red, self.green, self.blue, width,
                        lumaRow, self.cbPair, self.crPair
                    )
                    JPEG.BandEncoder.reduce(
                        above: self.cbPair, below: nil, width: width,
                        into: cbBand + j * chromaPitch, pitch: chromaPitch, kernel: self.boxes
                    )
                    JPEG.BandEncoder.reduce(
                        above: self.crPair, below: nil, width: width,
                        into: crBand + j * chromaPitch, pitch: chromaPitch, kernel: self.boxes
                    )
                } else {
                    let cb: UnsafeMutablePointer<UInt8> = self.cbPair + (j & 1) * lumaPitch
                    let cr: UnsafeMutablePointer<UInt8> = self.crPair + (j & 1) * lumaPitch
                    self.convert(
                        source, self.size, self.red, self.green, self.blue, width, lumaRow, cb, cr
                    )
                    // A chroma row is made when its second row arrives,
                    // or from its first alone when the image ends there.
                    let last: Bool = y == height - 1
                    if j & 1 == 1 || last {
                        let single: Bool = j & 1 == 0
                        JPEG.BandEncoder.reduce(
                            above: self.cbPair, below: single ? nil : self.cbPair + lumaPitch,
                            width: width, into: cbBand + (j >> 1) * chromaPitch,
                            pitch: chromaPitch, kernel: self.boxes
                        )
                        JPEG.BandEncoder.reduce(
                            above: self.crPair, below: single ? nil : self.crPair + lumaPitch,
                            width: width, into: crBand + (j >> 1) * chromaPitch,
                            pitch: chromaPitch, kernel: self.boxes
                        )
                    }
                }
                (lumaRow + width).update(
                    repeating: lumaRow[width - 1], count: lumaPitch - width
                )
            }
        }
    }

    /// How many entries ``shortcuts(of:)`` makes: sixteen runs of zeros by
    /// the 64 values from -32 through 31.
    static var shortcutCount: Int { 16 * 64 }

    /// For every run of zeros a code can carry and every coefficient within
    /// 31 of zero, the bits that code the pair and how many there are.
    ///
    /// Coding a coefficient takes its magnitude's bit length, the bits of
    /// its amplitude, the code for the run and the length together, and a
    /// shift and an OR to join code and amplitude. All of that depends only
    /// on the run and the value, and nearly every coefficient an image
    /// holds is small, so it is done once here for each pair and looked up
    /// thereafter.
    ///
    /// An entry holds the bits above its low five and their count in those
    /// five: a code is at most 16 bits and an amplitude here at most 5. A
    /// zero entry means the table has no code for the pair, which leaves it
    /// to the general path and its error.
    static func shortcuts(of ac: UnsafeBufferPointer<UInt32>) -> [UInt32] {
        var entries: [UInt32] = .init(repeating: 0, count: Self.shortcutCount)
        for run: Int in 0 ..< 16 {
            for value: Int in -31 ... 31 where value != 0 {
                let amplitude: (category: Int, bits: UInt16) =
                    JPEG.BitstreamWriter.amplitude(of: value)
                let entry: UInt32 = ac[run << 4 | amplitude.category]
                guard entry >> 16 > 0 else {
                    continue
                }
                let bits: UInt32 =
                    (entry & 0xFFFF) << UInt32(amplitude.category) | .init(amplitude.bits)
                let count: UInt32 = entry >> 16 + .init(amplitude.category)
                entries[run << 6 | (value + 32)] = bits << 5 | count
            }
        }
        return entries
    }

    /// Bits on their way into an entropy coded segment.
    ///
    /// `BitstreamWriter.Sink` again, for a coder that owns its buffer, with
    /// two differences that matter to a loop this hot. It lets 64 bits
    /// gather before any go out, where the sink sends 32, so the test that
    /// decides whether to write — which no processor can guess — is failed
    /// half as often. And a block codes through a copy of it held in
    /// locals, so the accumulator is not loaded and stored at every code.
    ///
    /// `free` counts the bits of the accumulator not yet used; the bits
    /// waiting are the low `64 - free` of it, and what lies above them is
    /// left over from earlier and is shifted out before it could be
    /// written.
    struct Bits {
        var accumulator: UInt64
        var free: Int
        var cursor: UnsafeMutablePointer<UInt8>

        init(cursor: UnsafeMutablePointer<UInt8>) {
            self.accumulator = 0
            self.free = 64
            self.cursor = cursor
        }

        /// The most a block can write, in bytes: 2048 bits, as
        /// `BitstreamWriter.Sink.capacity` reckons them, on top of 63
        /// waiting, every byte of it stuffed.
        static var capacity: Int { 528 }

        /// Appends the low `count` bits of `value`, which must have no
        /// others set. At least one and at most 32.
        @inline(__always)
        mutating func write(_ value: UInt64, count: Int) {
            self.free &-= count
            guard self.free < 0 else {
                self.accumulator = self.accumulator &<< UInt64(count) | value
                return
            }
            // Not all of it fits. What does fills the accumulator, which
            // goes out whole, and the rest starts the next.
            let over: Int = 0 &- self.free
            let word: UInt64 =
                self.accumulator &<< UInt64(count &- over) | value &>> UInt64(over)
            self.accumulator = value
            self.free = 64 &- over
            // The stuffing test `BitstreamWriter.drain()` makes of four
            // bytes, made of eight.
            if (~word &- 0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080 == 0 {
                UnsafeMutableRawPointer(self.cursor)
                    .storeBytes(of: word.bigEndian, as: UInt64.self)
                self.cursor += 8
            } else {
                self.cursor = Self.stuff(word, bits: 64, at: self.cursor)
            }
        }

        /// Writes the low `bits` bits of `word`, a multiple of eight, a
        /// byte at a time with a zero after each `0xFF`, and returns where
        /// it stopped.
        ///
        /// A function of values and not a method. Called on the writer, it
        /// would take the writer's address, and a writer whose address has
        /// been taken is kept in memory for good — the one thing a block's
        /// copy of it is made to avoid.
        @inline(never)
        static func stuff(
            _ word: UInt64,
            bits: Int,
            at cursor: UnsafeMutablePointer<UInt8>
        ) -> UnsafeMutablePointer<UInt8> {
            var cursor: UnsafeMutablePointer<UInt8> = cursor
            var left: Int = bits
            while left >= 8 {
                left &-= 8
                let byte: UInt8 = .init(truncatingIfNeeded: word &>> UInt64(left))
                cursor.pointee = byte
                cursor += 1
                if byte == 0xFF {
                    cursor.pointee = 0x00
                    cursor += 1
                }
            }
            return cursor
        }

        /// Pads to a whole byte with ones and writes out every bit held,
        /// which is what ends an entropy coded segment.
        mutating func finish() {
            var held: Int = 64 &- self.free
            let remainder: Int = held & 7
            if remainder > 0 {
                let padding: Int = 8 &- remainder
                self.accumulator = self.accumulator &<< UInt64(padding)
                    | ((1 &<< UInt64(padding)) &- 1)
                held &+= padding
            }
            self.cursor = Self.stuff(self.accumulator, bits: held, at: self.cursor)
            self.accumulator = 0
            self.free = 64
        }
    }

    /// Codes one coefficient after a run of zeros, the long way: a code
    /// for each sixteen zeros, then the code for what is left of the run
    /// and the coefficient's category, then its amplitude.
    ///
    /// Few coefficients come here, and this is kept out of the loop that
    /// codes the rest so that what it needs is not held in registers the
    /// loop could use. The writer comes and goes by value for the reason
    /// ``Bits/stuff(_:bits:at:)`` gives.
    @inline(never)
    static func encode(
        _ value: Int,
        after run: Int,
        ac: UnsafePointer<UInt32>,
        to bits: Bits
    ) throws(JPEG.Failure) -> Bits {
        var bits: Bits = bits
        var run: Int = run
        while run >= 16 {
            let zrl: UInt32 = ac[0xF0]
            guard zrl >> 16 > 0 else {
                throw .encoding(.unencodableSymbol(0xF0))
            }
            bits.write(.init(zrl & 0xFFFF), count: .init(zrl >> 16))
            run -= 16
        }
        let amplitude: (category: Int, bits: UInt16) =
            JPEG.BitstreamWriter.amplitude(of: value)
        guard amplitude.category <= 15 else {
            throw .encoding(.coefficientOutOfRange(value))
        }
        let symbol: Int = run << 4 | amplitude.category
        let entry: UInt32 = ac[symbol]
        guard entry >> 16 > 0 else {
            throw .encoding(.unencodableSymbol(.init(truncatingIfNeeded: symbol)))
        }
        bits.write(
            .init((entry & 0xFFFF) &<< UInt32(amplitude.category) | .init(amplitude.bits)),
            count: .init(entry >> 16) &+ amplitude.category
        )
        return bits
    }

    /// Codes one block, whose levels are in zigzag order and whose `mask`
    /// has a bit set for each that is not zero, as the transform kernel
    /// leaves them.
    ///
    /// The bits `Spectral.encode(_:dc:ac:to:predictor:nonzero:)` writes,
    /// which is the definition this is held to, with a coefficient near
    /// zero after a short run — nearly all of them — coded by one lookup
    /// in ``shortcuts(of:)``. Anything else takes that function's steps,
    /// and throws its errors.
    @inline(__always)
    static func encode(
        _ levels: UnsafePointer<Int16>,
        mask: UInt64,
        dc: UnsafePointer<UInt32>,
        ac: UnsafePointer<UInt32>,
        shortcuts: UnsafePointer<UInt32>,
        to destination: inout Bits,
        predictor: inout Int32
    ) throws(JPEG.Failure) {
        // Written through the pointer it is reached by, the writer would
        // be loaded and stored at every code. A copy is a set of locals
        // the optimizer keeps in registers, and goes back when the block
        // is done. A block that throws leaves the writer as it was, and
        // what it had written is abandoned with the file.
        var bits: Bits = destination

        let first: Int32 = .init(levels[0])
        let difference: Int = .init(first &- predictor)
        predictor = first

        let amplitude: (category: Int, bits: UInt16) =
            JPEG.BitstreamWriter.amplitude(of: difference)
        guard amplitude.category <= 15 else {
            throw .encoding(.coefficientOutOfRange(difference))
        }
        let entry: UInt32 = dc[amplitude.category]
        guard entry >> 16 > 0 else {
            throw .encoding(.unencodableSymbol(.init(truncatingIfNeeded: amplitude.category)))
        }
        bits.write(
            .init((entry & 0xFFFF) &<< UInt32(amplitude.category) | .init(amplitude.bits)),
            count: .init(entry >> 16) &+ amplitude.category
        )

        // The AC coefficients that are not zero.
        var mask: UInt64 = mask & ~1

        var next: Int = 1
        while mask != 0 {
            let z: Int = mask.trailingZeroBitCount
            mask &= mask &- 1
            let run: Int = z &- next
            next = z &+ 1
            let value: Int = .init(levels[z])

            // Within 31 of zero after fewer than 16 zeros: one lookup. The
            // two conditions are one test, of a number that is under 64
            // only if both its parts are.
            let offset: UInt = .init(bitPattern: value &+ 32)
            if offset | UInt(bitPattern: run) &<< 2 < 64 {
                let shortcut: UInt32 = shortcuts[run &<< 6 | Int(bitPattern: offset)]
                if shortcut != 0 {
                    bits.write(.init(shortcut &>> 5), count: .init(shortcut & 31))
                    continue
                }
            }

            bits = try Self.encode(value, after: run, ac: ac, to: bits)
        }

        if next < 64 {
            let entry: UInt32 = ac[0x00]
            guard entry >> 16 > 0 else {
                throw .encoding(.unencodableSymbol(0x00))
            }
            bits.write(.init(entry & 0xFFFF), count: .init(entry >> 16))
        }
        destination = bits
    }

    /// Encodes pixels to a baseline file, if this is an image it takes.
    ///
    /// -   Returns: Whether the file was written. If not, nothing was.
    ///
    /// -   Throws: Only what the tiers would throw for the same image
    ///     before coding anything, such as dimensions a frame header cannot
    ///     hold, or a destination that refuses the bytes.
    static func encode<Destination>(
        pixels: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        format: JPEG.PixelFormat,
        metadata: [JPEG.Metadata],
        options: JPEG.EncodeOptions,
        stream: inout Destination
    ) throws(JPEG.Failure) -> Bool where Destination: JPEG.Bytestream.Destination {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        guard Self.isEnabled, !options.arithmetic else {
            return false
        }
        // One component: the caller's samples if they are gray, and the
        // luma of its pixels if they are not and no chroma is wanted.
        let color: Bool = !format.isGray && options.subsampling != .gray
        if options.progressive {
            return try Self.encode(
                progressive: pixels, width: width, height: height, stride: stride,
                format: format, metadata: metadata, options: options, stream: &stream
            )
        }
        if options.optimizeHuffman {
            return try Self.encode(
                optimized: pixels, width: width, height: height, stride: stride,
                format: format, metadata: metadata, options: options, stream: &stream
            )
        }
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

        let lumaDC: JPEG.Table.Huffman = try .standard(.luminance, class: .dc, target: 0)
        let lumaAC: JPEG.Table.Huffman = try .standard(.luminance, class: .ac, target: 0)
        let chromaDC: JPEG.Table.Huffman = try .standard(.chrominance, class: .dc, target: 1)
        let chromaAC: JPEG.Table.Huffman = try .standard(.chrominance, class: .ac, target: 1)
        var tables: JPEG.Tables = .init()
        tables.push(lumaDC)
        tables.push(lumaAC)
        if color {
            tables.push(chromaDC)
            tables.push(chromaAC)
        }

        // The tables in the form the kernel divides by. A table with a
        // factor above 255 has none, and goes to the tiers.
        guard
        let lumaReciprocal: [UInt16] = lumaQuanta.scaled,
        let chromaReciprocal: [UInt16] = chromaQuanta.scaled
        else {
            return false
        }

        let restartInterval: Int = options.restartInterval
        var head: [UInt8] = []
        try head.format(
            opening: try layout.frame(), quanta: quanta, metadata: metadata + options.metadata
        )
        try head.format(
            scan: layout.scan(), process: .baseline, tables: tables,
            restartInterval: restartInterval
        )

        let mcus: (x: Int, y: Int) = layout.mcus
        let lumaPitch: Int = mcus.x * 8 * luma.x
        let lumaRows: Int = 8 * luma.y
        let chromaPitch: Int = mcus.x * 8
        let lumaBytes: Int = lumaPitch * lumaRows
        let chromaBytes: Int = color ? chromaPitch * 8 : 0
        // With the chroma halved: the full-width rows a chroma row is made
        // from, two if it is halved down as well and one if not. And with
        // no chroma kept, a row for the chroma of pixels that have it to
        // be converted into and left.
        let pairBytes: Int = color
            ? (luma.x == 2 ? luma.y * lumaPitch : 0)
            : (format.isGray ? 0 : lumaPitch)
        let total: Int = lumaBytes + 2 * chromaBytes + 2 * pairBytes

        // The most a row of MCUs can come to, and room for the padding and
        // the marker that may follow it.
        let blocks: Int = luma.x * luma.y + (color ? 2 : 0)
        let reserve: Int = mcus.x * blocks * Self.Bits.capacity + mcus.x * 16 + 64

        let convert: JPEG.Kernel.ForwardColorTransformBytes =
            JPEG.Kernel.forwardColorTransformBytes
        let boxes: JPEG.Kernel.BoxPairsBytes = JPEG.Kernel.boxPairsBytes
        let forward: JPEG.Kernel.ForwardTransformQuantizeBytes =
            JPEG.Kernel.forwardTransformQuantizeBytes

        let size: Int32 = .init(format.size)
        let red: Int32 = .init(format.red)
        let green: Int32 = .init(format.green)
        let blue: Int32 = .init(format.blue)

        let lumaShortcuts: [UInt32] = lumaAC.encoder().withUnsafeEntries {
            Self.shortcuts(of: $0)
        }
        let chromaShortcuts: [UInt32] = chromaAC.encoder().withUnsafeEntries {
            Self.shortcuts(of: $0)
        }

        // The file is written where it will stay: into the storage of the
        // array that is handed to the destination, which an empty array
        // takes without copying. How long the file will be is not known
        // until it is written, so the array is made with room for a guess
        // — four bits a sample, which few images reach — and if a row of
        // MCUs might not fit in what is left the attempt is dropped and
        // made again with twice the room. A second attempt costs the whole
        // encode over again, which is why the guess is a generous one. On
        // a system with virtual memory the pages of a large array that are
        // never written are never touched; a small file is copied out of
        // its array at the end, so that it does not keep several times
        // its own size.
        var capacity: Int = head.count + reserve + (width * height) / 2
        var file: [UInt8] = []
        var failed: Bool = false
        var overflowed: Bool = false
        repeat {
        overflowed = false
        file = .init(unsafeUninitializedCapacity: capacity) {
            (buffer: inout UnsafeMutableBufferPointer<UInt8>, initialized: inout Int) in
        let output: UnsafeMutablePointer<UInt8> = buffer.baseAddress!
        head.withUnsafeBufferPointer {
            output.update(from: $0.baseAddress!, count: $0.count)
        }
        var used: Int = 0
        do throws(JPEG.Failure) {
        try lumaDC.encoder().withUnsafeEntries { (lumaDC) throws(JPEG.Failure) in
        try lumaAC.encoder().withUnsafeEntries { (lumaAC) throws(JPEG.Failure) in
        try chromaDC.encoder().withUnsafeEntries { (chromaDC) throws(JPEG.Failure) in
        try chromaAC.encoder().withUnsafeEntries { (chromaAC) throws(JPEG.Failure) in
        try lumaShortcuts.withUnsafeBufferPointer { (lumaS) throws(JPEG.Failure) in
        try chromaShortcuts.withUnsafeBufferPointer { (chromaS) throws(JPEG.Failure) in
        try lumaReciprocal.withUnsafeBufferPointer { (lumaR) throws(JPEG.Failure) in
        try chromaReciprocal.withUnsafeBufferPointer { (chromaR) throws(JPEG.Failure) in
        try withUnsafeTemporaryAllocation(of: UInt8.self, capacity: total) {
            (storage) throws(JPEG.Failure) in
        try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
            (block) throws(JPEG.Failure) in

            let lumaBand: UnsafeMutablePointer<UInt8> = storage.baseAddress!
            let cbBand: UnsafeMutablePointer<UInt8> = lumaBand + lumaBytes
            let crBand: UnsafeMutablePointer<UInt8> = cbBand + chromaBytes
            let cbPair: UnsafeMutablePointer<UInt8> = crBand + chromaBytes
            let crPair: UnsafeMutablePointer<UInt8> = cbPair + pairBytes

            let levels: UnsafeMutablePointer<Int16> = block.baseAddress!
            let lumaDC: UnsafePointer<UInt32> = lumaDC.baseAddress!
            let lumaAC: UnsafePointer<UInt32> = lumaAC.baseAddress!
            let chromaDC: UnsafePointer<UInt32> = chromaDC.baseAddress!
            let chromaAC: UnsafePointer<UInt32> = chromaAC.baseAddress!
            let lumaS: UnsafePointer<UInt32> = lumaS.baseAddress!
            let chromaS: UnsafePointer<UInt32> = chromaS.baseAddress!
            let lumaR: UnsafePointer<UInt16> = lumaR.baseAddress!
            let chromaR: UnsafePointer<UInt16> = chromaR.baseAddress!

            var sink: Self.Bits = .init(cursor: output + head.count)
            var predictors: (Int32, Int32, Int32) = (0, 0, 0)
            var index: Int = 0
            var phase: Int = 0
            let units: Int = mcus.x * mcus.y

            for row: Int in 0 ..< mcus.y {
                // Room for this row, whatever it holds, or the attempt
                // is over.
                guard (sink.cursor - output) + reserve <= capacity else {
                    overflowed = true
                    break
                }

                // The band: this row of MCUs as samples. Rows below the
                // image repeat its last, and columns past it its last
                // column, which is how the tiers fill out a plane.
                let top: Int = row * lumaRows
                for j: Int in 0 ..< lumaRows {
                    let y: Int = top + j
                    let lumaRow: UnsafeMutablePointer<UInt8> = lumaBand + j * lumaPitch
                    guard y < height else {
                        lumaRow.update(from: lumaRow - lumaPitch, count: lumaPitch)
                        if !color {
                            continue
                        }
                        if luma.y == 1 {
                            let cb: UnsafeMutablePointer<UInt8> = cbBand + j * chromaPitch
                            let cr: UnsafeMutablePointer<UInt8> = crBand + j * chromaPitch
                            cb.update(from: cb - chromaPitch, count: chromaPitch)
                            cr.update(from: cr - chromaPitch, count: chromaPitch)
                        } else if j & 1 == 0 {
                            let cb: UnsafeMutablePointer<UInt8> = cbBand + (j >> 1) * chromaPitch
                            let cr: UnsafeMutablePointer<UInt8> = crBand + (j >> 1) * chromaPitch
                            cb.update(from: cb - chromaPitch, count: chromaPitch)
                            cr.update(from: cr - chromaPitch, count: chromaPitch)
                        }
                        continue
                    }

                    let source: UnsafePointer<UInt8> = pixels + y * stride
                    if !color {
                        if format.isGray {
                            lumaRow.update(from: source, count: width)
                        } else {
                            convert(source, size, red, green, blue, width, lumaRow, cbPair, crPair)
                        }
                    } else if luma.x == 1 {
                        let cb: UnsafeMutablePointer<UInt8> = cbBand + j * chromaPitch
                        let cr: UnsafeMutablePointer<UInt8> = crBand + j * chromaPitch
                        convert(source, size, red, green, blue, width, lumaRow, cb, cr)
                        (cb + width).update(repeating: cb[width - 1], count: chromaPitch - width)
                        (cr + width).update(repeating: cr[width - 1], count: chromaPitch - width)
                    } else if luma.y == 1 {
                        // Halved across and not down: a chroma row from
                        // each row of pixels, alone.
                        convert(source, size, red, green, blue, width, lumaRow, cbPair, crPair)
                        Self.reduce(
                            above: cbPair, below: nil, width: width,
                            into: cbBand + j * chromaPitch, pitch: chromaPitch, kernel: boxes
                        )
                        Self.reduce(
                            above: crPair, below: nil, width: width,
                            into: crBand + j * chromaPitch, pitch: chromaPitch, kernel: boxes
                        )
                    } else {
                        let cb: UnsafeMutablePointer<UInt8> = cbPair + (j & 1) * lumaPitch
                        let cr: UnsafeMutablePointer<UInt8> = crPair + (j & 1) * lumaPitch
                        convert(source, size, red, green, blue, width, lumaRow, cb, cr)
                        // A chroma row is made when its second row arrives,
                        // or from its first alone when the image ends there.
                        let last: Bool = y == height - 1
                        if j & 1 == 1 || last {
                            let single: Bool = j & 1 == 0
                            Self.reduce(
                                above: cbPair, below: single ? nil : cbPair + lumaPitch,
                                width: width, into: cbBand + (j >> 1) * chromaPitch,
                                pitch: chromaPitch, kernel: boxes
                            )
                            Self.reduce(
                                above: crPair, below: single ? nil : crPair + lumaPitch,
                                width: width, into: crBand + (j >> 1) * chromaPitch,
                                pitch: chromaPitch, kernel: boxes
                            )
                        }
                    }
                    (lumaRow + width).update(
                        repeating: lumaRow[width - 1], count: lumaPitch - width
                    )
                }

                for column: Int in 0 ..< mcus.x {
                    for v: Int in 0 ..< luma.y {
                        for h: Int in 0 ..< luma.x {
                            let mask: UInt64 = forward(
                                lumaBand + (v * 8 * lumaPitch + (column * luma.x + h) * 8),
                                lumaPitch, lumaR, levels
                            )
                            try Self.encode(
                                levels, mask: mask, dc: lumaDC, ac: lumaAC,
                                shortcuts: lumaS, to: &sink, predictor: &predictors.0
                            )
                        }
                    }
                    if color {
                        let cb: UInt64 = forward(
                            cbBand + column * 8, chromaPitch, chromaR, levels
                        )
                        try Self.encode(
                            levels, mask: cb, dc: chromaDC, ac: chromaAC,
                            shortcuts: chromaS, to: &sink, predictor: &predictors.1
                        )
                        let cr: UInt64 = forward(
                            crBand + column * 8, chromaPitch, chromaR, levels
                        )
                        try Self.encode(
                            levels, mask: cr, dc: chromaDC, ac: chromaAC,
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
            if !overflowed {
                sink.finish()
                // T.81 B.2.1: the end of the image.
                sink.cursor[0] = 0xFF
                sink.cursor[1] = 0xD9
                used = (sink.cursor - output) + 2
            }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        } catch {
            failed = true
        }
        initialized = failed || overflowed ? 0 : used
        }
        capacity *= 2
        } while overflowed && !failed

        // A symbol the standard tables cannot code. Eight-bit samples do
        // not produce one, but if they did the tiers know what to do about
        // it, and nothing has been written.
        guard !failed else {
            return false
        }
        if file.count < 1 << 16, file.count < file.capacity / 2 {
            // From its bytes and not from the array, which would be
            // the same storage again.
            file = file.withUnsafeBufferPointer { .init($0) }
        }
        guard stream.write(file) != nil else {
            throw .encoding(.unsupportedProcess(.baseline))
        }
        return true
    }
}
