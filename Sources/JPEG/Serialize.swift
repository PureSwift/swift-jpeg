extension JPEG.Header.Frame {
    /// Serializes this header as a start-of-frame segment body.
    public func serialized() -> [UInt8] {
        var data: [UInt8] = []
        data.reserveCapacity(6 + 3 * self.order.count)

        data.append(.init(truncatingIfNeeded: self.precision))
        data.append(.init(truncatingIfNeeded: self.height >> 8))
        data.append(.init(truncatingIfNeeded: self.height))
        data.append(.init(truncatingIfNeeded: self.width >> 8))
        data.append(.init(truncatingIfNeeded: self.width))
        data.append(.init(truncatingIfNeeded: self.order.count))

        for key: JPEG.Component.Key in self.order {
            guard let component: JPEG.Component = self.components[key] else {
                continue
            }
            data.append(key.value)
            data.append(
                .init(truncatingIfNeeded: component.sampling.x << 4 | component.sampling.y)
            )
            data.append(.init(truncatingIfNeeded: component.selector.value))
        }

        return data
    }
}

extension JPEG.Header.Scan {
    /// Serializes this header as a start-of-scan segment body.
    ///
    /// The process is needed because a lossless scan reuses the two spectral
    /// selection fields for something else: `Ss` carries the predictor and `Se`
    /// is always zero. Deriving them from the band, as the DCT processes do,
    /// writes a predictor into `Se` and produces a header no decoder accepts.
    ///
    /// -   Parameter process:
    ///     The coding process the frame declared.
    public func serialized(process: JPEG.Process) -> [UInt8] {
        var data: [UInt8] = []
        data.reserveCapacity(4 + 2 * self.components.count)

        data.append(.init(truncatingIfNeeded: self.components.count))
        for component: JPEG.ScanComponent in self.components {
            data.append(component.component.value)
            data.append(
                .init(truncatingIfNeeded: component.dc.value << 4 | component.ac.value)
            )
        }

        data.append(.init(truncatingIfNeeded: self.band.lowerBound))
        if case .lossless = process {
            data.append(0)
        } else {
            data.append(.init(truncatingIfNeeded: self.band.upperBound - 1))
        }
        // A first pass writes a high field of zero; the range's sentinel upper
        // bound is not a bit position and must not be written.
        let high: Int = self.isFirstPass ? 0 : self.bits.upperBound
        data.append(.init(truncatingIfNeeded: high << 4 | self.bits.lowerBound))

        return data
    }
}

extension JPEG.Bytestream.Destination {
    /// Writes a marker and, if it takes one, its length-prefixed body.
    ///
    /// The length field counts its own two bytes, which is the detail that
    /// makes an off-by-two here look like a corrupt file several segments
    /// later.
    public mutating func format(marker: JPEG.Marker, body: [UInt8] = []) throws(JPEG.Failure) {
        guard self.write([0xFF, marker.code]) != nil else {
            throw .encoding(.unsupportedProcess(.baseline))
        }
        guard marker.hasPayload else {
            return
        }

        let length: Int = body.count + 2
        guard length <= 65535 else {
            throw .encoding(.imageTooLarge(width: length, height: 0))
        }
        guard
        self.write([.init(truncatingIfNeeded: length >> 8), .init(truncatingIfNeeded: length)])
            != nil,
        body.isEmpty || self.write(body) != nil
        else {
            throw .encoding(.unsupportedProcess(.baseline))
        }
    }
}

extension Array: JPEG.Bytestream.Destination where Element == UInt8 {
    /// Appends to this array.
    ///
    /// An empty array takes the bytes as they are, storage and all, which
    /// is what lets an encoder that builds its whole file in one array
    /// hand it over without a copy.
    public mutating func write(_ bytes: [UInt8]) -> Void? {
        if self.isEmpty {
            self = bytes
        } else {
            self.append(contentsOf: bytes)
        }
        return ()
    }
}

extension JPEG.Bytestream.Destination {
    /// Writes everything that opens a file, through its frame header: the
    /// SOI, the JFIF segment and the other metadata, the quantization
    /// tables, and the frame.
    ///
    /// Shared by every encoder so that there is one account of how a file
    /// begins.
    ///
    /// -   Parameters:
    ///     -   frame: The frame header.
    ///     -   quanta: The quantization tables, written in order of their
    ///         keys.
    ///     -   metadata: The segments to carry, the image's own first.
    mutating func format(
        opening frame: JPEG.Header.Frame,
        quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization],
        metadata: [JPEG.Metadata]
    ) throws(JPEG.Failure) {
        try self.format(marker: .start)

        // The image's own metadata first — what a decode put there — then the
        // caller's extras. A JFIF among them replaces the minimal default and
        // is written first regardless of where it sits in the collection,
        // because JFIF requires its segment to open the stream. The default
        // exists because nothing in the codec needs a JFIF, but enough
        // consumers assume a JPEG opens with one that omitting it causes
        // trouble disproportionate to the sixteen bytes it costs.
        let segments: [JPEG.Metadata] = metadata
        let first: Int? = segments.firstIndex {
            if case .jfif = $0 { return true } else { return false }
        }
        let jfif: JPEG.JFIF
        if let index: Int = first, case .jfif(let carried) = segments[index] {
            jfif = carried
        } else {
            jfif = .init()
        }
        try self.format(marker: .application(0), body: jfif.serialized())

        for (index, segment): (Int, JPEG.Metadata) in segments.enumerated()
            where index != first
        {
            let (marker, body): (JPEG.Marker, [UInt8]) = segment.segment
            try self.format(marker: marker, body: body)
        }

        // Quantization tables must precede the frame header that references
        // them, and Huffman tables the scan that does.
        for key: JPEG.Table.Quantization.Key in quanta.keys.sorted() {
            guard let table: JPEG.Table.Quantization = quanta[key] else {
                continue
            }
            try self.format(marker: .quantization, body: table.serialized())
        }

        try self.format(marker: .frame(frame.process), body: frame.serialized())
    }

    /// Writes what precedes the entropy coded data of a sequential Huffman
    /// scan: its tables, the restart interval if there is one, and the scan
    /// header.
    mutating func format(
        scan: JPEG.Header.Scan,
        process: JPEG.Process,
        tables: JPEG.Tables,
        restartInterval: Int
    ) throws(JPEG.Failure) {
        for table: JPEG.Table.Huffman in tables.dc.values.sorted(by: { $0.target < $1.target })
            + tables.ac.values.sorted(by: { $0.target < $1.target })
        {
            try self.format(marker: .huffman, body: table.serialized())
        }

        if restartInterval > 0 {
            try self.format(
                marker: .restartInterval,
                body: [
                    .init(truncatingIfNeeded: restartInterval >> 8),
                    .init(truncatingIfNeeded: restartInterval),
                ]
            )
        }

        try self.format(marker: .scan, body: scan.serialized(process: process))
    }
}

extension JPEG.Layout {
    /// The frame header that describes this layout.
    func frame() throws(JPEG.Failure) -> JPEG.Header.Frame {
        guard 1 ... 65535 ~= self.width, 1 ... 65535 ~= self.height else {
            throw .encoding(.imageTooLarge(
                width: self.width,
                height: self.height
            ))
        }

        var components: [JPEG.Component.Key: JPEG.Component] = [:]
        for (plane, key): (Int, JPEG.Component.Key) in self.keys.enumerated() {
            components[key] = self.planes[plane]
        }

        return .init(
            process: self.process,
            precision: self.format.precision,
            width: self.width,
            height: self.height,
            components: components,
            order: self.keys
        )
    }

    /// The one scan of a sequential image: every component, the first with
    /// the tables in slot 0 and the rest with those in slot 1.
    func scan() -> JPEG.Header.Scan {
        .init(
            band: 0 ..< 64,
            bits: 0 ..< Int.max,
            components: self.keys.enumerated().map {
                let slot: JPEG.Table.Huffman.Key = .init($0.offset == 0 ? 0 : 1)
                return .init(component: $0.element, dc: slot, ac: slot)
            }
        )
    }
}

extension JPEG.Data.Spectral {
    /// The frame header describing this image.
    func frame() throws(JPEG.Failure) -> JPEG.Header.Frame {
        try self.layout.frame()
    }

    /// Returns tables that can actually code this image.
    ///
    /// The Annex K tables are used when they suffice, because matching what
    /// every other encoder emits keeps output comparable. When they do not —
    /// 12-bit samples reach magnitude categories past the eleven those tables
    /// cover — tables are built from the image's own symbol statistics instead.
    ///
    /// Deciding by trial rather than by rule: encode once with the given tables
    /// and see whether any symbol has no code. That is exact, where a rule
    /// about precision would be a guess about which images need it.
    ///
    /// The successful attempt's output is kept rather than discarded, so the
    /// common case — an image the standard tables handle — encodes exactly
    /// once. Only an image that needs optimal tables pays for a second pass.
    ///
    /// `optimize` asks for the built tables outright. The trial is skipped
    /// then, since its output would be thrown away whether it succeeded or
    /// not, so an optimized encode costs the same two passes a forced one
    /// does and not three.
    func coded(
        given tables: JPEG.Tables,
        scan: JPEG.Header.Scan,
        restartInterval: Int,
        optimize: Bool = false
    ) throws(JPEG.Failure) -> (tables: JPEG.Tables, ecs: [UInt8]) {
        if !optimize {
            do {
                return (
                    tables,
                    try self.encode(
                        scan: scan, encoders: .init(tables), restartInterval: restartInterval
                    )
                )
            } catch JPEG.Failure.encoding(.unencodableSymbol) {
                // Fall through and build tables that cover whatever this image
                // actually produces.
            }
        }

        let counting = JPEG.Encoders.counting(like: tables)

        _ = try self.encode(
            scan: scan, encoders: counting.encoders, restartInterval: restartInterval
        )

        var optimized: JPEG.Tables = .init()
        for (key, counter): (JPEG.Table.Huffman.Key, JPEG.Table.Huffman.Encoder.Counter)
            in counting.dc
        {
            optimized.push(
                try .optimal(frequencies: counter.frequencies, target: key, class: .dc)
            )
        }
        for (key, counter): (JPEG.Table.Huffman.Key, JPEG.Table.Huffman.Encoder.Counter)
            in counting.ac
        {
            optimized.push(
                try .optimal(frequencies: counter.frequencies, target: key, class: .ac)
            )
        }
        return (
            optimized,
            try self.encode(
                scan: scan, encoders: .init(optimized), restartInterval: restartInterval
            )
        )
    }

    /// A single interleaved scan covering every component and every
    /// coefficient.
    ///
    /// Which is what baseline means: one pass, everything at once. The table
    /// assignment follows the universal convention of slot 0 for the first
    /// component and slot 1 for the rest, which is what "luminance and
    /// chrominance tables" means in practice.
    func scan() -> JPEG.Header.Scan {
        self.layout.scan()
    }

    /// Writes this image as a complete JPEG stream.
    ///
    /// -   Parameters:
    ///     -   tables: The Huffman tables to code with. Every slot the scan
    ///         names must be present.
    ///     -   restartInterval: MCUs between restart markers, or 0 for none.
    ///     -   optimize: Whether to replace `tables` with ones built from this
    ///         image's own symbol statistics. Only a sequential Huffman image
    ///         has a use for it: a progressive one builds its tables per scan
    ///         regardless, and an arithmetic one has none.
    ///     -   metadata: Extra segments to write after the JFIF header, in
    ///         order, following whatever the image itself carries. The codec
    ///         neither reads nor validates any of them.
    public func compress<Destination>(
        stream: inout Destination,
        tables: JPEG.Tables,
        restartInterval: Int = 0,
        optimize: Bool = false,
        metadata: [JPEG.Metadata] = []
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        let frame: JPEG.Header.Frame = try self.frame()
        let scan: JPEG.Header.Scan = self.scan()
        // Neither a progressive image nor an arithmetic one is coded by the
        // single-scan Huffman path below, so neither pays for its trial encode.
        let deferred: Bool
        if case .arithmetic = self.layout.process.coding {
            deferred = true
        } else {
            deferred = self.layout.process.isProgressive
        }
        let coded: (tables: JPEG.Tables, ecs: [UInt8]) = deferred
            ? (tables, [])
            : try self.coded(
                given: tables, scan: scan, restartInterval: restartInterval,
                optimize: optimize
            )
        let tables: JPEG.Tables = coded.tables

        try stream.format(
            opening: frame, quanta: self.quanta, metadata: self.metadata + metadata
        )

        if case .arithmetic = self.layout.process.coding {
            // No Huffman tables, and no DAC segment either: this library codes
            // with the defaults, and a segment restating them would be noise.
            //
            // A progressive frame is the scans a Huffman one would be, each
            // coded this way; any other is the one scan.
            if restartInterval > 0 {
                try stream.format(
                    marker: .restartInterval,
                    body: [
                        .init(truncatingIfNeeded: restartInterval >> 8),
                        .init(truncatingIfNeeded: restartInterval),
                    ]
                )
            }
            for scan: JPEG.Header.Scan
                in self.layout.process.isProgressive ? self.progression() : [scan]
            {
                try stream.format(
                    marker: .scan, body: scan.serialized(process: self.layout.process)
                )
                let ecs: [UInt8] = try self.encode(
                    arithmetic: scan, conditioning: .init(), restartInterval: restartInterval
                )
                guard stream.write(ecs) != nil else {
                    throw .encoding(.unsupportedProcess(self.layout.process))
                }
            }
            try stream.format(marker: .end)
            return
        }

        guard !self.layout.process.isProgressive else {
            // A progressive image is many scans, each with its own tables, so
            // the single-scan tail below does not apply.
            try self.compress(
                progressive: &stream, restartInterval: restartInterval
            )
            try stream.format(marker: .end)
            return
        }

        try stream.format(
            scan: scan, process: self.layout.process, tables: tables,
            restartInterval: restartInterval
        )

        let ecs: [UInt8] = coded.ecs

        guard stream.write(ecs) != nil else {
            throw .encoding(.unsupportedProcess(self.layout.process))
        }

        try stream.format(marker: .end)
    }
}

extension JPEG.Data.Spectral {
    /// Writes the scans of a progressive image.
    ///
    /// Tables are emitted per scan rather than once up front, because each
    /// scan's statistics are its own and a shared table would fit none of them.
    /// Redefining a slot between scans is ordinary — that is what `DHT`
    /// appearing more than once means.
    func compress<Destination>(
        progressive stream: inout Destination,
        restartInterval: Int,
        script: [JPEG.Header.Scan]? = nil
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        if restartInterval > 0 {
            try stream.format(
                marker: .restartInterval,
                body: [
                    .init(truncatingIfNeeded: restartInterval >> 8),
                    .init(truncatingIfNeeded: restartInterval),
                ]
            )
        }

        for scan: JPEG.Header.Scan in script ?? self.progression() {
            // An AC scan, gathered once and written from what was gathered:
            // see `BandEncoder.coded(ac:…)`. It gives the tables and the
            // bytes the two calls below give, or nothing, and then they
            // are made.
            var band: (tables: JPEG.Tables, ecs: [UInt8])? = nil
            if JPEG.BandEncoder.isEnabled,
               case .ac(refining: let refining) = scan.kind(process: self.layout.process),
               scan.components.count == 1,
               let planes: [Int] = try? self.layout.validate(scan: scan)
            {
                let units: (x: Int, y: Int) = self.layout.blocks(plane: planes[0], scan: scan)
                let pitch: Int = self.planes[planes[0]].blocks.x
                band = try self.planes[planes[0]].withLevels {
                    (levels: UnsafeBufferPointer<Int16>) throws(JPEG.Failure) in
                    try JPEG.BandEncoder.coded(
                        ac: levels, refining: refining, band: scan.band,
                        approximation: scan.approximation, component: scan.components[0],
                        units: units, pitch: pitch, restartInterval: restartInterval
                    )
                }
            }

            let tables: JPEG.Tables
            if let band: (tables: JPEG.Tables, ecs: [UInt8]) = band {
                tables = band.tables
            } else {
                tables = try self.tables(for: scan, restartInterval: restartInterval)
            }

            for table: JPEG.Table.Huffman
                in tables.dc.values.sorted(by: { $0.target < $1.target })
                    + tables.ac.values.sorted(by: { $0.target < $1.target })
            {
                try stream.format(marker: .huffman, body: table.serialized())
            }

            try stream.format(marker: .scan, body: scan.serialized(process: self.layout.process))

            let ecs: [UInt8]
            if let band: (tables: JPEG.Tables, ecs: [UInt8]) = band {
                ecs = band.ecs
            } else {
                ecs = try self.encode(
                    scan: scan, encoders: .init(tables), restartInterval: restartInterval
                )
            }
            guard stream.write(ecs) != nil else {
                throw .encoding(.unsupportedProcess(self.layout.process))
            }
        }
    }
}

extension JPEG.Data.Planar {
    /// Encodes these planes as a baseline JPEG at the given quality.
    ///
    /// The samples are taken as already being in the frame's colorspace and at
    /// each component's own resolution, so neither color conversion nor
    /// subsampling happens here. That is what a caller who has their own YUV
    /// data wants: those two steps are exactly what they have already done.
    public func compress<Destination>(
        stream: inout Destination,
        quality: Int = 85,
        restartInterval: Int = 0,
        progressive: Bool = false,
        arithmetic: Bool = false,
        optimize: Bool = false,
        metadata: [JPEG.Metadata] = []
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        let precision: Int = self.layout.format.precision
        // Baseline is 8-bit by definition; 12-bit samples need the extended
        // sequential process, which is the same coding under a different
        // start-of-frame marker.
        let coding: JPEG.Coding = arithmetic ? .arithmetic : .huffman
        let process: JPEG.Process = progressive
            ? .progressive(coding: coding, differential: false)
            : precision == 8 && !arithmetic
                ? .baseline
                : .extended(coding: coding, differential: false)
        guard process.precisions.contains(precision) else {
            throw .encoding(.unsupportedPrecision(precision))
        }
        let baseline: Bool = process == .baseline

        var quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization] = [:]
        var tables: JPEG.Tables = .init()

        quanta[0] = .standard(.luminance, quality: quality, target: 0, baseline: baseline)
        tables.push(try .standard(.luminance, class: .dc, target: 0))
        tables.push(try .standard(.luminance, class: .ac, target: 0))

        if self.layout.planes.count > 1 {
            quanta[1] = .standard(
                .chrominance, quality: quality, target: 1, baseline: baseline
            )
            tables.push(try .standard(.chrominance, class: .dc, target: 1))
            tables.push(try .standard(.chrominance, class: .ac, target: 1))
        }

        try self.transformed(quanta: quanta).compress(
            stream: &stream,
            tables: tables,
            restartInterval: restartInterval,
            optimize: optimize,
            metadata: metadata
        )
    }
}

extension JPEG.Data.Rectangular {
    /// Encodes this image as a baseline JPEG at the given quality.
    ///
    /// Uses the Annex K sample tables throughout: the luminance quantization
    /// table scaled to `quality` for the first plane and the chrominance one
    /// for the rest, with the matching Huffman tables.
    ///
    /// -   Parameters:
    ///     -   quality: A rating from 1 through 100, on the IJG curve.
    ///     -   restartInterval: MCUs between restart markers, or 0 for none.
    ///     -   optimize: Whether to build the Huffman tables from the image
    ///         instead of using the Annex K ones. Smaller output for a second
    ///         pass over the coefficients.
    public func compress<Destination>(
        stream: inout Destination,
        quality: Int = 85,
        restartInterval: Int = 0,
        progressive: Bool = false,
        arithmetic: Bool = false,
        optimize: Bool = false,
        metadata: [JPEG.Metadata] = []
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        let precision: Int = self.layout.format.precision
        // Baseline is 8-bit by definition; 12-bit samples need the extended
        // sequential process, which is the same coding under a different
        // start-of-frame marker.
        let coding: JPEG.Coding = arithmetic ? .arithmetic : .huffman
        let process: JPEG.Process = progressive
            ? .progressive(coding: coding, differential: false)
            : precision == 8 && !arithmetic
                ? .baseline
                : .extended(coding: coding, differential: false)
        guard process.precisions.contains(precision) else {
            throw .encoding(.unsupportedPrecision(precision))
        }
        let baseline: Bool = process == .baseline

        var quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization] = [:]
        var tables: JPEG.Tables = .init()

        // Slot 0 carries luminance and slot 1 chrominance, which is the
        // arrangement every decoder expects and several tools assume.
        quanta[0] = .standard(.luminance, quality: quality, target: 0, baseline: baseline)
        tables.push(try .standard(.luminance, class: .dc, target: 0))
        tables.push(try .standard(.luminance, class: .ac, target: 0))

        if self.layout.planes.count > 1 {
            quanta[1] = .standard(
                .chrominance, quality: quality, target: 1, baseline: baseline
            )
            tables.push(try .standard(.chrominance, class: .dc, target: 1))
            tables.push(try .standard(.chrominance, class: .ac, target: 1))
        }

        // Rebuild the layout so each plane names the slot it will actually be
        // quantized with, rather than whatever it carried in.
        let layout: JPEG.Layout<Format> = try .init(
            format: self.layout.format,
            process: process,
            width: self.width,
            height: self.height,
            sampling: self.layout.planes.map { $0.sampling },
            selectors: self.layout.planes.indices.map { .init($0 == 0 ? 0 : 1) }
        )

        var source: Self = .init(layout: layout, values: self.values)
        source.metadata = self.metadata
        try source.spectral(quanta: quanta).compress(
            stream: &stream,
            tables: tables,
            restartInterval: restartInterval,
            optimize: optimize,
            metadata: metadata
        )
    }
}
