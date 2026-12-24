extension JPEG {
    /// The Huffman tables in effect at a point in the stream.
    ///
    /// DC and AC tables occupy separate slot spaces, so a scan naming table 0
    /// for DC and table 0 for AC is referring to two different tables.
    public struct Tables: Sendable {
        public var dc: [JPEG.Table.Huffman.Key: JPEG.Table.Huffman]
        public var ac: [JPEG.Table.Huffman.Key: JPEG.Table.Huffman]

        public init() {
            self.dc = [:]
            self.ac = [:]
        }

        /// Installs a table, replacing any previous definition of its slot.
        public mutating func push(_ table: JPEG.Table.Huffman) {
            switch table.class {
            case .dc:   self.dc[table.target] = table
            case .ac:   self.ac[table.target] = table
            }
        }
    }
}

extension JPEG.Data.Spectral {
    /// The tables and geometry one scan component needs, resolved once instead
    /// of per block.
    ///
    /// The tables are optional because a progressive scan only references one
    /// class: a DC scan never names an AC table, and a stream is free to leave
    /// the other slot undefined at that point. Requiring both would reject
    /// perfectly valid files.
    final class Resolved {
        let plane: Int
        let sampling: JPEG.Component.Sampling
        let dc: JPEG.Table.Huffman?
        let ac: JPEG.Table.Huffman?

        init(
            plane: Int,
            sampling: JPEG.Component.Sampling,
            dc: JPEG.Table.Huffman?,
            ac: JPEG.Table.Huffman?
        ) {
            self.plane = plane
            self.sampling = sampling
            self.dc = dc
            self.ac = ac
        }
    }

    /// Decodes one scan into this image's coefficients.
    ///
    /// -   Parameters:
    ///     -   ecs: The scan's entropy coded data, raw, as the lexer produced
    ///         it — stuffing and restart markers intact.
    ///     -   scan: The scan header.
    ///     -   tables: The Huffman tables currently defined.
    ///     -   restartInterval: MCUs between restart markers, or 0 for none.
    public mutating func decode(
        _ ecs: [UInt8],
        scan: JPEG.Header.Scan,
        tables: JPEG.Tables,
        restartInterval: Int
    ) throws(JPEG.Failure) {
        let process: JPEG.Process = self.layout.process

        let kind: JPEG.Header.Scan.Kind = scan.kind(process: process)
        let planes: [Int] = try self.layout.validate(scan: scan)

        // Resolve only the tables this kind of scan actually reads, so an
        // undefined slot the scan never names is not an error.
        let needsDC: Bool
        let needsAC: Bool
        switch kind {
        case .sequential:           (needsDC, needsAC) = (true, true)
        case .dc(refining: let r):  (needsDC, needsAC) = (!r, false)
        case .ac:                   (needsDC, needsAC) = (false, true)
        }

        let resolved: [Resolved] = try zip(planes, scan.components).map {
            (plane, component) throws(JPEG.Failure) -> Resolved in
            var dc: JPEG.Table.Huffman?
            var ac: JPEG.Table.Huffman?
            if needsDC {
                guard let table: JPEG.Table.Huffman = tables.dc[component.dc] else {
                    throw .decoding(.undefinedScanHuffmanTableReference(component.dc))
                }
                dc = table
            }
            if needsAC {
                guard let table: JPEG.Table.Huffman = tables.ac[component.ac] else {
                    throw .decoding(.undefinedScanHuffmanTableReference(component.ac))
                }
                ac = table
            }
            return .init(
                plane: plane,
                sampling: self.layout.planes[plane].sampling,
                dc: dc,
                ac: ac
            )
        }

        // An interleaved scan walks whole MCUs; a single-component scan walks
        // that component's own blocks, which is a different and usually smaller
        // grid. Everything below is written against `units`, so the two cases
        // differ only in what a unit means.
        let interleaved: Bool = resolved.count > 1
        let units: (x: Int, y: Int) = interleaved
            ? self.layout.mcus
            : self.layout.blocks(plane: resolved[0].plane, scan: scan)
        let total: Int = units.x * units.y

        // A sequential scan — the only kind a baseline image has — goes to a
        // decoder written for it. Everything below is what that decoder is
        // held to, and what the progressive scans still run.
        if case .sequential = kind, !ecs.isEmpty, JPEG.Bitstream.Direct.isEnabled {
            var components: [JPEG.SequentialComponent] = []
            for component: Resolved in resolved {
                guard
                let dc: JPEG.Table.Huffman = component.dc,
                let ac: JPEG.Table.Huffman = component.ac
                else {
                    break
                }
                components.append(
                    .init(plane: component.plane, sampling: component.sampling, dc: dc, ac: ac)
                )
            }
            if components.count == resolved.count {
                return try self.decode(
                    sequential: ecs, components: components, units: units,
                    restartInterval: restartInterval
                )
            }
        }

        // An AC scan of a progressive file, by the loops written for such
        // scans: see `BandDecoder.decode(ac:…)`. They say when they will not
        // answer for a scan, and may have written to the plane by then, so
        // it is kept as it was and put back, and the loop below reads the
        // scan and says what is wrong with it.
        if case .ac(refining: let refining) = kind,
           !interleaved, !ecs.isEmpty, JPEG.Bitstream.Direct.isEnabled,
           let table: JPEG.Table.Huffman = resolved[0].ac
        {
            let plane: Int = resolved[0].plane
            let kept: JPEG.Data.SpectralPlane = self.planes[plane]
            let pitch: Int = kept.blocks.x
            let whole: Bool = ecs.withUnsafeBufferPointer {
                (ecs: UnsafeBufferPointer<UInt8>) -> Bool in
                self.planes[plane].withMutableLevels {
                    (levels: UnsafeMutableBufferPointer<Int16>) -> Bool in
                    JPEG.BandDecoder.decode(
                        ac: ecs, refining: refining, band: scan.band,
                        approximation: scan.approximation, table: table,
                        units: units, pitch: pitch,
                        restartInterval: restartInterval, levels: levels
                    )
                }
            }
            if whole {
                return
            }
            self.planes[plane] = kept
        }

        var decoded: Int = 0
        for interval: [UInt8] in try JPEG.Bitstream.intervals(
            of: ecs,
            restartInterval: restartInterval
        ) {
            var bits: JPEG.Bitstream = .init(interval)
            // Both of these reset at every restart marker, and that reset is
            // the entire point of restarts: it is what lets a decoder recover
            // from a corrupt interval instead of producing a wrong image from
            // there to the bottom edge.
            var predictor: [Int32] = .init(repeating: 0, count: self.planes.count)
            var eobrun: Int = 0

            let end: Int = restartInterval > 0
                ? Swift.min(total, decoded + restartInterval)
                : total

            while decoded < end {
                let unit: (x: Int, y: Int) = (x: decoded % units.x, y: decoded / units.x)

                for component: Resolved in resolved {
                    let blocks: (x: Int, y: Int) = interleaved
                        ? (x: component.sampling.x, y: component.sampling.y)
                        : (x: 1, y: 1)

                    for v: Int in 0 ..< blocks.y {
                        for h: Int in 0 ..< blocks.x {
                            let block: (x: Int, y: Int) = interleaved
                                ? (
                                    x: unit.x * component.sampling.x + h,
                                    y: unit.y * component.sampling.y + v
                                )
                                : unit

                            switch kind {
                            case .sequential:
                                try self.decode(
                                    sequential: block,
                                    of: component,
                                    from: &bits,
                                    predictor: &predictor[component.plane]
                                )

                            case .dc(refining: false):
                                try self.decode(
                                    dcFirst: block,
                                    of: component,
                                    from: &bits,
                                    predictor: &predictor[component.plane],
                                    approximation: scan.approximation
                                )

                            case .dc(refining: true):
                                self.decode(
                                    dcRefining: block,
                                    of: component,
                                    from: &bits,
                                    approximation: scan.approximation
                                )

                            case .ac(refining: false):
                                try self.decode(
                                    acFirst: block,
                                    of: component,
                                    from: &bits,
                                    band: scan.band,
                                    approximation: scan.approximation,
                                    eobrun: &eobrun
                                )

                            case .ac(refining: true):
                                try self.decode(
                                    acRefining: block,
                                    of: component,
                                    from: &bits,
                                    band: scan.band,
                                    approximation: scan.approximation,
                                    eobrun: &eobrun
                                )
                            }
                        }
                    }
                }

                decoded += 1
            }
        }

        guard decoded == total else {
            throw .decoding(.truncatedEntropyCodedSegment(
                decoded: decoded,
                expected: total
            ))
        }
    }

    /// Decodes one 8×8 block of a sequential scan.
    ///
    /// The DC coefficient is coded as a difference from the previous block of
    /// the same component, so `predictor` carries across calls. The AC
    /// coefficients are coded as run-length and magnitude pairs walking the
    /// zigzag order, which is why the high-frequency tail — usually all zeros —
    /// costs one end-of-block symbol rather than 63 of them.
    private mutating func decode(
        sequential block: (x: Int, y: Int),
        of component: Resolved,
        from bits: inout JPEG.Bitstream,
        predictor: inout Int32
    ) throws(JPEG.Failure) {
        guard
        let dc: JPEG.Table.Huffman = component.dc,
        let ac: JPEG.Table.Huffman = component.ac
        else {
            return
        }

        // A block the scan codes but the plane does not contain. Its bits still
        // have to be consumed, or every block after it desynchronizes, so it is
        // decoded into scratch and dropped.
        //
        // No stream reaches this. `blocks(plane:)` already rounds every plane up
        // to whole MCUs, and both unit grids the caller walks are bounded by that
        // — 585 round trips over five samplings and thirteen widths, including
        // every awkward size near a block and MCU boundary, never took it. It
        // stays because the cost of being wrong changed: the plane subscript
        // absorbed an out-of-range write by ignoring it, and a raw pointer into
        // the block would not.
        guard self.planes[component.plane].contains(x: block.x, y: block.y) else {
            return try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
                (scratch) throws(JPEG.Failure) in
                scratch.initialize(repeating: 0)
                return try Self.decode(
                    sequential: scratch, dc: dc, ac: ac, from: &bits, predictor: &predictor
                )
            }
        }

        try self.planes[component.plane].withMutableBlock(x: block.x, y: block.y) {
            (coefficients) throws(JPEG.Failure) in
            try Self.decode(
                sequential: coefficients, dc: dc, ac: ac, from: &bits, predictor: &predictor
            )
        }
    }

    /// Decodes one sequential block into 64 coefficients.
    ///
    /// Writing them through a pointer rather than the plane subscript, for the
    /// reason ``Plane/withMutableBlock(x:y:_:)`` gives: the subscript pays two
    /// copy-on-write uniqueness checks per coefficient, and this pays them once
    /// per block. The mirror of the encoder's static counterpart, which took the
    /// same shape for the same reason.
    ///
    /// The block arrives zeroed — a plane starts that way and every block is
    /// written once — so a run of zeros is skipped rather than stored.
    private static func decode(
        sequential coefficients: UnsafeMutableBufferPointer<Int16>,
        dc: JPEG.Table.Huffman,
        ac: JPEG.Table.Huffman,
        from bits: inout JPEG.Bitstream,
        predictor: inout Int32
    ) throws(JPEG.Failure) {
        // One window serves the code and the amplitude that follows it. Reading
        // them separately cost two calls into the bit reader per coefficient,
        // and those calls were the largest single item in the decoder — not for
        // what they compute, but because there are a million of them and the
        // reader is deliberately not inlined. A code is at most 16 bits and an
        // amplitude at most 16, so both always fit one 64-bit window whatever
        // the byte alignment.
        let head: UInt64 = bits.window()
        guard let code: (symbol: UInt8, length: Int) = dc.symbol(in: head) else {
            throw .decoding(.invalidEntropyCodedSymbol)
        }
        let category: Int = .init(code.symbol)
        guard category <= 16 else {
            throw .decoding(.invalidEntropyCodedSymbol)
        }
        predictor &+= .init(
            JPEG.Bitstream.amplitude(of: head, at: code.length, category: category)
        )
        bits.advance(code.length + category)
        coefficients[0] = .init(truncatingIfNeeded: predictor)

        // The zigzag order is reached through a pointer, taken once for the whole
        // block rather than once per coefficient. `JPEG.zigzag` is a static let,
        // so every access to it carries the initialization check that guards a
        // lazy global, plus the retain and the bounds check that reading an array
        // element costs — and the AC loop reads it for every nonzero coefficient
        // in the image. Taking it once per block is worth 6.8% of the entropy
        // decode, 122.8M instructions against 114.5M.
        try JPEG.zigzag.withUnsafeBufferPointer { (zigzag) throws(JPEG.Failure) in
            var z: Int = 1
            ac:
            while z < 64 {
                // The same one-window pair as the DC coefficient above, and
                // this is the loop that matters: it runs once per nonzero
                // coefficient in the image, where the DC path runs once per
                // block.
                let head: UInt64 = bits.window()
                guard let code: (symbol: UInt8, length: Int) = ac.symbol(in: head) else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
                let run: Int = .init(code.symbol >> 4)
                let size: Int = .init(code.symbol & 0x0F)

                guard size > 0 else {
                    bits.advance(code.length)
                    if run == 15 {
                        // ZRL: sixteen zeros, and the run continues.
                        z += 16
                        continue
                    }
                    // EOB: every remaining coefficient in this block is zero.
                    break ac
                }

                z += run
                guard z < 64 else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }

                coefficients[zigzag[z]] = .init(
                    truncatingIfNeeded: JPEG.Bitstream.amplitude(
                        of: head, at: code.length, category: size
                    )
                )
                bits.advance(code.length + size)
                z += 1
            }
        }
    }
}
