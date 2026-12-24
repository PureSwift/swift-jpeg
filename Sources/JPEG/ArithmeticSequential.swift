extension JPEG.Arithmetic {
    /// The adaptive contexts one scan carries.
    ///
    /// Arithmetic coding replaces code tables with these. Every decision is
    /// coded against a context chosen by what has already been seen — the size
    /// of the previous block's DC difference, how far into the zigzag this
    /// coefficient sits — and each context learns its own probability as the
    /// scan proceeds. There is nothing to transmit: the decoder builds exactly
    /// the same contexts from exactly the same history.
    public struct Statistics {
        /// 64 bins per DC table, indexed by context and magnitude, one array
        /// for each of the sixteen tables a scan can name.
        ///
        /// A block takes the arrays it codes with and gives them back, and
        /// while it has one the entry here is empty. That is what lets it
        /// write to the array without the array being copied first: these
        /// were once dictionaries a block read its arrays out of, which left
        /// each array with two owners, so that every block copied 320 bytes
        /// to write to them and hashed four keys to find them and put them
        /// back.
        var dc: [[Context]]
        /// 256 bins per AC table.
        var ac: [[Context]]
        /// The DC context each component carries between blocks, derived from
        /// the size of its previous difference.
        public var contexts: [Int]
        /// The running DC predictor, as in Huffman coding.
        public var predictors: [Int32]
        /// A context that never adapts, used where the standard specifies a
        /// fixed probability.
        ///
        /// Its initial value is not zero but 113 — the one entry of Table D.2
        /// whose successors are both itself. Starting it at zero produces a
        /// context that *adapts*, which desynchronizes the coder at the first
        /// coefficient sign and is invisible in a round trip against one's own
        /// encoder.
        public var fixed: Context

        public init(planes: Int) {
            self.dc = .init(repeating: [], count: 16)
            self.ac = .init(repeating: [], count: 16)
            self.contexts = .init(repeating: 0, count: planes)
            self.predictors = .init(repeating: 0, count: planes)
            self.fixed = 113
        }

        mutating func prepare(_ scan: JPEG.Header.Scan) {
            for component: JPEG.ScanComponent in scan.components {
                self.dc[component.dc.value & 15] = .init(repeating: 0, count: 64)
                self.ac[component.ac.value & 15] = .init(repeating: 0, count: 256)
            }
        }

        /// Takes the bins of a DC table, leaving none here until they are
        /// given back.
        @inline(__always)
        mutating func take(dc key: JPEG.Table.Huffman.Key) -> [Context] {
            var taken: [Context] = []
            swap(&taken, &self.dc[key.value & 15])
            return taken.count == 64 ? taken : .init(repeating: 0, count: 64)
        }

        @inline(__always)
        mutating func give(dc key: JPEG.Table.Huffman.Key, _ contexts: inout [Context]) {
            swap(&contexts, &self.dc[key.value & 15])
        }

        /// Takes the bins of an AC table.
        @inline(__always)
        mutating func take(ac key: JPEG.Table.Huffman.Key) -> [Context] {
            var taken: [Context] = []
            swap(&taken, &self.ac[key.value & 15])
            return taken.count == 256 ? taken : .init(repeating: 0, count: 256)
        }

        @inline(__always)
        mutating func give(ac key: JPEG.Table.Huffman.Key, _ contexts: inout [Context]) {
            swap(&contexts, &self.ac[key.value & 15])
        }
    }
}

extension JPEG.Data.Spectral {
    /// Decodes one sequential arithmetic scan.
    ///
    /// The structure mirrors the Huffman decoder — same unit walk, same
    /// interleaving, same restarts — but every value is built one binary
    /// decision at a time rather than looked up in a table.
    mutating func decode(
        arithmetic ecs: [UInt8],
        scan: JPEG.Header.Scan,
        conditioning: JPEG.Arithmetic.Conditioners,
        restartInterval: Int
    ) throws(JPEG.Failure) {
        let planes: [Int] = try self.layout.validate(scan: scan)
        let interleaved: Bool = planes.count > 1
        let units: (x: Int, y: Int) = interleaved
            ? self.layout.mcus
            : self.layout.blocks(plane: planes[0], scan: scan)
        let total: Int = units.x * units.y
        let kind: JPEG.Header.Scan.Kind = scan.kind(process: self.layout.process)

        // The conditioning of each component's tables, found once for the
        // scan. It was found for every block, in two dictionaries.
        var conditions: [(dc: JPEG.Arithmetic.Conditioning, ac: JPEG.Arithmetic.Conditioning)] = []
        for component: JPEG.ScanComponent in scan.components {
            conditions.append((conditioning.dc(component.dc), conditioning.ac(component.ac)))
        }

        var decoded: Int = 0
        for interval: [UInt8] in try JPEG.Bitstream.intervals(
            of: ecs, restartInterval: restartInterval
        ) {
            // A restart resets the coder *and* everything it has learned. That
            // is what makes each interval independently decodable, and it is
            // why restarts cost noticeably more here than under Huffman coding.
            var coder: JPEG.Arithmetic.Decoder = .init(interval)
            var statistics: JPEG.Arithmetic.Statistics = .init(planes: self.planes.count)
            statistics.prepare(scan)

            let end: Int = restartInterval > 0
                ? Swift.min(total, decoded + restartInterval)
                : total

            // A scan of AC coefficients is of one component, and a file has
            // as many as ten of them: what the loop below finds for every
            // block is found here once for the interval, and the blocks
            // are the loop. The bins, the plane's levels and the order of
            // a block are pointers for its length; a block is reached by
            // its index; and the decisions are the two functions the loop
            // below comes to by way of `decode(arithmetic:…)`, in the
            // order it comes to them.
            if case .ac(refining: let refining) = kind, !interleaved {
                let plane: Int = planes[0]
                let held: (x: Int, y: Int) = self.planes[plane].blocks
                let band: Range<Int> = scan.band
                let approximation: Int = scan.approximation
                let kx: Int = conditions[0].ac.kx
                var ac: [JPEG.Arithmetic.Context] = statistics.take(ac: scan.components[0].ac)
                var fixed: JPEG.Arithmetic.Context = statistics.fixed
                let from: Int = decoded
                decoded = try self.planes[plane].withMutableLevels {
                    (levels: UnsafeMutableBufferPointer<Int16>) throws(JPEG.Failure) in
                try ac.withUnsafeMutableBufferPointer {
                    (ac: inout UnsafeMutableBufferPointer<JPEG.Arithmetic.Context>)
                    throws(JPEG.Failure) in
                try JPEG.zigzag.withUnsafeBufferPointer {
                    (zigzag: UnsafeBufferPointer<Int>) throws(JPEG.Failure) in
                try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
                    (scratch: UnsafeMutableBufferPointer<Int16>) throws(JPEG.Failure) in
                    let levels: UnsafeMutablePointer<Int16> = levels.baseAddress!
                    let ac: UnsafeMutablePointer<JPEG.Arithmetic.Context> = ac.baseAddress!
                    let zigzag: UnsafePointer<Int> = zigzag.baseAddress!
                    var x: Int = from % units.x
                    var y: Int = from / units.x
                    var index: Int = from
                    while index < end {
                        // A block the scan codes and the plane does not
                        // hold is decoded for its bits into zeros, and
                        // dropped: see `withCoefficients(plane:block:_:)`.
                        let coefficients: UnsafeMutablePointer<Int16>
                        if x < held.x, y < held.y {
                            coefficients = levels + (y &* held.x &+ x) &* 64
                        } else {
                            scratch.initialize(repeating: 0)
                            coefficients = scratch.baseAddress!
                        }
                        if refining {
                            try Self.decode(
                                arithmeticRefining: coefficients, band: band,
                                approximation: approximation, ac: ac,
                                zigzag: zigzag, coder: &coder, fixed: &fixed
                            )
                        } else {
                            try Self.decode(
                                arithmeticBand: coefficients,
                                from: Swift.max(band.lowerBound, 1),
                                through: band.upperBound - 1,
                                shift: approximation, kx: kx, ac: ac,
                                zigzag: zigzag, coder: &coder, fixed: &fixed
                            )
                        }
                        index &+= 1
                        x &+= 1
                        if x == units.x {
                            x = 0
                            y &+= 1
                        }
                    }
                    return index
                }
                }
                }
                }
                continue
            }

            while decoded < end {
                let unit: (x: Int, y: Int) = (x: decoded % units.x, y: decoded / units.x)

                for (index, plane): (Int, Int) in planes.enumerated() {
                    let component: JPEG.ScanComponent = scan.components[index]
                    let sampling: JPEG.Component.Sampling = interleaved
                        ? self.layout.planes[plane].sampling
                        : .init(x: 1, y: 1)

                    for v: Int in 0 ..< sampling.y {
                        for h: Int in 0 ..< sampling.x {
                            let block: (x: Int, y: Int) = interleaved
                                ? (
                                    x: unit.x * sampling.x + h,
                                    y: unit.y * sampling.y + v
                                )
                                : unit

                            try self.decode(
                                arithmetic: block,
                                plane: plane,
                                component: component,
                                kind: kind,
                                band: scan.band,
                                approximation: scan.approximation,
                                dcConditioning: conditions[index].dc,
                            acConditioning: conditions[index].ac,
                                coder: &coder,
                                statistics: &statistics,
                                slot: plane
                            )
                        }
                    }
                }
                decoded += 1
            }
        }

        guard decoded == total else {
            throw .decoding(.truncatedEntropyCodedSegment(
                decoded: decoded, expected: total
            ))
        }
    }

    /// Decodes what one scan holds of one block.
    ///
    /// A sequential scan holds all of it: the DC difference and then the
    /// AC coefficients. A scan of a progressive frame holds one of four
    /// things, T.81 G.1.3: the DC term less its low bits, coded as the
    /// sequential one is; one more bit of the DC term; a band of the AC
    /// coefficients less their low bits, coded as the sequential ones are
    /// but for where the band starts and ends; or one more bit of each
    /// coefficient of a band.
    private mutating func decode(
        arithmetic block: (x: Int, y: Int),
        plane: Int,
        component: JPEG.ScanComponent,
        kind: JPEG.Header.Scan.Kind,
        band: Range<Int>,
        approximation: Int,
        dcConditioning: JPEG.Arithmetic.Conditioning,
        acConditioning: JPEG.Arithmetic.Conditioning,
        coder: inout JPEG.Arithmetic.Decoder,
        statistics: inout JPEG.Arithmetic.Statistics,
        slot: Int
    ) throws(JPEG.Failure) {

        // Which coefficients the scan carries, and how far each value in it
        // is shifted down.
        let first: Int
        let last: Int
        let shift: Int
        switch kind {
        case .sequential:
            (first, last, shift) = (0, 63, 0)

        case .dc(refining: true):
            // One bit, with no context: each is as likely as the other.
            if coder.decode(&statistics.fixed) != 0 {
                let held: Int = .init(self.planes[plane][x: block.x, y: block.y, z: 0])
                self.planes[plane][x: block.x, y: block.y, z: 0] =
                    .init(truncatingIfNeeded: held | 1 << approximation)
            }
            return

        case .dc(refining: false):
            (first, last, shift) = (0, 0, approximation)

        case .ac(refining: true):
            try self.decode(
                arithmeticRefining: block, plane: plane, component: component,
                band: band, approximation: approximation, coder: &coder,
                statistics: &statistics
            )
            return

        case .ac(refining: false):
            (first, last, shift) = (band.lowerBound, band.upperBound - 1, approximation)
        }

        if first == 0 {
        // -- the DC difference, per T.81 F.1.4.1 -----------------------------
        var dc: [JPEG.Arithmetic.Context] = statistics.take(dc: component.dc)
        let base: Int = statistics.contexts[slot]

        if coder.decode(&dc[base]) != 0 {
            let sign: Int = coder.decode(&dc[base + 1])
            var index: Int = base + 2 + sign
            var magnitude: Int = coder.decode(&dc[index])

            if magnitude != 0 {
                // Table F.4 puts the magnitude ladder at a fixed offset, so
                // every difference size shares one set of contexts however the
                // scan reached it.
                index = 20
                while coder.decode(&dc[index]) != 0 {
                    magnitude <<= 1
                    guard magnitude != 0x8000 else {
                        throw .decoding(.invalidEntropyCodedSymbol)
                    }
                    index += 1
                }
            }

            // The next block's context is chosen by how big this difference
            // was, which is the whole of the conditioning a DAC segment
            // controls.
            if magnitude < (1 << dcConditioning.lower) >> 1 {
                statistics.contexts[slot] = 0
            } else if magnitude > (1 << dcConditioning.upper) >> 1 {
                statistics.contexts[slot] = 12 + sign * 4
            } else {
                statistics.contexts[slot] = 4 + sign * 4
            }

            var value: Int = magnitude
            index += 14
            var bit: Int = magnitude
            while true {
                bit >>= 1
                guard bit != 0 else {
                    break
                }
                if coder.decode(&dc[index]) != 0 {
                    value |= bit
                }
            }
            value += 1
            statistics.predictors[slot] = .init(
                truncatingIfNeeded: Int(statistics.predictors[slot])
                    + (sign != 0 ? -value : value)
            )
        } else {
            statistics.contexts[slot] = 0
        }
        statistics.give(dc: component.dc, &dc)

        self.planes[plane][x: block.x, y: block.y, z: 0] =
            .init(truncatingIfNeeded: Int(statistics.predictors[slot]) << shift)
        }
        guard last > 0 else {
            return
        }

        // -- the AC coefficients, per T.81 F.1.4.2 ---------------------------
        var ac: [JPEG.Arithmetic.Context] = statistics.take(ac: component.ac)
        defer {
            statistics.give(ac: component.ac, &ac)
        }
        var fixed: JPEG.Arithmetic.Context = statistics.fixed
        defer {
            statistics.fixed = fixed
        }
        let start: Int = Swift.max(first, 1)
        let kx: Int = acConditioning.kx

        try self.withCoefficients(plane: plane, block: block) {
            (coefficients: UnsafeMutablePointer<Int16>) throws(JPEG.Failure) in
            try ac.withUnsafeMutableBufferPointer {
                (ac: inout UnsafeMutableBufferPointer<JPEG.Arithmetic.Context>)
                throws(JPEG.Failure) in
                try JPEG.zigzag.withUnsafeBufferPointer {
                    (zigzag: UnsafeBufferPointer<Int>) throws(JPEG.Failure) in
                    try Self.decode(
                        arithmeticBand: coefficients, from: start, through: last,
                        shift: shift, kx: kx, ac: ac.baseAddress!,
                        zigzag: zigzag.baseAddress!, coder: &coder, fixed: &fixed
                    )
                }
            }
        }
    }

    /// Gives a body the 64 coefficients of a block to write to.
    ///
    /// A block the scan codes and the plane does not hold is decoded into
    /// 64 zeros that are then dropped: the coder has to be taken through it
    /// all the same, to be where the next block starts.
    @inline(__always)
    private mutating func withCoefficients<E>(
        plane: Int,
        block: (x: Int, y: Int),
        _ body: (UnsafeMutablePointer<Int16>) throws(E) -> Void
    ) throws(E) {
        guard self.planes[plane].contains(x: block.x, y: block.y) else {
            return try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
                (zeros: UnsafeMutableBufferPointer<Int16>) throws(E) in
                zeros.initialize(repeating: 0)
                try body(zeros.baseAddress!)
            }
        }
        try self.planes[plane].withMutableBlock(x: block.x, y: block.y) {
            (coefficients: UnsafeMutableBufferPointer<Int16>) throws(E) in
            try body(coefficients.baseAddress!)
        }
    }

    /// Decodes the AC coefficients of a band of one block, T.81 F.2.4.2.
    ///
    /// Through pointers: to the block, to the bins and to the zigzag order.
    /// Through the plane's subscript and two arrays, each coefficient
    /// written was a multiplication to find its block and a check that the
    /// block was there, and each decision a check of an index.
    @inline(__always)
    private static func decode(
        arithmeticBand coefficients: UnsafeMutablePointer<Int16>,
        from start: Int,
        through last: Int,
        shift: Int,
        kx: Int,
        ac: UnsafeMutablePointer<JPEG.Arithmetic.Context>,
        zigzag: UnsafePointer<Int>,
        coder: inout JPEG.Arithmetic.Decoder,
        fixed: inout JPEG.Arithmetic.Context
    ) throws(JPEG.Failure) {
        // The coder's interval, as this loop's own for as long as it runs:
        // see `JPEG.Arithmetic.Decoder.Registers`.
        //
        // Put back where the loop ends. Where it throws they are not, and
        // need not be: nothing is decoded with a coder after that.
        var coding: JPEG.Arithmetic.Decoder.Registers = coder.registers
        var k: Int = start
        while k <= last {
            var index: Int = 3 &* (k &- 1)
            if coding.decode(&ac[index], from: &coder) != 0 {
                // End of block: everything above this is zero.
                coder.registers = coding
                return
            }
            while coding.decode(&ac[index &+ 1], from: &coder) == 0 {
                index &+= 3
                k &+= 1
                guard k <= last else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
            }

            let sign: Int = coding.decode(&fixed, from: &coder)
            index &+= 2
            var magnitude: Int = coding.decode(&ac[index], from: &coder)

            if magnitude != 0, coding.decode(&ac[index], from: &coder) != 0 {
                magnitude &<<= 1
                // Low and high frequency coefficients get separate magnitude
                // ladders; `kx` is where the standard divides them.
                index = k <= kx ? 189 : 217
                while coding.decode(&ac[index], from: &coder) != 0 {
                    magnitude &<<= 1
                    guard magnitude != 0x8000 else {
                        throw .decoding(.invalidEntropyCodedSymbol)
                    }
                    index &+= 1
                }
            }

            var value: Int = magnitude
            index &+= 14
            var bit: Int = magnitude
            while true {
                bit &>>= 1
                guard bit != 0 else {
                    break
                }
                if coding.decode(&ac[index], from: &coder) != 0 {
                    value |= bit
                }
            }
            value &+= 1

            coefficients[zigzag[k]] =
                .init(truncatingIfNeeded: (sign != 0 ? 0 &- value : value) &<< shift)
            k &+= 1
        }
        coder.registers = coding
    }

    /// Decodes one more bit of each coefficient of a band, T.81 G.1.3.3.
    ///
    /// A coefficient the scans before this left at zero either stays there
    /// or becomes the bit, one way or the other. One they did not is asked
    /// whether it has the bit as well. The end of the block is asked about
    /// only past the last coefficient already there, since before that the
    /// block cannot have ended.
    private mutating func decode(
        arithmeticRefining block: (x: Int, y: Int),
        plane: Int,
        component: JPEG.ScanComponent,
        band: Range<Int>,
        approximation: Int,
        coder: inout JPEG.Arithmetic.Decoder,
        statistics: inout JPEG.Arithmetic.Statistics
    ) throws(JPEG.Failure) {
        var ac: [JPEG.Arithmetic.Context] = statistics.take(ac: component.ac)
        defer {
            statistics.give(ac: component.ac, &ac)
        }
        var fixed: JPEG.Arithmetic.Context = statistics.fixed
        defer {
            statistics.fixed = fixed
        }

        try self.withCoefficients(plane: plane, block: block) {
            (coefficients: UnsafeMutablePointer<Int16>) throws(JPEG.Failure) in
            try ac.withUnsafeMutableBufferPointer {
                (ac: inout UnsafeMutableBufferPointer<JPEG.Arithmetic.Context>)
                throws(JPEG.Failure) in
                try JPEG.zigzag.withUnsafeBufferPointer {
                    (zigzag: UnsafeBufferPointer<Int>) throws(JPEG.Failure) in
                    try Self.decode(
                        arithmeticRefining: coefficients, band: band,
                        approximation: approximation, ac: ac.baseAddress!,
                        zigzag: zigzag.baseAddress!, coder: &coder, fixed: &fixed
                    )
                }
            }
        }
    }

    /// The refinement of one block, through pointers, for the reason
    /// `decode(arithmeticBand:…)` gives.
    @inline(__always)
    private static func decode(
        arithmeticRefining coefficients: UnsafeMutablePointer<Int16>,
        band: Range<Int>,
        approximation: Int,
        ac: UnsafeMutablePointer<JPEG.Arithmetic.Context>,
        zigzag: UnsafePointer<Int>,
        coder: inout JPEG.Arithmetic.Decoder,
        fixed: inout JPEG.Arithmetic.Context
    ) throws(JPEG.Failure) {
        // The coder's interval, as this loop's own for as long as it runs:
        // see `JPEG.Arithmetic.Decoder.Registers`.
        //
        // Put back where the loop ends. Where it throws they are not, and
        // need not be: nothing is decoded with a coder after that.
        var coding: JPEG.Arithmetic.Decoder.Registers = coder.registers
        let bit: Int = 1 &<< approximation
        let last: Int = band.upperBound &- 1
        var settled: Int = last
        while settled > 0, coefficients[zigzag[settled]] == 0 {
            settled &-= 1
        }

        var k: Int = band.lowerBound
        while k <= last {
            var index: Int = 3 &* (k &- 1)
            if k > settled, coding.decode(&ac[index], from: &coder) != 0 {
                coder.registers = coding
                return
            }
            while true {
                let at: Int = zigzag[k]
                let held: Int = .init(coefficients[at])
                if held != 0 {
                    if coding.decode(&ac[index &+ 2], from: &coder) != 0 {
                        coefficients[at] =
                            .init(truncatingIfNeeded: held < 0 ? held &- bit : held &+ bit)
                    }
                    break
                }
                if coding.decode(&ac[index &+ 1], from: &coder) != 0 {
                    coefficients[at] =
                        .init(truncatingIfNeeded: coding.decode(&fixed, from: &coder) != 0 ? 0 &- bit : bit)
                    break
                }
                index &+= 3
                k &+= 1
                guard k <= last else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
            }
            k &+= 1
        }
        coder.registers = coding
    }
}
