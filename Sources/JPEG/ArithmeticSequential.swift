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
        /// 64 bins per DC table, indexed by context and magnitude.
        public var dc: [JPEG.Table.Huffman.Key: [Context]]
        /// 256 bins per AC table.
        public var ac: [JPEG.Table.Huffman.Key: [Context]]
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
            self.dc = [:]
            self.ac = [:]
            self.contexts = .init(repeating: 0, count: planes)
            self.predictors = .init(repeating: 0, count: planes)
            self.fixed = 113
        }

        mutating func prepare(_ scan: JPEG.Header.Scan) {
            for component: JPEG.ScanComponent in scan.components {
                self.dc[component.dc] = .init(repeating: 0, count: 64)
                self.ac[component.ac] = .init(repeating: 0, count: 256)
            }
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
                                conditioning: conditioning,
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
        conditioning: JPEG.Arithmetic.Conditioners,
        coder: inout JPEG.Arithmetic.Decoder,
        statistics: inout JPEG.Arithmetic.Statistics,
        slot: Int
    ) throws(JPEG.Failure) {
        let dcConditioning: JPEG.Arithmetic.Conditioning = conditioning.dc(component.dc)
        let acConditioning: JPEG.Arithmetic.Conditioning = conditioning.ac(component.ac)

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
        var dc: [JPEG.Arithmetic.Context] = statistics.dc[component.dc] ?? .init(
            repeating: 0, count: 64
        )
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
        statistics.dc[component.dc] = dc

        self.planes[plane][x: block.x, y: block.y, z: 0] =
            .init(truncatingIfNeeded: Int(statistics.predictors[slot]) << shift)
        }
        guard last > 0 else {
            return
        }

        // -- the AC coefficients, per T.81 F.1.4.2 ---------------------------
        var ac: [JPEG.Arithmetic.Context] = statistics.ac[component.ac] ?? .init(
            repeating: 0, count: 256
        )
        defer {
            statistics.ac[component.ac] = ac
        }

        var k: Int = Swift.max(first, 1)
        while k <= last {
            var index: Int = 3 * (k - 1)
            if coder.decode(&ac[index]) != 0 {
                // End of block: everything above this is zero.
                return
            }
            while coder.decode(&ac[index + 1]) == 0 {
                index += 3
                k += 1
                guard k <= last else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
            }

            let sign: Int = coder.decode(&statistics.fixed)
            index += 2
            var magnitude: Int = coder.decode(&ac[index])

            if magnitude != 0, coder.decode(&ac[index]) != 0 {
                magnitude <<= 1
                // Low and high frequency coefficients get separate magnitude
                // ladders; `kx` is where the standard divides them.
                index = k <= acConditioning.kx ? 189 : 217
                while coder.decode(&ac[index]) != 0 {
                    magnitude <<= 1
                    guard magnitude != 0x8000 else {
                        throw .decoding(.invalidEntropyCodedSymbol)
                    }
                    index += 1
                }
            }

            var value: Int = magnitude
            index += 14
            var bit: Int = magnitude
            while true {
                bit >>= 1
                guard bit != 0 else {
                    break
                }
                if coder.decode(&ac[index]) != 0 {
                    value |= bit
                }
            }
            value += 1

            self.planes[plane][x: block.x, y: block.y, z: JPEG.zigzag[k]] =
                .init(truncatingIfNeeded: (sign != 0 ? -value : value) << shift)
            k += 1
        }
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
        var ac: [JPEG.Arithmetic.Context] = statistics.ac[component.ac] ?? .init(
            repeating: 0, count: 256
        )
        defer {
            statistics.ac[component.ac] = ac
        }

        let bit: Int = 1 << approximation
        let last: Int = band.upperBound - 1
        var settled: Int = last
        while settled > 0,
            self.planes[plane][x: block.x, y: block.y, z: JPEG.zigzag[settled]] == 0
        {
            settled -= 1
        }

        var k: Int = band.lowerBound
        while k <= last {
            var index: Int = 3 * (k - 1)
            if k > settled, coder.decode(&ac[index]) != 0 {
                return
            }
            while true {
                let held: Int = .init(
                    self.planes[plane][x: block.x, y: block.y, z: JPEG.zigzag[k]]
                )
                if held != 0 {
                    if coder.decode(&ac[index + 2]) != 0 {
                        self.planes[plane][x: block.x, y: block.y, z: JPEG.zigzag[k]] =
                            .init(truncatingIfNeeded: held < 0 ? held - bit : held + bit)
                    }
                    break
                }
                if coder.decode(&ac[index + 1]) != 0 {
                    self.planes[plane][x: block.x, y: block.y, z: JPEG.zigzag[k]] =
                        .init(truncatingIfNeeded: coder.decode(&statistics.fixed) != 0 ? -bit : bit)
                    break
                }
                index += 3
                k += 1
                guard k <= last else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
            }
            k += 1
        }
    }
}
