extension JPEG.Data.Spectral {
    /// Entropy codes one sequential arithmetic scan.
    ///
    /// The exact mirror of the decoder. Where the decoder deduces each value
    /// from a sequence of decisions, this poses the same sequence and answers
    /// it — so the two walk identical context trees and neither needs to
    /// transmit anything about them.
    func encode(
        arithmetic scan: JPEG.Header.Scan,
        conditioning: JPEG.Arithmetic.Conditioners,
        restartInterval: Int
    ) throws(JPEG.Failure) -> [UInt8] {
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

        var output: [UInt8] = []
        var coder: JPEG.Arithmetic.Encoder = .init()
        var statistics: JPEG.Arithmetic.Statistics = .init(planes: self.planes.count)
        statistics.prepare(scan)
        var phase: Int = 0

        for index: Int in 0 ..< total {
            let unit: (x: Int, y: Int) = (x: index % units.x, y: index / units.x)

            for (component, plane): (Int, Int) in planes.enumerated() {
                let bound: JPEG.ScanComponent = scan.components[component]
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

                        self.encode(
                            arithmetic: block,
                            plane: plane,
                            component: bound,
                            kind: kind,
                            band: scan.band,
                            approximation: scan.approximation,
                            dcConditioning: conditions[component].dc,
                            acConditioning: conditions[component].ac,
                            coder: &coder,
                            statistics: &statistics,
                            slot: plane
                        )
                    }
                }
            }

            if restartInterval > 0,
               (index + 1) % restartInterval == 0,
               index + 1 < total
            {
                // The coder is flushed and everything it learned is discarded,
                // which is what lets the next interval stand alone.
                output.append(contentsOf: coder.finish())
                output.append(0xFF)
                output.append(0xD0 + .init(truncatingIfNeeded: phase))
                phase = (phase + 1) & 7
                coder = .init()
                statistics = .init(planes: self.planes.count)
                statistics.prepare(scan)
            }
        }

        output.append(contentsOf: coder.finish())
        return output
    }

    /// Encodes what one scan holds of one block: all of it for a
    /// sequential scan, and for a scan of a progressive frame one of the
    /// four things T.81 G.1.3 has it hold. A first pass over a band codes
    /// each coefficient's magnitude less its low bits, with its sign, the
    /// way a sequential scan codes the whole of it.
    private func encode(
        arithmetic block: (x: Int, y: Int),
        plane: Int,
        component: JPEG.ScanComponent,
        kind: JPEG.Header.Scan.Kind,
        band: Range<Int>,
        approximation: Int,
        dcConditioning: JPEG.Arithmetic.Conditioning,
        acConditioning: JPEG.Arithmetic.Conditioning,
        coder: inout JPEG.Arithmetic.Encoder,
        statistics: inout JPEG.Arithmetic.Statistics,
        slot: Int
    ) {

        let first: Int
        let end: Int
        let shift: Int
        switch kind {
        case .sequential:
            (first, end, shift) = (0, 63, 0)

        case .dc(refining: true):
            let held: Int = .init(self.planes[plane][x: block.x, y: block.y, z: 0])
            coder.encode(&statistics.fixed, held >> approximation & 1)
            return

        case .dc(refining: false):
            (first, end, shift) = (0, 0, approximation)

        case .ac(refining: true):
            self.encode(
                arithmeticRefining: block, plane: plane, component: component,
                band: band, approximation: approximation, coder: &coder,
                statistics: &statistics
            )
            return

        case .ac(refining: false):
            (first, end, shift) = (band.lowerBound, band.upperBound - 1, approximation)
        }

        if first == 0 {
        // -- the DC difference -----------------------------------------------
        var dc: [JPEG.Arithmetic.Context] = statistics.take(dc: component.dc)
        let base: Int = statistics.contexts[slot]
        let coefficient: Int32 =
            .init(self.planes[plane][x: block.x, y: block.y, z: 0]) >> Int32(shift)
        var difference: Int = .init(coefficient - statistics.predictors[slot])

        if difference == 0 {
            coder.encode(&dc[base], 0)
            statistics.contexts[slot] = 0
        } else {
            statistics.predictors[slot] = coefficient
            coder.encode(&dc[base], 1)

            var index: Int
            if difference > 0 {
                coder.encode(&dc[base + 1], 0)
                index = base + 2
                statistics.contexts[slot] = 4
            } else {
                difference = -difference
                coder.encode(&dc[base + 1], 1)
                index = base + 3
                statistics.contexts[slot] = 8
            }

            var magnitude: Int = 0
            difference -= 1
            if difference != 0 {
                coder.encode(&dc[index], 1)
                magnitude = 1
                var remaining: Int = difference
                index = 20
                while true {
                    remaining >>= 1
                    guard remaining != 0 else {
                        break
                    }
                    coder.encode(&dc[index], 1)
                    magnitude <<= 1
                    index += 1
                }
            }
            coder.encode(&dc[index], 0)

            if magnitude < (1 << dcConditioning.lower) >> 1 {
                statistics.contexts[slot] = 0
            } else if magnitude > (1 << dcConditioning.upper) >> 1 {
                statistics.contexts[slot] += 8
            }

            index += 14
            var bit: Int = magnitude
            while true {
                bit >>= 1
                guard bit != 0 else {
                    break
                }
                coder.encode(&dc[index], bit & difference != 0 ? 1 : 0)
            }
        }
        statistics.give(dc: component.dc, &dc)
        }
        guard end > 0 else {
            return
        }

        // -- the AC coefficients ---------------------------------------------
        var ac: [JPEG.Arithmetic.Context] = statistics.take(ac: component.ac)
        defer {
            statistics.give(ac: component.ac, &ac)
        }

        // The last nonzero coefficient, so the end-of-block decision is posed
        // exactly once rather than at every position.
        // The block is reached once and read where it lies. What this scan
        // sees of a coefficient is its magnitude without its low bits, and
        // its sign.
        self.planes[plane].withBlock(x: block.x, y: block.y) {
            (natural: UnsafeBufferPointer<Int16>) in
        // The bins and the zigzag order through pointers, as the decoder
        // has them and for its reason: a decision is otherwise a check of
        // an index into each.
        ac.withUnsafeMutableBufferPointer {
            (bins: inout UnsafeMutableBufferPointer<JPEG.Arithmetic.Context>) in
        let ac: UnsafeMutablePointer<JPEG.Arithmetic.Context> = bins.baseAddress!
        JPEG.zigzag.withUnsafeBufferPointer { (order: UnsafeBufferPointer<Int>) in
        let zigzag: UnsafePointer<Int> = order.baseAddress!
        let natural: UnsafePointer<Int16> = natural.baseAddress!
        // The coder's interval, as this loop's own for as long as it runs:
        // see `JPEG.Arithmetic.Encoder.Registers`.
        var coding: JPEG.Arithmetic.Encoder.Registers = coder.registers
        @inline(__always)
        func level(_ k: Int) -> (magnitude: Int, negative: Bool) {
            let value: Int = .init(natural[zigzag[k]])
            return (Int(value.magnitude) &>> shift, value < 0)
        }

        // Which positions of the zigzag hold something this scan codes, a
        // bit each. The last of them and the length of each run of zeros
        // were found by reading the block a coefficient at a time, back
        // from the end and then forward again: some hundred reads of a
        // block with a dozen coefficients in it. With the kernel that
        // marks what is not zero, only those are visited.
        var present: UInt64 = 0
        if let marks: JPEG.Kernel.NonzeroMask = JPEG.Kernel.nonzeroMask {
            var stored: UInt64 = marks(natural)
            JPEG.unzigzag.withUnsafeBufferPointer { (unzigzag: UnsafeBufferPointer<UInt8>) in
                while stored != 0 {
                    let place: Int = stored.trailingZeroBitCount
                    stored &= stored &- 1
                    if Int(natural[place].magnitude) &>> shift != 0 {
                        present |= 1 &<< UInt64(unzigzag[place])
                    }
                }
            }
        } else {
            for z: Int in 0 ..< 64 where level(z).magnitude != 0 {
                present |= 1 &<< UInt64(truncatingIfNeeded: z)
            }
        }

        let start: Int = Swift.max(first, 1)
        // The positions of the band, `start` through `end`, and the last of
        // them that holds anything: one below `start` where none does.
        let band: UInt64 = (~0 &>> UInt64(truncatingIfNeeded: 63 &- end))
            & (~0 &<< UInt64(truncatingIfNeeded: start))
        let last: Int = 63 &- (present & band | 1 &<< UInt64(truncatingIfNeeded: start &- 1))
            .leadingZeroBitCount

        var k: Int = start
        while k <= last {
            var index: Int = 3 * (k - 1)
            coding.encode(&ac[index], 0, into: &coder)

            while present & (1 &<< UInt64(truncatingIfNeeded: k)) == 0 {
                coding.encode(&ac[index + 1], 0, into: &coder)
                index += 3
                k += 1
            }
            coding.encode(&ac[index + 1], 1, into: &coder)

            let coded: (magnitude: Int, negative: Bool) = level(k)
            var value: Int = coded.magnitude
            coding.encode(&statistics.fixed, coded.negative ? 1 : 0, into: &coder)
            index += 2

            var magnitude: Int = 0
            value -= 1
            if value != 0 {
                coding.encode(&ac[index], 1, into: &coder)
                magnitude = 1
                var remaining: Int = value
                remaining >>= 1
                if remaining != 0 {
                    coding.encode(&ac[index], 1, into: &coder)
                    magnitude <<= 1
                    index = k <= acConditioning.kx ? 189 : 217
                    while true {
                        remaining >>= 1
                        guard remaining != 0 else {
                            break
                        }
                        coding.encode(&ac[index], 1, into: &coder)
                        magnitude <<= 1
                        index += 1
                    }
                }
            }
            coding.encode(&ac[index], 0, into: &coder)

            index += 14
            var bit: Int = magnitude
            while true {
                bit >>= 1
                guard bit != 0 else {
                    break
                }
                coding.encode(&ac[index], bit & value != 0 ? 1 : 0, into: &coder)
            }
            k += 1
        }

        if k <= end {
            coding.encode(&ac[3 * (k - 1)], 1, into: &coder)
        }
        coder.registers = coding
        }
        }
        }
    }

    /// Encodes one more bit of each coefficient of a band, T.81 G.1.3.3:
    /// what `decode(arithmeticRefining:…)` reads.
    private func encode(
        arithmeticRefining block: (x: Int, y: Int),
        plane: Int,
        component: JPEG.ScanComponent,
        band: Range<Int>,
        approximation: Int,
        coder: inout JPEG.Arithmetic.Encoder,
        statistics: inout JPEG.Arithmetic.Statistics
    ) {
        var ac: [JPEG.Arithmetic.Context] = statistics.take(ac: component.ac)
        defer {
            statistics.give(ac: component.ac, &ac)
        }

        self.planes[plane].withBlock(x: block.x, y: block.y) {
            (natural: UnsafeBufferPointer<Int16>) in
        // The bins and the zigzag order through pointers, as the decoder
        // has them and for its reason: a decision is otherwise a check of
        // an index into each.
        ac.withUnsafeMutableBufferPointer {
            (bins: inout UnsafeMutableBufferPointer<JPEG.Arithmetic.Context>) in
        let ac: UnsafeMutablePointer<JPEG.Arithmetic.Context> = bins.baseAddress!
        JPEG.zigzag.withUnsafeBufferPointer { (order: UnsafeBufferPointer<Int>) in
        let zigzag: UnsafePointer<Int> = order.baseAddress!
        let natural: UnsafePointer<Int16> = natural.baseAddress!
        /// The magnitude of a coefficient down to the bit this scan sends.
        var coding: JPEG.Arithmetic.Encoder.Registers = coder.registers
        @inline(__always)
        func level(_ k: Int) -> (magnitude: Int, negative: Bool) {
            let value: Int = .init(natural[zigzag[k]])
            return (Int(value.magnitude) &>> approximation, value < 0)
        }

        // The last coefficient of the band that has anything by the end of
        // this scan, and the last that had anything before it.
        let start: Int = band.lowerBound
        var last: Int = band.upperBound - 1
        while last >= start, level(last).magnitude == 0 {
            last -= 1
        }
        var settled: Int = last
        while settled >= start, level(settled).magnitude >> 1 == 0 {
            settled -= 1
        }

        var k: Int = start
        while k <= last {
            var index: Int = 3 * (k - 1)
            if k > settled {
                coding.encode(&ac[index], 0, into: &coder)
            }
            while true {
                let coded: (magnitude: Int, negative: Bool) = level(k)
                if coded.magnitude != 0 {
                    if coded.magnitude >> 1 != 0 {
                        coding.encode(&ac[index + 2], coded.magnitude & 1, into: &coder)
                    } else {
                        coding.encode(&ac[index + 1], 1, into: &coder)
                        coding.encode(&statistics.fixed, coded.negative ? 1 : 0, into: &coder)
                    }
                    break
                }
                coding.encode(&ac[index + 1], 0, into: &coder)
                index += 3
                k += 1
            }
            k += 1
        }

        if k <= band.upperBound - 1 {
            coding.encode(&ac[3 * (k - 1)], 1, into: &coder)
        }
        coder.registers = coding
        }
        }
        }
    }
}
