extension JPEG.BandDecoder {
    /// The coefficients of a progressive image, gathered from its scans.
    ///
    /// A progressive file cannot be decoded a row of MCUs at a time: every
    /// scan adds to every block, so the blocks have to be kept until the
    /// last scan has been read. This is where they are kept. What follows
    /// the last scan is the same as for a baseline file — a block is
    /// transformed into a band and the band written out — and
    /// ``JPEG/BandDecoder`` does it from here as it does it from the
    /// entropy decoder.
    struct Stored {
        /// Every block of every plane, 64 levels each in the order the
        /// transform reads them: the blocks of a plane row by row, at the
        /// plane's width in whole MCUs, and the planes one after another.
        var levels: [Int16]
        /// For each block, which of its AC levels are not zero, by position
        /// in the zigzag order.
        ///
        /// A refinement scan visits every level of its band in every block
        /// and does something only at those already set, which in most
        /// blocks is a handful of them or none. With this it visits those
        /// and no others.
        var masks: [UInt64]
    }

    /// One plane's place in ``Stored``.
    struct Extent {
        /// The index of its first block.
        let first: Int
        /// How many blocks a row of it holds.
        let pitch: Int
        /// How many blocks of it one MCU holds, across and down.
        let sampling: (x: Int, y: Int)
        /// The blocks a scan of this plane alone covers, which may be fewer
        /// than the plane holds: see `Layout.blocks(plane:scan:)`.
        let alone: (x: Int, y: Int)
    }

    /// Reads every scan of a progressive file.
    ///
    /// The scans `Spectral.decompress` would read, decoded by the
    /// procedures in `Progressive.swift` — which are the definition this is
    /// held to — from the bytes where they lie and through tables behind
    /// pointers.
    ///
    /// Nothing is reported from here. A file this cannot follow to its end
    /// of image, for whatever reason — a segment between scans other than
    /// a table or a restart interval, a scan naming a table that is not
    /// defined, a code that matches nothing, data that runs out — is `nil`,
    /// and the tiers then read it and say what is wrong with it, or decode
    /// what they can of it, in their own way.
    ///
    /// -   Parameters:
    ///     -   bytes: The file.
    ///     -   layout: The image its frame header describes.
    ///     -   extents: Where each plane's blocks go.
    ///     -   count: How many blocks there are in all.
    ///     -   data: The body of the first scan's header.
    ///     -   start: Where that scan's entropy coded data begins.
    ///     -   huffman: The tables defined before it.
    ///     -   restartInterval: The restart interval in force before it.
    static func gather(
        _ bytes: UnsafeBufferPointer<UInt8>,
        layout: JPEG.Layout<JPEG.Common>,
        extents: [Extent],
        count: Int,
        scan data: [UInt8],
        start: Int,
        huffman: JPEG.Tables,
        restartInterval: Int
    ) -> Stored? {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        var huffman: JPEG.Tables = huffman
        var restartInterval: Int = restartInterval
        var data: [UInt8] = data
        var start: Int = start

        var stored: Stored = .init(
            levels: .init(repeating: 0, count: 64 * count),
            masks: .init(repeating: 0, count: count)
        )
        let flat: Int = JPEG.Table.Huffman.flatCount
        var tables: [Int32] = .init(repeating: 0, count: flat * extents.count)

        while true {
            guard
            let scan: JPEG.Header.Scan = try? .parse(data, process: layout.process),
            let planes: [Int] = try? layout.validate(scan: scan),
            let end: Int = Self.terminator(of: bytes, from: start)
            else {
                return nil
            }
            // A point transform past thirteen bits leaves a sixteen-bit
            // level nothing to hold, and what the tiers make of one is
            // theirs to say.
            guard scan.approximation <= 13 else {
                return nil
            }

            let kind: JPEG.Header.Scan.Kind = scan.kind(process: layout.process)
            let refining: Bool
            let dc: Bool
            switch kind {
            case .dc(refining: let r):  (dc, refining) = (true, r)
            case .ac(refining: let r):  (dc, refining) = (false, r)
            case .sequential:           return nil
            }

            // The shapes of scan this follows: every component together, in
            // the order of the frame, or one alone.
            let interleaved: Bool = planes.count > 1
            if interleaved {
                guard planes == .init(0 ..< extents.count) else {
                    return nil
                }
            }

            // The one table each component of this scan reads, if it reads
            // any.
            if !(dc && refining) {
                for (index, component): (Int, JPEG.ScanComponent) in scan.components.enumerated() {
                    guard let table: JPEG.Table.Huffman = dc
                        ? huffman.dc[component.dc]
                        : huffman.ac[component.ac]
                    else {
                        return nil
                    }
                    tables.withUnsafeMutableBufferPointer {
                        table.flatten(into: $0.baseAddress! + flat * index)
                    }
                }
            }

            let units: (x: Int, y: Int) = interleaved ? layout.mcus : extents[planes[0]].alone
            let ecs: UnsafeBufferPointer<UInt8> = .init(
                start: bytes.baseAddress! + start, count: end - start
            )
            guard let intervals: [Range<Int>] = try? Spectral.intervals(
                of: ecs, restartInterval: restartInterval
            ) else {
                return nil
            }

            let whole: Bool = stored.levels.withUnsafeMutableBufferPointer { levels in
            stored.masks.withUnsafeMutableBufferPointer { masks in
            tables.withUnsafeBufferPointer { tables in
            JPEG.zigzag.withUnsafeBufferPointer { zigzag in
                let levels: UnsafeMutablePointer<Int16> = levels.baseAddress!
                let masks: UnsafeMutablePointer<UInt64> = masks.baseAddress!
                let tables: UnsafePointer<Int32> = tables.baseAddress!
                let zigzag: UnsafePointer<Int> = zigzag.baseAddress!
                let total: Int = units.x * units.y
                var decoded: Int = 0

                for interval: Range<Int> in intervals {
                    var reader: JPEG.Bitstream.Direct = .init(.init(rebasing: ecs[interval]))
                    let last: Int = restartInterval > 0
                        ? Swift.min(total, decoded + restartInterval)
                        : total
                    let ok: Bool
                    if dc {
                        ok = Self.decode(
                            dc: decoded ..< last, refining: refining, interleaved: interleaved,
                            extents: extents, plane: planes[0], across: units.x,
                            approximation: scan.approximation,
                            tables: tables, flat: flat, levels: levels, from: &reader
                        )
                    } else {
                        let extent: Extent = extents[planes[0]]
                        ok = refining
                            ? Self.decode(
                                acRefining: decoded ..< last, extent: extent, across: units.x,
                                band: scan.band, approximation: scan.approximation,
                                table: tables, zigzag: zigzag,
                                levels: levels, masks: masks, from: &reader
                            )
                            : Self.decode(
                                acFirst: decoded ..< last, extent: extent, across: units.x,
                                band: scan.band, approximation: scan.approximation,
                                table: tables, zigzag: zigzag,
                                levels: levels, masks: masks, from: &reader
                            )
                    }
                    guard ok else {
                        return false
                    }
                    decoded = last
                }
                // Fewer intervals than the scan has units to fill them is a
                // truncated scan.
                return decoded == total
            }
            }
            }
            }
            guard whole else {
                return nil
            }

            // What lies between this scan and the next, or the end.
            var i: Int = end
            segments:
            while true {
                guard i + 1 < bytes.count, bytes[i] == 0xFF else {
                    return nil
                }
                let marker: UInt8 = bytes[i + 1]
                if marker == 0xD9 {
                    return stored
                }
                guard marker == 0xC4 || marker == 0xDD || marker == 0xDA, i + 3 < bytes.count else {
                    return nil
                }
                let length: Int = .init(bytes[i + 2]) << 8 | .init(bytes[i + 3])
                guard length >= 2, i + 2 + length <= bytes.count else {
                    return nil
                }
                let body: [UInt8] = .init(
                    UnsafeBufferPointer(rebasing: bytes[i + 4 ..< i + 2 + length])
                )
                i += 2 + length

                switch marker {
                case 0xC4:
                    guard let parsed: [JPEG.Table.Huffman] = try? JPEG.Table.Huffman.parse(body)
                    else {
                        return nil
                    }
                    for table: JPEG.Table.Huffman in parsed {
                        huffman.push(table)
                    }
                case 0xDD:
                    guard let parsed: JPEG.Header.RestartInterval = try? .parse(body) else {
                        return nil
                    }
                    restartInterval = parsed.interval
                default:
                    data = body
                    start = i
                    break segments
                }
            }
        }
    }
}

extension JPEG.BandDecoder {
    /// Reads one AC scan of a progressive file into the levels of the plane
    /// it is a scan of, or says it could not.
    ///
    /// For the scan loop of `Spectral`, which is what reads a progressive
    /// file `gather` does not: one of twelve-bit samples, or of a shape or
    /// with segments `gather` has no use for. The AC scans are nearly all of
    /// such a file, each of one component, and the loops that read them for
    /// `gather` read them here.
    ///
    /// Those loops keep, for each block, which of its coefficients are not
    /// zero, and `gather` has that from the scans before. Here it is found
    /// from the levels, for a scan that refines, and that is the band's
    /// worth of comparisons a block.
    ///
    /// False is for a scan these loops will not vouch for, and says nothing
    /// of what was written before it was known: the caller puts the levels
    /// back as they were and reads the scan the long way, which is what
    /// says how it fails.
    ///
    /// - Parameters:
    ///   - ecs: The scan's entropy coded data, restart markers and all.
    ///   - units: How many blocks the scan codes, across and down.
    ///   - pitch: How many blocks the plane holds across.
    ///   - levels: The plane's coefficients, block after block.
    static func decode(
        ac ecs: UnsafeBufferPointer<UInt8>,
        refining: Bool,
        band: Range<Int>,
        approximation: Int,
        table: JPEG.Table.Huffman,
        units: (x: Int, y: Int),
        pitch: Int,
        restartInterval: Int,
        levels: UnsafeMutableBufferPointer<Int16>
    ) -> Bool {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        let count: Int = levels.count / 64
        guard
        approximation <= 13,
        band.lowerBound >= 1, band.upperBound <= 64, !band.isEmpty,
        units.x > 0, units.y > 0, units.x <= pitch,
        (units.y - 1) * pitch + units.x <= count,
        let base: UnsafeMutablePointer<Int16> = levels.baseAddress,
        let intervals: [Range<Int>] = try? Spectral.intervals(
            of: ecs, restartInterval: restartInterval
        )
        else {
            return false
        }

        var flat: [Int32] = .init(repeating: 0, count: JPEG.Table.Huffman.flatCount)
        flat.withUnsafeMutableBufferPointer {
            table.flatten(into: $0.baseAddress!)
        }
        var masks: [UInt64] = .init(repeating: 0, count: count)
        let extent: Extent = .init(first: 0, pitch: pitch, sampling: (1, 1), alone: units)
        let total: Int = units.x * units.y

        return masks.withUnsafeMutableBufferPointer { masks in
        flat.withUnsafeBufferPointer { flat in
        JPEG.zigzag.withUnsafeBufferPointer { zigzag in
            let masks: UnsafeMutablePointer<UInt64> = masks.baseAddress!
            let zigzag: UnsafePointer<Int> = zigzag.baseAddress!

            if refining {
                for block: Int in 0 ..< count {
                    let held: UnsafeMutablePointer<Int16> = base + 64 * block
                    var mask: UInt64 = 0
                    for k: Int in band {
                        mask |= (held[zigzag[k]] != 0 ? 1 : 0) &<< UInt64(k)
                    }
                    masks[block] = mask
                }
            }

            var decoded: Int = 0
            for interval: Range<Int> in intervals {
                var reader: JPEG.Bitstream.Direct = .init(.init(rebasing: ecs[interval]))
                let last: Int = restartInterval > 0
                    ? Swift.min(total, decoded + restartInterval)
                    : total
                let ok: Bool = refining
                    ? Self.decode(
                        acRefining: decoded ..< last, extent: extent, across: units.x,
                        band: band, approximation: approximation,
                        table: flat.baseAddress!, zigzag: zigzag,
                        levels: base, masks: masks, from: &reader
                    )
                    : Self.decode(
                        acFirst: decoded ..< last, extent: extent, across: units.x,
                        band: band, approximation: approximation,
                        table: flat.baseAddress!, zigzag: zigzag,
                        levels: base, masks: masks, from: &reader
                    )
                guard ok else {
                    return false
                }
                decoded = last
            }
            return decoded == total
        }
        }
        }
    }
}

extension JPEG.BandDecoder {
    /// One bit, the next.
    @inline(__always)
    private static func bit(_ reader: inout JPEG.Bitstream.Direct) -> Bool {
        if reader.count < 1 {
            reader.refill()
        }
        let set: Bool = reader.bits >> 63 != 0
        reader.skip(1)
        return set
    }

    /// Decodes the units of one restart interval of a DC scan, first pass
    /// or refinement.
    ///
    /// `Spectral.decode(dcFirst:…)` and `Spectral.decode(dcRefining:…)`.
    ///
    /// -   Returns: False if a code matched nothing.
    private static func decode(
        dc units: Range<Int>,
        refining: Bool,
        interleaved: Bool,
        extents: [Extent],
        plane: Int,
        across: Int,
        approximation: Int,
        tables: UnsafePointer<Int32>,
        flat: Int,
        levels: UnsafeMutablePointer<Int16>,
        from reader: inout JPEG.Bitstream.Direct
    ) -> Bool {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        var predictors: (Int32, Int32, Int32) = (0, 0, 0)
        let one: Int16 = .init(truncatingIfNeeded: 1 << approximation)

        @inline(__always)
        func block(
            _ level: UnsafeMutablePointer<Int16>,
            _ table: UnsafePointer<Int32>,
            _ predictor: inout Int32,
            _ reader: inout JPEG.Bitstream.Direct
        ) -> Bool {
            if refining {
                if Self.bit(&reader) {
                    level.pointee |= one
                }
                return true
            }
            if reader.count < 32 {
                reader.refill()
            }
            let code: Int = Spectral.symbol(table, reader.bits)
            guard code >= 0 else {
                return false
            }
            let category: Int = code &>> 8
            guard category <= 16 else {
                return false
            }
            if category > 0 {
                predictor &+= .init(
                    truncatingIfNeeded: Spectral.amplitude(
                        reader.bits, at: code & 0xFF, category: category
                    )
                )
            }
            reader.skip(code & 0xFF &+ category)
            level.pointee = .init(truncatingIfNeeded: predictor << Int32(approximation))
            return true
        }

        for unit: Int in units {
            let x: Int = unit % across
            let y: Int = unit / across
            guard interleaved else {
                let extent: Extent = extents[plane]
                guard block(
                    levels + 64 * (extent.first + y * extent.pitch + x),
                    tables, &predictors.0, &reader
                ) else {
                    return false
                }
                continue
            }
            for index: Int in 0 ..< extents.count {
                let extent: Extent = extents[index]
                for v: Int in 0 ..< extent.sampling.y {
                    for h: Int in 0 ..< extent.sampling.x {
                        let at: Int = extent.first
                            + (y * extent.sampling.y + v) * extent.pitch
                            + x * extent.sampling.x + h
                        let ok: Bool
                        switch index {
                        case 0:
                            ok = block(levels + 64 * at, tables, &predictors.0, &reader)
                        case 1:
                            ok = block(levels + 64 * at, tables + flat, &predictors.1, &reader)
                        default:
                            ok = block(levels + 64 * at, tables + 2 * flat, &predictors.2, &reader)
                        }
                        guard ok else {
                            return false
                        }
                    }
                }
            }
        }
        return true
    }

    /// Decodes the blocks of one restart interval of an AC scan, first
    /// pass.
    ///
    /// `Spectral.decode(acFirst:…)`, with the run of blocks an end-of-band
    /// code declares empty skipped as a run and not a block at a time.
    ///
    /// -   Returns: False if a code matched nothing or a run of zeros left
    ///     the band.
    private static func decode(
        acFirst units: Range<Int>,
        extent: Extent,
        across: Int,
        band: Range<Int>,
        approximation: Int,
        table: UnsafePointer<Int32>,
        zigzag: UnsafePointer<Int>,
        levels: UnsafeMutablePointer<Int16>,
        masks: UnsafeMutablePointer<UInt64>,
        from reader: inout JPEG.Bitstream.Direct
    ) -> Bool {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        var unit: Int = units.lowerBound
        while unit < units.upperBound {
            let at: Int = extent.first + (unit / across) * extent.pitch + unit % across
            let block: UnsafeMutablePointer<Int16> = levels + 64 * at
            var mask: UInt64 = masks[at]
            unit += 1

            var k: Int = band.lowerBound
            while k < band.upperBound {
                if reader.count < 32 {
                    reader.refill()
                }
                let code: Int = Spectral.symbol(table, reader.bits)
                guard code >= 0 else {
                    return false
                }
                let length: Int = code & 0xFF
                let run: Int = code &>> 12
                let size: Int = (code &>> 8) & 0x0F

                guard size > 0 else {
                    guard run == 15 else {
                        // This block is done, and so are the blocks the
                        // code counts after it, which nothing is read for.
                        var further: Int = (1 &<< run) &- 1
                        if run > 0 {
                            further &+= .init(
                                truncatingIfNeeded:
                                    (reader.bits &<< UInt64(length)) &>> UInt64(64 &- run)
                            )
                        }
                        reader.skip(length &+ run)
                        unit = Swift.min(units.upperBound, unit &+ further)
                        break
                    }
                    reader.skip(length)
                    k += 16
                    continue
                }

                k += run
                guard k < band.upperBound else {
                    return false
                }
                let value: Int16 = .init(
                    truncatingIfNeeded:
                        Spectral.amplitude(reader.bits, at: length, category: size)
                        << approximation
                )
                block[zigzag[k]] = value
                // A level shifted out of sixteen bits is a zero again.
                let place: UInt64 = 1 &<< UInt64(k)
                mask = value != 0 ? mask | place : mask & ~place
                reader.skip(length &+ size)
                k += 1
            }
            masks[at] = mask
        }
        return true
    }

    /// Decodes the blocks of one restart interval of an AC scan that
    /// refines.
    ///
    /// `Spectral.decode(acRefining:…)`. That procedure walks every position
    /// of the band asking whether the level there is zero; this asks the
    /// block's mask, which answers for all of them at once, and so visits
    /// only the levels a correction bit is owed for and the one a code
    /// places.
    ///
    /// -   Returns: False if a code matched nothing.
    private static func decode(
        acRefining units: Range<Int>,
        extent: Extent,
        across: Int,
        band: Range<Int>,
        approximation: Int,
        table: UnsafePointer<Int32>,
        zigzag: UnsafePointer<Int>,
        levels: UnsafeMutablePointer<Int16>,
        masks: UnsafeMutablePointer<UInt64>,
        from reader: inout JPEG.Bitstream.Direct
    ) -> Bool {
        typealias Spectral = JPEG.Data.Spectral<JPEG.Common>

        let positive: Int16 = .init(truncatingIfNeeded: 1 << approximation)
        let negative: Int16 = 0 &- positive
        // The positions of the band, as bits.
        let within: UInt64 = (band.upperBound == 64 ? 0 : 1 &<< UInt64(band.upperBound))
            &- (1 &<< UInt64(band.lowerBound))

        /// Reads a correction bit for each level `owed` has a bit for, in
        /// order.
        @inline(__always)
        func correct(
            _ owed: UInt64,
            _ block: UnsafeMutablePointer<Int16>,
            _ reader: inout JPEG.Bitstream.Direct
        ) {
            var owed: UInt64 = owed
            while owed != 0 {
                let z: Int = zigzag[owed.trailingZeroBitCount]
                owed &= owed &- 1
                let level: Int16 = block[z]
                if Self.bit(&reader), level & positive == 0 {
                    block[z] = level &+ (level >= 0 ? positive : negative)
                }
            }
        }

        var eobrun: Int = 0
        for unit: Int in units {
            let at: Int = extent.first + (unit / across) * extent.pitch + unit % across
            let block: UnsafeMutablePointer<Int16> = levels + 64 * at
            var mask: UInt64 = masks[at]

            // The positions of the band not yet passed.
            var ahead: UInt64 = within

            if eobrun == 0 {
                while ahead != 0 {
                    if reader.count < 32 {
                        reader.refill()
                    }
                    let code: Int = Spectral.symbol(table, reader.bits)
                    guard code >= 0 else {
                        return false
                    }
                    reader.skip(code & 0xFF)
                    var run: Int = code &>> 12
                    var value: Int16 = 0

                    if (code &>> 8) & 0x0F != 0 {
                        value = reader.bits >> 63 != 0 ? positive : negative
                        reader.skip(1)
                    } else if run != 15 {
                        eobrun = 1 &<< run
                        if run > 0 {
                            eobrun &+= .init(
                                truncatingIfNeeded: reader.bits &>> UInt64(64 &- run)
                            )
                            reader.skip(run)
                        }
                        break
                    }

                    // The level this code is about: the one after `run`
                    // that are zero, however many that are not lie among
                    // them. If the band ends first, there is none.
                    var zeros: UInt64 = ahead & ~mask
                    while run > 0, zeros != 0 {
                        zeros &= zeros &- 1
                        run -= 1
                    }
                    guard zeros != 0 else {
                        correct(ahead & mask, block, &reader)
                        ahead = 0
                        break
                    }
                    let k: Int = zeros.trailingZeroBitCount
                    let place: UInt64 = 1 &<< UInt64(k)
                    correct(ahead & mask & (place &- 1), block, &reader)
                    if value != 0 {
                        block[zigzag[k]] = value
                        mask |= place
                    }
                    ahead &= ~(place | (place &- 1))
                }
            }

            if eobrun > 0 {
                // Within a run of finished blocks nothing new appears, and
                // the levels already there still take a bit each.
                correct(ahead & mask, block, &reader)
                eobrun -= 1
            }
            masks[at] = mask
        }
        return true
    }
}
