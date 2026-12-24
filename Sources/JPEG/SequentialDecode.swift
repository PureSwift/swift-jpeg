extension JPEG.Bitstream {
    /// A bit reader over entropy coded data where it lies, with its state in
    /// locals.
    ///
    /// ``JPEG/Bitstream`` is handed one restart interval, copies it with the
    /// stuffing taken out, and is then read through a pointer to itself. For
    /// the scan every baseline image consists of, that is two copies of the
    /// data and a load and a store of the position for every symbol. This
    /// reads the caller's bytes, takes the stuffing out as it goes, and is
    /// meant to live in a local variable of the loop that uses it.
    ///
    /// It yields exactly the bits a ``JPEG/Bitstream`` over the same interval
    /// would, including what that type does with a byte that follows `0xFF`
    /// and is not zero — both are kept — and including zeros without end
    /// once the data runs out.
    struct Direct {
        /// Whether a sequential scan is decoded through this reader.
        ///
        /// True, always, outside the tests. They turn it off to run the
        /// general loop on a sequential scan, which is how the two are
        /// compared.
        nonisolated(unsafe) static var isEnabled: Bool = true

        /// The next byte not yet taken. The interval must not be empty of
        /// storage: an array with no elements has no address to start from.
        var next: UnsafePointer<UInt8>
        /// One past the last byte of the interval.
        let end: UnsafePointer<UInt8>
        /// Unread bits, the next one at the top. Bits below the top
        /// ``count`` are either zero or a copy of what the next refill will
        /// put there, so a refill can OR without clearing first.
        var bits: UInt64
        /// How many bits at the top of ``bits`` are valid.
        var count: Int

        init(_ interval: UnsafeBufferPointer<UInt8>) {
            let base: UnsafePointer<UInt8> = interval.baseAddress.unsafelyUnwrapped
            self.next = base
            self.end = base + interval.count
            self.bits = 0
            self.count = 0
        }

        /// Makes at least 32 bits valid, which is the most one code and its
        /// amplitude can take. Call it when fewer are.
        @inline(__always)
        mutating func refill() {
            // Both tests are marked as the way things nearly always go. What
            // follows them is a call, and without the mark the compiler
            // weighs a loop's rare call as it does the loop: on aarch64 it
            // then kept the bits, which every symbol waits on, in memory
            // through the loop so as to have them there for the call.
            if _fastPath(self.next + 8 <= self.end) {
                let raw: UInt64 = UnsafeRawPointer(self.next).loadUnaligned(as: UInt64.self)
                // No 0xFF among the eight: the test `Bitstream.init` uses.
                if _fastPath(
                    (~raw &- 0x0101_0101_0101_0101) & raw & 0x8080_8080_8080_8080 == 0
                ) {
                    // All eight go in below the valid bits. Only the whole
                    // bytes that fit are counted; the part of a byte that
                    // hangs below them is the same bits the next refill
                    // will write over it.
                    self.bits |= UInt64(bigEndian: raw) &>> UInt64(truncatingIfNeeded: self.count)
                    let taken: Int = (64 &- self.count) &>> 3
                    self.next += taken
                    self.count &+= taken &<< 3
                    return
                }
            }
            // By value and back. Handed to a function by address, a reader
            // lives in memory from then on, and the loop that decodes with
            // it reads and writes it there for every symbol: the bits and
            // their count are the one chain of work a symbol cannot do out
            // of order, and a store and a load in it is most of the chain.
            (self.next, self.bits, self.count) = Self.refillSlowly(
                self.next, self.end, self.bits, self.count
            )
        }

        /// A byte at a time, for the end of the data and around a `0xFF`.
        @inline(never)
        private static func refillSlowly(
            _ next: UnsafePointer<UInt8>,
            _ end: UnsafePointer<UInt8>,
            _ bits: UInt64,
            _ count: Int
        ) -> (UnsafePointer<UInt8>, UInt64, Int) {
            var (next, bits, count): (UnsafePointer<UInt8>, UInt64, Int) = (next, bits, count)
            while count <= 48 {
                guard next < end else {
                    // Zeros from here on, as many as are asked for.
                    count = 64
                    break
                }
                let byte: UInt8 = next.pointee
                next += 1
                bits |= UInt64(byte) &<< UInt64(56 &- count)
                count &+= 8

                if byte == 0xFF, next < end {
                    // A zero after 0xFF is stuffing and is dropped. Anything
                    // else is kept, and not looked at again.
                    let following: UInt8 = next.pointee
                    next += 1
                    if following != 0x00 {
                        bits |= UInt64(following) &<< UInt64(56 &- count)
                        count &+= 8
                    }
                }
            }
            return (next, bits, count)
        }

        /// Drops `count` bits, which must be valid and fewer than 64.
        @inline(__always)
        mutating func skip(_ count: Int) {
            self.bits = self.bits &<< UInt64(truncatingIfNeeded: count)
            self.count &-= count
        }
    }
}

extension JPEG {
    /// One component of a sequential scan, as its decoder wants it.
    ///
    /// Not nested in the image type, which is generic: a type nested there
    /// is generic too, and an array of them is then read through unspecialized
    /// code — several hundred instructions to fetch one element, which this
    /// was doing for every block.
    struct SequentialComponent {
        let plane: Int
        let sampling: JPEG.Component.Sampling
        let dc: JPEG.Table.Huffman
        let ac: JPEG.Table.Huffman
    }
}

extension JPEG.Data.Spectral {

    /// Where the restart intervals of entropy coded data begin and end.
    ///
    /// The boundaries ``JPEG/Bitstream/intervals(of:restartInterval:)``
    /// finds, as ranges into the data and not as copies of it.
    static func intervals(
        of data: UnsafeBufferPointer<UInt8>,
        restartInterval: Int
    ) throws(JPEG.Failure) -> [Range<Int>] {
        guard restartInterval > 0 else {
            return [0 ..< data.count]
        }

        var intervals: [Range<Int>] = []
        var start: Int = 0
        var phase: Int = 0
        var i: Int = 0

        while i + 1 < data.count {
            guard data[i] == 0xFF, case 0xD0 ... 0xD7 = data[i + 1] else {
                i += 1
                continue
            }

            let found: Int = .init(data[i + 1] - 0xD0)
            guard found == phase else {
                throw .decoding(.invalidRestartPhase(found, expected: phase))
            }

            intervals.append(start ..< i)
            phase = (phase + 1) & 7
            i += 2
            start = i
        }

        intervals.append(start ..< data.count)
        return intervals
    }

    /// Decodes a Huffman symbol from the top of the reader's bits.
    ///
    /// ``JPEG/Table/Huffman/symbol(in:)`` over a flattened table.
    ///
    /// -   Returns: The code's length in the low eight bits and the symbol
    ///     above them, which is how the table holds a short code; or -1 if
    ///     no code matches.
    @inline(__always)
    static func symbol(_ table: UnsafePointer<Int32>, _ bits: UInt64) -> Int {
        let entry: Int = .init(table[.init(truncatingIfNeeded: bits &>> 56)])
        if _fastPath(entry & 0xFF != 0) {
            return entry
        }
        return Self.longSymbol(table, bits)
    }

    /// The codes longer than eight bits. Rare, and kept out of line so the
    /// common path stays small.
    @inline(never)
    private static func longSymbol(_ table: UnsafePointer<Int32>, _ bits: UInt64) -> Int {
        // From one, not nine, because a table may leave short codes
        // unassigned and the general decoder searches from one.
        var length: Int = 1
        while true {
            let code: Int = .init(truncatingIfNeeded: bits &>> UInt64(64 &- length))
            if code <= .init(table[256 + length]) {
                break
            }
            length += 1
        }
        // Length 17 is the sentinel every code compares under.
        guard length <= 16 else {
            return -1
        }
        let code: Int = .init(truncatingIfNeeded: bits &>> UInt64(64 &- length))
        let index: Int = code + .init(table[274 + length])
        guard index >= 0, index < .init(table[292]) else {
            return -1
        }
        return .init(table[293 + index]) &<< 8 | length
    }

    /// The value of a `category`-bit amplitude that starts `offset` bits
    /// below the top of `bits`, for a category from 1 through 16, without a
    /// branch on its sign.
    ///
    /// A coefficient's sign is as good as random, so a branch on it is
    /// guessed wrong about half the time. The leading bit is turned into a
    /// mask instead.
    @inline(__always)
    static func amplitude(_ bits: UInt64, at offset: Int, category: Int) -> Int {
        let raw: Int = .init(
            truncatingIfNeeded: (bits &<< UInt64(truncatingIfNeeded: offset))
                &>> UInt64(truncatingIfNeeded: 64 &- category)
        )
        let negative: Int = (raw &>> (category &- 1)) &- 1
        return raw &+ (negative & (1 &- (1 &<< category)))
    }

    /// How many entries ``shorten(ac:into:)`` makes: one for every ten bits
    /// a scan could show next.
    static var shortCount: Int { 1024 }

    /// For each ten bits that could come next in a scan, the coefficient
    /// they code, if they code one whole.
    ///
    /// An AC coefficient is a code, which says how many zeros precede it
    /// and how many bits its amplitude takes, and then those bits. Nearly
    /// always the two together are ten bits or fewer: the common codes are
    /// two to six bits and the common amplitudes one to three. For those
    /// the next ten bits settle everything, so everything is worked out
    /// here once: an entry holds the coefficient in its high half, the run
    /// of zeros above its low byte, and in that byte how many bits the
    /// code and amplitude took. It is zero for ten bits that are something
    /// else — a longer code, an end of block, a run of sixteen zeros, or
    /// nothing valid — which the long way round still decodes.
    ///
    /// Each entry is made by that long way, from the same table, so the
    /// two cannot disagree. A code no longer than ten bits is recognised
    /// from those bits whatever follows them, which is what makes it sound
    /// to ask with zeros following.
    static func shorten(
        ac table: UnsafePointer<Int32>,
        into short: UnsafeMutablePointer<Int32>
    ) {
        for prefix: Int in 0 ..< Self.shortCount {
            short[prefix] = 0
            let bits: UInt64 = .init(prefix) &<< 54
            let code: Int = Self.symbol(table, bits)
            guard code >= 0 else {
                continue
            }
            let length: Int = code & 0xFF
            let run: Int = code &>> 12
            let size: Int = (code &>> 8) & 0x0F
            guard size > 0, run <= 15, length + size <= 10 else {
                continue
            }
            let value: Int = Self.amplitude(bits, at: length, category: size)
            short[prefix] = .init(truncatingIfNeeded: value &<< 16 | run &<< 8 | (length + size))
        }
    }

    /// Decodes one block of a sequential scan into 64 zeroed coefficients.
    ///
    /// The symbols, the coefficients and the errors of the block decoder in
    /// `Decode.swift`, which is the definition this is held to.
    ///
    /// -   Parameter short: The table ``shorten(ac:into:)`` makes of `ac`,
    ///     if the caller has one. It changes how fast a block decodes and
    ///     nothing else.
    ///
    /// -   Returns: The zigzag position of the last coefficient the block
    ///     codes, which is zero when it codes nothing but its DC term. An
    ///     amplitude is never zero, so every position counted holds a
    ///     nonzero coefficient.
    @inline(never)
    @discardableResult
    static func decode(
        block coefficients: UnsafeMutablePointer<Int16>,
        dc: UnsafePointer<Int32>,
        ac: UnsafePointer<Int32>,
        zigzag: UnsafePointer<Int>,
        from source: inout JPEG.Bitstream.Direct,
        predictor: inout Int32,
        short: UnsafePointer<Int32>
    ) throws(JPEG.Failure) -> Int {
        // The reader as this function's own, put back where it returns.
        // Where it throws it is not, and need not be: nothing is decoded
        // with a reader after that.
        //
        // And this function as one of its own, not a part of each loop
        // that calls it. The reader's bits are what every symbol waits on,
        // and they must be in a register from one symbol to the next. In a
        // function this size they are. Inlined into a loop over the blocks
        // of an MCU, three times over and beside the transforms, they were
        // one of more values than there are registers, and which of those
        // was kept in memory was the compiler's to choose: on aarch64 it
        // chose the bits.
        var reader: JPEG.Bitstream.Direct = source
        if reader.count < 32 {
            reader.refill()
        }
        let code: Int = Self.symbol(dc, reader.bits)
        guard code >= 0 else {
            throw .decoding(.invalidEntropyCodedSymbol)
        }
        let category: Int = code &>> 8
        guard category <= 16 else {
            throw .decoding(.invalidEntropyCodedSymbol)
        }
        if category > 0 {
            predictor &+= .init(
                truncatingIfNeeded: Self.amplitude(
                    reader.bits, at: code & 0xFF, category: category
                )
            )
        }
        // The code and its amplitude leave together: one shift of the bits,
        // not two.
        reader.skip(code & 0xFF &+ category)
        coefficients[0] = .init(truncatingIfNeeded: predictor)

        var z: Int = 1
        var last: Int = 0
        while z < 64 {
            if reader.count < 32 {
                reader.refill()
            }
            let entry: Int = .init(short[.init(truncatingIfNeeded: reader.bits &>> 54)])
            if entry != 0 {
                z &+= (entry &>> 8) & 0x0F
                guard z < 64 else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
                coefficients[zigzag[z]] = .init(truncatingIfNeeded: entry &>> 16)
                reader.skip(entry & 0xFF)
                last = z
                z &+= 1
                continue
            }
            let code: Int = Self.symbol(ac, reader.bits)
            guard code >= 0 else {
                throw .decoding(.invalidEntropyCodedSymbol)
            }
            let length: Int = code & 0xFF
            let run: Int = code &>> 12
            let size: Int = (code &>> 8) & 0x0F

            guard size > 0 else {
                reader.skip(length)
                if run == 15 {
                    z += 16
                    continue
                }
                break
            }

            z += run
            guard z < 64 else {
                throw .decoding(.invalidEntropyCodedSymbol)
            }
            coefficients[zigzag[z]] = .init(
                truncatingIfNeeded: Self.amplitude(reader.bits, at: length, category: size)
            )
            reader.skip(length &+ size)
            last = z
            z &+= 1
        }
        source = reader
        return last
    }

    /// Decodes a whole sequential Huffman scan.
    ///
    /// What ``decode(_:scan:tables:restartInterval:)`` does for such a scan,
    /// with the data read where it lies. The general loop stays for the
    /// progressive scans, and as the definition of this one.
    mutating func decode(
        sequential ecs: [UInt8],
        components: [JPEG.SequentialComponent],
        units: (x: Int, y: Int),
        restartInterval: Int
    ) throws(JPEG.Failure) {
        let interleaved: Bool = components.count > 1
        let total: Int = units.x * units.y
        let flat: Int = JPEG.Table.Huffman.flatCount

        // Both tables of every component, end to end, behind one pointer.
        var tables: [Int32] = .init(repeating: 0, count: 2 * flat * components.count)
        tables.withUnsafeMutableBufferPointer {
            for (index, component): (Int, JPEG.SequentialComponent) in components.enumerated() {
                component.dc.flatten(into: $0.baseAddress! + 2 * flat * index)
                component.ac.flatten(into: $0.baseAddress! + 2 * flat * index + flat)
            }
        }

        // The short form of each AC table, which gives a coefficient whole
        // for the codes that with their bits are ten bits or fewer: most of
        // what a block holds.
        let shortCount: Int = Self.shortCount
        var shorts: [Int32] = .init(repeating: 0, count: shortCount * components.count)
        tables.withUnsafeBufferPointer { tables in
            shorts.withUnsafeMutableBufferPointer { shorts in
                for index: Int in components.indices {
                    Self.shorten(
                        ac: tables.baseAddress! + 2 * flat * index + flat,
                        into: shorts.baseAddress! + shortCount * index
                    )
                }
            }
        }

        // What the loop below needs of each component, as plain integers
        // behind a pointer: its plane, and how many blocks of it an MCU
        // holds across and down. The components themselves carry tables,
        // and copying one out per block would retain and release them.
        var shape: [Int] = []
        for component: JPEG.SequentialComponent in components {
            shape.append(component.plane)
            shape.append(interleaved ? component.sampling.x : 1)
            shape.append(interleaved ? component.sampling.y : 1)
        }
        let count: Int = components.count
        // One predictor for each plane and not for each component of the
        // scan: a scan that names a component twice has both share one, in
        // the general loop, and so here.
        let planes: Int = self.planes.count

        var decoded: Int = 0
        try ecs.withUnsafeBufferPointer { (data) throws(JPEG.Failure) in
        try tables.withUnsafeBufferPointer { (tables) throws(JPEG.Failure) in
        try shorts.withUnsafeBufferPointer { (shorts) throws(JPEG.Failure) in
        try shape.withUnsafeBufferPointer { (shape) throws(JPEG.Failure) in
        try JPEG.zigzag.withUnsafeBufferPointer { (zigzag) throws(JPEG.Failure) in
        try withUnsafeTemporaryAllocation(of: Int32.self, capacity: planes) {
            (predictors) throws(JPEG.Failure) in
            // Found before anything is decoded, so a restart marker out of
            // order is reported whatever precedes it — as the general loop
            // reports it.
            let intervals: [Range<Int>] = try Self.intervals(
                of: data, restartInterval: restartInterval
            )
            let zigzag: UnsafePointer<Int> = zigzag.baseAddress!

            for interval: Range<Int> in intervals {
                var reader: JPEG.Bitstream.Direct = .init(.init(rebasing: data[interval]))
                predictors.initialize(repeating: 0)

                let end: Int = restartInterval > 0
                    ? Swift.min(total, decoded + restartInterval)
                    : total

                while decoded < end {
                    let x: Int = decoded % units.x
                    let y: Int = decoded / units.x

                    for index: Int in 0 ..< count {
                        let plane: Int = shape[3 * index]
                        let across: Int = shape[3 * index + 1]
                        let down: Int = shape[3 * index + 2]
                        let dc: UnsafePointer<Int32> = tables.baseAddress! + 2 * flat * index
                        let ac: UnsafePointer<Int32> = dc + flat
                        let short: UnsafePointer<Int32> =
                            shorts.baseAddress! + shortCount * index

                        for v: Int in 0 ..< down {
                            for h: Int in 0 ..< across {
                                let column: Int = x * across + h
                                let row: Int = y * down + v

                                // A block the scan codes and the plane does
                                // not hold is decoded and dropped, for its
                                // bits: see the general loop.
                                guard self.planes[plane].contains(x: column, y: row) else {
                                    try withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) {
                                        (scratch) throws(JPEG.Failure) in
                                        scratch.initialize(repeating: 0)
                                        try Self.decode(
                                            block: scratch.baseAddress!, dc: dc, ac: ac,
                                            zigzag: zigzag, from: &reader,
                                            predictor: &predictors[plane], short: short
                                        )
                                    }
                                    continue
                                }
                                try self.planes[plane].withMutableBlock(x: column, y: row) {
                                    (block) throws(JPEG.Failure) in
                                    try Self.decode(
                                        block: block.baseAddress!, dc: dc, ac: ac,
                                        zigzag: zigzag, from: &reader,
                                        predictor: &predictors[plane], short: short
                                    )
                                }
                            }
                        }
                    }
                    decoded += 1
                }
            }
        }
        }
        }
        }
        }
        }

        guard decoded == total else {
            throw .decoding(.truncatedEntropyCodedSegment(
                decoded: decoded,
                expected: total
            ))
        }
    }
}
