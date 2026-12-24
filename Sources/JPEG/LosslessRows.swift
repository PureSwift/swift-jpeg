extension JPEG {
    /// The loops of the lossless row coders.
    ///
    /// Here and not in `JPEG.Data.Lossless` because that type is generic
    /// over a format these loops have no use for. Inside it they ran as
    /// generic code, finding the layout of their own reader at run time
    /// for every sample.
    enum LosslessRows {
        /// Whether the row coders are used. Tests turn them off to get
        /// what the walk a sample at a time makes of the same scan, which
        /// is what they are held to.
        nonisolated(unsafe) static var isEnabled: Bool = true

        /// A place in the bytes of an interval, for the row decoder.
        ///
        /// `JPEG.Bitstream` with its array already found. Past the end it
        /// reads zeros, as that does.
        struct Reader {
            let base: UnsafePointer<UInt8>
            let count: Int
            /// The bits not yet taken, the next of them at the top.
            var buffer: UInt64
            /// How many bits of the buffer are counted as there. What is
            /// below them is zeros or the bits that come next, never
            /// anything else, so bringing more in over them changes
            /// nothing.
            var valid: Int
            /// The byte the next bits to be brought in start at.
            var position: Int

            init(base: UnsafePointer<UInt8>, count: Int) {
                self.base = base
                self.count = count
                self.buffer = 0
                self.valid = 0
                self.position = 0
            }

            /// Brings the buffer up to 56 bits or more.
            ///
            /// Eight bytes are read and laid under the bits there are, and
            /// the whole bytes of them that fit are counted. Past the end
            /// of the interval the bits are zeros.
            @inline(__always)
            mutating func fill() {
                guard self.position &+ 8 <= self.count else {
                    // By value and back: a reader that is handed to a
                    // function by address lives in memory from then on,
                    // and every sample reads and writes it there.
                    (self.buffer, self.valid, self.position) = Self.tail(
                        self.base, self.count, self.buffer, self.valid, self.position
                    )
                    return
                }
                let word: UInt64 = .init(
                    bigEndian: UnsafeRawPointer(self.base + self.position)
                        .loadUnaligned(as: UInt64.self)
                )
                self.buffer |= word &>> UInt64(self.valid)
                self.position &+= (63 &- self.valid) &>> 3
                self.valid |= 56
            }

            @inline(never)
            private static func tail(
                _ base: UnsafePointer<UInt8>,
                _ count: Int,
                _ buffer: UInt64,
                _ valid: Int,
                _ position: Int
            ) -> (UInt64, Int, Int) {
                var (buffer, valid, position): (UInt64, Int, Int) = (buffer, valid, position)
                while valid <= 56 {
                    if position < count {
                        buffer |= UInt64(base[position]) &<< UInt64(56 &- valid)
                    }
                    position += 1
                    valid += 8
                }
                return (buffer, valid, position)
            }

            /// Takes `bits` bits, at most 32, off the top.
            @inline(__always)
            mutating func take(_ bits: Int) {
                self.buffer &<<= UInt64(bits)
                self.valid &-= bits
            }
        }

        /// How many bits of a window the table of short codes is reached by.
        static var shortBits: Int { 9 }

        /// For each table, what its codes of nine bits or fewer decode to, by
        /// the nine bits a window begins with: the symbol above the length,
        /// and zero where the code is longer or there is none.
        static func shortCodes(of decoders: [JPEG.Table.Huffman]) -> [UInt16] {
            var entries: [UInt16] = []
            entries.reserveCapacity(decoders.count << Self.shortBits)
            for decoder: JPEG.Table.Huffman in decoders {
                for prefix: UInt64 in 0 ..< 1 << UInt64(Self.shortBits) {
                    // A code is a prefix of nothing but itself, so one found
                    // within the nine bits is the code whatever follows them.
                    if  let (symbol, length): (UInt8, Int) =
                            decoder.symbol(in: prefix << UInt64(64 - Self.shortBits)),
                        length <= Self.shortBits
                    {
                        entries.append(UInt16(symbol) << 8 | UInt16(length))
                    } else {
                        entries.append(0)
                    }
                }
            }
            return entries
        }

        /// Reads one difference: its category, by a code, and then that many
        /// bits.
        @inline(__always)
        static func difference(
            _ decoder: UnsafePointer<JPEG.Table.Huffman>,
            _ short: UnsafePointer<UInt16>,
            _ bits: inout Reader
        ) throws(JPEG.Failure) -> Int32 {
            // A code is at most 16 bits and what follows it at most 16, so one
            // window holds both.
            //
            // The window is kept in a register from one sample to the next
            // and topped up when it runs low, not read from memory for
            // each: where the next code starts waits on this one's length,
            // and a load in that chain is most of what a sample costs.
            if bits.valid < 32 {
                bits.fill()
            }
            let window: UInt64 = bits.buffer
            let entry: UInt16 =
                short[.init(truncatingIfNeeded: window &>> UInt64(64 - Self.shortBits))]
            var category: Int = .init(entry &>> 8)
            var length: Int = .init(entry & 0xFF)
            if entry == 0 {
                (category, length) = try Self.long(decoder, window)
            }
            guard category < 16 else {
                guard category == 16 else {
                    throw .decoding(.invalidEntropyCodedSymbol)
                }
                bits.take(length)
                return -32768
            }
            bits.take(length &+ category)
            // The category's bits, and what T.81 F.2.2.1 makes of them: as
            // they are if the first is set, and less 2^category - 1 if not.
            // Which it is is as good as a coin toss, so it is decided
            // without a branch: the test's sign bit, spread, masks what is
            // taken away. With no bits there is nothing to take, and the
            // shifts, which wrap, come to that.
            let raw: Int32 = .init(
                truncatingIfNeeded:
                    ((window &<< UInt64(length)) &>> UInt64(63 &- category)) &>> 1
            )
            let width: Int32 = .init(truncatingIfNeeded: category)
            let low: Int32 = (raw &- (1 &<< (width &- 1))) &>> 31
            return raw &+ (low & ((-1 &<< width) &+ 1))
        }

        /// A code longer than nine bits, or one that is not a code.
        @inline(never)
        static func long(
            _ decoder: UnsafePointer<JPEG.Table.Huffman>,
            _ window: UInt64
        ) throws(JPEG.Failure) -> (Int, Int) {
            guard let (symbol, length): (UInt8, Int) = decoder.pointee.symbol(in: window) else {
                throw .decoding(.invalidEntropyCodedSymbol)
            }
            return (.init(symbol), length)
        }

        /// Counts one difference and keeps what there is to write of it: its
        /// category above, and below it the bits that follow the category's
        /// code.
        @inline(__always)
        static func token(
            _ difference: Int32,
            _ frequencies: UnsafeMutablePointer<Int>,
            _ next: inout UnsafeMutablePointer<UInt32>,
            _ loose: inout Int
        ) {
            let coded: (category: Int, bits: UInt16, count: Int) =
                JPEG.BitstreamWriter.difference(of: difference)
            frequencies[coded.category] &+= 1
            loose &+= coded.count
            next[0] = UInt32(truncatingIfNeeded: coded.category) &<< 16 | UInt32(coded.bits)
            next += 1
        }

        /// Decodes the samples of a row after its first pixel, each from
        /// what `predict` makes of the three before it: to its left, above
        /// it, and above that one.
        ///
        /// Inlined into a call for each predictor, with the predictor
        /// written out at the call, so that each gets a loop of its own
        /// and none chooses its rule a sample at a time.
        @inline(__always)
        static func decode(
            row: UnsafeMutablePointer<UInt16>,
            count: Int,
            width: Int,
            decoders: UnsafePointer<JPEG.Table.Huffman>,
            short: UnsafePointer<UInt16>,
            bits: inout Reader,
            _ predict: (Int32, Int32, Int32) -> Int32
        ) throws(JPEG.Failure) {
            var here: UnsafeMutablePointer<UInt16> = row + count
            let end: UnsafeMutablePointer<UInt16> = row + width
            while here < end {
                for component: Int in 0 ..< count {
                    let prediction: Int32 = predict(
                        .init(here[0 &- count]),
                        .init(here[0 &- width]),
                        .init(here[0 &- width &- count])
                    )
                    here[0] = .init(
                        truncatingIfNeeded: prediction &+ (
                            try Self.difference(
                                decoders + component, short + component &<< Self.shortBits, &bits
                            )
                        )
                    )
                    here += 1
                }
            }
        }

        /// Decodes the rows of a scan into `samples`: `rows` of `pitch`
        /// pixels, each of `count` samples together.
        ///
        /// Together, and not a plane at a time as the image keeps them,
        /// because that is the order they are coded in: the next sample
        /// to decode is the next in memory, and its neighbours are at
        /// distances that do not change.
        ///
        /// -   Returns: How many rows were decoded.
        static func decode(
            _ ecs: [UInt8],
            into samples: UnsafeMutablePointer<UInt16>,
            count: Int,
            pitch: Int,
            rows: Int,
            selected: JPEG.Predictor,
            decoders: [JPEG.Table.Huffman],
            midpoint: Int32,
            restartInterval: Int
        ) throws(JPEG.Failure) -> Int {
            let width: Int = pitch * count
            let each: Int = restartInterval > 0 ? restartInterval / pitch : rows
            var y: Int = 0
            let intervals: [[UInt8]] = try JPEG.Bitstream.intervals(
                of: ecs, restartInterval: restartInterval
            )
            let short: [UInt16] = Self.shortCodes(of: decoders)
            try decoders.withUnsafeBufferPointer {
                (decoders: UnsafeBufferPointer<JPEG.Table.Huffman>) throws(JPEG.Failure) in
                try short.withUnsafeBufferPointer {
                (short: UnsafeBufferPointer<UInt16>) throws(JPEG.Failure) in
                let decoders: UnsafePointer<JPEG.Table.Huffman> = decoders.baseAddress!
                let short: UnsafePointer<UInt16> = short.baseAddress!
                for interval: [UInt8] in intervals {
                    let unstuffed: JPEG.Bitstream = .init(interval)
                    try unstuffed.withUnsafeBytes {
                    (bytes: UnsafeBufferPointer<UInt8>) throws(JPEG.Failure) in
                    guard let base: UnsafePointer<UInt8> = bytes.baseAddress else {
                        return
                    }
                    // The reader is a local of this closure and is passed
                    // to what reads from it. Captured by a function nested
                    // here it would be boxed, and every read of it checked.
                    var bits: Reader = .init(base: base, count: bytes.count)
                    let end: Int = Swift.min(rows, y + each)
                    // The row that opens an interval has nothing above it,
                    // as the top of the image has not.
                    var first: Bool = true
                    while y < end {
                        let row: UnsafeMutablePointer<UInt16> = samples + y * width
                        // The first pixel of a row: from the one above, or
                        // from the middle of the range where there is none.
                        for component: Int in 0 ..< count {
                            let prediction: Int32 =
                                first ? midpoint : .init(row[component &- width])
                            row[component] = .init(
                                truncatingIfNeeded: prediction &+ (
                                    try Self.difference(
                                        decoders + component,
                                        short + component &<< Self.shortBits, &bits
                                    )
                                )
                            )
                        }
                        // The rest of it: from the sample before in a row
                        // with nothing above it, and by the scan's rule in
                        // any other.
                        switch first ? .horizontal : selected {
                        case .horizontal:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (a: Int32, _: Int32, _: Int32) in a }
                        case .vertical:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (_: Int32, b: Int32, _: Int32) in b }
                        case .diagonal:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (_: Int32, _: Int32, c: Int32) in c }
                        case .plane:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (a: Int32, b: Int32, c: Int32) in a &+ b &- c }
                        case .horizontalPlane:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (a: Int32, b: Int32, c: Int32) in a &+ ((b &- c) >> 1) }
                        case .verticalPlane:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (a: Int32, b: Int32, c: Int32) in b &+ ((a &- c) >> 1) }
                        case .average:
                            try Self.decode(
                                row: row, count: count, width: width,
                                decoders: decoders, short: short, bits: &bits
                            ) { (a: Int32, b: Int32, _: Int32) in (a &+ b) >> 1 }
                        }
                        first = false
                        y += 1
                    }
                    }
                }
                }
            }
            return y
        }

        /// Keeps what there is to write of the samples of a row after its
        /// first pixel. The counterpart of
        /// ``decode(row:count:width:decoders:short:bits:_:)``, inlined the
        /// same way.
        @inline(__always)
        static func tokens(
            row: UnsafeMutablePointer<UInt16>,
            count: Int,
            width: Int,
            slots: UnsafePointer<Int>,
            frequencies: UnsafeMutablePointer<Int>,
            next: inout UnsafeMutablePointer<UInt32>,
            loose: inout Int,
            _ predict: (Int32, Int32, Int32) -> Int32
        ) {
            var here: UnsafeMutablePointer<UInt16> = row + count
            let end: UnsafeMutablePointer<UInt16> = row + width
            while here < end {
                for component: Int in 0 ..< count {
                    let prediction: Int32 = predict(
                        .init(here[0 &- count]),
                        .init(here[0 &- width]),
                        .init(here[0 &- width &- count])
                    )
                    Self.token(
                        Int32(here[0]) &- prediction,
                        frequencies + slots[component] &<< 8, &next, &loose
                    )
                    here += 1
                }
            }
        }

        /// Predicts every sample and keeps what there is to write of it,
        /// in the order it is written in, counting as it goes. `samples`
        /// are as ``decode(_:into:count:pitch:rows:selected:decoders:midpoint:restartInterval:)``
        /// leaves them.
        ///
        /// -   Returns: How many bits there are to write that are not codes.
        static func tokens(
            of samples: UnsafeMutablePointer<UInt16>,
            count: Int,
            pitch: Int,
            rows: Int,
            each: Int,
            selected: JPEG.Predictor,
            midpoint: Int32,
            slots: [Int],
            frequencies: UnsafeMutablePointer<Int>,
            into tokens: UnsafeMutablePointer<UInt32>
        ) -> Int {
            let width: Int = pitch * count
            // The count of bits that are not codes, and the place of the
            // next token, are locals of the closure and are passed to what
            // changes them: captured by a function nested there they would
            // be boxed.
            return slots.withUnsafeBufferPointer { (slots: UnsafeBufferPointer<Int>) in
                let slots: UnsafePointer<Int> = slots.baseAddress!
                var next: UnsafeMutablePointer<UInt32> = tokens
                var loose: Int = 0
                for y: Int in 0 ..< rows {
                    let row: UnsafeMutablePointer<UInt16> = samples + y * width
                    let first: Bool = y % each == 0
                    for component: Int in 0 ..< count {
                        let prediction: Int32 = first ? midpoint : .init(row[component &- width])
                        Self.token(
                            Int32(row[component]) &- prediction,
                            frequencies + slots[component] &<< 8, &next, &loose
                        )
                    }
                    switch first ? .horizontal : selected {
                    case .horizontal:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (a: Int32, _: Int32, _: Int32) in a }
                    case .vertical:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (_: Int32, b: Int32, _: Int32) in b }
                    case .diagonal:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (_: Int32, _: Int32, c: Int32) in c }
                    case .plane:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (a: Int32, b: Int32, c: Int32) in a &+ b &- c }
                    case .horizontalPlane:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (a: Int32, b: Int32, c: Int32) in a &+ ((b &- c) >> 1) }
                    case .verticalPlane:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (a: Int32, b: Int32, c: Int32) in b &+ ((a &- c) >> 1) }
                    case .average:
                        Self.tokens(
                            row: row, count: count, width: width, slots: slots,
                            frequencies: frequencies, next: &next, loose: &loose
                        ) { (a: Int32, b: Int32, _: Int32) in (a &+ b) >> 1 }
                    }
                }
                return loose
            }
        }

        /// Writes what ``tokens(of:count:pitch:rows:each:selected:midpoint:slots:frequencies:into:)``
        /// kept, in the codes of `entries`, with a restart marker after
        /// every `each` rows if that is not zero.
        static func write(
            _ tokens: UnsafeMutablePointer<UInt32>,
            count: Int,
            pitch: Int,
            rows: Int,
            each: Int,
            slots: [Int],
            entries: [UInt32],
            room: Int
        ) -> [UInt8] {
            .init(unsafeUninitializedCapacity: room) {
                (buffer: inout UnsafeMutableBufferPointer<UInt8>, initialized: inout Int) in
                var sink: JPEG.BandEncoder.Bits = .init(cursor: buffer.baseAddress!)
                entries.withUnsafeBufferPointer { (entries: UnsafeBufferPointer<UInt32>) in
                slots.withUnsafeBufferPointer { (slots: UnsafeBufferPointer<Int>) in
                    var next: UnsafeMutablePointer<UInt32> = tokens
                    var phase: Int = 0
                    for y: Int in 0 ..< rows {
                        if each > 0, y > 0, y % each == 0 {
                            sink.finish()
                            sink.cursor[0] = 0xFF
                            sink.cursor[1] = 0xD0 + .init(truncatingIfNeeded: phase)
                            sink.cursor += 2
                            phase = (phase + 1) & 7
                        }
                        for _: Int in 0 ..< pitch {
                            for component: Int in 0 ..< count {
                                let token: UInt32 = next[0]
                                next += 1
                                let category: Int = .init(truncatingIfNeeded: token &>> 16)
                                let entry: UInt32 = entries[slots[component] &<< 8 | category]
                                // The sixteenth category is its code alone.
                                let after: Int = category & 15
                                sink.write(
                                    UInt64(entry & 0xFFFF) &<< UInt64(after) | UInt64(token & 0xFFFF),
                                    count: .init(truncatingIfNeeded: entry &>> 16) &+ after
                                )
                            }
                        }
                    }
                }
                }
                sink.finish()
                initialized = sink.cursor - buffer.baseAddress!
            }
        }
    }
}

extension JPEG.Data.Lossless {
    /// Whether a scan is one the row coders take: each of its components
    /// gives one sample to a unit, and a restart interval, if there is
    /// one, is whole rows.
    ///
    /// A scan of one component always gives one sample, and a scan of
    /// several does when none is subsampled, which is every lossless file
    /// there is reason to write. T.81 H.1.1 requires the interval to be
    /// whole rows; one that is not goes the long way with the rest.
    static func isRows(
        _ layout: JPEG.Layout<Format>,
        planes: [Int],
        across: Int,
        restartInterval: Int
    ) -> Bool {
        guard JPEG.LosslessRows.isEnabled, restartInterval % across == 0 else {
            return false
        }
        return planes.count == 1 || planes.allSatisfy {
            layout.planes[$0].sampling.x == 1 && layout.planes[$0].sampling.y == 1
        }
    }

    /// Decodes a scan a row at a time.
    ///
    /// What ``decode(_:scan:tables:restartInterval:)`` does a sample at a
    /// time, for the scans ``isRows(_:planes:across:restartInterval:)``
    /// allows, and with its errors. That walk finds the plane, the
    /// neighbours and the rule for every sample through the image's
    /// arrays; this one holds a row and the row above it as pointers,
    /// reads a code and the bits after it from one window, and knows the
    /// rule from where in the row it is.
    ///
    /// The samples are decoded as they were coded, without the point
    /// transform, which is how they predict one another, and are given it
    /// as they are put into the planes.
    mutating func decodeRows(
        _ ecs: [UInt8],
        selected: JPEG.Predictor,
        planes: [Int],
        decoders: [JPEG.Table.Huffman],
        units: (x: Int, y: Int),
        transform: Int,
        midpoint: Int32,
        restartInterval: Int
    ) throws(JPEG.Failure) {
        let count: Int = planes.count
        let pitch: Int = units.x
        let rows: Int = units.y
        let area: Int = pitch * rows
        guard area > 0 else {
            return
        }

        // Into an array, which is kept if it is the whole image: see
        // `whole`. Nothing of it is counted as written unless every row
        // was, and then every sample has been.
        self.whole = nil
        var y: Int = 0
        var failure: JPEG.Failure? = nil
        var samples: [UInt16] = .init(unsafeUninitializedCapacity: count * area) {
            (buffer: inout UnsafeMutableBufferPointer<UInt16>, initialized: inout Int) in
            do throws(JPEG.Failure) {
                y = try JPEG.LosslessRows.decode(
                    ecs, into: buffer.baseAddress!, count: count, pitch: pitch, rows: rows,
                    selected: selected, decoders: decoders, midpoint: midpoint,
                    restartInterval: restartInterval
                )
            } catch {
                failure = error
            }
            initialized = failure == nil && y == rows ? count * area : 0
        }
        if let failure: JPEG.Failure = failure {
            throw failure
        }

        guard y == rows else {
            throw .decoding(.truncatedEntropyCodedSegment(
                decoded: y * pitch, expected: area
            ))
        }

        // The bits a point transform took off are put back as zeros, once,
        // where the samples lie.
        if transform > 0 {
            samples.withUnsafeMutableBufferPointer {
                for index: Int in $0.indices {
                    $0[index] &<<= UInt16(truncatingIfNeeded: transform)
                }
            }
        }

        samples.withUnsafeBufferPointer { (samples: UnsafeBufferPointer<UInt16>) in
        for (component, plane): (Int, Int) in planes.enumerated() where !self.hollow {
            let width: Int = self.planes[plane].size.x
            let source: UnsafePointer<UInt16> = samples.baseAddress! + component
            self.planes[plane].withUnsafeMutableSamples {
                (out: UnsafeMutableBufferPointer<UInt16>) in
                let out: UnsafeMutablePointer<UInt16> = out.baseAddress!
                for y: Int in 0 ..< rows {
                    let from: UnsafePointer<UInt16> = source + y * pitch * count
                    let to: UnsafeMutablePointer<UInt16> = out + y * width
                    for x: Int in 0 ..< pitch {
                        to[x] = from[x &* count]
                    }
                }
            }
        }
        }

        // The whole image, if the scan was of every component in the
        // frame's order and each has a sample for every pixel.
        if Self.isWhole(self.layout, planes: planes, units: units) {
            self.whole = samples
        }
    }

    /// Whether a scan is of the whole image, a pixel after a pixel: every
    /// component, in the frame's order, each with a sample for every pixel
    /// and none besides.
    static func isWhole(
        _ layout: JPEG.Layout<Format>,
        planes: [Int],
        units: (x: Int, y: Int)
    ) -> Bool {
        planes == .init(layout.planes.indices)
            && units.x == layout.width && units.y == layout.height
            && layout.planes.allSatisfy { $0.sampling.x == 1 && $0.sampling.y == 1 }
    }

    /// Codes a scan a row at a time, with tables built from it.
    ///
    /// The tables ``tables(for:restartInterval:)`` builds and the bytes
    /// ``encode(scan:encoders:restartInterval:)`` then writes with them,
    /// for the scans ``isRows(_:planes:across:restartInterval:)`` allows.
    /// Those two walk the image twice, a sample at a time through its
    /// arrays, once to count and once to write. This predicts each sample
    /// once, from a row and the row above it held as pointers, and keeps
    /// what there is to write of it; the tables come from the counts, the
    /// length of the scan from the counts and the tables, and one pass
    /// over what was kept writes it.
    func codedRows(
        scan: JPEG.Header.Scan,
        selected: JPEG.Predictor,
        planes: [Int],
        units: (x: Int, y: Int),
        transform: Int,
        midpoint: Int32,
        restartInterval: Int
    ) throws(JPEG.Failure) -> (tables: JPEG.Tables, ecs: [UInt8]) {
        let count: Int = planes.count
        let pitch: Int = units.x
        let rows: Int = units.y
        let area: Int = pitch * rows

        // Which table each component is coded with, among those the scan
        // names.
        var keys: [JPEG.Table.Huffman.Key] = []
        var slots: [Int] = []
        for component: JPEG.ScanComponent in scan.components {
            if let slot: Int = keys.firstIndex(of: component.dc) {
                slots.append(slot)
            } else {
                slots.append(keys.count)
                keys.append(component.dc)
            }
        }

        let samples: UnsafeMutablePointer<UInt16> = .allocate(capacity: Swift.max(count * area, 1))
        let tokens: UnsafeMutablePointer<UInt32> = .allocate(capacity: Swift.max(count * area, 1))
        let frequencies: UnsafeMutablePointer<Int> = .allocate(capacity: 256 * keys.count)
        frequencies.update(repeating: 0, count: 256 * keys.count)
        defer {
            samples.deallocate()
            tokens.deallocate()
            frequencies.deallocate()
        }

        // The samples as they are coded: without the low bits the point
        // transform drops.
        for (component, plane): (Int, Int) in planes.enumerated() {
            let width: Int = self.planes[plane].size.x
            let destination: UnsafeMutablePointer<UInt16> = samples + component
            self.planes[plane].withUnsafeSamples { (source: UnsafeBufferPointer<UInt16>) in
                guard let source: UnsafePointer<UInt16> = source.baseAddress else {
                    return
                }
                for y: Int in 0 ..< rows {
                    let from: UnsafePointer<UInt16> = source + y * width
                    let to: UnsafeMutablePointer<UInt16> = destination + y * pitch * count
                    for x: Int in 0 ..< pitch {
                        to[x &* count] = from[x] &>> UInt16(truncatingIfNeeded: transform)
                    }
                }
            }
        }

        let each: Int = restartInterval > 0 ? restartInterval / pitch : Swift.max(rows, 1)
        let loose: Int = JPEG.LosslessRows.tokens(
            of: samples, count: count, pitch: pitch, rows: rows, each: each,
            selected: selected, midpoint: midpoint, slots: slots,
            frequencies: frequencies, into: tokens
        )

        var tables: JPEG.Tables = .init()
        var entries: [UInt32] = .init(repeating: 0, count: 256 * keys.count)
        var bits: Int = loose
        for (slot, key): (Int, JPEG.Table.Huffman.Key) in keys.enumerated() {
            let table: JPEG.Table.Huffman = try .optimal(
                frequencies: .init(UnsafeBufferPointer(start: frequencies + 256 * slot, count: 256)),
                target: key, class: .dc
            )
            tables.push(table)
            table.encoder().withUnsafeEntries {
                for symbol: Int in 0 ..< 256 {
                    entries[256 * slot + symbol] = $0[symbol]
                }
            }
            for symbol: Int in 0 ..< 256 where frequencies[256 * slot + symbol] > 0 {
                let length: Int = .init(entries[256 * slot + symbol] >> 16)
                guard length > 0 else {
                    throw .encoding(.unencodableSymbol(.init(truncatingIfNeeded: symbol)))
                }
                bits += frequencies[256 * slot + symbol] * length
            }
        }

        // How long the scan is: the codes, the bits after them, each
        // stretch between markers padded to a byte, and the markers. Every
        // byte of it may be stuffed, and the writer may hold eight.
        let restarts: Int = restartInterval > 0 ? Swift.max(rows - 1, 0) / each : 0
        let room: Int = 2 * ((bits + 7) / 8 + restarts + 1) + 2 * restarts + 16

        let ecs: [UInt8] = JPEG.LosslessRows.write(
            tokens, count: count, pitch: pitch, rows: rows,
            each: restartInterval > 0 ? each : 0, slots: slots, entries: entries, room: room
        )
        return (tables, ecs)
    }
}
