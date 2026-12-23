extension JPEG.Table {
    /// A Huffman table.
    ///
    /// JPEG does not transmit the codes themselves, only how many codes there
    /// are of each length and which symbols they map to. The codes are then
    /// reconstructed canonically: shortest first, and in increasing numeric
    /// order within a length. That makes decoding possible without storing a
    /// tree — see ``symbol(from:)``.
    public struct Huffman: Sendable {
        /// A Huffman table slot.
        ///
        /// DC and AC tables occupy separate slot spaces, so a stream may define
        /// up to four of each. Baseline frames are limited to slots 0 and 1.
        public struct Key: Sendable, Hashable, Comparable, CustomStringConvertible {
            /// The slot index, 0 through 3.
            public let value: Int

            public init(_ value: Int) {
                self.value = value
            }

            public static func < (lhs: Self, rhs: Self) -> Bool {
                lhs.value < rhs.value
            }

            public var description: String {
                "\(self.value)"
            }
        }

        /// Which coefficients a table codes.
        public enum Class: Sendable, Hashable, CustomStringConvertible {
            /// Codes DC coefficient magnitude categories.
            case dc
            /// Codes AC run-length and magnitude category pairs.
            case ac

            public var description: String {
                switch self {
                case .dc:   return "DC"
                case .ac:   return "AC"
                }
            }
        }

        /// The symbols, ordered by code length and then by code value.
        let values: [UInt8]
        /// How many codes have each length from 1 through 16.
        ///
        /// Kept because writing the table back out needs exactly what was read
        /// in — a `DHT` segment transmits the counts and symbols, never the
        /// codes — and deriving them back from the decode tables would be work
        /// to undo work.
        let counts: [Int]
        /// The numerically smallest code of each length, indexed by length.
        ///
        /// Index 0 is unused so that a length can index directly.
        private let mincode: [Int]
        /// The numerically largest code of each length, or `-1` if no code has
        /// that length.
        private let maxcode: [Int]
        /// Where each length's symbols begin in ``values``.
        private let offset: [Int]

        /// A lookup keyed on the next eight bits, resolving any code that
        /// short in one step.
        ///
        /// Each entry packs the symbol in its high byte and the code length in
        /// its low; a length of zero means the code is longer than eight bits
        /// and the slow path has to walk it.
        ///
        /// Eight bits is the useful width because canonical codes are assigned
        /// shortest first, so the common symbols are the short ones — in a
        /// typical image the overwhelming majority of codes resolve here, and
        /// the table costs 512 bytes.
        private let lookup: [UInt16]

        /// The slot this table was defined in.
        public let target: Key
        /// Whether this table codes DC or AC coefficients.
        public let `class`: Class
    }
}

extension JPEG.Table.Huffman.Key: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) {
        self.init(value)
    }
}

extension JPEG.Table.Huffman {
    /// Builds a table from the per-length code counts and the symbol list.
    ///
    /// This is the canonical code construction of T.81 Annex C. Codes are
    /// assigned in increasing length, incrementing within a length and shifting
    /// left when the length increases, which makes every code a prefix-free
    /// extension of the ones before it.
    ///
    /// -   Parameters:
    ///     -   counts: How many codes have each length from 1 through 16.
    ///     -   values: The symbols, in code order. Must be `counts.reduce(0, +)`
    ///         elements long.
    init(counts: [Int], values: [UInt8], target: Key, class: Class) throws(JPEG.Failure) {
        precondition(counts.count == 16)

        guard values.count == counts.reduce(0, +) else {
            throw .parsing(.invalidHuffmanTable)
        }

        var mincode: [Int] = .init(repeating: 0, count: 17)
        var maxcode: [Int] = .init(repeating: -1, count: 17)
        var offset: [Int] = .init(repeating: 0, count: 17)

        var code: Int = 0
        var index: Int = 0
        for length: Int in 1 ... 16 {
            let count: Int = counts[length - 1]
            offset[length] = index
            mincode[length] = code

            if count > 0 {
                maxcode[length] = code + count - 1
                code += count
                index += count
            }

            // A code of length `length` must remain a valid prefix: once more
            // codes have been handed out than the length can address, the code
            // space is overfull and the table is not decodable.
            guard code <= 1 << length else {
                throw .parsing(.invalidHuffmanTable)
            }
            code <<= 1
        }

        // Fill the fast path. Every code of length n claims the 2^(8-n)
        // entries that begin with it, because the bits after it belong to
        // whatever follows and cannot change which symbol this is.
        var lookup: [UInt16] = .init(repeating: 0, count: 256)
        var fast: Int = 0
        var symbol: Int = 0
        for length: Int in 1 ... 8 {
            for _: Int in 0 ..< counts[length - 1] {
                let code: Int = mincode[length] + (symbol - offset[length])
                let start: Int = code << (8 - length)
                for entry: Int in start ..< start + (1 << (8 - length)) {
                    lookup[entry] = .init(values[symbol]) << 8 | .init(truncatingIfNeeded: length)
                }
                symbol += 1
                fast += 1
            }
        }
        _ = fast

        self.values = values
        self.counts = counts
        self.lookup = lookup
        self.mincode = mincode
        self.maxcode = maxcode
        self.offset = offset
        self.target = target
        self.class = `class`
    }

    /// Parses the body of a `DHT` segment.
    ///
    /// One segment may define several tables back to back, each prefixed by a
    /// byte holding the table class in its high nibble and the destination slot
    /// in its low nibble, then sixteen length counts, then the symbols.
    ///
    /// -   Parameter data:
    ///     The segment body, excluding the length field.
    public static func parse(_ data: [UInt8]) throws(JPEG.Failure) -> [Self] {
        var tables: [Self] = []
        var base: Int = 0

        while base < data.count {
            guard base + 17 <= data.count else {
                throw .parsing(.truncatedMarkerSegmentBody(
                    .huffman,
                    count: data.count,
                    expected: (base + 17) ... (base + 17)
                ))
            }

            let byte: UInt8 = data[base]

            let `class`: Class
            switch byte >> 4 {
            case 0:     `class` = .dc
            case 1:     `class` = .ac
            default:    throw .parsing(.invalidHuffmanTypeCode(byte >> 4))
            }

            let slot: UInt8 = byte & 0x0F
            guard slot < 4 else {
                throw .parsing(.invalidHuffmanTargetCode(slot))
            }

            let counts: [Int] = data[base + 1 ..< base + 17].map(Int.init)
            let total: Int = counts.reduce(0, +)
            guard base + 17 + total <= data.count else {
                throw .parsing(.truncatedMarkerSegmentBody(
                    .huffman,
                    count: data.count,
                    expected: (base + 17 + total) ... (base + 17 + total)
                ))
            }

            tables.append(
                try .init(
                    counts: counts,
                    values: .init(data[base + 17 ..< base + 17 + total]),
                    target: .init(.init(slot)),
                    class: `class`
                )
            )
            base += 17 + total
        }

        return tables
    }
}

extension JPEG.Table.Huffman {
    /// Reads one symbol from the bit reader.
    ///
    /// Implements the decoding procedure of T.81 Figure F.16. Bits are consumed
    /// one at a time, accumulating a candidate code, until the code falls
    /// within the range of codes of the current length. Because the codes are
    /// canonical, a code's position within that range is also its symbol's
    /// position in ``values``, so no tree traversal is needed.
    ///
    /// Codes of eight bits or fewer resolve from ``lookup`` in one step, which
    /// is nearly all of them: canonical assignment gives the shortest codes to
    /// the commonest symbols. Longer ones fall back to walking the bits, which
    /// is correct but costs a peek per bit.
    /// Resolves one symbol from a window, without consuming anything.
    ///
    /// The same decoding procedure as ``symbol(from:)``, reading its bits from
    /// a window the caller holds instead of from the reader. The caller gets
    /// the code's length back so it can advance past the symbol and its
    /// amplitude together, which is the point: that pair is two reads
    /// otherwise, and reads are what the entropy decoder spends its time on.
    ///
    /// The fallback for codes longer than eight bits is cheaper here than in
    /// the reader-based form, which walks a bit at a time and costs a read per
    /// bit. A code of `n` bits is simply the top `n` bits of the window, so
    /// this indexes them directly. `maxcode` is -1 at any length carrying no
    /// codes, and a code is never negative, so those lengths fall through
    /// without needing a separate test.
    ///
    /// Inlined always, and the attribute is insurance rather than a win. Whole
    /// decode of a megapixel 4:2:0 image: 1406.3M instructions with no
    /// attribute, 1402.9M inlined (−0.24%), and 1468.3M with `@inline(never)`
    /// (+4.4%). The optimizer already chooses to inline this, so pinning it
    /// buys almost nothing today — but the difference between its choosing
    /// right and choosing wrong is 4.4%, and the history of ``JPEG/Bitstream/peek(_:)``
    /// in this codebase is a body that changed size, crossed the threshold, and
    /// silently took a 6% regression with it.
    ///
    /// -   Returns:
    ///     The symbol and the bit length of the code that encoded it, or `nil`
    ///     if no code of any length matches — a corrupt stream.
    @inline(__always)
    public func symbol(in window: UInt64) -> (symbol: UInt8, length: Int)? {
        let entry: UInt16 = self.lookup[.init(UInt8(truncatingIfNeeded: window >> 56))]
        let length: Int = .init(entry & 0xFF)
        if length > 0 {
            return (.init(truncatingIfNeeded: entry >> 8), length)
        }

        for length: Int in 1 ... 16 {
            let code: Int = .init(truncatingIfNeeded: window &>> (64 - length))
            if code <= self.maxcode[length] {
                return (self.values[self.offset[length] + code - self.mincode[length]], length)
            }
        }
        return nil
    }

    public func symbol(from bits: inout JPEG.Bitstream) throws(JPEG.Failure) -> UInt8 {
        let entry: UInt16 = self.lookup[.init(bits.peek(8))]
        let length: Int = .init(entry & 0xFF)
        if length > 0 {
            bits.advance(length)
            return .init(truncatingIfNeeded: entry >> 8)
        }

        var code: Int = 0
        for length: Int in 1 ... 16 {
            code = code << 1 | .init(bits.read(1))

            if code <= self.maxcode[length] {
                return self.values[self.offset[length] + code - self.mincode[length]]
            }
        }
        throw .decoding(.invalidEntropyCodedSymbol)
    }
}

extension JPEG.Table.Huffman {
    /// How many `Int32`s ``flatten(into:)`` writes.
    static var flatCount: Int { 256 + 18 + 18 + 1 + 256 }

    /// Writes this table as one run of `Int32`s, for a decoder that wants a
    /// single pointer to it.
    ///
    /// The fields are the ones ``symbol(in:)`` reads, laid end to end:
    ///
    /// -   256 lookup entries, symbol in bits 8 and up and code length below;
    /// -   18 largest codes by length, with length 17 set so that every code
    ///     compares at or below it — a search for a code's length then needs
    ///     no bound of its own;
    /// -   18 differences `offset - mincode` by length, so that a code plus
    ///     its difference is the index of its symbol;
    /// -   the number of symbols;
    /// -   up to 256 symbols.
    func flatten(into flat: UnsafeMutablePointer<Int32>) {
        for i: Int in 0 ..< 256 {
            flat[i] = .init(self.lookup[i])
        }
        for length: Int in 0 ... 16 {
            flat[256 + length] = .init(self.maxcode[length])
            flat[274 + length] = .init(self.offset[length] - self.mincode[length])
        }
        flat[256 + 17] = .max
        flat[274 + 17] = 0
        flat[292] = .init(self.values.count)
        for i: Int in 0 ..< 256 {
            flat[293 + i] = i < self.values.count ? .init(self.values[i]) : 0
        }
    }
}
