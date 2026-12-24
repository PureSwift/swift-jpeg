extension JPEG {
    /// A namespace for the table types a JPEG stream defines inline.
    public enum Table {
    }
}

extension JPEG {
    /// The order in which the 64 coefficients of a block appear in the entropy
    /// coded stream.
    ///
    /// Entry `z` is the row-major index of the coefficient that occupies
    /// position `z` of the zigzag sequence. The sequence walks the block's
    /// anti-diagonals in alternating directions, so that coefficients are
    /// visited roughly in order of increasing spatial frequency and the
    /// high-frequency tail — which quantization usually flattens to zero — ends
    /// up contiguous and cheap to run-length code.
    ///
    /// Computed rather than transcribed from T.81 Figure A.6, since the pattern
    /// is short to state and a typo in a 64-entry literal is invisible.
    public static let zigzag: [Int] = {
        var order: [Int] = []
        order.reserveCapacity(64)

        for diagonal: Int in 0 ... 14 {
            let lower: Int = max(0, diagonal - 7)
            let upper: Int = min(7, diagonal)
            // Even diagonals run up and to the right, odd ones down and to the
            // left. The alternation is what makes the path a zigzag instead of
            // a sawtooth, and it is what keeps successive entries adjacent.
            let xs: [Int] = diagonal & 1 == 0
                ? .init(lower ... upper)
                : .init((lower ... upper).reversed())

            for x: Int in xs {
                order.append((diagonal - x) << 3 | x)
            }
        }

        return order
    }()

    /// The inverse of ``zigzag``: the scan position of each row-major index.
    ///
    /// `unzigzag[zigzag[z]] == z`. Bytes, because the one loop that reads it
    /// turns a row-major index into a shift amount and wants the table in a
    /// single cache line.
    static let unzigzag: [UInt8] = {
        var positions: [UInt8] = .init(repeating: 0, count: 64)
        for (z, index): (Int, Int) in JPEG.zigzag.enumerated() {
            positions[index] = .init(z)
        }
        return positions
    }()
}

extension JPEG.Table {
    /// A quantization table.
    ///
    /// Dequantization is a coefficient-wise multiply, so the whole table is 64
    /// factors. Values are stored in **row-major order**, already un-zigzagged,
    /// which lets the inverse DCT and the dequantization step index a block the
    /// same way.
    public struct Quantization: Sendable {
        /// A quantization table slot.
        ///
        /// A stream defines up to four, and a frame component names the one it
        /// was quantized with. Later definitions of the same slot replace
        /// earlier ones, which is how a progressive stream can requantize
        /// between scans.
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

        /// The width of the values as they appeared in the stream.
        ///
        /// Retained because it has to be reproduced on write: a 16-bit table is
        /// invalid in a baseline frame, so this is not merely cosmetic.
        public enum Precision: Sendable, Hashable {
            /// 8-bit values.
            case uint8
            /// 16-bit values.
            case uint16
        }

        /// The 64 quantization factors, in row-major order.
        public let factors: [UInt16]
        /// The slot this table was defined in.
        public let target: Key
        /// The width of the values as written.
        public let precision: Precision

        init(factors: [UInt16], target: Key, precision: Precision) {
            precondition(factors.count == 64)
            self.factors = factors
            self.target = target
            self.precision = precision
        }
    }
}

extension JPEG.Table.Quantization.Key: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) {
        self.init(value)
    }
}

extension JPEG.Table.Quantization {
    /// Parses the body of a `DQT` segment.
    ///
    /// One segment may define several tables back to back, each prefixed by a
    /// byte holding the value precision in its high nibble and the destination
    /// slot in its low nibble.
    ///
    /// -   Parameter data:
    ///     The segment body, excluding the length field.
    public static func parse(_ data: [UInt8]) throws(JPEG.Failure) -> [Self] {
        var tables: [Self] = []
        var base: Int = 0

        while base < data.count {
            let byte: UInt8 = data[base]

            let precision: Precision
            switch byte >> 4 {
            case 0:     precision = .uint8
            case 1:     precision = .uint16
            default:    throw .parsing(.invalidQuantizationPrecisionCode(byte >> 4))
            }

            let slot: UInt8 = byte & 0x0F
            guard slot < 4 else {
                throw .parsing(.invalidQuantizationTargetCode(slot))
            }

            let stride: Int = precision == .uint8 ? 1 : 2
            let count: Int = 64 * stride
            guard base + 1 + count <= data.count else {
                throw .parsing(.truncatedMarkerSegmentBody(
                    .quantization,
                    count: data.count,
                    expected: (base + 1 + count) ... (base + 1 + count)
                ))
            }

            // Values arrive in zigzag order; scatter them into row-major so
            // that every later stage can index a block the obvious way.
            var factors: [UInt16] = .init(repeating: 0, count: 64)
            for z: Int in 0 ..< 64 {
                let i: Int = base + 1 + z * stride
                let factor: UInt16 = precision == .uint8
                    ? .init(data[i])
                    : .init(data[i]) << 8 | .init(data[i + 1])
                factors[JPEG.zigzag[z]] = factor
            }

            tables.append(
                .init(factors: factors, target: .init(.init(slot)), precision: precision)
            )
            base += 1 + count
        }

        return tables
    }

    /// The quantization factor for the coefficient at the given row-major
    /// index.
    public subscript(z z: Int) -> UInt16 {
        self.factors[z]
    }

    /// The scale the reciprocal multipliers carry.
    static let reciprocalBits: Int = 32

    /// This table's factors rewritten as multipliers, so that quantizing a block
    /// multiplies instead of dividing.
    ///
    /// Quantizing is two divisions per coefficient by a factor the compiler
    /// cannot see, which is 20-odd cycles each on hardware that multiplies in
    /// three. The standard fix, and libjpeg-turbo's: replace `n / d` with the
    /// high half of `n * m` for `m = floor(2^32 / d) + 1`.
    ///
    /// That identity is exact, but only up to a bound — it needs `n * d < 2^32`,
    /// and past that it starts returning a quotient one too small. So the bound
    /// is checked here rather than assumed, once per table, against the largest
    /// numerator a block can present: a coefficient of a `precision`-bit block is
    /// at most `2^(precision + 2)` by T.81's own range for the FDCT, and the
    /// round-to-nearest addend adds `factor / 2` to it.
    ///
    /// The check passes for every table a DCT process can carry — 8- and 12-bit
    /// precision against every factor from 1 to 32767, with four times the
    /// headroom at the worst pair — and it is still checked, because the bound
    /// depends on the range the forward transform produces, and that transform is
    /// reachable through ``JPEG/Kernel`` by code this file cannot see.
    ///
    /// -   Returns:
    ///     The multipliers, or nil if any factor would make the identity
    ///     inexact. A factor of zero also returns nil, which leaves a table that
    ///     carries one dividing by zero exactly as it did before.
    func reciprocal(precision: Int) -> Reciprocal? {
        let bound: Int = 1 << (precision + 2)
        var entries: [Reciprocal.Entry] = []
        entries.reserveCapacity(64)

        for z: Int in 0 ..< 64 {
            let factor: Int = .init(self.factors[z])
            guard factor > 0 else {
                return nil
            }
            let addend: Int = factor / 2
            guard (bound + addend) * factor < 1 << Self.reciprocalBits else {
                return nil
            }
            entries.append(.init(
                multiplier: (1 << UInt64(Self.reciprocalBits)) / .init(factor) + 1,
                addend: .init(addend)
            ))
        }

        return .init(entries: entries)
    }
}

extension JPEG.Table.Quantization {
    /// The table as 192 sixteen-bit values a kernel divides eight-bit
    /// images by — 64 multipliers, 64 scales and 64 addends — or nil if a
    /// factor is zero or more than 255.
    ///
    /// The form a kernel wants when everything fits sixteen bits, which
    /// the coefficients of eight-bit samples and the factors of an
    /// eight-bit table do: it then divides sixteen coefficients to a
    /// register, with two multiplications that each keep a high half.
    ///
    /// For a factor `f` let `s` be one more than the bits `f - 1` takes,
    /// so that `f` is above `2^(s - 2)` and no more than `2^(s - 1)`. The
    /// multiplier is `2^(13 + s) / f` rounded up, which that range puts
    /// from `2^14` up to but not reaching `2^15`; the scale is
    /// `2^(15 - s)`; and the addend is `f / 2`, the rounding. With `n` a
    /// magnitude plus the addend,
    ///
    ///     ((n * multiplier >> 13) * scale) >> 15  ==  n / f
    ///
    /// for every `n` below `2^14`. The two shifts together drop `13 + s`
    /// bits, and the multiplier exceeds `2^(13 + s) / f` by less than one,
    /// so the product exceeds `n / f` by less than `n / 2^(13 + s)`, which
    /// is under `1 / f` when `n` is under `2^14` — too little to reach the
    /// next whole number, since a quotient short of one is short by at
    /// least `1 / f`. A coefficient of eight-bit samples is no more than
    /// 1024 or so, far inside that. `Reciprocal` quantizes to the same
    /// quotient by another route, and the tests hold the two together.
    var scaled: [UInt16]? {
        var table: [UInt16] = .init(repeating: 0, count: 192)
        for z: Int in 0 ..< 64 {
            let factor: Int = .init(self.factors[z])
            guard 1 ... 255 ~= factor else {
                return nil
            }
            let bits: Int = 1 + (Int.bitWidth - (factor - 1).leadingZeroBitCount)
            table[z] = .init((1 << (13 + bits) + factor - 1) / factor)
            table[64 + z] = 1 << (15 - bits)
            table[128 + z] = .init(factor / 2)
        }
        return table
    }

    /// A quantization table in the form the encoder's inner loop wants.
    ///
    /// Derived once per plane by ``reciprocal(precision:)``, which is also where
    /// the arithmetic is explained. Held as one array of pairs rather than two
    /// arrays, so the inner loop makes one indexed access per coefficient instead
    /// of two.
    struct Reciprocal: Sendable {
        /// What one coefficient's factor becomes.
        struct Entry: Sendable {
            /// `floor(2^reciprocalBits / factor) + 1`.
            ///
            /// Wider than the scale, because a factor of 1 — which quality 100
            /// produces — makes this `2^32 + 1`.
            let multiplier: UInt64
            /// `factor / 2`, the round-to-nearest addend.
            let addend: UInt32
        }

        private let entries: [Entry]

        init(entries: [Entry]) {
            self.entries = entries
        }

        /// The table as two arrays of 32-bit values, or nil if a multiplier
        /// does not fit one.
        ///
        /// The form a vector kernel wants: eight multipliers to a register,
        /// where the paired 64-bit entries above are laid out for a scalar
        /// loop.
        ///
        /// Only a factor of 1 has a multiplier too wide — `2^32 + 1` — and
        /// it is given another pair that divides by one as exactly. With a
        /// multiplier of `2^32 - 1` and an addend of 1 the kernel computes
        /// `(c + 1) * (2^32 - 1) >> 32`, which is `c + 1` less a fraction
        /// between zero and one, floored: `c`. A factor of 1 is not rare.
        /// The standard luminance table has one from quality 95 up, and
        /// without this every such image went the slow way round.
        var narrowed: (multipliers: [UInt32], addends: [UInt32])? {
            var multipliers: [UInt32] = []
            var addends: [UInt32] = []
            multipliers.reserveCapacity(64)
            addends.reserveCapacity(64)
            for entry: Entry in self.entries {
                if let multiplier: UInt32 = .init(exactly: entry.multiplier) {
                    multipliers.append(multiplier)
                    addends.append(entry.addend)
                } else if entry.multiplier == 1 << 32 + 1, entry.addend == 0 {
                    multipliers.append(.max)
                    addends.append(1)
                } else {
                    return nil
                }
            }
            return (multipliers, addends)
        }

        /// Runs `body` on the 64 entries, without a bounds check per access.
        func withUnsafeEntries<T>(_ body: (UnsafeBufferPointer<Entry>) -> T) -> T {
            self.entries.withUnsafeBufferPointer(body)
        }
    }

    /// Returns this table with its two frequency axes exchanged.
    ///
    /// Required by any transform that transposes an image. Moving a
    /// coefficient from horizontal frequency `u` to vertical frequency `u`
    /// without moving its quantization factor with it would dequantize it by
    /// the wrong number.
    ///
    /// The mistake hides well: the Annex K *chrominance* table is symmetric, so
    /// chroma looks perfect while luminance — whose table is not symmetric,
    /// with 11 against 12 in the very first off-diagonal pair — comes out
    /// subtly wrong everywhere.
    public func transposed() -> Self {
        var factors: [UInt16] = .init(repeating: 0, count: 64)
        for v: Int in 0 ..< 8 {
            for u: Int in 0 ..< 8 {
                factors[u << 3 | v] = self.factors[v << 3 | u]
            }
        }
        return .init(factors: factors, target: self.target, precision: self.precision)
    }
}
