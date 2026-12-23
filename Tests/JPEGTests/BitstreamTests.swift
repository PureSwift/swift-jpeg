import Testing

@testable import JPEG

/// Covers the bit reader, whose failures are the hardest to diagnose downstream:
/// a single misplaced bit desynchronizes every symbol after it, so the image
/// goes wrong far from the actual mistake.
struct BitstreamTests {
    /// Unstuffing, held against a byte-at-a-time reference over inputs long
    /// enough to reach the eight-byte fast path.
    ///
    /// The hand-written cases below are all shorter than eight bytes, so the
    /// word scan never runs in any of them — it would have been possible to
    /// break it and keep every one of them passing. This is the test that
    /// covers it, and the lengths are chosen to straddle the word boundary in
    /// both directions.
    @Test
    func unstuffingMatchesAByteAtATimeReference() {
        /// The documented semantics, one byte at a time: everything up to and
        /// including a `0xFF` is kept, and the byte after a `0xFF` is dropped
        /// if it is `0x00` and otherwise kept without being examined for
        /// stuffing of its own.
        func reference(_ input: [UInt8]) -> [UInt8] {
            var output: [UInt8] = []
            var i: Int = 0
            while i < input.count {
                var j: Int = i
                while j < input.count, input[j] != 0xFF {
                    j += 1
                }
                guard j < input.count else {
                    output.append(contentsOf: input[i...])
                    break
                }
                output.append(contentsOf: input[i ... j])
                i = j + 1
                if i < input.count {
                    if input[i] != 0x00 {
                        output.append(input[i])
                    }
                    i += 1
                }
            }
            return output
        }

        var state: UInt64 = 0x5DEECE66D
        func random(_ bound: UInt64) -> Int {
            state ^= state >> 12; state ^= state << 25; state ^= state >> 27
            return .init((state &* 2685821657736338717) >> 33 % bound)
        }

        var longest: Int = 0
        for round: Int in 0 ..< 4000 {
            // Lengths from nothing to well past a word, so a run of clean
            // bytes reaches the fast path and a 0xFF lands at every offset
            // within a word across the corpus.
            let count: Int = round % 40
            var input: [UInt8] = []
            for _: Int in 0 ..< count {
                // Weighted towards the bytes that mean something here, with
                // enough clean bytes between them to make whole words skippable.
                switch random(8) {
                case 0:     input.append(0xFF)
                case 1:     input.append(0x00)
                default:    input.append(.init(truncatingIfNeeded: random(254) + 1))
                }
            }

            let expected: [UInt8] = reference(input)
            let bits: JPEG.Bitstream = .init(input)

            #expect(bits.count == expected.count << 3, "length, input \(input)")
            guard bits.count == expected.count << 3 else {
                continue
            }
            for byte: Int in 0 ..< expected.count {
                var reader: JPEG.Bitstream = .init(input)
                reader.advance(byte << 3)
                #expect(
                    reader.peek(8) == .init(expected[byte]),
                    "byte \(byte), input \(input)"
                )
            }
            longest = max(longest, input.count)
        }

        // A corpus that never reached the fast path would pass every
        // assertion above and prove nothing about it.
        #expect(longest >= 16, "the corpus never reached the word scan")

        // The corpus above stops at 39 bytes, so the word scan only ever takes
        // a few steps in a row. This is the shape of a real scan: kilobytes,
        // with a 0xFF rare enough that most runs cross many words.
        var input: [UInt8] = []
        for _: Int in 0 ..< 5000 {
            if random(200) == 0 {
                input.append(0xFF)
                input.append(random(4) == 0 ? 0xD0 : 0x00)
            } else {
                input.append(.init(truncatingIfNeeded: random(255)))
            }
        }

        let expected: [UInt8] = reference(input)
        #expect(expected.count < input.count, "nothing was stuffed")

        var reader: JPEG.Bitstream = .init(input)
        #expect(reader.count == expected.count << 3)
        var actual: [UInt8] = []
        for _: Int in 0 ..< expected.count {
            actual.append(.init(truncatingIfNeeded: reader.peek(8)))
            reader.advance(8)
        }
        #expect(actual == expected)
    }

    @Test
    func removesByteStuffing() {
        // A literal 0xFF in entropy coded data is always written as FF 00. The
        // trailing zero is transport, not data, and must not reach the reader.
        let bits: JPEG.Bitstream = .init([0xFF, 0x00, 0x41])
        #expect(bits.count == 16)
        #expect(bits.peek(16) == 0xFF41)
    }

    @Test
    func removesConsecutiveByteStuffing() {
        let bits: JPEG.Bitstream = .init([0xFF, 0x00, 0xFF, 0x00])
        #expect(bits.count == 16)
        #expect(bits.peek(16) == 0xFFFF)
    }

    @Test
    func leavesUnstuffedDataAlone() {
        let bits: JPEG.Bitstream = .init([0x12, 0x34, 0x56])
        #expect(bits.count == 24)
        #expect(bits.peek(16) == 0x1234)
    }

    @Test
    func readsAcrossByteBoundaries() {
        var bits: JPEG.Bitstream = .init([0b1010_1100, 0b1111_0000])

        #expect(bits.read(3) == 0b101)
        // Straddles the byte boundary: three bits from the first byte and two
        // from the second.
        #expect(bits.read(3) == 0b011)
        #expect(bits.read(4) == 0b0011)
        #expect(bits.read(6) == 0b110000)
    }

    @Test
    func peekDoesNotAdvance() {
        var bits: JPEG.Bitstream = .init([0b1101_0000])
        #expect(bits.peek(4) == 0b1101)
        #expect(bits.peek(4) == 0b1101)
        #expect(bits.read(4) == 0b1101)
        #expect(bits.peek(4) == 0)
    }

    @Test
    func readsMaximumWindowUnaligned() {
        // A 16-bit window starting mid-byte spans three bytes, which is the
        // case the gather has to get right.
        var bits: JPEG.Bitstream = .init([0x0F, 0xFF, 0xF0])
        #expect(bits.read(4) == 0x0)
        #expect(bits.read(16) == 0xFFFF)
    }

    @Test
    func padsPastEndWithZeros() {
        var bits: JPEG.Bitstream = .init([0xFF])
        #expect(bits.read(8) == 0xFF)
        #expect(bits.isExhausted)
        // Reading past the end yields zeros rather than trapping. Truncation is
        // caught by the decoder running out of blocks, not here.
        #expect(bits.read(8) == 0)
    }

    /// The RECEIVE and EXTEND pair of T.81 §F.2.2.1.
    ///
    /// A category of `t` bits encodes `2^t` values: the upper half stored
    /// directly, the lower half offset negative. Category 3 therefore covers
    /// -7 ... -4 and 4 ... 7, and a leading zero bit is what marks the
    /// negative side.
    @Test(arguments: [
        (0b000, -7), (0b001, -6), (0b010, -5), (0b011, -4),
        (0b100, 4), (0b101, 5), (0b110, 6), (0b111, 7),
    ])
    func extendsAmplitudes(_ raw: Int, _ expected: Int) {
        var bits: JPEG.Bitstream = .init([UInt8(raw << 5)])
        #expect(bits.amplitude(category: 3) == expected)
    }

    @Test
    func categoryZeroConsumesNothing() {
        var bits: JPEG.Bitstream = .init([0xFF])
        #expect(bits.amplitude(category: 0) == 0)
        #expect(bits.bit == 0)
    }

    @Test
    func splitsAtRestartMarkers() throws {
        // Two intervals separated by RST0, then RST1.
        let data: [UInt8] = [0x11, 0x22, 0xFF, 0xD0, 0x33, 0xFF, 0xD1, 0x44]
        let intervals: [[UInt8]] = try JPEG.Bitstream.intervals(of: data, restartInterval: 1)

        #expect(intervals.count == 3)
        #expect(intervals[0] == [0x11, 0x22])
        #expect(intervals[1] == [0x33])
        #expect(intervals[2] == [0x44])
    }

    @Test
    func doesNotSplitWithoutRestartInterval() throws {
        let data: [UInt8] = [0x11, 0xFF, 0xD0, 0x22]
        let intervals: [[UInt8]] = try JPEG.Bitstream.intervals(of: data, restartInterval: 0)

        #expect(intervals == [data])
    }

    @Test
    func rejectsOutOfOrderRestartPhase() {
        // Phases must count 0, 1, 2 ... and wrap at 8. Jumping straight to RST3
        // means two intervals were lost, which is exactly what the phase exists
        // to detect.
        let data: [UInt8] = [0x11, 0xFF, 0xD3, 0x22]

        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try JPEG.Bitstream.intervals(of: data, restartInterval: 1)
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.DecodingError.namespace)
    }

    @Test
    func treatsStuffedFFAsDataNotRestart() throws {
        // The reason the lexer keeps stuffing intact: after unstuffing, a
        // literal 0xFF followed by a data byte 0xD0 would be indistinguishable
        // from a restart marker. Here FF 00 is a literal and must not split.
        let data: [UInt8] = [0xFF, 0x00, 0xD0, 0x22]
        let intervals: [[UInt8]] = try JPEG.Bitstream.intervals(of: data, restartInterval: 1)

        #expect(intervals.count == 1)
        #expect(JPEG.Bitstream(intervals[0]).peek(16) == 0xFFD0)
    }

    /// A reader that extracts one bit at a time, to check the real one against.
    ///
    /// Deliberately the slowest possible implementation. Its whole value is that
    /// there is nowhere for a windowing or buffering mistake to hide in it: it
    /// indexes a bit, and past the end it returns zero.
    private struct Reference {
        private let bytes: [UInt8]
        /// The read position, for checking the real reader's own bookkeeping.
        private(set) var position: Int

        init(_ bytes: [UInt8]) {
            self.bytes = bytes
            self.position = 0
        }

        private func bit(at i: Int) -> UInt16 {
            let byte: Int = i >> 3
            guard byte < self.bytes.count else {
                return 0
            }
            return .init((self.bytes[byte] >> (7 - UInt8(i & 7))) & 1)
        }

        func peek(_ count: Int) -> UInt16 {
            var value: UInt16 = 0
            for k: Int in 0 ..< count {
                value = value << 1 | self.bit(at: self.position + k)
            }
            return value
        }

        mutating func advance(_ count: Int) {
            self.position += count
        }
    }

    /// The reader must agree with a bit-at-a-time reference, everywhere.
    ///
    /// The hand-written cases above pin down the behaviour that was thought
    /// about; this one covers the behaviour that was not. It exists because the
    /// obvious optimization for this type is a register-held bit cache — see the
    /// note on `peek` — and the way a cache breaks is at a refill boundary, on
    /// one width out of sixteen, at one offset out of eight. A case-by-case test
    /// will not find that and a decoded image will not either: it will just be
    /// wrong somewhere.
    ///
    /// Reads run past the end of the interval on purpose. Zero padding there is
    /// contract, not an accident — a truncated stream has to decode as far as it
    /// can rather than trap.
    @Test("agrees with a bit-at-a-time reference")
    func differential() {
        var state: UInt64 = 0xB17_5EED
        func next() -> UInt64 {
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            return state &* 2685821657736338717
        }

        for trial: Int in 0 ..< 64 {
            // Short intervals so the walk spends much of its time near and past
            // the end, which is where the padding rule applies.
            let count: Int = 1 + trial % 24
            var raw: [UInt8] = []
            for _ in 0 ..< count {
                // No 0xFF, so unstuffing leaves the bytes alone and the
                // reference sees exactly what the reader does. Stuffing itself is
                // covered by the cases above.
                raw.append(.init(truncatingIfNeeded: next() >> 56) & 0xFE)
            }

            var bits: JPEG.Bitstream = .init(raw)
            var reference: Reference = .init(raw)

            // Walk well past the end.
            var step: Int = 0
            while step < 200 {
                let width: Int = 1 + .init(next() % 16)
                #expect(
                    bits.peek(width) == reference.peek(width),
                    "trial \(trial), step \(step), peek \(width) at bit \(bits.bit)"
                )

                // A peek must not move the position, which is what lets a
                // decoder look at a window before knowing how much of it to
                // consume.
                #expect(bits.peek(width) == reference.peek(width))

                let consumed: Int = 1 + .init(next() % 16)
                #expect(
                    bits.read(consumed) == reference.peek(consumed),
                    "trial \(trial), step \(step), read \(consumed)"
                )
                reference.advance(consumed)
                #expect(bits.bit == reference.position)

                step += 1
            }
        }
    }
}

