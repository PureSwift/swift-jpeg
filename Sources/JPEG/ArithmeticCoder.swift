extension JPEG.Arithmetic {
    /// The arithmetic decoder of T.81 §D.2.
    ///
    /// An interval subdivision coder. The register `a` holds the width of the
    /// current probability interval and `c` the offset into it; each decision
    /// splits `a` in proportion to the context's estimate, and whichever
    /// subinterval `c` lands in is the symbol. When `a` grows too small to
    /// subdivide meaningfully it is renormalized, which is where fresh input
    /// bits enter.
    public struct Decoder {
        private let bytes: [UInt8]
        private var index: Int
        /// The interval width.
        private var a: Int32
        /// The offset within it.
        private var c: Int32
        /// Bits remaining before more input is needed.
        private var ct: Int
        /// Whether a marker has been reached.
        ///
        /// Unlike Huffman coding, running into a marker mid-stream is legal
        /// here: the convention is to keep supplying zero bytes until decoding
        /// finishes, because the coder can consume more bits than were actually
        /// written.
        private var exhausted: Bool
        /// The estimation machine, a state to a word. See `packed`.
        private let states: UnsafePointer<UInt32>

        public init(_ bytes: [UInt8]) {
            self.bytes = bytes
            self.index = 0
            self.a = 0
            self.c = 0
            self.ct = -16
            self.exhausted = false
            self.states = JPEG.Arithmetic.packed
        }

        /// Reads the next byte, unstuffing and stopping at a marker.
        @inline(never)
        fileprivate mutating func byte() -> Int32 {
            guard !self.exhausted, self.index < self.bytes.count else {
                self.exhausted = true
                return 0
            }
            var value: UInt8 = self.bytes[self.index]
            self.index += 1

            guard value == 0xFF else {
                return .init(value)
            }
            // A run of 0xFF is padding; what follows decides whether this is a
            // stuffed literal or the end of the data.
            while self.index < self.bytes.count, self.bytes[self.index] == 0xFF {
                self.index += 1
            }
            guard self.index < self.bytes.count else {
                self.exhausted = true
                return 0
            }
            value = self.bytes[self.index]
            self.index += 1
            guard value == 0x00 else {
                self.exhausted = true
                return 0
            }
            return 0xFF
        }

        /// The interval, the offset and the count of bits left of the byte
        /// last taken: what a decision reads and writes.
        ///
        /// Apart from the rest of the decoder for the reason the encoder's
        /// are apart from the rest of it: see
        /// ``JPEG/Arithmetic/Encoder/Registers``.
        struct Registers {
            var a: Int32
            var c: Int32
            var ct: Int
            let states: UnsafePointer<UInt32>

            /// Decodes one binary decision in the given context, taking
            /// from `coder` each byte that falls due.
            @inline(__always)
            mutating func decode(_ context: inout Context, from coder: inout Decoder) -> Int {
                // Renormalize first, per D.2.6, pulling in input as needed.
                while self.a < 0x8000 {
                    self.ct &-= 1
                    if self.ct < 0 {
                        self.c = self.c &<< 8 | coder.byte()
                        self.ct &+= 8
                        if self.ct < 0 {
                            self.ct &+= 1
                            if self.ct == 0 {
                                // Two initial bytes are in; the interval is now
                                // meaningful.
                                self.a = 0x8000
                            }
                        }
                    }
                    self.a &<<= 1
                }

                // The sense *before* any update. The decoded symbol is defined
                // relative to it, and the conditional exchange can flip the stored
                // sense independently — so reading the answer back out of the new
                // context gives the wrong bit exactly when the exchange fires.
                let sense: UInt8 = context & 0x80
                let more: Int = .init(sense >> 7)
                let less: Int = more ^ 1
                let state: UInt32 = self.states[.init(context & 0x7F)]
                let qe: Int32 = .init(truncatingIfNeeded: state & 0xFFFF)

                // What the context becomes after each kind of symbol. The less
                // probable one's successor carries the exchange in its high bit.
                var afterLess: UInt8 {
                    sense ^ .init(truncatingIfNeeded: state &>> 24)
                }
                var afterMore: UInt8 {
                    sense | .init(truncatingIfNeeded: state &>> 16)
                }

                var temp: Int32 = self.a &- qe
                self.a = temp
                temp &<<= Int32(truncatingIfNeeded: self.ct)

                if self.c >= temp {
                    self.c &-= temp
                    // The offset fell in the lower subinterval. That normally means
                    // the less probable symbol — unless the interval has shrunk
                    // past the estimate, in which case the roles have exchanged.
                    // The comparison uses the reduced width, so it must happen
                    // before the width is replaced.
                    let exchanged: Bool = self.a < qe
                    self.a = qe
                    context = exchanged ? afterMore : afterLess
                    return exchanged ? more : less
                }

                if self.a < 0x8000 {
                    let exchanged: Bool = self.a < qe
                    context = exchanged ? afterLess : afterMore
                    return exchanged ? less : more
                }

                // The interval is still wide enough to subdivide again, so nothing
                // is renormalized and nothing re-estimated.
                return more
            }
        }

        /// The decoder's ``Registers``, to be held by a loop of decisions
        /// and set again after it. Between the two the decoder's own are
        /// stale, and nothing but ``Registers/decode(_:from:)`` may be asked
        /// of it.
        var registers: Registers {
            @inline(__always)
            get {
                .init(a: self.a, c: self.c, ct: self.ct, states: self.states)
            }
            @inline(__always)
            set {
                self.a = newValue.a
                self.c = newValue.c
                self.ct = newValue.ct
            }
        }

        /// Decodes one binary decision in the given context.
        @inline(__always)
        public mutating func decode(_ context: inout Context) -> Int {
            var registers: Registers = self.registers
            let value: Int = registers.decode(&context, from: &self)
            self.registers = registers
            return value
        }
    }
}

extension JPEG.Arithmetic {
    /// The arithmetic encoder of T.81 §D.1.
    ///
    /// The mirror of the decoder, with one complication it does not have:
    /// output carries. Adding to the offset register can propagate a carry into
    /// bytes already produced, so a byte cannot be released until it is known
    /// that nothing will change it. Pending `0xFF` bytes are stacked and
    /// pending zeros counted, and both are resolved when the next definite byte
    /// arrives.
    public struct Encoder {
        private var bytes: [UInt8]
        private var a: Int32
        private var c: Int32
        private var ct: Int
        /// The byte awaiting release, or negative if there is none yet.
        private var buffer: Int
        /// Stacked `0xFF` bytes, which a carry would turn into zeros.
        private var stacked: Int
        /// Pending zero bytes.
        private var zeros: Int
        /// The estimation machine, a state to a word. See `packed`.
        private let states: UnsafePointer<UInt32>

        public init() {
            self.bytes = []
            self.a = 0x10000
            self.c = 0
            self.ct = 11
            self.buffer = -1
            self.stacked = 0
            self.zeros = 0
            self.states = JPEG.Arithmetic.packed
        }

        private mutating func emit(_ value: UInt8) {
            self.bytes.append(value)
            // Byte stuffing, exactly as in Huffman-coded data: a literal 0xFF
            // is followed by a zero so it cannot be read as a marker.
            if value == 0xFF {
                self.bytes.append(0x00)
            }
        }

        private mutating func flushZeros() {
            while self.zeros > 0 {
                self.bytes.append(0x00)
                self.zeros -= 1
            }
        }

        /// Releases the pending byte, incremented by a carry.
        private mutating func carry() {
            if self.buffer >= 0 {
                self.flushZeros()
                self.emit(.init(truncatingIfNeeded: self.buffer + 1))
            }
            // The carry turns every stacked 0xFF into 0x00.
            self.zeros += self.stacked
            self.stacked = 0
        }

        /// Releases the pending byte unchanged.
        private mutating func settle() {
            if self.buffer == 0 {
                self.zeros += 1
            } else if self.buffer >= 0 {
                self.flushZeros()
                self.emit(.init(truncatingIfNeeded: self.buffer))
            }
            if self.stacked > 0 {
                self.flushZeros()
                while self.stacked > 0 {
                    self.bytes.append(0xFF)
                    self.bytes.append(0x00)
                    self.stacked -= 1
                }
            }
        }

        /// The interval, the offset and the count of shifts left before a
        /// byte is due: what a decision reads and writes.
        ///
        /// Apart from the rest of the encoder so that a loop of decisions
        /// can hold them as its own, in registers, and put them back when it
        /// is done: see ``registers``. The encoder itself is handed to that
        /// loop by address, and what is reached through an address is read
        /// from memory and written back to it for every decision. These
        /// three are the chain each decision waits on the one before for.
        struct Registers {
            var a: Int32
            var c: Int32
            var ct: Int
            let states: UnsafePointer<UInt32>

            /// Encodes one binary decision in the given context, giving
            /// `coder` each byte that falls due.
            @inline(__always)
            mutating func encode(
                _ context: inout Context, _ value: Int, into coder: inout Encoder
            ) {
                let sense: UInt8 = context & 0x80
                let state: UInt32 = self.states[.init(context & 0x7F)]
                let qe: Int32 = .init(truncatingIfNeeded: state & 0xFFFF)

                self.a &-= qe

                if value != .init(sense >> 7) {
                    // The less probable symbol. The interval exchange below
                    // affects only the arithmetic; the state always advances
                    // along the LPS path, because the encoder knows what it
                    // just wrote.
                    if self.a >= qe {
                        self.c &+= self.a
                        self.a = qe
                    }
                    context = sense ^ .init(truncatingIfNeeded: state &>> 24)
                } else {
                    if self.a >= 0x8000 {
                        // Still a usable interval, so nothing to renormalize
                        // and nothing to re-estimate.
                        return
                    }
                    if self.a < qe {
                        self.c &+= self.a
                        self.a = qe
                    }
                    context = sense | .init(truncatingIfNeeded: state &>> 16)
                }

                repeat {
                    self.a &<<= 1
                    self.c &<<= 1
                    self.ct &-= 1
                    if self.ct == 0 {
                        coder.put(self.c &>> 19)
                        self.c &= 0x7FFFF
                        self.ct &+= 8
                    }
                } while self.a < 0x8000
            }
        }

        /// The encoder's ``Registers``, to be held by a loop of decisions
        /// and set again after it. Between the two the encoder's own are
        /// stale, and nothing but ``Registers/encode(_:_:into:)`` may be
        /// asked of it.
        var registers: Registers {
            @inline(__always)
            get {
                .init(a: self.a, c: self.c, ct: self.ct, states: self.states)
            }
            @inline(__always)
            set {
                self.a = newValue.a
                self.c = newValue.c
                self.ct = newValue.ct
            }
        }

        /// Takes the byte, and the carry above it, that eight shifts have
        /// pushed out of the offset.
        @inline(never)
        fileprivate mutating func put(_ temp: Int32) {
            if temp > 0xFF {
                self.carry()
                self.buffer = .init(temp & 0xFF)
            } else if temp == 0xFF {
                self.stacked &+= 1
            } else {
                self.settle()
                self.buffer = .init(temp & 0xFF)
            }
        }

        /// Encodes one binary decision in the given context.
        @inline(__always)
        public mutating func encode(_ context: inout Context, _ value: Int) {
            var registers: Registers = self.registers
            registers.encode(&context, value, into: &self)
            self.registers = registers
        }

        /// Flushes the coder and returns the finished data.
        public mutating func finish() -> [UInt8] {
            // Choose the shortest offset that still lies in the final interval.
            let temp: Int32 = (self.a &- 1 &+ self.c) & Int32(bitPattern: 0xFFFF_0000)
            self.c = temp < self.c ? temp &+ 0x8000 : temp
            self.c <<= Int32(self.ct)

            if self.c & Int32(bitPattern: 0xF800_0000) != 0 {
                self.carry()
            } else {
                self.settle()
            }

            if self.c & 0x7FF_F800 != 0 {
                self.flushZeros()
                self.emit(.init(truncatingIfNeeded: (self.c >> 19) & 0xFF))
                if self.c & 0x7F800 != 0 {
                    self.emit(.init(truncatingIfNeeded: (self.c >> 11) & 0xFF))
                }
            }

            defer {
                self = .init()
            }
            return self.bytes
        }
    }
}
