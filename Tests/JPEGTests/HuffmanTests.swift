import Testing

@testable import JPEG

/// Covers canonical Huffman code construction against the example tables in
/// T.81 Annex K, which almost every real encoder ships verbatim.
struct HuffmanTests {
    /// The typical luminance DC table, T.81 Table K.3.
    ///
    /// One 2-bit code, five 3-bit codes, then one code at each length from 4
    /// through 9 — twelve symbols covering the magnitude categories.
    private static let luminanceDC: (counts: [Int], values: [UInt8]) = (
        counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    )

    private static func table(
        _ definition: (counts: [Int], values: [UInt8])
    ) throws -> JPEG.Table.Huffman {
        try .init(counts: definition.counts, values: definition.values, target: 0, class: .dc)
    }

    /// The canonical assignment for Table K.3, derived by hand from T.81 Annex
    /// C: codes are handed out shortest first, incrementing within a length and
    /// shifting left when the length grows.
    ///
    /// Symbol 0 is `00`; symbols 1 through 5 are `010` through `110`; then one
    /// symbol per length, each a run of ones followed by a zero.
    @Test(arguments: [
        (0b00, 2, UInt8(0)),
        (0b010, 3, UInt8(1)),
        (0b011, 3, UInt8(2)),
        (0b100, 3, UInt8(3)),
        (0b101, 3, UInt8(4)),
        (0b110, 3, UInt8(5)),
        (0b1110, 4, UInt8(6)),
        (0b11110, 5, UInt8(7)),
        (0b111110, 6, UInt8(8)),
        (0b1111110, 7, UInt8(9)),
        (0b11111110, 8, UInt8(10)),
        (0b111111110, 9, UInt8(11)),
    ])
    func decodesCanonicalCodes(_ code: Int, _ length: Int, _ expected: UInt8) throws {
        let table: JPEG.Table.Huffman = try Self.table(Self.luminanceDC)

        // Left-align the code in a 24-bit buffer so the reader sees it first.
        let padded: Int = code << (24 - length)
        var bits: JPEG.Bitstream = .init([
            .init(truncatingIfNeeded: padded >> 16),
            .init(truncatingIfNeeded: padded >> 8),
            .init(truncatingIfNeeded: padded),
        ])

        #expect(try table.symbol(from: &bits) == expected)
        #expect(bits.bit == length, "consumed \(bits.bit) bits, expected \(length)")
    }

    @Test
    func decodesConsecutiveSymbols() throws {
        let table: JPEG.Table.Huffman = try Self.table(Self.luminanceDC)
        // 00 | 010 | 011 packed into one byte.
        var bits: JPEG.Bitstream = .init([0b00_010_011])

        #expect(try table.symbol(from: &bits) == 0)
        #expect(try table.symbol(from: &bits) == 1)
        #expect(try table.symbol(from: &bits) == 2)
    }

    @Test
    func rejectsOverfullCodeSpace() {
        // Three codes of length 1 cannot be prefix-free — only two exist.
        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try JPEG.Table.Huffman(
                counts: [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                values: [0, 1, 2],
                target: 0,
                class: .dc
            )
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.ParsingError.namespace)
    }

    @Test
    func rejectsSymbolCountMismatch() {
        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try JPEG.Table.Huffman(
                counts: [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                values: [0],
                target: 0,
                class: .dc
            )
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.ParsingError.namespace)
    }

    @Test
    func rejectsUnassignedCode() throws {
        let table: JPEG.Table.Huffman = try Self.table(Self.luminanceDC)
        // Table K.3's longest code is nine bits; a run of sixteen ones matches
        // nothing and must be reported rather than silently returning a symbol.
        var bits: JPEG.Bitstream = .init([0xFF, 0xFF, 0xFF])

        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try table.symbol(from: &bits)
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.DecodingError.namespace)
    }

    @Test
    func parsesSegmentWithTwoTables() throws {
        // Two definitions back to back: a DC table in slot 0 and an AC table in
        // slot 1, each with a single one-bit code.
        var data: [UInt8] = []
        for (selector, symbol): (UInt8, UInt8) in [(0x00, 0xAA), (0x11, 0xBB)] {
            data.append(selector)
            data.append(contentsOf: [1] + [UInt8](repeating: 0, count: 15))
            data.append(symbol)
        }

        let tables: [JPEG.Table.Huffman] = try JPEG.Table.Huffman.parse(data)
        #expect(tables.count == 2)
        #expect(tables[0].class == .dc)
        #expect(tables[0].target == 0)
        #expect(tables[1].class == .ac)
        #expect(tables[1].target == 1)

        var bits: JPEG.Bitstream = .init([0x00])
        #expect(try tables[0].symbol(from: &bits) == 0xAA)
    }

    @Test
    func rejectsInvalidTableClass() {
        var data: [UInt8] = [0x20]
        data.append(contentsOf: [UInt8](repeating: 0, count: 16))

        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try JPEG.Table.Huffman.parse(data)
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.ParsingError.namespace)
    }

    /// A table that assigns a symbol no code has to refuse to encode it.
    ///
    /// Silently skipping it would desynchronize everything after it, so the
    /// failure would surface as a corrupt image rather than as an error — which
    /// is what happened with 12-bit samples, whose magnitude categories run past
    /// the eleven the Annex K DC table covers.
    ///
    /// Worth stating as a unit test rather than trusting a round trip to find:
    /// no fixture in this suite reaches an unassigned symbol, so breaking this
    /// guard changes nothing anywhere else.
    @Test
    func refusesUnassignedSymbol() throws {
        let table: JPEG.Table.Huffman = try .standard(.luminance, class: .dc, target: 0)
        let encoder: JPEG.Table.Huffman.Encoder = table.encoder()

        // Categories 0 through 11 are what the standard table carries.
        #expect(encoder.encodes(11))
        #expect(!encoder.encodes(12))

        var bits: JPEG.BitstreamWriter = .init()
        try encoder.encode(11, to: &bits)

        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            try encoder.encode(12, to: &bits)
        }
        #expect(failure?.stage == JPEG.EncodingError.namespace)
    }

    /// Statistics skewed enough that an unconstrained code would run past
    /// sixteen bits still have to produce a table, with every symbol in it.
    ///
    /// Each frequency is double the one before, which is the worst case for
    /// depth: every merge joins the running total to the next symbol alone,
    /// so thirty symbols make a tree thirty levels deep. The construction
    /// then has to push fourteen levels of it back under the limit, and the
    /// symbols that were down there must come back with codes.
    ///
    /// Doubling and not a Fibonacci sequence, which looks like the same idea
    /// and is not: with the reserved symbol's count of one added, a Fibonacci
    /// sequence builds two trees in alternation and reaches only half the
    /// depth, comfortably inside sixteen bits. Written that way first, this
    /// test passed with the defect it is here for still in place.
    ///
    /// No fixture reaches this — they are 133×101, and it takes on the order
    /// of a megapixel for the rarest symbol to be rare enough. It was found by
    /// encoding one progressively, which failed outright.
    @Test
    func limitsOverlongCodesWithoutLosingSymbols() throws {
        var frequencies: [Int] = .init(repeating: 0, count: 256)
        for symbol: Int in 0 ..< 30 {
            // Spread across the byte range, so nothing depends on the symbols
            // being the first thirty.
            frequencies[symbol * 8 + 3] = 1 << symbol
        }

        let table: JPEG.Table.Huffman = try .optimal(
            frequencies: frequencies, target: 0, class: .ac
        )
        let encoder: JPEG.Table.Huffman.Encoder = table.encoder()

        var bits: JPEG.BitstreamWriter = .init()
        var written: [UInt8] = []
        for symbol: Int in 0 ..< 256 {
            let coded: Bool = encoder.encodes(.init(symbol))
            #expect(coded == (frequencies[symbol] > 0), "symbol \(symbol)")
            if coded {
                try encoder.encode(.init(symbol), to: &bits)
                written.append(.init(symbol))
            }
        }
        #expect(written.count == 30)

        // Decodable, and as the symbols that went in: a table can hold every
        // symbol and still have dealt the codes out to the wrong ones.
        var reader: JPEG.Bitstream = .init(bits.finish())
        var read: [UInt8] = []
        for _: UInt8 in written {
            read.append(try table.symbol(from: &reader))
        }
        #expect(read == written)
    }
}
