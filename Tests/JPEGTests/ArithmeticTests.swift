import Foundation
import Testing

@testable import JPEG

/// Covers the arithmetic entropy coder of T.81 Annex D.
///
/// The important test here is not the round trip. Encoder and decoder that
/// share a misreading of the standard round-trip perfectly and interoperate
/// with nothing — which is exactly what happened during development, and was
/// only caught by decoding a file this library did not produce.
///
/// So `ref-arith.jpg` is a fixture written by libjpeg, and decoding it
/// correctly is the claim that actually matters.
struct ArithmeticTests {
    private static func resource(_ name: String, _ ext: String) throws -> [UInt8] {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/\(name)", withExtension: ext)
        )
        return .init(try Data(contentsOf: url))
    }

    /// The coder must be its own inverse over an arbitrary decision sequence.
    @Test(arguments: [0, 1, 8, 15, 16])
    func coderRoundTripsAtEveryBias(_ bias: Int) {
        var seed: UInt64 = 0x2545_F491_4F6C_DD1D
        func random() -> Int {
            seed ^= seed << 13
            seed ^= seed >> 7
            seed ^= seed << 17
            return .init(seed >> 60)
        }

        var decisions: [(context: Int, bit: Int)] = []
        for _ in 0 ..< 20000 {
            decisions.append((context: random() & 7, bit: random() < bias ? 0 : 1))
        }

        var encoder: JPEG.Arithmetic.Encoder = .init()
        var writing: [JPEG.Arithmetic.Context] = .init(repeating: 0, count: 8)
        for decision: (context: Int, bit: Int) in decisions {
            encoder.encode(&writing[decision.context], decision.bit)
        }
        let bytes: [UInt8] = encoder.finish()

        var decoder: JPEG.Arithmetic.Decoder = .init(bytes)
        var reading: [JPEG.Arithmetic.Context] = .init(repeating: 0, count: 8)
        for decision: (context: Int, bit: Int) in decisions {
            #expect(decoder.decode(&reading[decision.context]) == decision.bit)
        }
    }

    /// The decisive test: a file this library did not write.
    @Test
    func decodesAReferenceImage() throws {
        let image: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource("ref-arith", "jpg")
        )
        #expect(image.layout.process == .extended(coding: .arithmetic, differential: false))

        let reference: [UInt8] = try Self.resource("ref-arith", "rgb")
        var deviation: Int = 0
        for y: Int in 0 ..< image.height {
            for x: Int in 0 ..< image.width {
                let color: JPEG.RGB = JPEG.YCbCr(
                    y: .init(image[x: x, y: y, 0]),
                    cb: .init(image[x: x, y: y, 1]),
                    cr: .init(image[x: x, y: y, 2])
                ).rgb
                let base: Int = (y * image.width + x) * 3
                for (k, sample): (Int, UInt8) in [color.r, color.g, color.b].enumerated() {
                    deviation = max(deviation, abs(.init(sample) - .init(reference[base + k])))
                }
            }
        }
        // The same bound the Huffman fixtures meet: this is ordinary inverse
        // transform rounding, not coder disagreement.
        #expect(deviation <= 4, "worst-case deviation from libjpeg's decode was \(deviation)")
    }

    /// The same, for the progressive process, which codes four kinds of
    /// scan where the sequential one codes one.
    ///
    /// `ref-arith-prog.jpg` is `ref-arith.jpg` put through libjpeg-turbo's
    /// `jpegtran -arithmetic -progressive`, which recodes a file's
    /// coefficients and does not change them. So the two must decode to
    /// the same samples exactly, and before this library read the scans of
    /// a progressive arithmetic frame for what they are it decoded this
    /// one, without complaint, to noise.
    @Test
    func decodesAProgressiveReferenceImage() throws {
        let progressive: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource("ref-arith-prog", "jpg")
        )
        #expect(
            progressive.layout.process == .progressive(coding: .arithmetic, differential: false)
        )
        let sequential: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource("ref-arith", "jpg")
        )
        #expect(progressive.values == sequential.values)
    }

    /// A progressive arithmetic file of this library's own: a progressive
    /// frame, more than one scan, and the coefficients the Huffman coder
    /// is given, with restart intervals and without.
    @Test(arguments: ["full", "gray", "subsampled", "wide"], [0, 3])
    func codesProgressiveScans(_ name: String, _ restartInterval: Int) throws {
        let source: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource(name, "jpg")
        )

        var huffman: [UInt8] = []
        try source.compress(stream: &huffman, quality: 90)
        var arithmetic: [UInt8] = []
        try source.compress(
            stream: &arithmetic, quality: 90, restartInterval: restartInterval,
            progressive: true, arithmetic: true
        )

        // SOF10 is progressive, arithmetic coded.
        var frames: [UInt8] = []
        var scans: Int = 0
        var restarts: Int = 0
        var i: Int = 2
        while i + 3 < arithmetic.count, arithmetic[i] == 0xFF {
            let marker: UInt8 = arithmetic[i + 1]
            let length: Int = .init(arithmetic[i + 2]) << 8 | .init(arithmetic[i + 3])
            if 0xC0 ... 0xCF ~= marker, ![0xC4, 0xC8, 0xCC].contains(marker) {
                frames.append(marker)
            }
            restarts += marker == 0xDD ? 1 : 0
            i += 2 + length
            if marker == 0xDA {
                scans += 1
                // The entropy coded data, as far as the next marker that is
                // not a restart.
                while i + 1 < arithmetic.count,
                    !(arithmetic[i] == 0xFF && arithmetic[i + 1] != 0
                        && !(0xD0 ... 0xD7 ~= arithmetic[i + 1]))
                {
                    i += 1
                }
            }
        }
        #expect(frames == [0xCA])
        #expect(scans == source.layout.progression().count)
        #expect(restarts == (restartInterval > 0 ? 1 : 0))

        let a: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(huffman)
        let b: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(arithmetic)
        #expect(a.values == b.values, "\(name): arithmetic and Huffman decodes differ")
    }

    /// A sequential arithmetic file with restart intervals says how long
    /// they are, which a decoder cannot otherwise know.
    @Test(arguments: ["full", "subsampled"])
    func codesRestartIntervals(_ name: String) throws {
        let source: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource(name, "jpg")
        )
        var plain: [UInt8] = []
        try source.compress(stream: &plain, quality: 90, arithmetic: true)
        var restarting: [UInt8] = []
        try source.compress(stream: &restarting, quality: 90, restartInterval: 2, arithmetic: true)
        #expect(restarting != plain)

        let a: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(plain)
        let b: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(restarting)
        #expect(a.values == b.values)
    }

    @Test(arguments: ["full", "gray", "subsampled", "wide"])
    func codesTheSameCoefficientsAsHuffman(_ name: String) throws {
        let source: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(
            Self.resource(name, "jpg")
        )

        var huffman: [UInt8] = []
        try source.compress(stream: &huffman, quality: 90)
        var arithmetic: [UInt8] = []
        try source.compress(stream: &arithmetic, quality: 90, arithmetic: true)

        // SOF9 is extended sequential, arithmetic coded.
        var frame: Int?
        for i: Int in 0 ..< arithmetic.count - 1
        where arithmetic[i] == 0xFF && 0xC0 ... 0xCF ~= arithmetic[i + 1]
            && ![0xC4, 0xC8, 0xCC].contains(arithmetic[i + 1])
        {
            frame = i
            break
        }
        #expect(arithmetic[try #require(frame) + 1] == 0xC9)

        // Entropy coding does not touch the coefficients, so the two files must
        // decode to exactly the same samples.
        let a: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(huffman)
        let b: JPEG.Data.Rectangular<JPEG.Common> = try .decompress(arithmetic)
        #expect(a.values == b.values, "\(name): arithmetic and Huffman decodes differ")

        // And it should be smaller, which is the only reason to use it.
        #expect(
            arithmetic.count < huffman.count,
            "\(name): arithmetic \(arithmetic.count) vs Huffman \(huffman.count)"
        )
    }
}
