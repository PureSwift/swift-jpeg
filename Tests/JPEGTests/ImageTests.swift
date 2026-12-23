import Foundation
import Testing

@testable import JPEG

/// Covers the one-call pixel API: ``JPEG/decode(_:as:scale:)``,
/// ``JPEG/encode(_:options:)`` and ``JPEG/inspect(_:)``.
///
/// These calls are a way of reaching the codec, not a second codec, so most of
/// what is checked here is agreement: the pixels they produce have to be the
/// pixels the three tiers produce, exactly, and the bytes they write have to
/// be the bytes the tiers write. Whether those pixels are *right* is what the
/// decode and encode suites establish against reference images; holding this
/// API to equality with the tiers inherits all of that, and it is also the
/// invariant any faster path put behind these calls has to keep.
struct ImageTests {
    /// Every fixture, so that every process and sampling mode the tiers are
    /// tested on reaches these calls too.
    static let fixtures: [String] = [
        "gray", "aligned-gray", "full", "aligned", "subsampled", "wide", "restarts",
        "progressive", "progressive-gray", "ref-arith",
    ]

    static let formats: [JPEG.PixelFormat] = [.rgb, .bgr, .rgba, .bgra, .argb, .abgr]

    private static func resource(_ name: String) throws -> [UInt8] {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/\(name)", withExtension: "jpg"),
            "missing test resource \(name).jpg"
        )
        return .init(try Data(contentsOf: url))
    }

    /// The tiered decode, flattened to r, g, b bytes.
    private static func tiered(_ bytes: [UInt8], scale: Int = 8) throws -> [UInt8] {
        let spectral: JPEG.Data.Spectral<JPEG.Common> = try .decompress(bytes)
        return spectral.rectangular(scale: scale).unpack(as: JPEG.RGB.self).flatMap {
            [$0.r, $0.g, $0.b]
        }
    }

    /// A deterministic color image with enough structure to make chroma
    /// subsampling and the quantizer do real work.
    private static func picture(width: Int, height: Int) -> [UInt8] {
        var pixels: [UInt8] = []
        pixels.reserveCapacity(width * height * 3)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                pixels.append(.init(truncatingIfNeeded: x * 255 / width))
                pixels.append(.init(truncatingIfNeeded: y * 255 / height))
                pixels.append(.init(truncatingIfNeeded: (x * 7) ^ (y * 5)))
            }
        }
        return pixels
    }

    // MARK: decoding

    @Test(arguments: ImageTests.fixtures)
    func decodesToTheSamePixelsAsTheTiers(_ name: String) throws {
        let bytes: [UInt8] = try Self.resource(name)
        let expected: [UInt8] = try Self.tiered(bytes)

        // Not every fixture is the same size: the aligned ones are whole
        // blocks on purpose.
        let size: (x: Int, y: Int) = try JPEG.Data.Rectangular<JPEG.Common>
            .decompress(bytes).size

        let image: JPEG.Image = try JPEG.decode(bytes)
        #expect(image.width == size.x)
        #expect(image.height == size.y)
        #expect(image.stride == size.x * 3)
        #expect(image.pixels == expected)
    }

    /// Every channel order is the same pixels in different places, and alpha
    /// is opaque.
    @Test(arguments: ["full", "subsampled", "gray"], ImageTests.formats)
    func placesChannelsWhereTheFormatSays(_ name: String, _ format: JPEG.PixelFormat) throws {
        let bytes: [UInt8] = try Self.resource(name)
        let expected: [UInt8] = try Self.tiered(bytes)

        let image: JPEG.Image = try JPEG.decode(bytes, as: format)
        #expect(image.pixels.count == 133 * 101 * format.size)

        var mismatches: Int = 0
        for i: Int in 0 ..< 133 * 101 {
            let pixel: Int = i * format.size
            if image.pixels[pixel + format.red] != expected[3 * i]
                || image.pixels[pixel + format.green] != expected[3 * i + 1]
                || image.pixels[pixel + format.blue] != expected[3 * i + 2]
            {
                mismatches += 1
            }
            if let alpha: Int = format.alpha, image.pixels[pixel + alpha] != 0xFF {
                mismatches += 1
            }
        }
        #expect(mismatches == 0)
    }

    /// Gray output is the luminance component, not a conversion of the color.
    @Test(arguments: ["full", "subsampled", "gray", "progressive"])
    func decodesLuminanceForGray(_ name: String) throws {
        let bytes: [UInt8] = try Self.resource(name)
        let expected: [UInt8] = try JPEG.Data.Rectangular<JPEG.Common>
            .decompress(bytes)
            .unpack(as: JPEG.YCbCr.self)
            .map(\.y)

        let image: JPEG.Image = try JPEG.decode(bytes, as: .gray)
        #expect(image.stride == 133)
        #expect(image.pixels == expected)
    }

    /// A padded stride and a padding byte both have to be left exactly as the
    /// caller had them — the two things an output loop most easily tramples.
    @Test(arguments: [JPEG.PixelFormat.rgb, .bgra, .init(size: 4, red: 2, green: 1, blue: 0)])
    func writesOnlyThePixelsOfACallerBuffer(_ format: JPEG.PixelFormat) throws {
        let bytes: [UInt8] = try Self.resource("subsampled")
        let expected: [UInt8] = try Self.tiered(bytes)

        let stride: Int = 133 * format.size + 11
        var buffer: [UInt8] = .init(repeating: 0xA5, count: stride * 101)
        let written: (width: Int, height: Int, metadata: [JPEG.Metadata]) =
            try buffer.withUnsafeMutableBytes {
                try JPEG.decode(bytes, as: format, into: $0, stride: stride)
            }
        #expect(written.width == 133)
        #expect(written.height == 101)

        var mismatches: Int = 0
        for y: Int in 0 ..< 101 {
            for x: Int in 0 ..< 133 {
                let pixel: Int = y * stride + x * format.size
                let source: Int = (y * 133 + x) * 3
                for channel: Int in 0 ..< format.size {
                    let value: UInt8 = buffer[pixel + channel]
                    switch channel {
                    case format.red:    mismatches += value == expected[source] ? 0 : 1
                    case format.green:  mismatches += value == expected[source + 1] ? 0 : 1
                    case format.blue:   mismatches += value == expected[source + 2] ? 0 : 1
                    case format.alpha:  mismatches += value == 0xFF ? 0 : 1
                    default:            mismatches += value == 0xA5 ? 0 : 1
                    }
                }
            }
            for x: Int in 133 * format.size ..< stride where buffer[y * stride + x] != 0xA5 {
                mismatches += 1
            }
        }
        #expect(mismatches == 0)
    }

    /// The array-returning form has no caller bytes to preserve, so a padding
    /// byte there has to be something defined instead.
    @Test
    func zeroesPaddingItAllocated() throws {
        let format: JPEG.PixelFormat = .init(size: 4, red: 0, green: 1, blue: 2)
        let image: JPEG.Image = try JPEG.decode(try Self.resource("full"), as: format)
        #expect(stride(from: 3, to: image.pixels.count, by: 4).allSatisfy {
            image.pixels[$0] == 0
        })
    }

    @Test(arguments: ["subsampled", "full", "progressive"], [1, 2, 4, 5])
    func decodesAtReducedScale(_ name: String, _ scale: Int) throws {
        let bytes: [UInt8] = try Self.resource(name)
        let size: (width: Int, height: Int) = try JPEG.inspect(bytes).size(scale: scale)

        let image: JPEG.Image = try JPEG.decode(bytes, scale: scale)
        #expect(image.width == size.width)
        #expect(image.height == size.height)
        #expect(image.pixels == (try Self.tiered(bytes, scale: scale)))
    }

    /// The lossless process is a different codec behind the same call, and
    /// what it promises is exactness.
    @Test
    func decodesLosslessExactly() throws {
        let (width, height): (Int, Int) = (61, 43)
        let pixels: [UInt8] = Self.picture(width: width, height: height)
        let layout: JPEG.Layout<JPEG.Common> = try .init(
            format: .rgb(82, 71, 66, precision: 8),
            process: .lossless(coding: .huffman, differential: false),
            width: width,
            height: height,
            sampling: .init(repeating: .init(x: 1, y: 1), count: 3),
            selectors: .init(repeating: 0, count: 3)
        )
        var bytes: [UInt8] = []
        try JPEG.Data.Lossless<JPEG.Common>(layout: layout, values: pixels.map { .init($0) })
            .compress(stream: &bytes)

        #expect(try JPEG.decode(bytes).pixels == pixels)
        // Scale is meaningless without coefficients, and the result says so
        // by its size rather than by failing.
        let scaled: JPEG.Image = try JPEG.decode(bytes, scale: 4)
        #expect(scaled.width == width)
        #expect(scaled.pixels == pixels)
        #expect(try JPEG.inspect(bytes).size(scale: 4) == (width, height))
    }

    // MARK: inspecting

    @Test(arguments: zip(
        ["gray", "full", "wide", "subsampled", "progressive"],
        [JPEG.Subsampling.gray, .s444, .s422, .s420, .s420]
    ))
    func inspectsWithoutDecoding(_ name: String, _ subsampling: JPEG.Subsampling) throws {
        let bytes: [UInt8] = try Self.resource(name)
        let info: JPEG.Info = try JPEG.inspect(bytes)
        let spectral: JPEG.Data.Spectral<JPEG.Common> = try .decompress(bytes)

        #expect(info.width == 133)
        #expect(info.height == 101)
        #expect(info.precision == 8)
        #expect(info.process == spectral.layout.process)
        #expect(info.subsampling == subsampling)
        #expect(info.size() == (133, 101))

        // Reading the headers must not depend on anything after them.
        let headers: [UInt8] = .init(bytes.prefix(bytes.count / 4))
        #expect(throws: Never.self) {
            try JPEG.inspect(headers)
        }
    }

    @Test
    func inspectRejectsWhatIsNotAJPEG() {
        #expect(throws: JPEG.Failure.self) {
            try JPEG.inspect([0x89, 0x50, 0x4E, 0x47])
        }
        #expect(throws: JPEG.Failure.self) {
            try JPEG.inspect([0xFF, 0xD8, 0xFF, 0xD9])
        }
    }

    // MARK: encoding

    /// The same bytes the tiers write when driven by hand, which is what the
    /// benchmark and every caller before this API had to do.
    @Test(arguments: [JPEG.Subsampling.s444, .s422, .s420])
    func encodesTheSameBytesAsTheTiers(_ subsampling: JPEG.Subsampling) throws {
        let (width, height): (Int, Int) = (133, 101)
        let pixels: [UInt8] = Self.picture(width: width, height: height)

        let layout: JPEG.Layout<JPEG.Common> = try .init(
            format: .ycc(1, 2, 3, precision: 8),
            process: .baseline,
            width: width,
            height: height,
            sampling: [subsampling.luma, .init(x: 1, y: 1), .init(x: 1, y: 1)],
            selectors: [0, 1, 1]
        )
        var values: [UInt16] = []
        for i: Int in 0 ..< width * height {
            let color: JPEG.YCbCr = .init(
                .init(pixels[3 * i], pixels[3 * i + 1], pixels[3 * i + 2])
            )
            values += [.init(color.y), .init(color.cb), .init(color.cr)]
        }
        var expected: [UInt8] = []
        try JPEG.Data.Rectangular<JPEG.Common>(layout: layout, values: values)
            .compress(stream: &expected, quality: 80)

        let image: JPEG.Image = .init(width: width, height: height, format: .rgb, pixels: pixels)
        let encoded: [UInt8] = try JPEG.encode(
            image, options: .init(quality: 80, subsampling: subsampling)
        )
        #expect(encoded == expected)
        #expect(try JPEG.inspect(encoded).subsampling == subsampling)
    }

    /// Channel order, row padding and who owns the buffer are all ways of
    /// presenting the same pixels, so none of them may change a byte.
    @Test(arguments: ImageTests.formats)
    func encodesAnyLayoutOfTheSamePixelsIdentically(_ format: JPEG.PixelFormat) throws {
        let (width, height): (Int, Int) = (67, 45)
        let rgb: [UInt8] = Self.picture(width: width, height: height)
        let expected: [UInt8] = try JPEG.encode(
            .init(width: width, height: height, format: .rgb, pixels: rgb)
        )

        let stride: Int = width * format.size + 5
        var padded: [UInt8] = .init(repeating: 0x3C, count: stride * height)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                let pixel: Int = y * stride + x * format.size
                let source: Int = (y * width + x) * 3
                padded[pixel + format.red] = rgb[source]
                padded[pixel + format.green] = rgb[source + 1]
                padded[pixel + format.blue] = rgb[source + 2]
            }
        }

        let image: JPEG.Image = .init(
            width: width, height: height, format: format, stride: stride, pixels: padded
        )
        #expect(try JPEG.encode(image) == expected)

        var borrowed: [UInt8] = []
        try padded.withUnsafeBytes {
            try JPEG.encode(
                pixels: $0, width: width, height: height, stride: stride, format: format,
                stream: &borrowed
            )
        }
        #expect(borrowed == expected)
    }

    /// An encode followed by a decode comes back close, at every option that
    /// changes how the image is coded rather than what is in it.
    @Test(arguments: [
        JPEG.EncodeOptions(quality: 90, subsampling: .s444),
        .init(quality: 90, subsampling: .s422),
        .init(quality: 90, subsampling: .s420),
        .init(quality: 90, subsampling: .s420, progressive: true),
        .init(quality: 90, subsampling: .s420, arithmetic: true),
        .init(quality: 90, subsampling: .s420, restartInterval: 5),
        .init(quality: 90, subsampling: .s420, optimizeHuffman: true),
    ])
    func roundTrips(_ options: JPEG.EncodeOptions) throws {
        // A real photograph's pixels, so the error bound means what it means
        // for the decode suite.
        let source: JPEG.Image = try JPEG.decode(try Self.resource("full"))
        let decoded: JPEG.Image = try JPEG.decode(try JPEG.encode(source, options: options))

        #expect(decoded.width == source.width)
        #expect(decoded.height == source.height)

        var total: Int = 0
        for (a, b): (UInt8, UInt8) in zip(source.pixels, decoded.pixels) {
            total += abs(Int(a) - Int(b))
        }
        let mean: Double = Double(total) / Double(source.pixels.count)
        // Subsampled chroma costs more than full, but either is a few counts;
        // a wrong channel order or a misplaced plane is tens.
        #expect(mean < (options.subsampling == .s444 ? 2.0 : 4.0), "mean error \(mean)")
    }

    /// Optimized tables change how the coefficients are coded and nothing
    /// about them, so the file gets smaller and the image does not move.
    @Test
    func optimizedTablesAreSmallerAndDecodeIdentically() throws {
        let source: JPEG.Image = try JPEG.decode(try Self.resource("full"))
        let standard: [UInt8] = try JPEG.encode(source)
        let optimized: [UInt8] = try JPEG.encode(source, options: .init(optimizeHuffman: true))

        #expect(optimized.count < standard.count)
        #expect(try JPEG.decode(optimized).pixels == (try JPEG.decode(standard).pixels))
    }

    /// Gray pixels make a one-component file whatever was asked for, and
    /// asking for gray from color keeps exactly the luminance.
    @Test
    func encodesGray() throws {
        let (width, height): (Int, Int) = (67, 45)
        let rgb: [UInt8] = Self.picture(width: width, height: height)
        let luminance: [UInt8] = (0 ..< width * height).map {
            JPEG.YCbCr(.init(rgb[3 * $0], rgb[3 * $0 + 1], rgb[3 * $0 + 2])).y
        }

        let fromGray: [UInt8] = try JPEG.encode(
            .init(width: width, height: height, format: .gray, pixels: luminance),
            options: .init(subsampling: .s420)
        )
        let fromColor: [UInt8] = try JPEG.encode(
            .init(width: width, height: height, format: .rgb, pixels: rgb),
            options: .init(subsampling: .gray)
        )
        #expect(try JPEG.inspect(fromGray).subsampling == .gray)
        #expect(fromGray == fromColor)
    }

    /// Metadata rides on the image through both calls without being asked.
    @Test
    func carriesMetadata() throws {
        var image: JPEG.Image = .init(
            width: 16, height: 16, format: .gray, pixels: .init(repeating: 90, count: 256)
        )
        image.metadata = [.jfif(.init(density: (300, 300), unit: .inches))]
        let encoded: [UInt8] = try JPEG.encode(
            image, options: .init(metadata: [.comment(data: [0x68, 0x69])])
        )

        let decoded: JPEG.Image = try JPEG.decode(encoded, as: .gray)
        guard case .jfif(let jfif)? = decoded.metadata.first else {
            Issue.record("no JFIF segment came back")
            return
        }
        #expect(jfif.density == (300, 300))
        guard case .comment(data: let comment)? = decoded.metadata.last else {
            Issue.record("no comment came back")
            return
        }
        #expect(comment == [0x68, 0x69])
        #expect(try JPEG.inspect(encoded).metadata.count == decoded.metadata.count)
    }
}
