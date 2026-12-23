import Foundation
import Testing

@testable import JPEG
import JPEGAccelerate

/// The band decoder must write the pixels the tiers write.
///
/// It is a second implementation of everything after the entropy decoder —
/// the transform to bytes, the upsampling, the colour conversion, the order
/// in which rows are finished — and each of those is a place to be off by a
/// row, a column or a rounding. The tiers are the definition, so every test
/// here decodes twice and compares: once with the band decoder allowed and
/// once with it turned off.
///
/// These extend the accelerated suite because they share its hazard: which
/// kernels are installed, and whether the band decoder runs, are both
/// process-wide. That suite is serialized.
extension AccelerateTests {
    private struct Noise {
        private var state: UInt64

        init(seed: UInt64) {
            self.state = seed
        }

        mutating func next() -> UInt64 {
            self.state ^= self.state >> 12
            self.state ^= self.state << 25
            self.state ^= self.state >> 27
            return self.state &* 2685821657736338717
        }
    }

    /// The three byte kernels as the portable engine defines them and as the
    /// accelerated library installs them.
    private static func kernels() -> (
        portable: (
            JPEG.Kernel.InverseTransformBytes,
            JPEG.Kernel.UpsamplePairsBytes,
            JPEG.Kernel.ColorTransformBytes
        ),
        installed: (
            JPEG.Kernel.InverseTransformBytes,
            JPEG.Kernel.UpsamplePairsBytes,
            JPEG.Kernel.ColorTransformBytes
        )
    ) {
        JPEG.Kernel.reset()
        let portable = (
            JPEG.Kernel.inverseTransformBytes,
            JPEG.Kernel.upsamplePairsBytes,
            JPEG.Kernel.colorTransformBytes
        )
        JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }
        return (
            portable,
            (
                JPEG.Kernel.inverseTransformBytes,
                JPEG.Kernel.upsamplePairsBytes,
                JPEG.Kernel.colorTransformBytes
            )
        )
    }

    /// Decodes with the band decoder allowed or not, through the entry point
    /// that returns an image.
    private static func pixels(
        _ bytes: [UInt8],
        as format: JPEG.PixelFormat,
        bands: Bool
    ) throws -> [UInt8] {
        JPEG.BandDecoder.isEnabled = bands
        defer { JPEG.BandDecoder.isEnabled = true }
        return try JPEG.decode(bytes, as: format).pixels
    }

    /// An image that is flat in places and busy in others, so that a decode
    /// of it meets blocks with nothing but a DC term, blocks with a few
    /// coefficients and blocks with many.
    private static func scene(width: Int, height: Int, seed: UInt64) -> [UInt8] {
        var noise: Noise = .init(seed: seed)
        var pixels: [UInt8] = []
        pixels.reserveCapacity(3 * width * height)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                if (x / 24 + y / 24) & 1 == 0 {
                    pixels += [200, 40, 90]
                } else {
                    let grain: Int = .init(noise.next() >> 40 & 63) - 32
                    pixels.append(.init(clamping: x * 255 / Swift.max(width - 1, 1) + grain))
                    pixels.append(.init(clamping: y * 255 / Swift.max(height - 1, 1) - grain))
                    pixels.append(.init(truncatingIfNeeded: (x * 7) ^ (y * 5)))
                }
            }
        }
        return pixels
    }

    private static func file(
        width: Int,
        height: Int,
        subsampling: JPEG.Subsampling,
        quality: Int = 85,
        restartInterval: Int = 0
    ) throws -> [UInt8] {
        try JPEG.encode(
            .init(
                width: width, height: height, format: .rgb,
                pixels: Self.scene(
                    width: width, height: height, seed: .init(width * 1000 + height)
                )
            ),
            options: .init(
                quality: quality, subsampling: subsampling, restartInterval: restartInterval
            )
        )
    }

    // MARK: kernels

    /// The byte transform against the sixteen-bit one it narrows.
    ///
    /// Against the installed sixteen-bit kernel it is held to equality for
    /// any input at all, since it is the same arithmetic with a different
    /// store: levels and factors far outside what an image holds, where the
    /// intermediate sums wrap, must wrap the same way and clamp the same
    /// way. Against the portable transform it is held to equality for the
    /// inputs an image can hold, which is as far as the portable and the
    /// accelerated transforms agree with each other: one accumulates in 64
    /// bits and the other in 32.
    @Test("byte transform matches the sixteen-bit one")
    func inverseBytes() {
        let (portable, installed) = Self.kernels()
        JPEG.Accelerate.install()
        let wide: JPEG.Kernel.DequantizeInverseTransform? =
            JPEG.Kernel.dequantizeInverseTransform
        JPEG.Kernel.reset()

        var noise: Noise = .init(seed: 0xB17E)
        var mismatches: Int = 0
        var cases: Int = 0

        for round: Int in 0 ..< 6000 {
            // Sparse and dense blocks. One in five is wild: any level under
            // any factor.
            var levels: [Int16] = .init(repeating: 0, count: 64)
            var factors: [UInt16] = .init(repeating: 1, count: 64)
            let dense: Int = [1, 3, 10, 64][round & 3]
            let wild: Bool = round % 5 == 0
            for _: Int in 0 ..< dense {
                let raw: UInt64 = noise.next()
                let z: Int = .init(raw >> 8 & 63)
                if wild {
                    levels[z] = .init(truncatingIfNeeded: raw >> 20)
                    factors[z] = .init(truncatingIfNeeded: raw >> 40)
                } else {
                    // A coefficient within 2048 of zero, as a level and
                    // the factor it was divided by.
                    let factor: Int = .init(raw >> 40 & 0x3F) + 1
                    let coefficient: Int = .init(raw >> 20 & 0xFFF) - 2048
                    levels[z] = .init(coefficient / factor)
                    factors[z] = .init(factor)
                }
            }

            var reference: [UInt8]?
            if let wide: JPEG.Kernel.DequantizeInverseTransform = wide {
                var samples: [UInt16] = .init(repeating: 0, count: 64)
                samples.withUnsafeMutableBufferPointer {
                    wide(levels, factors, 8, $0.baseAddress!)
                }
                reference = samples.map { .init($0) }
            }

            for stride: Int in [8, 11, 32] {
                // Guard bytes everywhere a row is not: the kernel is handed
                // a band and must write eight bytes of eight rows.
                var expected: [UInt8] = .init(repeating: 0xA5, count: stride * 8 + 16)
                var actual: [UInt8] = expected
                expected.withUnsafeMutableBufferPointer {
                    portable.0(levels, factors, $0.baseAddress! + 4, stride)
                }
                actual.withUnsafeMutableBufferPointer {
                    installed.0(levels, factors, $0.baseAddress! + 4, stride)
                }
                cases += 1
                if !wild, actual != expected {
                    mismatches += 1
                }
                if let reference: [UInt8] = reference {
                    var laid: [UInt8] = .init(repeating: 0xA5, count: stride * 8 + 16)
                    for y: Int in 0 ..< 8 {
                        for x: Int in 0 ..< 8 {
                            laid[4 + y * stride + x] = reference[y * 8 + x]
                        }
                    }
                    if actual != laid {
                        mismatches += 1
                    }
                }
            }
        }
        #expect(mismatches == 0, "\(mismatches) of \(cases) cases")
    }

    @Test("byte upsampling matches the portable loop")
    func upsampleBytes() {
        let (portable, installed) = Self.kernels()
        var noise: Noise = .init(seed: 0x5A3D)
        var mismatches: Int = 0

        for pairs: Int in 0 ... 70 {
            for v: (Int32, Int32) in [(1, 3), (3, 1)] {
                for _: Int in 0 ..< 6 {
                    // One column before the first pair and one after the
                    // last, which is all the kernel may read.
                    let above: [UInt8] = (0 ..< pairs + 2).map { _ in
                        .init(truncatingIfNeeded: noise.next() >> 24)
                    }
                    let below: [UInt8] = (0 ..< pairs + 2).map { _ in
                        .init(truncatingIfNeeded: noise.next() >> 24)
                    }
                    var expected: [UInt8] = .init(repeating: 0xA5, count: 2 * pairs + 2)
                    var actual: [UInt8] = expected
                    above.withUnsafeBufferPointer { above in
                        below.withUnsafeBufferPointer { below in
                            expected.withUnsafeMutableBufferPointer {
                                portable.1(
                                    above.baseAddress! + 1, below.baseAddress! + 1,
                                    pairs, v.0, v.1, $0.baseAddress! + 1
                                )
                            }
                            actual.withUnsafeMutableBufferPointer {
                                installed.1(
                                    above.baseAddress! + 1, below.baseAddress! + 1,
                                    pairs, v.0, v.1, $0.baseAddress! + 1
                                )
                            }
                        }
                    }
                    if actual != expected {
                        mismatches += 1
                    }
                }
            }
        }
        #expect(mismatches == 0)
    }

    /// Every colour there is, since there are only 2^24 of them: a kernel
    /// that rounds one of them differently has nowhere to hide.
    @Test("byte color transform matches for every color")
    func colorBytes() {
        let (portable, installed) = Self.kernels()
        var mismatches: Int = 0

        let cb: [UInt8] = (0 ..< 65536).map { .init($0 >> 8) }
        let cr: [UInt8] = (0 ..< 65536).map { .init($0 & 0xFF) }
        var expected: [UInt8] = .init(repeating: 0, count: 3 * 65536)
        var actual: [UInt8] = expected
        for luma: Int in 0 ..< 256 {
            let y: [UInt8] = .init(repeating: .init(luma), count: 65536)
            expected.withUnsafeMutableBufferPointer {
                portable.2(y, cb, cr, 65536, $0.baseAddress!)
            }
            actual.withUnsafeMutableBufferPointer {
                installed.2(y, cb, cr, 65536, $0.baseAddress!)
            }
            if actual != expected {
                mismatches += 1
            }
        }
        #expect(mismatches == 0, "\(mismatches) of 256 luma levels")

        // And every length around the kernel's stride, with a guard byte
        // either side: it writes rows of a caller's buffer.
        var noise: Noise = .init(seed: 0xC010)
        var overruns: Int = 0
        for count: Int in 0 ... 50 {
            let y: [UInt8] = (0 ... count).map { _ in .init(truncatingIfNeeded: noise.next() >> 24) }
            let cb: [UInt8] = (0 ... count).map { _ in .init(truncatingIfNeeded: noise.next() >> 24) }
            let cr: [UInt8] = (0 ... count).map { _ in .init(truncatingIfNeeded: noise.next() >> 24) }
            var expected: [UInt8] = .init(repeating: 0xA5, count: 3 * count + 2)
            var actual: [UInt8] = expected
            expected.withUnsafeMutableBufferPointer {
                portable.2(y, cb, cr, count, $0.baseAddress! + 1)
            }
            actual.withUnsafeMutableBufferPointer {
                installed.2(y, cb, cr, count, $0.baseAddress! + 1)
            }
            if actual != expected {
                overruns += 1
            }
        }
        #expect(overruns == 0)
    }

    /// A block with only a DC term is filled without the transform. The
    /// fill has to be the transform's answer for every term there is.
    @Test("a flat block is filled with what the transform gives")
    func flatBlocks() {
        let installed = Self.kernels().installed
        var mismatches: Int = 0
        var cases: Int = 0

        for factor: UInt16 in [1, 2, 3, 16, 99, 255, 1000, 65535] {
            var factors: [UInt16] = .init(repeating: 1, count: 64)
            factors[0] = factor
            // Every level near zero, where the samples are not all clamped,
            // and a spread of the rest.
            let levels: [Int] = .init(-2200 ... 2200)
                + .init(stride(from: -32768, through: 32767, by: 37))
                + [-32768, 32767]
            for level: Int in levels {
                var block: [Int16] = .init(repeating: 0, count: 64)
                block[0] = .init(level)
                var expected: [UInt8] = .init(repeating: 0xA5, count: 11 * 8 + 16)
                var actual: [UInt8] = expected
                expected.withUnsafeMutableBufferPointer {
                    installed.0(block, factors, $0.baseAddress! + 4, 11)
                }
                actual.withUnsafeMutableBufferPointer {
                    JPEG.BandDecoder.reconstruct(
                        block, last: 0, factors: factors,
                        into: $0.baseAddress! + 4, stride: 11, kernel: installed.0
                    )
                }
                cases += 1
                if actual != expected {
                    mismatches += 1
                }
            }
        }
        #expect(mismatches == 0, "\(mismatches) of \(cases) cases")
    }

    // MARK: whole images

    @Test(
        "bands decode to the tiers' pixels",
        arguments: [false, true], [JPEG.Subsampling.s444, .s420, .gray]
    )
    func bands(_ accelerated: Bool, _ subsampling: JPEG.Subsampling) throws {
        if accelerated {
            JPEG.Accelerate.install()
        }
        defer { JPEG.Kernel.reset() }

        // Sizes either side of every boundary there is: a block, an MCU of
        // either sampling, two of them, and one pixel.
        let sizes: [(Int, Int)] = [
            (1, 1), (1, 17), (17, 1), (2, 2), (7, 9), (8, 8), (9, 7), (15, 15), (16, 16),
            (17, 17), (16, 33), (33, 16), (31, 32), (32, 31), (40, 24), (47, 49), (64, 64),
            (65, 66), (129, 70),
        ]
        let formats: [JPEG.PixelFormat] = [
            .rgb, .bgr, .rgba, .argb, .gray, .init(size: 4, red: 2, green: 1, blue: 0),
        ]
        var taken: Int = 0
        var mismatches: [String] = []

        for (width, height): (Int, Int) in sizes {
            for (quality, restartInterval): (Int, Int) in [(85, 0), (30, 3), (100, 1)] {
                let bytes: [UInt8] = try Self.file(
                    width: width, height: height, subsampling: subsampling,
                    quality: quality, restartInterval: restartInterval
                )
                if JPEG.BandDecoder(bytes) != nil {
                    taken += 1
                }
                for format: JPEG.PixelFormat in formats {
                    let expected: [UInt8] = try Self.pixels(bytes, as: format, bands: false)
                    let actual: [UInt8] = try Self.pixels(bytes, as: format, bands: true)
                    if actual != expected {
                        mismatches.append(
                            "\(width)x\(height) q\(quality) r\(restartInterval) size \(format.size)"
                        )
                    }
                }
            }
        }
        #expect(mismatches.isEmpty, "\(mismatches.prefix(8))")
        // Every one of them is a file the band decoder is for. If it were
        // declining them, the comparison above would be of the tiers with
        // themselves.
        #expect(taken == sizes.count * 3)
    }

    @Test("bands decode the fixtures to the tiers' pixels", arguments: ImageTests.fixtures)
    func bandsOnFixtures(_ name: String) throws {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/\(name)", withExtension: "jpg")
        )
        let bytes: [UInt8] = .init(try Data(contentsOf: url))

        for accelerated: Bool in [false, true] {
            if accelerated {
                JPEG.Accelerate.install()
            }
            defer { JPEG.Kernel.reset() }
            for format: JPEG.PixelFormat in [.rgb, .bgra, .gray] {
                let expected: [UInt8] = try Self.pixels(bytes, as: format, bands: false)
                let actual: [UInt8] = try Self.pixels(bytes, as: format, bands: true)
                #expect(actual == expected, "\(name) size \(format.size)")
            }
        }
    }

    /// The entry point that writes into a caller's rows: at a stride wider
    /// than the row, where the padding is not the decoder's to touch, and
    /// at a negative one, which is an image written bottom row first.
    @Test("bands write a caller's rows at any stride", arguments: [JPEG.Subsampling.s444, .s420])
    func bandsIntoRows(_ subsampling: JPEG.Subsampling) throws {
        let (width, height): (Int, Int) = (45, 38)
        let bytes: [UInt8] = try Self.file(width: width, height: height, subsampling: subsampling)
        try #require(JPEG.BandDecoder(bytes) != nil)

        let stride: Int = 3 * width + 5
        func rows(bands: Bool, flipped: Bool) throws -> [UInt8] {
            JPEG.BandDecoder.isEnabled = bands
            defer { JPEG.BandDecoder.isEnabled = true }
            var buffer: [UInt8] = .init(repeating: 0xA5, count: stride * height)
            try buffer.withUnsafeMutableBufferPointer {
                _ = try JPEG.decode(
                    bytes, as: .rgb,
                    rows: $0.baseAddress! + (flipped ? stride * (height - 1) : 0),
                    stride: flipped ? -stride : stride
                )
            }
            return buffer
        }
        for flipped: Bool in [false, true] {
            let expected: [UInt8] = try rows(bands: false, flipped: flipped)
            let actual: [UInt8] = try rows(bands: true, flipped: flipped)
            #expect(actual == expected)
            // The padding of every row is as it was.
            for y: Int in 0 ..< height {
                #expect(actual[(y * stride + 3 * width) ..< (y + 1) * stride].allSatisfy {
                    $0 == 0xA5
                })
            }
        }
    }

    /// Damaged entropy coded data must end the way it ends in the tiers: in
    /// the same pixels, when the damage still decodes, or the same error.
    ///
    /// The damage is confined to the scan and leaves its end where it was,
    /// so the band decoder takes these files — the test checks that it does
    /// — and the errors compared are its own.
    @Test(
        "bands fail as the tiers fail",
        arguments: [JPEG.Subsampling.s444, .s420, .gray], [0, 3]
    )
    func bandsOnDamage(_ subsampling: JPEG.Subsampling, _ restartInterval: Int) throws {
        let bytes: [UInt8] = try Self.file(
            width: 70, height: 52, subsampling: subsampling, restartInterval: restartInterval
        )
        var start: Int = 0
        for i: Int in 0 ..< bytes.count - 1 where bytes[i] == 0xFF && bytes[i + 1] == 0xDA {
            start = i + 2 + (Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]))
        }
        try #require(start > 0)

        func outcome(_ bytes: [UInt8], bands: Bool) -> String {
            do {
                return "pixels \(try Self.pixels(bytes, as: .rgb, bands: bands).hashValue)"
            } catch {
                return "error \(error)"
            }
        }

        var noise: Noise = .init(seed: 0xDA4A6E ^ UInt64(bytes.count))
        var variants: [[UInt8]] = []
        let span: Int = bytes.count - 2 - start
        for _: Int in 0 ..< 120 {
            var changed: [UInt8] = bytes
            let at: Int = start + .init(noise.next() >> 20) % span
            var value: UInt8 = .init(truncatingIfNeeded: noise.next() >> 24)
            // Not 0xFF, which could end the scan early and hand the file
            // to the tiers; those cases follow.
            if value == 0xFF {
                value = 0x7F
            }
            changed[at] = value
            variants.append(changed)
        }
        for following: UInt8 in [0x00, 0xD0, 0xD1, 0xD2, 0xD7] {
            for _: Int in 0 ..< 10 {
                var changed: [UInt8] = bytes
                let at: Int = start + .init(noise.next() >> 20) % (span - 1)
                changed[at] = 0xFF
                changed[at + 1] = following
                variants.append(changed)
            }
        }
        // A scan cut short, with its EOI put back: fewer bytes than MCUs.
        for cut: Int in [1, 2, 3, 9, 40, span / 2, span - 1] {
            variants.append(.init(bytes[..<(bytes.count - 2 - cut)]) + [0xFF, 0xD9])
        }

        var taken: Int = 0
        var errors: Int = 0
        for (index, variant): (Int, [UInt8]) in variants.enumerated() {
            let expected: String = outcome(variant, bands: false)
            let actual: String = outcome(variant, bands: true)
            #expect(actual == expected, "variant \(index)")
            if JPEG.BandDecoder(variant) != nil {
                taken += 1
                if expected.hasPrefix("error") {
                    errors += 1
                }
            }
        }
        #expect(taken > variants.count / 2)
        #expect(errors > 0)
        #expect(errors < taken)
    }

    /// What the band decoder is not for, it must decline — and so leave to
    /// the tiers — and not attempt.
    @Test("bands decline what they do not decode")
    func bandsDecline() throws {
        func fixture(_ name: String) throws -> [UInt8] {
            let url: URL = try #require(
                Bundle.module.url(forResource: "Images/\(name)", withExtension: "jpg")
            )
            return .init(try Data(contentsOf: url))
        }
        for name: String in ["full", "subsampled", "gray", "restarts"] {
            #expect(JPEG.BandDecoder(try fixture(name)) != nil, "\(name)")
        }
        for name: String in ["progressive", "progressive-gray", "ref-arith"] {
            #expect(JPEG.BandDecoder(try fixture(name)) == nil, "\(name)")
        }
        #expect(JPEG.BandDecoder(try Self.file(width: 40, height: 40, subsampling: .s422)) == nil)

        // A file that does not end with its scan: truncated anywhere, or
        // with something after the scan that is not the EOI.
        let whole: [UInt8] = try Self.file(width: 40, height: 40, subsampling: .s420)
        try #require(JPEG.BandDecoder(whole) != nil)
        for cut: Int in [1, 2, 3, 50, whole.count / 2] {
            #expect(JPEG.BandDecoder(.init(whole[..<(whole.count - cut)])) == nil)
        }
        #expect(JPEG.BandDecoder(.init(whole.dropLast(2)) + [0xFF, 0xFF, 0xD9]) == nil)
        #expect(JPEG.BandDecoder(.init(whole.dropLast(2)) + [0xFF, 0xDC, 0, 4, 0, 40, 0xFF, 0xD9]) == nil)

        // And with it turned off, everything.
        JPEG.BandDecoder.isEnabled = false
        defer { JPEG.BandDecoder.isEnabled = true }
        #expect(JPEG.BandDecoder(whole) == nil)
    }
}
