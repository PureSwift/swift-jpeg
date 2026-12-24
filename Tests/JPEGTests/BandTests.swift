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
/// An error written out so that two of the same error read the same.
///
/// A few errors carry a set, and a set is written in whatever order it
/// happens to hold its members, which two sets of the same members need
/// not share. Tests that compare one decoder's failure with another's by
/// what they print were comparing that order too. Here the members of each
/// set are put in order first.
func described(_ error: any Error) -> String {
    var text: Substring = "\(error)"[...]
    var result: String = ""
    while let open: Range<Substring.Index> = text.range(of: "Set(["),
          let close: Range<Substring.Index> = text[open.upperBound...].range(of: "])") {
        let members: [Substring] = text[open.upperBound ..< close.lowerBound]
            .split(separator: ",").map { $0.drop { $0 == " " } }.sorted()
        result += text[..<open.upperBound] + members.joined(separator: ", ") + "])"
        text = text[close.upperBound...]
    }
    return result + text
}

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
            // One round in three keeps to the first four rows and columns:
            // the blocks a kernel may have a shorter way with, which it
            // must come to the same samples by.
            let corner: Bool = round % 3 == 0
            for _: Int in 0 ..< dense {
                let raw: UInt64 = noise.next()
                let z: Int = corner
                    ? .init(raw >> 8 & 3) << 3 | .init(raw >> 11 & 3)
                    : .init(raw >> 8 & 63)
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
        arguments: [false, true], [JPEG.Subsampling.s444, .s422, .s420, .gray]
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
    @Test("bands write a caller's rows at any stride", arguments: [JPEG.Subsampling.s444, .s422, .s420])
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
        arguments: [JPEG.Subsampling.s444, .s422, .s420, .gray], [0, 3]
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
                return "error \(described(error))"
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
        for name: String in [
            "full", "subsampled", "wide", "gray", "restarts", "progressive", "progressive-gray",
        ] {
            #expect(JPEG.BandDecoder(try fixture(name)) != nil, "\(name)")
        }
        for name: String in ["ref-arith"] {
            #expect(JPEG.BandDecoder(try fixture(name)) == nil, "\(name)")
        }
        #expect(JPEG.BandDecoder(try Self.file(width: 40, height: 40, subsampling: .s422)) != nil)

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

    /// A block whose last coefficient is coded after a run that carries it
    /// past the end, by a code short enough for the decoder's table of
    /// whole coefficients: the one error that table can meet itself.
    ///
    /// Damage at random does not find this. Garbage in a scan nearly
    /// always meets an end of block long before it has coded 63
    /// coefficients, so the scan here is written out by hand, in the
    /// standard luminance tables: a DC difference of nothing, `00`; then
    /// `00` and a bit, a coefficient of one or minus one with no zeros
    /// before it, for as many positions as wanted; then `1100` and a bit,
    /// the same after one zero.
    @Test("bands report a run off the end of a block as the tiers do", arguments: [61, 62, 63])
    func bandsOnOverrun(_ filled: Int) throws {
        let file: [UInt8] = try JPEG.encode(
            .init(width: 8, height: 8, format: .gray, pixels: .init(repeating: 128, count: 64))
        )
        var start: Int = 0
        for i: Int in 0 ..< file.count - 1 where file[i] == 0xFF && file[i + 1] == 0xDA {
            start = i + 2 + (Int(file[i + 2]) << 8 | Int(file[i + 3]))
        }
        try #require(start > 0)

        var bits: String = "00"
        for position: Int in 0 ..< filled {
            bits += position % 3 == 0 ? "000" : "001"
        }
        // One zero and then a coefficient: the last place if 61 are
        // filled, one past it if 62. With all 63 filled there is nothing
        // left to code, and what follows is the padding.
        if filled < 63 {
            bits += "11000"
        }
        while bits.count % 8 != 0 {
            bits += "1"
        }
        var scan: [UInt8] = []
        var index: String.Index = bits.startIndex
        while index < bits.endIndex {
            let next: String.Index = bits.index(index, offsetBy: 8)
            let byte: UInt8 = try #require(.init(bits[index ..< next], radix: 2))
            scan.append(byte)
            if byte == 0xFF {
                scan.append(0x00)
            }
            index = next
        }
        let made: [UInt8] = .init(file[..<start]) + scan + [0xFF, 0xD9]
        try #require(JPEG.BandDecoder(made) != nil)

        func outcome(bands: Bool) -> String {
            do {
                return "pixels \(try Self.pixels(made, as: .rgb, bands: bands))"
            } catch {
                return "error \(described(error))"
            }
        }
        let expected: String = outcome(bands: false)
        #expect(outcome(bands: true) == expected)
        // That the three cases are the three meant.
        #expect(expected.hasPrefix("error") == (filled == 62))
    }

    /// The same error twice, its set built in two orders and to two
    /// sizes, which is what makes two sets hold the same members
    /// differently.
    @Test("an error with a set in it reads the same however the set is held")
    func describedInOrder() {
        var grown: Set<JPEG.Component.Key> = .init(minimumCapacity: 64)
        for member: JPEG.Component.Key in [111, 3, 20, 1] {
            grown.insert(member)
        }
        let plain: Set<JPEG.Component.Key> = [1, 20, 3, 111]
        let first: JPEG.Failure = .decoding(.undefinedScanComponentReference(7, plain))
        let second: JPEG.Failure = .decoding(.undefinedScanComponentReference(7, grown))
        #expect(described(first) == described(second))
        #expect(described(first).contains("Set([1, 111, 20, 3])"))
        #expect(described(first).hasSuffix("))"))
    }

    // MARK: a file read where it lies

    /// Decodes a file held as memory, through the entry point that takes
    /// it that way.
    private static func lying(_ bytes: [UInt8], width: Int, height: Int) -> String {
        var pixels: [UInt8] = .init(repeating: 0, count: width * height * 3)
        do {
            try bytes.withUnsafeBufferPointer { bytes in
                try pixels.withUnsafeMutableBufferPointer {
                    _ = try JPEG.decode(
                        bytes, as: .rgb, rows: $0.baseAddress!, stride: width * 3
                    )
                }
            }
            return "pixels \(pixels.hashValue)"
        } catch {
            return "error \(described(error))"
        }
    }

    private static func standing(_ bytes: [UInt8], width: Int, height: Int) -> String {
        var pixels: [UInt8] = .init(repeating: 0, count: width * height * 3)
        do {
            try pixels.withUnsafeMutableBufferPointer {
                _ = try JPEG.decode(bytes, as: .rgb, rows: $0.baseAddress!, stride: width * 3)
            }
            return "pixels \(pixels.hashValue)"
        } catch {
            return "error \(described(error))"
        }
    }

    /// Where the headers end is where the first scan's data begins, and a
    /// file read from memory decodes to what it does from an array —
    /// whole, damaged, or with headers the plain walk will not follow.
    @Test(
        "a file read where it lies decodes the same",
        arguments: [JPEG.Subsampling.s444, .s420, .s422, .gray], [0, 3]
    )
    func bandsReadInPlace(_ subsampling: JPEG.Subsampling, _ restartInterval: Int) throws {
        let (width, height): (Int, Int) = (70, 52)
        let bytes: [UInt8] = try Self.file(
            width: width, height: height, subsampling: subsampling,
            restartInterval: restartInterval
        )
        var start: Int = 0
        for i: Int in 0 ..< bytes.count - 1 where bytes[i] == 0xFF && bytes[i + 1] == 0xDA {
            start = i + 2 + (Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]))
        }
        try #require(start > 0)
        #expect(bytes.withUnsafeBufferPointer { JPEG.headerLength(of: $0) } == start)

        // What the walk must not vouch for.
        let unwalkable: [[UInt8]] = [
            [],
            [0xFF, 0xD8],
            [0xFF, 0xD8, 0xFF, 0xD9],
            .init(bytes[..<(start - 1)]),
            .init(bytes[..<20]),
            [0x00] + bytes,
            // A fill byte before the second marker, which is legal.
            .init(bytes[..<2]) + [0xFF] + bytes[2...],
            // A length that runs off the end.
            .init(bytes[..<4]) + [0xFF, 0xFF] + bytes[6...],
            // A fill byte that, taken for a marker, has a length after it
            // that leads straight back onto the real segments.
            [0xFF, 0xD8, 0xFF, 0xFF, 0x00, 0x04, 0x00, 0x00] + bytes[2...],
        ]
        for file: [UInt8] in unwalkable {
            #expect(file.withUnsafeBufferPointer { JPEG.headerLength(of: $0) } == nil)
        }

        // The file, the file with a legal fill byte, and the file damaged.
        var variants: [[UInt8]] = [bytes, .init(bytes[..<2]) + [0xFF] + bytes[2...]]
        var noise: Noise = .init(seed: 0x1A1D ^ UInt64(bytes.count))
        for _: Int in 0 ..< 40 {
            var changed: [UInt8] = bytes
            changed[.init(noise.next() >> 20) % bytes.count] =
                .init(truncatingIfNeeded: noise.next() >> 24)
            variants.append(changed)
        }
        for cut: Int in [1, 2, 9, bytes.count / 2, bytes.count - start, bytes.count - 30] {
            variants.append(.init(bytes[..<(bytes.count - cut)]))
        }

        var read: Int = 0
        for (index, variant): (Int, [UInt8]) in variants.enumerated() {
            let expected: String = Self.standing(variant, width: width, height: height)
            let actual: String = Self.lying(variant, width: width, height: height)
            #expect(actual == expected, "variant \(index)")
            // Read in place whenever an array of it would be read by bands.
            let inPlace: Bool = variant.withUnsafeBufferPointer { JPEG.BandDecoder($0) != nil }
            let walked: Bool = variant.withUnsafeBufferPointer {
                JPEG.headerLength(of: $0) != nil
            }
            if walked {
                #expect(inPlace == (JPEG.BandDecoder(variant) != nil), "variant \(index)")
            } else {
                #expect(!inPlace)
            }
            read += inPlace ? 1 : 0
        }
        #expect(read > variants.count / 2)
    }

    // MARK: encoding

    /// The three byte kernels of the encoder as the portable engine defines
    /// them and as the accelerated library installs them.
    private static func encodeKernels() -> (
        portable: (
            JPEG.Kernel.ForwardColorTransformBytes,
            JPEG.Kernel.BoxPairsBytes,
            JPEG.Kernel.ForwardTransformQuantizeBytes
        ),
        installed: (
            JPEG.Kernel.ForwardColorTransformBytes,
            JPEG.Kernel.BoxPairsBytes,
            JPEG.Kernel.ForwardTransformQuantizeBytes
        )
    ) {
        JPEG.Kernel.reset()
        let portable = (
            JPEG.Kernel.forwardColorTransformBytes,
            JPEG.Kernel.boxPairsBytes,
            JPEG.Kernel.forwardTransformQuantizeBytes
        )
        JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }
        return (
            portable,
            (
                JPEG.Kernel.forwardColorTransformBytes,
                JPEG.Kernel.boxPairsBytes,
                JPEG.Kernel.forwardTransformQuantizeBytes
            )
        )
    }

    /// Every colour, in the plain layout; then every layout, at every
    /// length around the kernel's stride, with guard bytes.
    @Test("byte forward color transform matches for every color")
    func forwardColorBytes() {
        let (portable, installed) = Self.encodeKernels()
        var mismatches: Int = 0

        var pixels: [UInt8] = .init(repeating: 0, count: 3 * 65536)
        for i: Int in 0 ..< 65536 {
            pixels[3 * i + 1] = .init(i >> 8)
            pixels[3 * i + 2] = .init(i & 0xFF)
        }
        // Three runs of 65536 end to end in one buffer.
        func planes(_ kernel: JPEG.Kernel.ForwardColorTransformBytes) -> [UInt8] {
            var out: [UInt8] = .init(repeating: 0, count: 3 * 65536)
            out.withUnsafeMutableBufferPointer {
                kernel(
                    pixels, 3, 0, 1, 2, 65536,
                    $0.baseAddress!, $0.baseAddress! + 65536, $0.baseAddress! + 2 * 65536
                )
            }
            return out
        }
        for red: Int in 0 ..< 256 {
            for i: Int in 0 ..< 65536 {
                pixels[3 * i] = .init(red)
            }
            if planes(installed.0) != planes(portable.0) {
                mismatches += 1
            }
        }
        #expect(mismatches == 0, "\(mismatches) of 256 red levels")

        var noise: Noise = .init(seed: 0xF0C0)
        var layouts: Int = 0
        let formats: [JPEG.PixelFormat] = [
            .rgb, .bgr, .rgba, .bgra, .argb, .abgr,
            .init(size: 5, red: 4, green: 0, blue: 2),
        ]
        for format: JPEG.PixelFormat in formats {
            for count: Int in 0 ... 50 {
                let pixels: [UInt8] = (0 ..< count * format.size + 1).map { _ in
                    .init(truncatingIfNeeded: noise.next() >> 24)
                }
                func planes(_ kernel: JPEG.Kernel.ForwardColorTransformBytes) -> [UInt8] {
                    // Three runs in one buffer, a guard byte round each.
                    var out: [UInt8] = .init(repeating: 0xA5, count: 3 * (count + 2))
                    out.withUnsafeMutableBufferPointer {
                        kernel(
                            pixels, .init(format.size),
                            .init(format.red), .init(format.green), .init(format.blue),
                            count,
                            $0.baseAddress! + 1,
                            $0.baseAddress! + (count + 2) + 1,
                            $0.baseAddress! + 2 * (count + 2) + 1
                        )
                    }
                    return out
                }
                if planes(installed.0) != planes(portable.0) {
                    layouts += 1
                }
            }
        }
        #expect(layouts == 0)
    }

    @Test("byte box filter matches")
    func boxBytes() {
        let (portable, installed) = Self.encodeKernels()
        var noise: Noise = .init(seed: 0xB0C5)
        var mismatches: Int = 0
        for count: Int in 0 ... 70 {
            for _: Int in 0 ..< 6 {
                let above: [UInt8] = (0 ... 2 * count).map { _ in
                    .init(truncatingIfNeeded: noise.next() >> 24)
                }
                let below: [UInt8] = (0 ... 2 * count).map { _ in
                    .init(truncatingIfNeeded: noise.next() >> 24)
                }
                var expected: [UInt8] = .init(repeating: 0xA5, count: count + 2)
                var actual: [UInt8] = expected
                expected.withUnsafeMutableBufferPointer {
                    portable.1(above, below, count, $0.baseAddress! + 1)
                }
                actual.withUnsafeMutableBufferPointer {
                    installed.1(above, below, count, $0.baseAddress! + 1)
                }
                if actual != expected {
                    mismatches += 1
                }
            }
        }
        #expect(mismatches == 0)
    }

    /// The table the byte kernels divide by, on every factor it takes and
    /// every numerator its argument covers, against division itself.
    ///
    /// The kernels are compared with each other on blocks, which reach
    /// only the numerators those blocks happen to make. This is the
    /// arithmetic alone and all of it.
    @Test("a scaled table divides exactly")
    func scaledDivides() throws {
        var wrong: Int = 0
        for factor: UInt16 in 1 ... 255 {
            let table: JPEG.Table.Quantization = .init(
                factors: .init(repeating: factor, count: 64), target: 0, precision: .uint8
            )
            let scaled: [UInt16] = try #require(table.scaled)
            let (multiplier, scale, addend): (Int, Int, Int) =
                (.init(scaled[63]), .init(scaled[127]), .init(scaled[191]))
            // What the kernels rely on to keep each step in a word.
            if multiplier >= 1 << 15 || scale > 1 << 14 || addend != factor / 2 {
                wrong += 1
            }
            for n: Int in 0 ..< 1 << 14 where (((n * multiplier) >> 13) * scale) >> 15 != n / Int(factor) {
                wrong += 1
            }
        }
        #expect(wrong == 0)

        for factor: UInt16 in [0, 256, 1000] {
            var factors: [UInt16] = .init(repeating: 16, count: 64)
            factors[37] = factor
            #expect(JPEG.Table.Quantization(
                factors: factors, target: 0, precision: .uint16
            ).scaled == nil)
        }
    }

    /// Any block of bytes at all, under the tables of several qualities:
    /// with eight-bit samples there is no input out of range, so the two
    /// are held to equality throughout.
    @Test("byte transform and quantize matches", arguments: [5, 50, 85, 97, 100])
    func forwardQuantizeBytes(_ quality: Int) throws {
        let (portable, installed) = Self.encodeKernels()
        var noise: Noise = .init(seed: 0xFD07 ^ UInt64(quality))
        var mismatches: Int = 0

        for kind: JPEG.Table.Quantization.Standard in [.luminance, .chrominance] {
            let table: JPEG.Table.Quantization =
                .standard(kind, quality: quality, target: 0, baseline: true)
            let reciprocal: [UInt16] = try #require(table.scaled)
            let narrowed: (multipliers: [UInt32], addends: [UInt32]) =
                try #require(table.reciprocal(precision: 8)?.narrowed)

            for round: Int in 0 ..< 3000 {
                for stride: Int in [8, 11, 40] {
                    // Noise, flat blocks, steps and extremes — and first of
                    // all the blocks that drive one coefficient as far as
                    // it will go: each of the 64 basis functions at full
                    // swing, either way up. The kernels keep their values
                    // in sixteen bits, and these are what would not fit
                    // if anything did not.
                    let samples: [UInt8] = (0 ..< stride * 8).map {
                        if round < 128 {
                            let (u, v): (Int, Int) = (round & 7, round >> 3 & 7)
                            let (x, y): (Int, Int) = ($0 % stride & 7, $0 / stride)
                            let across: Bool = cos(Double((2 * x + 1) * u) * .pi / 16) > 0
                            let down: Bool = cos(Double((2 * y + 1) * v) * .pi / 16) > 0
                            return (across == down) == (round < 64) ? 255 : 0
                        }
                        switch round % 4 {
                        case 0:     return .init(truncatingIfNeeded: noise.next() >> 24)
                        case 1:     return .init(round & 0xFF)
                        case 2:     return ($0 % stride) < 4 ? 0 : 255
                        default:    return noise.next() >> 30 & 1 == 0 ? 0 : 255
                        }
                    }
                    var expected: [Int16] = .init(repeating: 0x5A5A, count: 66)
                    var actual: [Int16] = expected
                    let expectedMask: UInt64 = expected.withUnsafeMutableBufferPointer {
                        portable.2(samples, stride, reciprocal, $0.baseAddress! + 1)
                    }
                    let actualMask: UInt64 = actual.withUnsafeMutableBufferPointer {
                        installed.2(samples, stride, reciprocal, $0.baseAddress! + 1)
                    }
                    // The portable kernel is itself held to what the tiers
                    // make of the block: their transform and quantizer, in
                    // rows, put in zigzag order here.
                    if round < 200 {
                        let wide: [UInt16] = (0 ..< 64).map {
                            .init(samples[($0 >> 3) * stride + $0 & 7])
                        }
                        var coefficients: [Int32] = .init(repeating: 0, count: 64)
                        wide.withUnsafeBufferPointer { wide in
                            coefficients.withUnsafeMutableBufferPointer {
                                JPEG.FDCT.transform8(wide, precision: 8, into: $0)
                            }
                        }
                        var mask: UInt64 = 0
                        for z: Int in 0 ..< 64 {
                            let index: Int = JPEG.zigzag[z]
                            let numerator: UInt64 = .init(coefficients[index].magnitude)
                                + .init(narrowed.addends[index])
                            let magnitude: UInt64 =
                                (numerator * .init(narrowed.multipliers[index])) >> 32
                            let level: Int16 = coefficients[index] < 0
                                ? -Int16(magnitude) : Int16(magnitude)
                            if level != 0 {
                                mask |= 1 << UInt64(z)
                            }
                            if expected[z + 1] != level {
                                mismatches += 1
                            }
                        }
                        if mask != expectedMask {
                            mismatches += 1
                        }
                    }
                    if actualMask != expectedMask {
                        mismatches += 1
                    }
                    if actual != expected {
                        mismatches += 1
                    }
                }
            }
        }
        #expect(mismatches == 0)
    }

    /// Encodes with the band encoder allowed or not.
    private static func encoded(
        _ image: JPEG.Image,
        _ options: JPEG.EncodeOptions,
        bands: Bool
    ) throws -> [UInt8] {
        JPEG.BandEncoder.isEnabled = bands
        defer { JPEG.BandEncoder.isEnabled = true }
        return try JPEG.encode(image, options: options)
    }

    /// The scene in any pixel layout, with whatever the layout does not
    /// name set to a value that must not leak into the file.
    private static func image(
        width: Int,
        height: Int,
        format: JPEG.PixelFormat,
        padding: Int = 0
    ) -> JPEG.Image {
        let rgb: [UInt8] = Self.scene(
            width: width, height: height, seed: .init(width * 1000 + height)
        )
        let stride: Int = width * format.size + padding
        var pixels: [UInt8] = .init(repeating: 0x3C, count: stride * height)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                let at: Int = y * stride + x * format.size
                pixels[at + format.red] = rgb[3 * (y * width + x)]
                pixels[at + format.green] = rgb[3 * (y * width + x) + 1]
                pixels[at + format.blue] = rgb[3 * (y * width + x) + 2]
            }
        }
        return .init(width: width, height: height, format: format, stride: stride, pixels: pixels)
    }

    @Test(
        "bands encode to the tiers' bytes",
        arguments: [false, true], [JPEG.Subsampling.s444, .s422, .s420, .gray]
    )
    func bandsEncode(_ accelerated: Bool, _ subsampling: JPEG.Subsampling) throws {
        if accelerated {
            JPEG.Accelerate.install()
        }
        defer { JPEG.Kernel.reset() }

        let sizes: [(Int, Int)] = [
            (1, 1), (1, 17), (17, 1), (2, 2), (3, 3), (7, 9), (8, 8), (9, 7), (15, 15),
            (16, 16), (17, 17), (16, 33), (33, 16), (31, 32), (32, 31), (40, 24), (47, 49),
            (64, 64), (65, 66), (129, 70),
        ]
        var taken: Int = 0
        var cases: Int = 0
        var mismatches: [String] = []

        for (index, (width, height)): (Int, (Int, Int)) in sizes.enumerated() {
            for (quality, restartInterval): (Int, Int) in [(85, 0), (30, 3), (95, 1), (100, 8)] {
                // The layouts in rotation, and now and then rows wider than
                // their pixels. Gray pixels make a gray file whatever
                // sampling is asked for.
                let format: JPEG.PixelFormat = [
                    .rgb, .bgra, .argb, .bgr, .init(size: 4, red: 2, green: 1, blue: 0), .gray,
                ][(index + quality / 5) % 6]
                let image: JPEG.Image = Self.image(
                    width: width, height: height, format: format,
                    padding: (index + restartInterval) % 3 == 0 ? 7 : 0
                )
                var options: JPEG.EncodeOptions = .init(
                    quality: quality, subsampling: subsampling,
                    restartInterval: restartInterval
                )
                if index % 4 == 0 {
                    options.metadata = [.comment(data: [UInt8]("bands".utf8))]
                }
                // And tables built for the image, which is another encoder:
                // the blocks kept, their symbols counted, and then coded.
                for optimize: Bool in [false, true] {
                options.optimizeHuffman = optimize

                let expected: [UInt8] = try Self.encoded(image, options, bands: false)
                let actual: [UInt8] = try Self.encoded(image, options, bands: true)
                cases += 1
                if actual != expected {
                    mismatches.append(
                        "\(width)x\(height) q\(quality) r\(restartInterval) o\(optimize)"
                    )
                }
                // A small file does not keep the room it was written in.
                if actual.count < 1 << 16, actual.capacity > 2 * actual.count + 64 {
                    mismatches.append("\(width)x\(height) keeps \(actual.capacity)")
                }

                // That it was the band encoder that wrote it.
                var direct: [UInt8] = []
                let wrote: Bool = try image.pixels.withUnsafeBufferPointer {
                    try JPEG.BandEncoder.encode(
                        pixels: $0.baseAddress!, width: width, height: height,
                        stride: image.stride, format: format, metadata: [],
                        options: options, stream: &direct
                    )
                }
                if wrote, direct == expected {
                    taken += 1
                }
                }
            }
        }
        #expect(mismatches.isEmpty, "\(mismatches.prefix(8))")
        #expect(taken == cases)
    }

    /// Blocks whose only coefficients are at the far end of the zigzag
    /// order, which are coded after runs of more than thirty-one zeros:
    /// two or three of the symbol for sixteen before the coefficient. How
    /// many there are decides the tables built for the image, so a count
    /// that is off writes another file.
    @Test("bands count long runs of zeros for the tables they build")
    func bandsCountLongRuns() throws {
        // A scene, for symbols of every kind, with every third block of it
        // replaced by one function of the transform's basis: the last of
        // the 63, or the highest that varies down and not across. Such a
        // block has one coefficient, a long way from its first. The wave
        // is cos((2x + 1) 7π / 16) at the eight samples, in 64ths.
        let wave: [Int] = [12, -36, 53, -63, 63, -53, 36, -12]
        let side: Int = 96
        let scene: [UInt8] = Self.scene(width: side, height: side, seed: 0x10E6)
        var pixels: [UInt8] = .init(repeating: 128, count: side * side)
        for y: Int in 0 ..< side {
            for x: Int in 0 ..< side {
                let block: Int = x / 8 + y / 8 * 12
                let depth: Int = 20 + 7 * (block % 13)
                let value: Int
                switch block % 6 {
                case 1:     value = 128 + depth * wave[x % 8] * wave[y % 8] / 4096
                case 4:     value = 128 + depth * wave[y % 8] / 64
                default:    value = .init(scene[3 * (y * side + x) + 1])
                }
                pixels[y * side + x] = .init(value)
            }
        }
        let image: JPEG.Image = .init(width: side, height: side, format: .gray, pixels: pixels)
        for quality: Int in [50, 90, 100] {
            let options: JPEG.EncodeOptions = .init(quality: quality, optimizeHuffman: true)
            let expected: [UInt8] = try Self.encoded(image, options, bands: false)
            let actual: [UInt8] = try Self.encoded(image, options, bands: true)
            #expect(actual == expected)
        }
    }

    /// The band encoder writes into an array sized by a guess and starts
    /// again with more room when the guess was short. Noise at the highest
    /// quality in a tall, narrow image is several times the guess, so this
    /// goes round more than once, and each restart interval ends in a
    /// marker written at the edge of what was allowed for.
    @Test("bands start again when the file outgrows its array", arguments: [0, 1, 5])
    func bandsOutgrow(_ restartInterval: Int) throws {
        JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }

        var noise: Noise = .init(seed: 0x0B16)
        for (width, height): (Int, Int) in [(8, 700), (16, 900), (40, 333)] {
            let pixels: [UInt8] = (0 ..< width * height * 3).map { _ in
                .init(truncatingIfNeeded: noise.next() >> 24)
            }
            let image: JPEG.Image = .init(
                width: width, height: height, format: .rgb, pixels: pixels
            )
            for subsampling: JPEG.Subsampling in [.s444, .s422, .s420, .gray] {
                let options: JPEG.EncodeOptions = .init(
                    quality: 100, subsampling: subsampling, restartInterval: restartInterval
                )
                let expected: [UInt8] = try Self.encoded(image, options, bands: false)
                let actual: [UInt8] = try Self.encoded(image, options, bands: true)
                #expect(actual == expected, "\(width)x\(height) \(subsampling)")
                // More than the first guess allowed for, or this was no test.
                if subsampling == .s444 {
                    #expect(expected.count > width * height * 3 / 2)
                }

                var direct: [UInt8] = []
                let wrote: Bool = try pixels.withUnsafeBufferPointer {
                    try JPEG.BandEncoder.encode(
                        pixels: $0.baseAddress!, width: width, height: height,
                        stride: width * 3, format: .rgb, metadata: [],
                        options: options, stream: &direct
                    )
                }
                #expect(wrote && direct == expected)

                // Onto bytes already there, which is an append and not
                // the handing over of an array.
                var appended: [UInt8] = [1, 2, 3]
                appended.write(expected)
                #expect(appended == [1, 2, 3] + expected)
            }
        }
    }

    /// What the band encoder is not for it must leave alone: decline, and
    /// write nothing.
    @Test("bands decline what they do not encode")
    func bandsDeclineToEncode() throws {
        let image: JPEG.Image = Self.image(width: 40, height: 40, format: .rgb)
        func attempt(_ image: JPEG.Image, _ options: JPEG.EncodeOptions) throws -> (Bool, Int) {
            var stream: [UInt8] = []
            let wrote: Bool = try image.pixels.withUnsafeBufferPointer {
                try JPEG.BandEncoder.encode(
                    pixels: $0.baseAddress!, width: image.width, height: image.height,
                    stride: image.stride, format: image.format, metadata: [],
                    options: options, stream: &stream
                )
            }
            return (wrote, stream.count)
        }

        #expect(try attempt(image, .init()).0)
        #expect(try attempt(image, .init(subsampling: .s444)).0)
        #expect(try attempt(image, .init(subsampling: .s422)).0)
        #expect(try attempt(image, .init(subsampling: .gray)).0)
        #expect(try attempt(image, .init(progressive: true)).0)
        #expect(try attempt(image, .init(progressive: true, optimizeHuffman: true)).0)
        #expect(try attempt(image, .init(optimizeHuffman: true)).0)
        #expect(try attempt(image, .init(subsampling: .gray, optimizeHuffman: true)).0)

        #expect(try attempt(image, .init(subsampling: .s422, progressive: true)).0)
        #expect(try attempt(image, .init(subsampling: .gray, progressive: true)).0)

        let declined: [JPEG.EncodeOptions] = [
            .init(progressive: true, arithmetic: true),
            // A progressive file is not held to factors of eight bits, and
            // at this quality its tables have larger ones, which the
            // kernel that divides by them has no form for.
            .init(quality: 5, progressive: true),
            .init(arithmetic: true),
            .init(arithmetic: true, optimizeHuffman: true),
        ]
        for options: JPEG.EncodeOptions in declined {
            let (wrote, count): (Bool, Int) = try attempt(image, options)
            #expect(!wrote && count == 0)
        }
        let gray: JPEG.Image = .init(
            width: 8, height: 8, format: .gray, pixels: .init(repeating: 7, count: 64)
        )
        #expect(try attempt(gray, .init()).0)
        #expect(try attempt(gray, .init(progressive: true)).0)

        JPEG.BandEncoder.isEnabled = false
        defer { JPEG.BandEncoder.isEnabled = true }
        #expect(try attempt(image, .init()) == (false, 0))
    }

    /// A progressive file written from coefficients has its AC scans
    /// gathered and written by the loops written for such scans, and must
    /// come to the bytes the scan loop writes: its tables and its entropy
    /// coded data, with and without restart markers.
    ///
    /// On the coefficients of the fixtures as they are, and again with
    /// every one of them sixteen times the size, which is what a file of
    /// twelve-bit samples holds and reaches the long codes. And on a block
    /// with a coefficient no code can carry, which both must refuse in the
    /// same words.
    @Test("band scans are written as the scan loop writes them")
    func bandScansMatchTheScanLoop() throws {
        func fixture(_ name: String) throws -> [UInt8] {
            let url: URL = try #require(
                Bundle.module.url(forResource: "Images/\(name)", withExtension: "jpg")
            )
            return .init(try Data(contentsOf: url))
        }
        func outcome(
            _ image: JPEG.Data.Spectral<JPEG.Common>, restartInterval: Int, bands: Bool,
            whole: Bool
        ) -> String {
            JPEG.BandEncoder.isEnabled = bands
            defer { JPEG.BandEncoder.isEnabled = true }
            // The scans the layout would choose, which leave the low bits
            // of every coefficient to a later scan, or scans that code each
            // coefficient whole in two bands, which is where one too large
            // for any code is met as it is.
            let keys: [JPEG.Component.Key] = image.layout.keys
            var script: [JPEG.Header.Scan]? = nil
            if whole {
                var scans: [JPEG.Header.Scan] = [
                    .init(
                        band: 0 ..< 1, bits: 0 ..< Int.max,
                        components: keys.enumerated().map {
                            let slot: JPEG.Table.Huffman.Key = .init($0.offset == 0 ? 0 : 1)
                            return .init(component: $0.element, dc: slot, ac: slot)
                        }
                    ),
                ]
                for (plane, key): (Int, JPEG.Component.Key) in keys.enumerated() {
                    let slot: JPEG.Table.Huffman.Key = .init(plane == 0 ? 0 : 1)
                    for band: Range<Int> in [1 ..< 6, 6 ..< 64] {
                        scans.append(
                            .init(
                                band: band, bits: 0 ..< Int.max,
                                components: [.init(component: key, dc: slot, ac: slot)]
                            )
                        )
                    }
                }
                script = scans
            }
            do {
                var stream: [UInt8] = []
                try image.compress(
                    progressive: &stream, restartInterval: restartInterval, script: script
                )
                var hash: UInt64 = 0xCBF2_9CE4_8422_2325
                for byte: UInt8 in stream {
                    hash = (hash ^ UInt64(byte)) &* 0x0000_0100_0000_01B3
                }
                return "\(stream.count) bytes \(hash)"
            } catch {
                return "error \(described(error))"
            }
        }

        var written: Int = 0
        var refused: Int = 0
        for name: String in ["gray", "full", "subsampled", "wide", "restarts", "progressive"] {
            let spectral: JPEG.Data.Spectral<JPEG.Common> = try .decompress(try fixture(name))
            var plain: JPEG.Data.Spectral<JPEG.Common> = try #require(
                spectral.reprocessed(as: .progressive(coding: .huffman, differential: false))
            )
            var wide: JPEG.Data.Spectral<JPEG.Common> = plain
            for plane: Int in wide.planes.indices {
                for y: Int in 0 ..< wide.planes[plane].blocks.y {
                    wide.withBlockRow(plane: plane, y) {
                        for index: Int in $0.indices {
                            $0[index] = .init(
                                truncatingIfNeeded: max(-32767, min(32767, Int($0[index]) * 16))
                            )
                        }
                    }
                }
            }
            // The one value of sixteen bits no magnitude category holds.
            var uncodable: JPEG.Data.Spectral<JPEG.Common> = plain
            uncodable.withBlockRow(plane: 0, 0) {
                $0[9] = -32768
            }
            // And a block of nothing but its last coefficient, for the run
            // of zeros before it.
            plain.withBlockRow(plane: 0, 0) {
                for index: Int in 1 ..< 64 {
                    $0[index] = index == 63 ? 3 : 0
                }
            }

            for (label, image): (String, JPEG.Data.Spectral<JPEG.Common>) in [
                ("plain", plain), ("wide", wide), ("uncodable", uncodable),
            ] {
                for restartInterval: Int in [0, 1, 7] {
                    for whole: Bool in [false, true] {
                        let expected: String = outcome(
                            image, restartInterval: restartInterval, bands: false, whole: whole
                        )
                        let actual: String = outcome(
                            image, restartInterval: restartInterval, bands: true, whole: whole
                        )
                        #expect(
                            actual == expected,
                            "\(name) \(label) restart \(restartInterval) whole \(whole)"
                        )
                        if expected.hasPrefix("error") {
                            refused += 1
                        } else {
                            written += 1
                        }
                    }
                }
            }
        }
        // Both outcomes have to have been seen.
        #expect(written > 0)
        #expect(refused > 0)
    }
}
