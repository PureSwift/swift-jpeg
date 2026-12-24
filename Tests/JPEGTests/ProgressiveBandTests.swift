import Foundation
import Testing

@testable import JPEG
import JPEGAccelerate

/// The band decoder on progressive files, against the tiers.
///
/// A progressive file reaches the band decoder's transform, upsampling and
/// colour conversion through a second implementation of the scan decoders:
/// the four procedures of `Progressive.swift` over pointers, with a mask
/// standing in for the question of which levels are zero. The tiers are
/// the definition of those too, so these decode twice and compare, as the
/// baseline tests do.
///
/// In the accelerated suite for the reason those are: the switch that
/// turns the band decoder off is process-wide.
extension AccelerateTests {
    private static func decoded(
        _ bytes: [UInt8],
        as format: JPEG.PixelFormat,
        bands: Bool
    ) throws -> [UInt8] {
        JPEG.BandDecoder.isEnabled = bands
        defer { JPEG.BandDecoder.isEnabled = true }
        return try JPEG.decode(bytes, as: format).pixels
    }

    /// Flat squares among busy ones, so that blocks with nothing in a band,
    /// blocks with a little and blocks with a lot all occur, and runs of
    /// empty blocks of every length.
    private static func picture(width: Int, height: Int, seed: UInt64) -> [UInt8] {
        var state: UInt64 = seed &* 0x9E37_79B9_7F4A_7C15 | 1
        var pixels: [UInt8] = []
        pixels.reserveCapacity(3 * width * height)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                state ^= state << 13
                state ^= state >> 7
                state ^= state << 17
                if (x / 24 + y / 24) & 1 == 0 {
                    pixels += [60, 180, 110]
                } else {
                    let grain: Int = .init(state >> 40 & 127) - 64
                    pixels.append(.init(clamping: x * 255 / Swift.max(width - 1, 1) + grain))
                    pixels.append(.init(clamping: y * 255 / Swift.max(height - 1, 1) - grain))
                    pixels.append(.init(truncatingIfNeeded: (x * 11) ^ (y * 3)))
                }
            }
        }
        return pixels
    }

    private static func progressive(
        width: Int,
        height: Int,
        subsampling: JPEG.Subsampling,
        quality: Int = 85,
        restartInterval: Int = 0
    ) throws -> [UInt8] {
        try JPEG.encode(
            .init(
                width: width, height: height, format: .rgb,
                pixels: Self.picture(
                    width: width, height: height, seed: .init(width * 1000 + height)
                )
            ),
            options: .init(
                quality: quality, subsampling: subsampling, progressive: true,
                restartInterval: restartInterval
            )
        )
    }

    @Test(
        "bands decode progressive files to the tiers' pixels",
        arguments: [false, true], [JPEG.Subsampling.s444, .s422, .s420, .gray]
    )
    func bandsProgressive(_ accelerated: Bool, _ subsampling: JPEG.Subsampling) throws {
        if accelerated {
            JPEG.Accelerate.install()
        }
        defer { JPEG.Kernel.reset() }

        // Either side of a block and of an MCU of either sampling. A scan
        // of one component covers the blocks that component needs and not
        // the whole MCUs an interleaved scan covers, and the sizes where
        // those differ are the ones just past a block and short of an MCU.
        let sizes: [(Int, Int)] = [
            (1, 1), (1, 17), (17, 1), (7, 9), (8, 8), (9, 7), (16, 16), (17, 17), (16, 33),
            (33, 16), (31, 32), (40, 24), (47, 49), (64, 64), (65, 66), (129, 70), (200, 150),
        ]
        var taken: Int = 0
        var mismatches: [String] = []
        for (width, height): (Int, Int) in sizes {
            for (quality, restartInterval): (Int, Int) in [(85, 0), (30, 3), (100, 1), (97, 7)] {
                let bytes: [UInt8] = try Self.progressive(
                    width: width, height: height, subsampling: subsampling,
                    quality: quality, restartInterval: restartInterval
                )
                if JPEG.BandDecoder(bytes) != nil {
                    taken += 1
                }
                for format: JPEG.PixelFormat in [.rgb, .bgra, .gray] {
                    let expected: [UInt8] = try Self.decoded(bytes, as: format, bands: false)
                    let actual: [UInt8] = try Self.decoded(bytes, as: format, bands: true)
                    if actual != expected {
                        mismatches.append(
                            "\(width)x\(height) q\(quality) r\(restartInterval) size \(format.size)"
                        )
                    }
                }
            }
        }
        #expect(mismatches.isEmpty, "\(mismatches.prefix(8))")
        // If it were declining them this would compare the tiers with
        // themselves.
        #expect(taken == sizes.count * 4)
    }

    /// Scripts the encoder does not write by default: the DC of each
    /// component in a scan of its own, more bits held back and so more
    /// refinements, bands cut in other places, and refinements over part
    /// of a band.
    @Test("bands follow any script", arguments: [JPEG.Subsampling.s444, .s422, .s420], [0, 5])
    func bandsFollowScripts(_ subsampling: JPEG.Subsampling, _ restartInterval: Int) throws {
        let (width, height): (Int, Int) = (93, 75)
        let baseline: [UInt8] = try JPEG.encode(
            .init(
                width: width, height: height, format: .rgb,
                pixels: Self.picture(width: width, height: height, seed: 77)
            ),
            options: .init(quality: 92, subsampling: subsampling)
        )
        let spectral: JPEG.Data.Spectral<JPEG.Common> = try #require(
            try JPEG.Data.Spectral<JPEG.Common>.decompress(baseline)
                .reprocessed(as: .progressive(coding: .huffman, differential: false))
        )
        let keys: [JPEG.Component.Key] = spectral.layout.keys

        func bits(_ high: Int, _ low: Int) -> Range<Int> {
            low ..< (high == 0 ? Int.max : high)
        }
        func component(_ plane: Int) -> JPEG.ScanComponent {
            let slot: JPEG.Table.Huffman.Key = .init(plane == 0 ? 0 : 1)
            return .init(component: keys[plane], dc: slot, ac: slot)
        }
        func together(_ high: Int, _ low: Int) -> JPEG.Header.Scan {
            .init(band: 0 ..< 1, bits: bits(high, low), components: keys.indices.map(component))
        }
        func alone(_ plane: Int, _ high: Int, _ low: Int) -> JPEG.Header.Scan {
            .init(band: 0 ..< 1, bits: bits(high, low), components: [component(plane)])
        }
        func ac(_ plane: Int, _ band: Range<Int>, _ high: Int, _ low: Int) -> JPEG.Header.Scan {
            .init(band: band, bits: bits(high, low), components: [component(plane)])
        }

        let scripts: [(String, [JPEG.Header.Scan])] = [
            (
                "nothing held back",
                [together(0, 0)] + keys.indices.map { ac($0, 1 ..< 64, 0, 0) }
            ),
            (
                "each DC alone, twice refined",
                keys.indices.map { alone($0, 0, 2) }
                    + keys.indices.map { alone($0, 2, 1) }
                    + [together(1, 0)]
                    + keys.indices.map { ac($0, 1 ..< 64, 0, 0) }
            ),
            (
                "three refinements",
                [together(0, 1)]
                    + keys.indices.map { ac($0, 1 ..< 64, 0, 3) }
                    + keys.indices.map { ac($0, 1 ..< 64, 3, 2) }
                    + keys.indices.map { ac($0, 1 ..< 64, 2, 1) }
                    + [together(1, 0)]
                    + keys.indices.map { ac($0, 1 ..< 64, 1, 0) }
            ),
            (
                "bands cut and refined apart",
                [together(0, 0)]
                    + keys.indices.flatMap {
                        [ac($0, 1 ..< 3, 0, 2), ac($0, 3 ..< 20, 0, 1), ac($0, 20 ..< 64, 0, 2)]
                    }
                    + keys.indices.flatMap {
                        [ac($0, 1 ..< 3, 2, 1), ac($0, 20 ..< 41, 2, 1), ac($0, 41 ..< 64, 2, 1)]
                    }
                    + keys.indices.flatMap {
                        [ac($0, 1 ..< 10, 1, 0), ac($0, 10 ..< 64, 1, 0)]
                    }
            ),
            (
                // The second time round every bit a correction could set
                // is set already, and has to be left alone.
                "a refinement sent twice",
                [together(0, 0)]
                    + keys.indices.map { ac($0, 1 ..< 64, 0, 1) }
                    + keys.indices.map { ac($0, 1 ..< 64, 1, 0) }
                    + keys.indices.map { ac($0, 1 ..< 64, 1, 0) }
            ),
        ]

        for (label, script): (String, [JPEG.Header.Scan]) in scripts {
            var stream: [UInt8] = []
            try stream.format(marker: .start)
            for key: JPEG.Table.Quantization.Key in spectral.quanta.keys.sorted() {
                try stream.format(marker: .quantization, body: spectral.quanta[key]!.serialized())
            }
            try stream.format(
                marker: .frame(spectral.layout.process), body: try spectral.frame().serialized()
            )
            try spectral.compress(
                progressive: &stream, restartInterval: restartInterval, script: script
            )
            try stream.format(marker: .end)

            #expect(JPEG.BandDecoder(stream) != nil, "\(label)")
            for accelerated: Bool in [false, true] {
                if accelerated {
                    JPEG.Accelerate.install()
                }
                defer { JPEG.Kernel.reset() }
                let expected: [UInt8] = try Self.decoded(stream, as: .rgb, bands: false)
                let actual: [UInt8] = try Self.decoded(stream, as: .rgb, bands: true)
                #expect(actual == expected, "\(label)")
            }
        }
    }

    /// Damage anywhere in any scan must end as it ends in the tiers: the
    /// same pixels or the same error.
    ///
    /// The band decoder reports nothing about a progressive file itself.
    /// Whatever it cannot follow it leaves, whole, to the tiers. So what
    /// can go wrong here is not a different error but pixels where the
    /// tiers have an error, or different pixels — a scan decoder that
    /// carries on where the definition stops, or stops elsewhere.
    @Test(
        "bands leave a damaged progressive file as the tiers leave it",
        arguments: [JPEG.Subsampling.s444, .s422, .s420, .gray], [0, 4]
    )
    func bandsOnProgressiveDamage(
        _ subsampling: JPEG.Subsampling,
        _ restartInterval: Int
    ) throws {
        let bytes: [UInt8] = try Self.progressive(
            width: 70, height: 52, subsampling: subsampling, restartInterval: restartInterval
        )
        // Where the first scan's data begins. Everything from there to the
        // end is scans and the tables between them.
        var start: Int = 0
        for i: Int in 0 ..< bytes.count - 1 where bytes[i] == 0xFF && bytes[i + 1] == 0xDA {
            start = i + 2 + (Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]))
            break
        }
        try #require(start > 0)

        func outcome(_ bytes: [UInt8], bands: Bool) -> String {
            do {
                return "pixels \(try Self.decoded(bytes, as: .rgb, bands: bands).hashValue)"
            } catch {
                return "error \(described(error))"
            }
        }

        var state: UInt64 = 0xDA4A6E ^ UInt64(bytes.count) | 1
        func next() -> Int {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return .init(state >> 33)
        }
        var variants: [[UInt8]] = []
        let span: Int = bytes.count - 2 - start
        for _: Int in 0 ..< 400 {
            var changed: [UInt8] = bytes
            changed[start + next() % span] = .init(truncatingIfNeeded: next())
            variants.append(changed)
        }
        for following: UInt8 in [0x00, 0xD0, 0xD1, 0xD7, 0xD9, 0xC4, 0xDA] {
            for _: Int in 0 ..< 10 {
                var changed: [UInt8] = bytes
                let at: Int = start + next() % (span - 1)
                changed[at] = 0xFF
                changed[at + 1] = following
                variants.append(changed)
            }
        }
        for cut: Int in [1, 2, 3, 9, 40, span / 2, span - 1] {
            variants.append(.init(bytes[..<(bytes.count - 2 - cut)]) + [0xFF, 0xD9])
        }

        var taken: Int = 0
        var declined: Int = 0
        for (index, variant): (Int, [UInt8]) in variants.enumerated() {
            let expected: String = outcome(variant, bands: false)
            let actual: String = outcome(variant, bands: true)
            #expect(actual == expected, "variant \(index)")
            if JPEG.BandDecoder(variant) != nil {
                taken += 1
            } else {
                declined += 1
            }
        }
        // Both happen: damage that still decodes, which the band decoder
        // has to decode to the same wrong picture, and damage it has to
        // walk away from.
        #expect(taken > variants.count / 4)
        #expect(declined > 0)
    }

    /// A level that a first pass shifts out of sixteen bits.
    ///
    /// A first pass stores each level shifted up by the bits it holds
    /// back, and a level large enough leaves the sixteen bits a level has:
    /// what is stored is zero. To the scans that follow, that position is
    /// one where nothing has appeared yet. No encoder writes such a file,
    /// so this one is written by hand: one block, whose first AC level is
    /// 16384 with two bits held back, and whose second is one; then a
    /// refinement that places a level at the first position still zero and
    /// corrects the rest.
    @Test("bands take a level shifted out of range for the zero it is")
    func bandsOnOverflow() throws {
        let file: [UInt8] = try JPEG.encode(
            .init(width: 8, height: 8, format: .gray, pixels: .init(repeating: 128, count: 64)),
            options: .init(progressive: true)
        )
        let key: JPEG.Component.Key =
            try JPEG.Data.Spectral<JPEG.Common>.decompress(file).layout.keys[0]
        var head: Int = 0
        for i: Int in 0 ..< file.count - 1 where file[i] == 0xFF && file[i + 1] == 0xC4 {
            head = i
            break
        }
        try #require(head > 0)

        let process: JPEG.Process = .progressive(coding: .huffman, differential: false)
        func scan(_ band: Range<Int>, _ bits: Range<Int>) -> [UInt8] {
            JPEG.Header.Scan(
                band: band, bits: bits, components: [.init(component: key, dc: 0, ac: 0)]
            ).serialized(process: process)
        }
        var made: [UInt8] = .init(file[..<head])
        // A DC table of one code, `0`, for no difference.
        try made.format(
            marker: .huffman,
            body: try JPEG.Table.Huffman(
                counts: [1] + .init(repeating: 0, count: 15), values: [0], target: 0, class: .dc
            ).serialized()
        )
        try made.format(marker: .scan, body: scan(0 ..< 1, 0 ..< Int.max))
        made.append(0b0111_1111)
        // An AC table of three: `0` for a level of fifteen bits, `10` for
        // the end of the band, `110` for a level of one bit.
        try made.format(
            marker: .huffman,
            body: try JPEG.Table.Huffman(
                counts: [1, 1, 1] + .init(repeating: 0, count: 13),
                values: [0x0F, 0x00, 0x01], target: 0, class: .ac
            ).serialized()
        )
        try made.format(marker: .scan, body: scan(1 ..< 64, 2 ..< Int.max))
        // `0` and 16384 in fifteen bits; `110` and a one; `10`; padding.
        made += [0b0100_0000, 0b0000_0000, 0b1101_1011]
        try made.format(marker: .scan, body: scan(1 ..< 64, 1 ..< 2))
        // `110` and a sign, a level at the first zero; `10`; a correction.
        made += [0b1101_1011]
        try made.format(marker: .end)

        try #require(JPEG.BandDecoder(made) != nil)
        let expected: [UInt8] = try Self.decoded(made, as: .gray, bands: false)
        #expect(try Self.decoded(made, as: .gray, bands: true) == expected)
        // The levels the tiers arrive at: the first position took the
        // level the refinement placed, which it could only as a zero.
        let levels: [Int16] =
            try JPEG.Data.Spectral<JPEG.Common>.decompress(made).planes[0].block(x: 0, y: 0)
        #expect(levels[JPEG.zigzag[1]] == 2)
        #expect(levels[JPEG.zigzag[2]] == 6)
    }

    /// A progressive file read where it lies, as a C caller hands one over.
    @Test("bands read a progressive file in place", arguments: [JPEG.Subsampling.s444, .s422, .s420])
    func bandsReadProgressiveInPlace(_ subsampling: JPEG.Subsampling) throws {
        let (width, height): (Int, Int) = (61, 45)
        let bytes: [UInt8] = try Self.progressive(
            width: width, height: height, subsampling: subsampling, restartInterval: 2
        )
        let expected: [UInt8] = try Self.decoded(bytes, as: .rgb, bands: false)
        var actual: [UInt8] = .init(repeating: 0, count: 3 * width * height)
        try bytes.withUnsafeBufferPointer { file in
            try #require(JPEG.BandDecoder(file) != nil)
            try actual.withUnsafeMutableBufferPointer {
                _ = try JPEG.decode(file, as: .rgb, rows: $0.baseAddress!, stride: 3 * width)
            }
        }
        #expect(actual == expected)
    }

    // MARK: encoding

    private static func encoded(
        _ image: JPEG.Image,
        _ options: JPEG.EncodeOptions,
        bands: Bool
    ) throws -> [UInt8] {
        JPEG.BandEncoder.isEnabled = bands
        defer { JPEG.BandEncoder.isEnabled = true }
        return try JPEG.encode(image, options: options)
    }

    /// Whether the band encoder takes the image, and writes `expected`.
    private static func taken(
        _ image: JPEG.Image,
        _ options: JPEG.EncodeOptions,
        writing expected: [UInt8]
    ) throws -> Bool {
        var direct: [UInt8] = []
        let wrote: Bool = try image.pixels.withUnsafeBufferPointer {
            try JPEG.BandEncoder.encode(
                pixels: $0.baseAddress!, width: image.width, height: image.height,
                stride: image.stride, format: image.format, metadata: [],
                options: options, stream: &direct
            )
        }
        return wrote && direct == expected
    }

    /// The picture in any pixel layout, at any stride.
    private static func image(
        width: Int,
        height: Int,
        format: JPEG.PixelFormat,
        padding: Int = 0,
        seed: UInt64 = 0
    ) -> JPEG.Image {
        let rgb: [UInt8] = Self.picture(
            width: width, height: height, seed: seed + .init(width * 1000 + height)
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

    /// The band encoder writes a progressive file from one walk of each
    /// scan, where the tiers walk each twice, and from masks where they
    /// read every level. The file must be the tiers' to the byte: the same
    /// symbols in the same order, so the same counts, the same tables and
    /// the same bits.
    @Test(
        "bands encode progressive files to the tiers' bytes",
        arguments: [false, true], [JPEG.Subsampling.s444, .s422, .s420, .gray]
    )
    func bandsEncodeProgressive(_ accelerated: Bool, _ subsampling: JPEG.Subsampling) throws {
        if accelerated {
            JPEG.Accelerate.install()
        }
        defer { JPEG.Kernel.reset() }

        let sizes: [(Int, Int)] = [
            (1, 1), (1, 17), (17, 1), (3, 3), (7, 9), (8, 8), (9, 7), (16, 16), (17, 17),
            (16, 33), (33, 16), (31, 32), (40, 24), (47, 49), (64, 64), (65, 66), (129, 70),
            (240, 200),
        ]
        var taken: Int = 0
        var cases: Int = 0
        var mismatches: [String] = []

        for (index, (width, height)): (Int, (Int, Int)) in sizes.enumerated() {
            for (quality, restartInterval): (Int, Int)
                in [(85, 0), (40, 3), (95, 1), (100, 8), (70, 50)]
            {
                // Gray pixels make a gray file whatever sampling is asked
                // for.
                let format: JPEG.PixelFormat = [
                    .rgb, .bgra, .argb, .bgr, .init(size: 4, red: 2, green: 1, blue: 0), .gray,
                ][(index + quality / 5) % 6]
                let image: JPEG.Image = Self.image(
                    width: width, height: height, format: format,
                    padding: (index + restartInterval) % 3 == 0 ? 7 : 0
                )
                var options: JPEG.EncodeOptions = .init(
                    quality: quality, subsampling: subsampling, progressive: true,
                    restartInterval: restartInterval
                )
                if index % 4 == 0 {
                    options.metadata = [.comment(data: [UInt8]("bands".utf8))]
                }

                let expected: [UInt8] = try Self.encoded(image, options, bands: false)
                let actual: [UInt8] = try Self.encoded(image, options, bands: true)
                cases += 1
                if actual != expected {
                    mismatches.append("\(width)x\(height) q\(quality) r\(restartInterval)")
                }
                if try Self.taken(image, options, writing: expected) {
                    taken += 1
                }
            }
        }
        #expect(mismatches.isEmpty, "\(mismatches.prefix(8))")
        #expect(taken == cases)
    }

    /// Noise, which is what fills a band: levels in every position, of
    /// every size, with long runs of zeros among them once the low bits
    /// are held back — the codes for sixteen zeros, in a first pass and in
    /// a refinement, and corrections by the dozen in a block.
    @Test("bands encode noise to the tiers' bytes", arguments: [35, 75, 100])
    func bandsEncodeProgressiveNoise(_ quality: Int) throws {
        JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }

        let (width, height): (Int, Int) = (120, 88)
        var state: UInt64 = 0x51A7E ^ UInt64(quality) | 1
        var pixels: [UInt8] = []
        for index: Int in 0 ..< 3 * width * height {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            // Sparse in places, so that some blocks have a few levels far
            // apart.
            let sparse: Bool = (index / (3 * width * 16)) & 1 == 0
            let value: UInt8 = .init(truncatingIfNeeded: state >> 29)
            pixels.append(sparse && state >> 60 != 0 ? 128 : value)
        }
        let image: JPEG.Image = .init(width: width, height: height, format: .rgb, pixels: pixels)
        for subsampling: JPEG.Subsampling in [.s444, .s422, .s420, .gray] {
            for restartInterval: Int in [0, 7] {
                let options: JPEG.EncodeOptions = .init(
                    quality: quality, subsampling: subsampling, progressive: true,
                    restartInterval: restartInterval
                )
                let expected: [UInt8] = try Self.encoded(image, options, bands: false)
                #expect(try Self.encoded(image, options, bands: true) == expected)
                #expect(try Self.taken(image, options, writing: expected))
            }
        }
    }

    /// More finished blocks in a row than one code can count.
    ///
    /// A run of blocks with nothing in a band is written as one code, and
    /// the longest run a code carries is 32767. A flat image of more
    /// blocks than that is one run from end to end in every AC scan, and
    /// has to be cut exactly where the tiers cut it.
    @Test("bands cut a run of finished blocks where the tiers do")
    func bandsEncodeLongRuns() throws {
        JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }

        let (width, height): (Int, Int) = (1480, 1480)
        var pixels: [UInt8] = .init(repeating: 90, count: 3 * width * height)
        // One block that is not flat, in the last row of blocks — 34215
        // blocks in — so that a run is broken by something after it has
        // been cut once.
        for y: Int in 1472 ..< 1480 {
            for x: Int in 1400 ..< 1408 {
                pixels[3 * (y * width + x)] = .init(truncatingIfNeeded: x * 37 + y * 11)
            }
        }
        let image: JPEG.Image = .init(width: width, height: height, format: .rgb, pixels: pixels)
        let options: JPEG.EncodeOptions = .init(subsampling: .s444, progressive: true)
        let expected: [UInt8] = try Self.encoded(image, options, bands: false)
        #expect(try Self.encoded(image, options, bands: true) == expected)
        #expect(try Self.taken(image, options, writing: expected))
    }
}
