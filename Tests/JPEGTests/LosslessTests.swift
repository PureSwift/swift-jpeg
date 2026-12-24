import Foundation
import Testing

@testable import JPEG

/// Covers the lossless process.
///
/// One claim to test, and it admits no tolerance: the samples that come out
/// must be the samples that went in. Every check here is exact equality, and
/// anything less would mean the process is misnamed.
///
/// One test at a time, because some of them turn the row coders off to see
/// what the walk a sample at a time does, and that switch is the whole
/// process's: a test running beside one of those would not know which of
/// the two it had tested.
@Suite(.serialized)
struct LosslessTests {
    private static func image(
        precision: Int,
        width: Int = 61,
        height: Int = 43
    ) throws -> (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) {
        let ceiling: Int = (1 << precision) - 1
        let layout: JPEG.Layout<JPEG.Common> = try .init(
            format: .rgb(82, 71, 66, precision: precision),
            process: .lossless(coding: .huffman, differential: false),
            width: width,
            height: height,
            sampling: .init(repeating: .init(x: 1, y: 1), count: 3),
            selectors: .init(repeating: 0, count: 3)
        )

        var values: [UInt16] = .init(repeating: 0, count: width * height * 3)
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                let base: Int = (y * width + x) * 3
                // A smooth ramp, a hard checkerboard and a second ramp: the
                // first suits a plane predictor, the second suits none of them,
                // and between them they keep any single predictor from looking
                // accidentally good.
                values[base] = .init(x * ceiling / width)
                values[base + 1] = .init((x ^ y) & 1 == 0 ? 0 : ceiling)
                values[base + 2] = .init(y * ceiling / height)
            }
        }
        return (.init(layout: layout, values: values), values)
    }

    private static func identical(
        _ image: JPEG.Data.Lossless<JPEG.Common>,
        _ other: JPEG.Data.Lossless<JPEG.Common>
    ) -> Bool {
        guard
        image.layout.width == other.layout.width,
        image.layout.height == other.layout.height,
        image.planes.count == other.planes.count
        else {
            return false
        }
        for plane: Int in image.planes.indices {
            for y: Int in 0 ..< image.layout.height {
                for x: Int in 0 ..< image.layout.width {
                    if image.planes[plane][x: x, y: y] != other.planes[plane][x: x, y: y] {
                        return false
                    }
                }
            }
        }
        return true
    }

    /// Every predictor at every precision the process allows at the extremes.
    @Test(arguments: JPEG.Predictor.allCases, [8, 12, 16])
    func roundTripsExactly(_ predictor: JPEG.Predictor, _ precision: Int) throws {
        let (source, _): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: precision)

        var encoded: [UInt8] = []
        try source.compress(stream: &encoded, predictor: predictor)
        let decoded: JPEG.Data.Lossless<JPEG.Common> = try .decompress(encoded)

        #expect(
            Self.identical(source, decoded),
            "predictor \(predictor.rawValue) at \(precision)-bit is not exact"
        )
    }

    private static func resource(_ name: String, _ ext: String) throws -> [UInt8] {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/\(name)", withExtension: ext)
        )
        return .init(try Data(contentsOf: url))
    }

    /// Files libjpeg-turbo 3.1.3 wrote, of a picture made by a rule that is
    /// repeated here, so that what they must decode to is known without
    /// asking any decoder.
    ///
    /// The first has a point transform of two bits and the fourth
    /// predictor. Its samples come back without their low two bits, and
    /// this library once predicted each from neighbours that had been
    /// given those bits back as zeros, four times too large.
    ///
    /// The second has a restart interval of two rows and the sixth
    /// predictor. The row that opens an interval is predicted from the
    /// left, all of it, and this library once predicted all but its first
    /// sample by the scan's rule, from a row above that the encoder had not
    /// used.
    ///
    /// Neither showed in a round trip, since the encoder here was right
    /// about the first and wrong the same way about the second, nor with
    /// the first predictor, which is the one most files use.
    @Test(arguments: [("ref-lossless-pt", 3, 2), ("ref-lossless-restart", 1, 0)])
    func decodesReferenceImages(_ name: String, _ planes: Int, _ transform: Int) throws {
        let (width, height): (Int, Int) = (67, 41)
        var state: UInt32 = 0x2545_F491
        var source: [UInt16] = []
        for index: Int in 0 ..< planes * width * height {
            state ^= state << 13
            state ^= state >> 17
            state ^= state << 5
            let pixel: Int = index / planes
            let value: Int = (pixel % width) * 3 + (pixel / width) * 2 + Int(state & 31)
            source.append(.init(UInt8(truncatingIfNeeded: value)))
        }

        for rows: Bool in [true, false] {
            JPEG.LosslessRows.isEnabled = rows
            defer { JPEG.LosslessRows.isEnabled = true }
            let decoded: JPEG.Data.Lossless<JPEG.Common> =
                try .decompress(try Self.resource(name, "jpg"))
            #expect(decoded.planes.count == planes)
            var wrong: Int = 0
            for plane: Int in decoded.planes.indices {
                for y: Int in 0 ..< height {
                    for x: Int in 0 ..< width {
                        let expected: UInt16 =
                            (source[(y * width + x) * planes + plane] >> transform) << transform
                        if decoded.planes[plane][x: x, y: y] != expected {
                            wrong += 1
                        }
                    }
                }
            }
            #expect(wrong == 0, "\(name), rows \(rows)")
        }
    }

    /// The row coders are held to the walk a sample at a time: the same
    /// bytes from the encoder, and the same samples from the decoder, for
    /// every predictor, with and without a point transform, with and
    /// without restart intervals, at each precision, for three components
    /// and for one.
    @Test(arguments: JPEG.Predictor.allCases, [8, 12, 16])
    func rowsMatchTheWalk(_ predictor: JPEG.Predictor, _ precision: Int) throws {
        let (width, height): (Int, Int) = (37, 23)
        let (color, values): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: precision, width: width, height: height)
        let gray: JPEG.Data.Lossless<JPEG.Common> = .init(
            layout: try .init(
                format: .y(1, precision: precision),
                process: .lossless(coding: .huffman, differential: false),
                width: width,
                height: height,
                sampling: [.init(x: 1, y: 1)],
                selectors: [0]
            ),
            // Noise on a slope, which no predictor makes little of.
            values: (0 ..< width * height).map {
                let noise: Int = ($0 &* 2_654_435_761) >> 7 & 63
                return .init(($0 % width * 5 + noise) & ((1 << precision) - 1))
            }
        )
        // The planes are the samples it was given, taken apart: every
        // other check here is of one thing this library made against
        // another, and would pass if all three planes were the first.
        var misplaced: Int = 0
        for plane: Int in 0 ..< 3 {
            for y: Int in 0 ..< height {
                for x: Int in 0 ..< width
                where color.planes[plane][x: x, y: y] != values[(y * width + x) * 3 + plane] {
                    misplaced += 1
                }
            }
        }
        #expect(misplaced == 0)

        func coded(
            _ image: JPEG.Data.Lossless<JPEG.Common>, _ transform: Int, _ interval: Int, rows: Bool
        ) throws -> [UInt8] {
            JPEG.LosslessRows.isEnabled = rows
            defer { JPEG.LosslessRows.isEnabled = true }
            var encoded: [UInt8] = []
            try image.compress(
                stream: &encoded, predictor: predictor, transform: transform,
                restartInterval: interval
            )
            return encoded
        }
        func decoded(_ bytes: [UInt8], rows: Bool) throws -> JPEG.Data.Lossless<JPEG.Common> {
            JPEG.LosslessRows.isEnabled = rows
            defer { JPEG.LosslessRows.isEnabled = true }
            return try .decompress(bytes)
        }

        for image: JPEG.Data.Lossless<JPEG.Common> in [color, gray] {
            for (transform, interval): (Int, Int) in [
                (0, 0), (0, width), (0, 3 * width), (3, 0), (2, 2 * width), (precision - 1, 0),
            ] {
                let label: String =
                    "\(image.planes.count) planes, transform \(transform), interval \(interval)"
                let walked: [UInt8] = try coded(image, transform, interval, rows: false)
                let rowed: [UInt8] = try coded(image, transform, interval, rows: true)
                #expect(rowed == walked, "\(label)")

                let fromWalk: JPEG.Data.Lossless<JPEG.Common> = try decoded(walked, rows: false)
                let fromRows: JPEG.Data.Lossless<JPEG.Common> = try decoded(walked, rows: true)
                #expect(Self.identical(fromRows, fromWalk), "\(label)")

                // And what both must be: the samples without the bits the
                // transform drops.
                var wrong: Int = 0
                for plane: Int in image.planes.indices {
                    for y: Int in 0 ..< height {
                        for x: Int in 0 ..< width {
                            let expected: UInt16 =
                                (image.planes[plane][x: x, y: y] >> transform) << transform
                            if fromRows.planes[plane][x: x, y: y] != expected {
                                wrong += 1
                            }
                        }
                    }
                }
                #expect(wrong == 0, "\(label)")

                // The pixels as one array. From the rows it is the array
                // they were decoded into, kept, and from the walk it is put
                // together from the planes: the same samples either way.
                #expect(fromRows.whole != nil, "\(label)")
                #expect(fromWalk.whole == nil, "\(label)")
                #expect(
                    fromRows.rectangular().values == fromWalk.rectangular().values, "\(label)"
                )
                #expect(
                    fromRows.rectangular().values == fromRows.planar().interleaved().values,
                    "\(label)"
                )
                // And not kept past a write to a plane.
                var written: JPEG.Data.Lossless<JPEG.Common> = fromRows
                written[0][x: 1, y: 1] ^= 1
                #expect(written.whole == nil)
                #expect(
                    written.rectangular().values == written.planar().interleaved().values,
                    "\(label)"
                )
                #expect(written.rectangular().values != fromRows.rectangular().values)

                // And straight to pixels, which makes no planes for a file
                // like this one when the rows are on and makes them as
                // ever when they are not.
                for rows: Bool in [true, false] {
                    JPEG.LosslessRows.isEnabled = rows
                    defer { JPEG.LosslessRows.isEnabled = true }
                    let pixels: JPEG.Data.Rectangular<JPEG.Common> =
                        try JPEG.Data.Lossless<JPEG.Common>.pixels(walked)
                    #expect(pixels.values == fromWalk.rectangular().values, "\(label)")
                    #expect(pixels.width == width && pixels.height == height)
                    #expect(pixels.stride == image.planes.count)
                }
            }
        }
    }

    /// `pixels(_:)` decodes a file of one whole scan without making planes,
    /// and has to make them after all if the file goes on. A second scan,
    /// of the first component alone, is written into the planes, so they
    /// have to hold what the first scan decoded by then: the other two
    /// components come from nowhere else.
    ///
    /// There is no encoder that writes such a file, so one is put together:
    /// the scan of a gray image, with its table, set after the scan of a
    /// color one whose first component has the same name.
    @Test(arguments: [8, 12])
    func pixelsOfTwoScans(_ precision: Int) throws {
        let (width, height): (Int, Int) = (37, 23)
        let (color, values): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: precision, width: width, height: height)
        let second: [UInt16] = (0 ..< width * height).map {
            .init(($0 &* 40503 >> 3) & ((1 << precision) - 1))
        }
        let gray: JPEG.Data.Lossless<JPEG.Common> = .init(
            layout: try .init(
                format: .y(82, precision: precision),
                process: .lossless(coding: .huffman, differential: false),
                width: width,
                height: height,
                sampling: [.init(x: 1, y: 1)],
                selectors: [0]
            ),
            values: second
        )

        func encoded(_ image: JPEG.Data.Lossless<JPEG.Common>) throws -> [UInt8] {
            var bytes: [UInt8] = []
            try image.compress(stream: &bytes, predictor: .horizontal)
            return bytes
        }
        // Where a file's first Huffman table segment starts, by walking its
        // segments, which all carry their length until the scan.
        func tables(of bytes: [UInt8]) throws -> Int {
            var i: Int = 2
            while i + 3 < bytes.count, bytes[i] == 0xFF, bytes[i + 1] != 0xC4 {
                try #require(bytes[i + 1] != 0xDA)
                i += 2 + (Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]))
            }
            return i
        }
        let first: [UInt8] = try encoded(color)
        let other: [UInt8] = try encoded(gray)
        let spliced: [UInt8] = first.dropLast(2) + other[try tables(of: other)...]

        // What it is: the gray image where the first component was, and
        // the color one's other two.
        var expected: [UInt16] = values
        for index: Int in 0 ..< width * height {
            expected[3 * index] = second[index]
        }

        for rows: Bool in [true, false] {
            JPEG.LosslessRows.isEnabled = rows
            defer { JPEG.LosslessRows.isEnabled = true }
            let whole: JPEG.Data.Lossless<JPEG.Common> = try .decompress(spliced)
            #expect(whole.rectangular().values == expected, "rows \(rows)")
            #expect(whole.whole == nil)
            #expect(
                try JPEG.Data.Lossless<JPEG.Common>.pixels(spliced).values == expected,
                "rows \(rows)"
            )
        }
    }

    /// Differences of every size, most of them rare: a flat field with a
    /// spike of each power of two here and there. The table built for
    /// that gives the rare sizes codes of ten bits and more, which the row
    /// decoder does not find in its table of short codes and must look
    /// up the long way.
    @Test
    func decodesLongCodes() throws {
        let (width, height): (Int, Int) = (256, 96)
        var values: [UInt16] = .init(repeating: 1000, count: width * height)
        var spikes: Int = 0
        for power: Int in 0 ..< 16 {
            // Half as many of each size as of the one before, which is
            // what makes a code a bit longer for each.
            for _: Int in 0 ..< 1 << Swift.max(0, 11 - power) {
                values[3 * spikes + 5] = .init(truncatingIfNeeded: 1000 + (1 << power))
                spikes += 1
            }
        }
        let source: JPEG.Data.Lossless<JPEG.Common> = .init(
            layout: try .init(
                format: .y(1, precision: 16),
                process: .lossless(coding: .huffman, differential: false),
                width: width,
                height: height,
                sampling: [.init(x: 1, y: 1)],
                selectors: [0]
            ),
            values: values
        )
        var encoded: [UInt8] = []
        try source.compress(stream: &encoded, predictor: .horizontal)

        // That the table is what this is a test of: some code is longer
        // than the nine bits the short table is reached by.
        var longest: Int = 0
        for i: Int in 0 ..< encoded.count - 1 where encoded[i] == 0xFF && encoded[i + 1] == 0xC4 {
            for length: Int in 1 ... 16 where encoded[i + 4 + length] > 0 {
                longest = Swift.max(longest, length)
            }
        }
        #expect(longest > 9)

        let decoded: JPEG.Data.Lossless<JPEG.Common> = try .decompress(encoded)
        #expect(Self.identical(source, decoded))
    }

    @Test
    func writesALosslessFrameHeader() throws {
        let (source, _): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: 8)
        var encoded: [UInt8] = []
        try source.compress(stream: &encoded, predictor: .plane)

        // SOF3 is lossless sequential Huffman.
        var frame: Int?
        for i: Int in 0 ..< encoded.count - 1
        where encoded[i] == 0xFF && 0xC0 ... 0xCF ~= encoded[i + 1]
            && ![0xC4, 0xC8, 0xCC].contains(encoded[i + 1])
        {
            frame = i
            break
        }
        #expect(encoded[try #require(frame) + 1] == 0xC3)

        // The scan header reuses the spectral selection fields: Ss carries the
        // predictor and Se must be zero. Writing the band's upper bound there,
        // as the DCT processes do, produces a header no decoder accepts.
        var scan: Int?
        for i: Int in 0 ..< encoded.count - 1 where encoded[i] == 0xFF && encoded[i + 1] == 0xDA {
            scan = i
            break
        }
        let body: Int = try #require(scan) + 4
        let components: Int = .init(encoded[body])
        #expect(encoded[body + 1 + 2 * components] == 4, "Ss carries the predictor")
        #expect(encoded[body + 2 + 2 * components] == 0, "Se must be zero")
        #expect(encoded[body + 3 + 2 * components] == 0, "Ah and Al must be zero")

        // No quantization tables: there is nothing to quantize.
        let quantization: Bool = (0 ..< encoded.count - 1).contains {
            encoded[$0] == 0xFF && encoded[$0 + 1] == 0xDB
        }
        #expect(!quantization, "a lossless image defines no quantization table")
    }

    @Test
    func pointTransformTradesExactnessForSize() throws {
        let (source, _): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: 8)

        var exact: [UInt8] = []
        try source.compress(stream: &exact, predictor: .plane, transform: 0)
        var reduced: [UInt8] = []
        try source.compress(stream: &reduced, predictor: .plane, transform: 2)

        #expect(reduced.count < exact.count, "a point transform must shrink the output")

        // And it is the one way this process loses anything, so the result is
        // deliberately *not* identical.
        let decoded: JPEG.Data.Lossless<JPEG.Common> = try .decompress(reduced)
        #expect(!Self.identical(source, decoded))
    }

    @Test
    func rejectsAnInvalidPredictor() throws {
        // Ss of zero means "no prediction", which T.81 reserves for the
        // differential frames of a hierarchical sequence.
        var encoded: [UInt8] = []
        let (source, _): (JPEG.Data.Lossless<JPEG.Common>, [UInt16]) =
            try Self.image(precision: 8)
        try source.compress(stream: &encoded, predictor: .plane)

        var scan: Int?
        for i: Int in 0 ..< encoded.count - 1 where encoded[i] == 0xFF && encoded[i + 1] == 0xDA {
            scan = i
            break
        }
        let body: Int = try #require(scan) + 4
        let components: Int = .init(encoded[body])
        encoded[body + 1 + 2 * components] = 0

        let failure: JPEG.Failure? = #expect(throws: JPEG.Failure.self) {
            _ = try JPEG.Data.Lossless<JPEG.Common>.decompress(encoded)
        }
        // The stage is the useful part of the assertion: it says the failure
        // was found where it should have been.
        #expect(failure?.stage == JPEG.ParsingError.namespace)
    }
}
