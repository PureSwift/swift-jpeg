import Foundation
import Testing

@testable import JPEG
import JPEGAccelerate

/// An accelerated kernel is only useful if it computes what it replaced.
///
/// These install the accelerated transforms and check them against the portable
/// ones block by block. A decoded image would not do: it averages the transform
/// together with upsampling and colour conversion, and a kernel that was wrong
/// in one lane out of eight — the classic vector bug, an index or a shuffle
/// mask off by one — would still produce a picture that looked fine.
///
/// Serialized because the kernel seam is process-wide state. Tests that run in
/// parallel would install over each other.
@Suite("Accelerate", .serialized)
struct AccelerateTests {
    private struct Generator {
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

    /// Runs `body` with the accelerated kernels installed, then restores the
    /// portable ones however it exits.
    private static func accelerated<T>(_ body: (String) throws -> T) rethrows -> T {
        let installed: String = JPEG.Accelerate.install()
        defer { JPEG.Kernel.reset() }
        return try body(installed)
    }

    /// Detection must agree with the machine, and installation must be honest
    /// about what it did.
    @Test("detects and installs")
    func detection() {
        let features: [String] = JPEG.Accelerate.features
        Self.accelerated { installed in
            // The order has to match the order `install` prefers them in, not
            // just the set of things the processor can do.
            if features.contains("avx2") {
                #expect(installed == "avx2")
            } else if features.contains("neon") {
                #expect(installed == "neon")
            } else {
                // No accelerated kernel for this processor is a correct
                // outcome, not a skipped test: the portable path is the
                // product too.
                #expect(installed == "portable")
            }
        }
        #expect(JPEG.Kernel.description == "portable", "install must be undoable")
    }

    /// The accelerated inverse transform against the portable one.
    @Test("inverse transform matches")
    func inverse() {
        var generator: Generator = .init(seed: 0xACCE1)
        var worst: Int = 0
        var blocks: Int = 0

        Self.accelerated { installed in
            guard installed != "portable" else {
                return
            }
            for _: Int in 0 ..< 4096 {
                var coefficients: [Int32] = .init(repeating: 0, count: 64)
                coefficients[0] = .init(truncatingIfNeeded: generator.next() % 16384) - 8192
                for _: Int in 0 ..< 8 {
                    let z: Int = .init(generator.next() % 63) + 1
                    coefficients[JPEG.zigzag[z]] =
                        .init(truncatingIfNeeded: generator.next() % 4096) - 2048
                }

                var fast: [UInt16] = .init(repeating: 0, count: 64)
                fast.withUnsafeMutableBufferPointer { samples in
                    coefficients.withUnsafeBufferPointer { coefficients in
                        JPEG.Kernel.inverseTransform(
                            coefficients.baseAddress!, 8, samples.baseAddress!
                        )
                    }
                }

                var portable: [UInt16] = .init(repeating: 0, count: 64)
                portable.withUnsafeMutableBufferPointer { samples in
                    coefficients.withUnsafeBufferPointer { coefficients in
                        JPEG.IDCT.transform8(coefficients, precision: 8, into: samples)
                    }
                }

                for (a, b): (UInt16, UInt16) in zip(fast, portable) {
                    worst = max(worst, abs(Int(a) - Int(b)))
                }
                blocks += 1
            }
        }

        // Exact. Both run the same factorization with the same constants and
        // the same descaling; the only difference is 32-bit lanes against
        // 64-bit accumulators, and for coefficients in this range that cannot
        // change a result. A single count of disagreement would mean a lane
        // is being computed differently, not rounded differently.
        #expect(worst == 0, "worst deviation \(worst) over \(blocks) blocks")
    }

    /// The fused dequantize-and-transform against the two steps it replaces.
    ///
    /// Held to bit equality, not to a tolerance. It is the same transform over
    /// the same products; the only difference is that the products stay in
    /// registers. Any disagreement is a defect, not rounding.
    ///
    /// The factors are drawn across the whole `UInt16` range and the levels
    /// across the whole `Int16` range on purpose. Their product is at most
    /// 2147385345, which is inside `Int32` by about 98,000 — a margin thin
    /// enough that a kernel widening to the wrong lane type, or the scalar
    /// path being changed to a narrower one, shows up here rather than on some
    /// future image.
    @Test("fused dequantize and transform matches")
    func fusedDequantize() {
        var generator: Generator = .init(seed: 0xDEC0DE)
        var worst: Int = 0
        var blocks: Int = 0

        Self.accelerated { installed in
            guard let fused: JPEG.Kernel.DequantizeInverseTransform =
                JPEG.Kernel.dequantizeInverseTransform
            else {
                // No fused kernel on this machine; the engine takes the two
                // step path and there is nothing to compare against.
                _ = installed
                return
            }

            for round: Int in 0 ..< 4096 {
                var levels: [Int16] = .init(repeating: 0, count: 64)
                var factors: [UInt16] = .init(repeating: 0, count: 64)
                for z: Int in 0 ..< 64 {
                    // Every round exercises a different corner. The extremes
                    // are what pin the 32-bit product bound.
                    switch round % 4 {
                    case 0:
                        factors[z] = .init(truncatingIfNeeded: generator.next() % 255 + 1)
                        levels[z] = .init(truncatingIfNeeded: generator.next() % 2048) - 1024
                    case 1:
                        factors[z] = .max
                        levels[z] = z % 2 == 0 ? .max : .min
                    case 2:
                        factors[z] = 1
                        levels[z] = .init(truncatingIfNeeded: generator.next())
                    default:
                        factors[z] = .init(truncatingIfNeeded: generator.next())
                        levels[z] = .init(truncatingIfNeeded: generator.next() % 512) - 256
                    }
                }
                // Only a few nonzero coefficients in the common rounds, which
                // is what survives quantization on a real image.
                if round % 4 == 0 {
                    for z: Int in 9 ..< 64 {
                        levels[JPEG.zigzag[z]] = 0
                    }
                }

                var fast: [UInt16] = .init(repeating: 0, count: 64)
                fast.withUnsafeMutableBufferPointer { samples in
                    levels.withUnsafeBufferPointer { levels in
                        factors.withUnsafeBufferPointer { factors in
                            fused(
                                levels.baseAddress!,
                                factors.baseAddress!,
                                8,
                                samples.baseAddress!
                            )
                        }
                    }
                }

                // The two steps, exactly as the engine performs them when no
                // fused kernel is installed.
                var coefficients: [Int32] = .init(repeating: 0, count: 64)
                for z: Int in 0 ..< 64 {
                    coefficients[z] = .init(levels[z]) * .init(factors[z])
                }
                var separate: [UInt16] = .init(repeating: 0, count: 64)
                separate.withUnsafeMutableBufferPointer { samples in
                    coefficients.withUnsafeBufferPointer { coefficients in
                        JPEG.Kernel.inverseTransform(
                            coefficients.baseAddress!, 8, samples.baseAddress!
                        )
                    }
                }

                for (a, b): (UInt16, UInt16) in zip(fast, separate) {
                    worst = max(worst, abs(Int(a) - Int(b)))
                }
                blocks += 1
            }
        }

        #expect(worst == 0, "worst deviation \(worst) over \(blocks) blocks")
    }

    /// The accelerated forward transform against the portable one.
    @Test("forward transform matches")
    func forward() {
        var generator: Generator = .init(seed: 0xDEC0DE)
        var worst: Int = 0
        var blocks: Int = 0

        Self.accelerated { installed in
            guard installed != "portable" else {
                return
            }
            for _: Int in 0 ..< 4096 {
                let samples: [UInt16] = (0 ..< 64).map { _ in
                    .init(truncatingIfNeeded: generator.next() % 256)
                }

                var fast: [Int32] = .init(repeating: 0, count: 64)
                fast.withUnsafeMutableBufferPointer { coefficients in
                    samples.withUnsafeBufferPointer { samples in
                        JPEG.Kernel.forwardTransform(
                            samples.baseAddress!, 8, coefficients.baseAddress!
                        )
                    }
                }

                var portable: [Int32] = .init(repeating: 0, count: 64)
                portable.withUnsafeMutableBufferPointer { coefficients in
                    samples.withUnsafeBufferPointer { samples in
                        JPEG.FDCT.transform8(samples, precision: 8, into: coefficients)
                    }
                }

                for (a, b): (Int32, Int32) in zip(fast, portable) {
                    worst = max(worst, abs(Int(a) - Int(b)))
                }
                blocks += 1
            }
        }

        #expect(worst == 0, "worst deviation \(worst) over \(blocks) blocks")
    }

    /// Runs whichever color transform is installed, over a buffer with a
    /// sentinel past the end.
    private static func converted(
        _ interleaved: [UInt16], shift: Int32, padding: Int
    ) -> [UInt8] {
        // Three samples in per pixel and three bytes out, so the output is the
        // same count as the input.
        var output: [UInt8] = .init(
            repeating: 0xAA, count: interleaved.count + padding
        )
        output.withUnsafeMutableBufferPointer { output in
            interleaved.withUnsafeBufferPointer { input in
                JPEG.Kernel.colorTransform(
                    input.baseAddress!,
                    interleaved.count / 3,
                    shift,
                    output.baseAddress!
                )
            }
        }
        return output
    }

    /// The accelerated color transform against the portable one.
    ///
    /// Held to exactness, unlike the transforms. Those are two roundings of one
    /// real-valued factorization and may legitimately differ in the last bit;
    /// this is one fixed-point matrix with one rounding, so a disagreement of a
    /// single count would not be rounding, it would be a tint on every pixel of
    /// every image — visible only to users of whichever processor selected the
    /// wrong kernel.
    ///
    /// Every pixel count from one to forty, because the kernel converts eight
    /// at a time and an image whose pixel count is not a multiple of eight is
    /// the ordinary case rather than the edge one. The padding past the end
    /// catches the other half of that mistake: a kernel that writes a whole
    /// vector where only a tail was asked for.
    @Test("color transform matches")
    func color() {
        var generator: Generator = .init(seed: 0xC0FFEE)

        // Zero is 8-bit, four is the 12-bit path. The negative ones are formats
        // narrower than a byte, which are rare but reachable, and shift the
        // other way — the direction a kernel written for the common case gets
        // wrong.
        for shift: Int32 in [0, 4, 8, -1, -2] {
            for count: Int in 1 ... 40 {
                let interleaved: [UInt16] = (0 ..< 3 * count).map { _ in
                    .init(truncatingIfNeeded: generator.next())
                }

                var fast: [UInt8] = []
                Self.accelerated { installed in
                    guard installed != "portable" else {
                        return
                    }
                    fast = Self.converted(interleaved, shift: shift, padding: 16)
                }
                guard !fast.isEmpty else {
                    return
                }

                let portable: [UInt8] = Self.converted(
                    interleaved, shift: shift, padding: 16
                )
                #expect(fast == portable, "shift \(shift), \(count) pixels")
            }
        }
    }

    /// Runs whichever encoding color transform is installed, over a buffer with
    /// a sentinel past the end.
    private static func packed(
        _ pixels: [UInt8],
        size: Int32,
        red: Int32,
        green: Int32,
        blue: Int32,
        count: Int,
        padding: Int
    ) -> [UInt16] {
        var output: [UInt16] = .init(repeating: 0xAAAA, count: 3 * count + padding)
        output.withUnsafeMutableBufferPointer { output in
            pixels.withUnsafeBufferPointer { input in
                JPEG.Kernel.forwardColorTransform(
                    input.baseAddress!, size, red, green, blue, count,
                    output.baseAddress!
                )
            }
        }
        return output
    }

    /// The accelerated encoding color transform against the portable one.
    ///
    /// Every channel arrangement, not just RGB. The kernel builds its gather
    /// masks from the offsets it is given, so an arrangement it has never seen
    /// is the ordinary case rather than the exotic one — and a size of five is
    /// included because the vector path has to decline a pixel size it cannot
    /// gather rather than compute something wrong.
    @Test("encoding color transform matches")
    func forwardColor() {
        var generator: Generator = .init(seed: 0xFEED)

        let layouts: [(size: Int32, red: Int32, green: Int32, blue: Int32)] = [
            (3, 0, 1, 2),   // RGB
            (3, 2, 1, 0),   // BGR
            (4, 0, 1, 2),   // RGBX
            (4, 2, 1, 0),   // BGRX
            (4, 1, 2, 3),   // XRGB
            (4, 3, 2, 1),   // XBGR
            (5, 0, 2, 4),   // no vector path
        ]

        for layout: (size: Int32, red: Int32, green: Int32, blue: Int32) in layouts {
            for count: Int in 1 ... 40 {
                let pixels: [UInt8] = (0 ..< count * .init(layout.size)).map { _ in
                    .init(truncatingIfNeeded: generator.next() >> 56)
                }

                var fast: [UInt16] = []
                Self.accelerated { installed in
                    guard installed != "portable" else {
                        return
                    }
                    fast = Self.packed(
                        pixels, size: layout.size, red: layout.red,
                        green: layout.green, blue: layout.blue,
                        count: count, padding: 16
                    )
                }
                guard !fast.isEmpty else {
                    return
                }

                let portable: [UInt16] = Self.packed(
                    pixels, size: layout.size, red: layout.red,
                    green: layout.green, blue: layout.blue,
                    count: count, padding: 16
                )
                #expect(fast == portable, "\(layout), \(count) pixels")
            }
        }
    }

    /// A whole image must decode identically either way.
    ///
    /// The block tests above cover the arithmetic; this covers the wiring —
    /// that the kernel actually gets called, with the right buffers, for every
    /// block of every plane including the padded ones at the edges.
    @Test("whole image decodes identically")
    func image() throws {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/subsampled", withExtension: "jpg")
        )
        let bytes: [UInt8] = .init(try Data(contentsOf: url))

        let portable: [JPEG.RGB] = try JPEG.Data.Rectangular<JPEG.Common>
            .decompress(bytes).unpack(as: JPEG.RGB.self)

        let accelerated: [JPEG.RGB] = try Self.accelerated { _ in
            try JPEG.Data.Rectangular<JPEG.Common>
                .decompress(bytes).unpack(as: JPEG.RGB.self)
        }

        #expect(portable.count == accelerated.count)
        #expect(portable == accelerated)
    }

    /// The fused transform-and-quantize must produce exactly the levels the
    /// two separate steps do.
    ///
    /// Held to bit equality because both halves are: the transform is the
    /// same factorization, and the quantizer is the same reciprocal multiply
    /// with the tables narrowed to 32 bits. A lane computed differently —
    /// the odd lanes go through a second multiply and a blend — would not be
    /// a rounding difference, it would be a wrong coefficient.
    ///
    /// The blocks are read out of the middle of a wider buffer at a stride
    /// that is not eight, because that is how the engine calls it and a
    /// kernel that assumed contiguous rows would pass on a packed block. The
    /// tables run from the smallest factor that narrows, 2, to the largest a
    /// table can hold, and the samples across the whole range at both
    /// precisions the transform codes.
    @Test("fused transform and quantize matches")
    func fusedQuantize() throws {
        var generator: Generator = .init(seed: 0x9A77)
        var blocks: Int = 0
        var mismatches: Int = 0

        try Self.accelerated { _ in
            guard let fused: JPEG.Kernel.ForwardTransformQuantize =
                JPEG.Kernel.forwardTransformQuantize
            else {
                // No fused kernel on this machine; the engine takes the two
                // step path and there is nothing to compare against.
                return
            }
            let transform: JPEG.Kernel.ForwardTransform = JPEG.Kernel.forwardTransform

            let stride: Int = 13
            for round: Int in 0 ..< 4096 {
                let precision: Int = round % 3 == 2 ? 12 : 8
                let ceiling: UInt64 = 1 << UInt64(precision)

                var factors: [UInt16] = .init(repeating: 0, count: 64)
                for z: Int in 0 ..< 64 {
                    switch round % 4 {
                    case 0:     factors[z] = .init(generator.next() % 254 + 2)
                    case 1:     factors[z] = 2
                    case 2:     factors[z] = .init(generator.next() % 65534 + 2)
                    default:    factors[z] = .max
                    }
                }
                let table: JPEG.Table.Quantization = .init(
                    factors: factors, target: 0, precision: .uint16
                )
                // A table this large may be one the reciprocal form declines,
                // in which case the engine would not have called the kernel.
                guard
                let reciprocal: JPEG.Table.Quantization.Reciprocal =
                    table.reciprocal(precision: precision),
                let narrowed: (multipliers: [UInt32], addends: [UInt32]) =
                    reciprocal.narrowed
                else {
                    continue
                }

                var plane: [UInt16] = .init(repeating: 0, count: stride * 8 + 5)
                var block: [UInt16] = .init(repeating: 0, count: 64)
                for y: Int in 0 ..< 8 {
                    for x: Int in 0 ..< 8 {
                        let sample: UInt16
                        switch round % 5 {
                        // Flat extremes and a checkerboard are what reach the
                        // largest coefficients; noise reaches everything else.
                        case 0:     sample = .init(ceiling - 1)
                        case 1:     sample = (x ^ y) & 1 == 0 ? 0 : .init(ceiling - 1)
                        default:    sample = .init(generator.next() % ceiling)
                        }
                        plane[3 + y * stride + x] = sample
                        block[y * 8 + x] = sample
                    }
                }

                var fast: [Int16] = .init(repeating: 0, count: 64)
                plane.withUnsafeBufferPointer { plane in
                    fused(
                        plane.baseAddress! + 3, stride, .init(precision),
                        narrowed.multipliers, narrowed.addends, &fast
                    )
                }

                var coefficients: [Int32] = .init(repeating: 0, count: 64)
                transform(block, .init(precision), &coefficients)
                var slow: [Int16] = .init(repeating: 0, count: 64)
                coefficients.withUnsafeBufferPointer { coefficients in
                    slow.withUnsafeMutableBufferPointer { levels in
                        JPEG.FDCT.quantize(coefficients, by: reciprocal, into: levels)
                    }
                }

                blocks += 1
                if fast != slow {
                    mismatches += 1
                }
            }

            #expect(blocks > 2048, "too few tables narrowed to say anything")
        }
        #expect(mismatches == 0, "\(mismatches) of \(blocks) blocks differ")
    }

    /// A whole image must encode to the same bytes either way.
    ///
    /// The wiring twin of the block test above: that the fused kernel is
    /// handed the right block of the right plane with the right table, for
    /// every block including the padded ones at the edges. Quality 100 is in
    /// the list because its tables are full of ones, which do not narrow —
    /// so it is the case where the engine has to decline the kernel, plane by
    /// plane, and take its own path.
    @Test("whole image encodes identically", arguments: [35, 85, 100])
    func encodes(_ quality: Int) throws {
        var generator: Generator = .init(seed: 0xE1C0DE)
        let (width, height): (Int, Int) = (133, 101)
        var pixels: [UInt8] = []
        for y: Int in 0 ..< height {
            for x: Int in 0 ..< width {
                // Structure with noise over it, so the quantizer sees large
                // coefficients and small ones.
                let noise: Int = .init(generator.next() >> 59)
                pixels.append(.init(truncatingIfNeeded: x * 2 + noise))
                pixels.append(.init(truncatingIfNeeded: y * 2 + noise))
                pixels.append(.init(truncatingIfNeeded: (x ^ y) * 3 + noise))
            }
        }
        let image: JPEG.Image = .init(width: width, height: height, format: .rgb, pixels: pixels)

        for subsampling: JPEG.Subsampling in [.s444, .s420, .gray] {
            let options: JPEG.EncodeOptions = .init(quality: quality, subsampling: subsampling)
            let portable: [UInt8] = try JPEG.encode(image, options: options)
            let accelerated: [UInt8] = try Self.accelerated { _ in
                try JPEG.encode(image, options: options)
            }
            #expect(portable == accelerated, "\(subsampling)")
        }
    }

    /// The upsampling kernel must reproduce the engine's inline loop exactly.
    ///
    /// The whole-image test above covers it at one size; this sweeps sizes so
    /// that the kernel's vector body and scalar tail cover different shares of
    /// each row, including widths whose interior is too narrow for the vector
    /// body to run at all. Bit equality, not a tolerance: the kernel computes
    /// the same integers or it is a different filter.
    @Test("upsampling matches the inline loop")
    func upsampling() throws {
        var generator: Generator = .init(seed: 0x5CA1E)

        for width: Int in [4, 5, 16, 17, 18, 19, 31, 32, 33, 47, 133] {
            for height: Int in [2, 3, 16, 17, 101] {
                let layout: JPEG.Layout<JPEG.Common> = try .init(
                    format: .ycc(1, 2, 3, precision: 8),
                    process: .baseline,
                    width: width,
                    height: height,
                    sampling: [.init(x: 2, y: 2), .init(x: 1, y: 1), .init(x: 1, y: 1)],
                    selectors: [0, 1, 1]
                )
                let values: [UInt16] = (0 ..< width * height * 3).map { _ in
                    .init(truncatingIfNeeded: generator.next() >> 56)
                }
                let planar: JPEG.Data.Planar<JPEG.Common> = JPEG.Data.Rectangular(
                    layout: layout, values: values
                ).subsampled()

                let portable: [UInt16] = planar.interleaved().values
                let accelerated: [UInt16] = Self.accelerated { _ in
                    planar.interleaved().values
                }

                #expect(portable == accelerated, "\(width)x\(height)")
            }
        }
    }

    /// The nonzero-coefficient scan must set exactly the bits of the nonzero
    /// positions.
    ///
    /// The entropy encoder codes what this reports and nothing else, so a
    /// bit missing is a coefficient silently dropped from the file and a bit
    /// extra is a zero coded as though it were not — which the encoder has no
    /// symbol for. Neither would fail to decode.
    ///
    /// Each of the 64 positions is tried alone, which is what catches lanes
    /// put back in the wrong order: the kernel narrows sixteen-bit compares
    /// to bytes with a pack that interleaves by half-register. Each is also
    /// tried as the only zero. The values include the ones a narrowing
    /// mistake would misread — a coefficient whose low byte is zero, one
    /// whose high byte is, and the most negative.
    @Test("nonzero scan matches")
    func nonzeroMask() throws {
        var generator: Generator = .init(seed: 0x0B17)
        var blocks: Int = 0
        var mismatches: Int = 0

        func reference(_ block: [Int16]) -> UInt64 {
            var mask: UInt64 = 0
            for (index, value): (Int, Int16) in block.enumerated() where value != 0 {
                mask |= 1 << UInt64(index)
            }
            return mask
        }

        try Self.accelerated { _ in
            guard let scan: JPEG.Kernel.NonzeroMask = JPEG.Kernel.nonzeroMask else {
                return
            }
            func check(_ block: [Int16]) {
                blocks += 1
                if scan(block) != reference(block) {
                    mismatches += 1
                }
            }

            let values: [Int16] = [1, -1, 0x0100, 0x00FF, -0x0100, .min, .max]
            for value: Int16 in values {
                for position: Int in 0 ..< 64 {
                    var alone: [Int16] = .init(repeating: 0, count: 64)
                    alone[position] = value
                    check(alone)

                    var missing: [Int16] = .init(repeating: value, count: 64)
                    missing[position] = 0
                    check(missing)
                }
            }
            check(.init(repeating: 0, count: 64))

            // Every density from almost empty to almost full.
            for round: Int in 0 ..< 4000 {
                let threshold: UInt64 = .init(round % 65)
                var block: [Int16] = .init(repeating: 0, count: 64)
                for position: Int in 0 ..< 64 where generator.next() % 64 < threshold {
                    block[position] = .init(truncatingIfNeeded: generator.next())
                }
                check(block)
            }
            try #require(blocks > 4000)
        }
        #expect(mismatches == 0, "\(mismatches) of \(blocks) blocks")
    }

    /// The planar colour kernel must write the bytes the interleaved one
    /// does for the same samples.
    ///
    /// They are two entrances to one conversion, and a decode picks between
    /// them by what is installed — so a difference would be an image whose
    /// colours depend on the machine. Every count from none to forty, which
    /// puts every length of scalar tail after every number of vector
    /// iterations; samples over the full sixteen bits, since narrowing
    /// truncates and does not clamp; and the shifts of 8, 12 and 16-bit
    /// precision, plus a negative one for a precision under eight.
    @Test("planar color transform matches the interleaved one")
    func planarColor() throws {
        var generator: Generator = .init(seed: 0x91A7)
        var cases: Int = 0
        var mismatches: Int = 0

        try Self.accelerated { _ in
            guard let planar: JPEG.Kernel.PlanarColorTransform =
                JPEG.Kernel.planarColorTransform
            else {
                return
            }
            let interleaved: JPEG.Kernel.ColorTransform = JPEG.Kernel.colorTransform

            for shift: Int32 in [0, 4, 8, -2] {
                for count: Int in 0 ... 40 {
                    for _: Int in 0 ..< 8 {
                        var y: [UInt16] = []
                        var cb: [UInt16] = []
                        var cr: [UInt16] = []
                        var mixed: [UInt16] = []
                        for _: Int in 0 ..< count {
                            // Half the cases stay in range for the precision,
                            // where the colours are meaningful; half do not.
                            let mask: UInt64 = generator.next() & 1 == 0
                                ? 0xFFFF
                                : (1 << UInt64(8 + Int(shift))) - 1
                            let sample: (UInt16, UInt16, UInt16) = (
                                .init(generator.next() >> 20 & mask),
                                .init(generator.next() >> 20 & mask),
                                .init(generator.next() >> 20 & mask)
                            )
                            y.append(sample.0)
                            cb.append(sample.1)
                            cr.append(sample.2)
                            mixed += [sample.0, sample.1, sample.2]
                        }
                        // A guard byte either side: the kernel is handed rows
                        // of a caller's buffer and must not write outside its
                        // `3 * count`.
                        var expected: [UInt8] = .init(repeating: 0xA5, count: 3 * count + 2)
                        var actual: [UInt8] = expected
                        // Never empty, so the pointers are never nil.
                        y.append(0); cb.append(0); cr.append(0); mixed.append(0)
                        expected.withUnsafeMutableBufferPointer {
                            interleaved(mixed, count, shift, $0.baseAddress! + 1)
                        }
                        actual.withUnsafeMutableBufferPointer {
                            planar(y, cb, cr, count, shift, $0.baseAddress! + 1)
                        }
                        cases += 1
                        if actual != expected {
                            mismatches += 1
                        }
                    }
                }
            }
            try #require(cases > 1000)
        }
        #expect(mismatches == 0, "\(mismatches) of \(cases) cases")
    }

    /// A decode that goes from planes to pixels must produce the pixels the
    /// interleaved tier does.
    ///
    /// With a planar kernel installed, `JPEG.decode` skips the interleaved
    /// image altogether for a YCbCr file, so nothing in the portable suite
    /// reaches the code that does it. Here both are run under the same
    /// kernels and compared: every fixture, every pixel format, reduced
    /// scales as well as full size, and a row stride wider than the pixels
    /// so that a row written a byte too long shows up.
    ///
    /// The fixtures cover what the path branches on: all three planes at
    /// full resolution, chroma halved one way and both, widths that are and
    /// are not whole blocks, and gray files, which do not take the path and
    /// must still come out the same.
    @Test("decoding from planes matches the interleaved tier", arguments: ImageTests.fixtures)
    func planes(_ name: String) throws {
        let url: URL = try #require(
            Bundle.module.url(forResource: "Images/\(name)", withExtension: "jpg")
        )
        let bytes: [UInt8] = .init(try Data(contentsOf: url))

        try Self.accelerated { _ in
            for scale: Int in [8, 5, 4, 1] {
                let tier: JPEG.Data.Rectangular<JPEG.Common> =
                    try JPEG.Data.Spectral<JPEG.Common>.decompress(bytes)
                        .rectangular(scale: scale)

                for format: JPEG.PixelFormat in ImageTests.formats + [.gray] {
                    let stride: Int = tier.width * format.size + 5
                    let count: Int = stride * tier.height

                    var expected: [UInt8] = .init(repeating: 0x5A, count: count)
                    expected.withUnsafeMutableBufferPointer {
                        tier.write(as: format, into: $0.baseAddress!, stride: stride)
                    }

                    var actual: [UInt8] = .init(repeating: 0x5A, count: count)
                    let size: (width: Int, height: Int, metadata: [JPEG.Metadata]) =
                        try actual.withUnsafeMutableBytes {
                            try JPEG.decode(
                                bytes, as: format, scale: scale, into: $0, stride: stride
                            )
                        }

                    #expect(size.width == tier.width)
                    #expect(size.height == tier.height)
                    #expect(actual == expected, "\(name) scale \(scale) size \(format.size)")

                    let image: JPEG.Image = try JPEG.decode(bytes, as: format, scale: scale)
                    var packed: [UInt8] = .init(
                        repeating: format.isDense ? 0x5A : 0,
                        count: tier.width * format.size * tier.height
                    )
                    packed.withUnsafeMutableBufferPointer {
                        tier.write(
                            as: format, into: $0.baseAddress!, stride: tier.width * format.size
                        )
                    }
                    #expect(image.pixels == packed, "\(name) scale \(scale) packed")
                }
            }
        }
    }

    /// The planar encoding kernel must write the samples the interleaved one
    /// does, in three rows where that one uses one.
    ///
    /// Three and four byte pixels in every channel order the engine defines,
    /// every count to forty for the tails, and a guard sample either side of
    /// each row.
    @Test("planar forward color transform matches the interleaved one")
    func planarForwardColor() throws {
        var generator: Generator = .init(seed: 0xF0C0)
        var cases: Int = 0
        var mismatches: Int = 0

        try Self.accelerated { _ in
            guard let planar: JPEG.Kernel.PlanarForwardColorTransform =
                JPEG.Kernel.planarForwardColorTransform
            else {
                return
            }
            let interleaved: JPEG.Kernel.ForwardColorTransform =
                JPEG.Kernel.forwardColorTransform

            for format: JPEG.PixelFormat in ImageTests.formats {
                for count: Int in 0 ... 40 {
                    // Room past the last pixel: the vector loop reads whole
                    // registers, as it does for the interleaved form.
                    var pixels: [UInt8] = .init(repeating: 0, count: count * format.size + 32)
                    for i: Int in pixels.indices {
                        pixels[i] = .init(truncatingIfNeeded: generator.next() >> 24)
                    }
                    let size: Int32 = .init(format.size)
                    let (r, g, b): (Int32, Int32, Int32) =
                        (.init(format.red), .init(format.green), .init(format.blue))

                    var mixed: [UInt16] = .init(repeating: 0, count: 3 * count + 1)
                    mixed.withUnsafeMutableBufferPointer {
                        interleaved(pixels, size, r, g, b, count, $0.baseAddress!)
                    }

                    var rows: [[UInt16]] = .init(
                        repeating: .init(repeating: 0xA5A5, count: count + 2), count: 3
                    )
                    var y: [UInt16] = rows[0], cb: [UInt16] = rows[1], cr: [UInt16] = rows[2]
                    y.withUnsafeMutableBufferPointer { y in
                        cb.withUnsafeMutableBufferPointer { cb in
                            cr.withUnsafeMutableBufferPointer { cr in
                                planar(
                                    pixels, size, r, g, b, count,
                                    y.baseAddress! + 1, cb.baseAddress! + 1, cr.baseAddress! + 1
                                )
                            }
                        }
                    }
                    rows = [y, cb, cr]

                    cases += 1
                    for (plane, row): (Int, [UInt16]) in rows.enumerated() {
                        let expected: [UInt16] =
                            [0xA5A5] + (0 ..< count).map { mixed[3 * $0 + plane] } + [0xA5A5]
                        if row != expected {
                            mismatches += 1
                        }
                    }
                }
            }
            try #require(cases > 200)
        }
        #expect(mismatches == 0, "\(mismatches) rows of \(cases) cases")
    }

    /// The box kernel must average exactly as the subsampler's own loop.
    ///
    /// Rounded half up, which is the `+ 2` before the shift. Samples run to
    /// the top of the range the kernel is specified for, just under
    /// `1 << 14`, where a row sum is one short of what its signed lanes
    /// hold; and every count to forty for the tails.
    @Test("box filter matches")
    func boxes() throws {
        var generator: Generator = .init(seed: 0xB0C5)
        var cases: Int = 0
        var mismatches: Int = 0

        try Self.accelerated { _ in
            guard let boxes: JPEG.Kernel.BoxPairs = JPEG.Kernel.boxPairs else {
                return
            }
            for limit: UInt64 in [256, 4096, 16384] {
                for count: Int in 0 ... 40 {
                    for extreme: Bool in [false, true] {
                        var above: [UInt16] = .init(repeating: 0, count: 2 * count + 1)
                        var below: [UInt16] = above
                        for i: Int in 0 ..< 2 * count {
                            above[i] = extreme ? .init(limit - 1) : .init(generator.next() >> 20 % limit)
                            below[i] = extreme ? .init(limit - 1) : .init(generator.next() >> 20 % limit)
                        }
                        var expected: [UInt16] = .init(repeating: 0xA5A5, count: count + 2)
                        for i: Int in 0 ..< count {
                            let total: Int = .init(above[2 * i]) + .init(above[2 * i + 1])
                                + .init(below[2 * i]) + .init(below[2 * i + 1])
                            expected[i + 1] = .init((total + 2) >> 2)
                        }
                        var actual: [UInt16] = .init(repeating: 0xA5A5, count: count + 2)
                        actual.withUnsafeMutableBufferPointer {
                            boxes(above, below, count, $0.baseAddress! + 1)
                        }
                        cases += 1
                        if actual != expected {
                            mismatches += 1
                        }
                    }
                }
            }
            try #require(cases > 200)
        }
        #expect(mismatches == 0, "\(mismatches) of \(cases) cases")
    }

    /// An encode that goes from pixels to planes must write the file the
    /// interleaved route does.
    ///
    /// With the planar kernels installed `JPEG.encode` never builds the
    /// interleaved image, so the portable suite does not reach this. The
    /// same encode is run twice under the same transform kernels, once with
    /// the two planar ones taken out again, and the files compared.
    ///
    /// Every subsampling, since that is what the path branches on: all
    /// planes copied, chroma halved across, and chroma boxed. Sizes that are
    /// one pixel, whole blocks, and odd both ways, so that the padding out
    /// to a block is exercised at every edge. Three and four byte pixels
    /// with padded rows. And each way of coding the result, because the
    /// path builds the layout those depend on.
    @Test(
        "encoding from planes matches the interleaved tier",
        arguments: [JPEG.Subsampling.s444, .s422, .s420]
    )
    func planesEncode(_ subsampling: JPEG.Subsampling) throws {
        var generator: Generator = .init(seed: 0xE2C0)
        let variants: [JPEG.EncodeOptions] = [
            .init(subsampling: subsampling),
            .init(quality: 40, subsampling: subsampling, progressive: true),
            .init(subsampling: subsampling, arithmetic: true),
            .init(quality: 95, subsampling: subsampling, restartInterval: 3, optimizeHuffman: true),
        ]

        try Self.accelerated { _ in
            let planar: JPEG.Kernel.PlanarForwardColorTransform? =
                JPEG.Kernel.planarForwardColorTransform
            let boxes: JPEG.Kernel.BoxPairs? = JPEG.Kernel.boxPairs
            guard planar != nil else {
                return
            }

            for (width, height): (Int, Int) in [(1, 1), (16, 16), (17, 9), (7, 33), (133, 101)] {
                for format: JPEG.PixelFormat in [.rgb, .bgra] {
                    let stride: Int = width * format.size + 3
                    var pixels: [UInt8] = .init(repeating: 0, count: stride * height + 32)
                    for i: Int in pixels.indices {
                        // Smooth with some noise: enough structure to code
                        // like a picture and enough variety to tell samples
                        // apart.
                        pixels[i] = .init(truncatingIfNeeded: i / 3 + .init(generator.next() >> 60))
                    }
                    let image: JPEG.Image = .init(
                        width: width, height: height, format: format,
                        stride: stride, pixels: pixels
                    )

                    for options: JPEG.EncodeOptions in variants {
                        JPEG.Kernel.planarForwardColorTransform = planar
                        JPEG.Kernel.boxPairs = boxes
                        let actual: [UInt8] = try JPEG.encode(image, options: options)

                        JPEG.Kernel.planarForwardColorTransform = nil
                        JPEG.Kernel.boxPairs = nil
                        let expected: [UInt8] = try JPEG.encode(image, options: options)

                        #expect(
                            actual == expected,
                            "\(width)x\(height) size \(format.size) progressive \(options.progressive) arithmetic \(options.arithmetic)"
                        )
                    }
                }
            }
        }
    }

    /// The arithmetic encoder finds what a block holds by the nonzero scan
    /// where one is installed and by reading the block where none is, and
    /// the two must write the same file.
    ///
    /// Progressive as well as sequential, since a progressive scan codes a
    /// coefficient without its low bits and one that is not zero may be
    /// nothing to the scan: the kernel marks it and the encoder must not
    /// code it. The pixels are noisy so that there are many of those.
    @Test("arithmetic encoding with the nonzero scan matches without")
    func arithmeticNonzero() throws {
        var generator: Generator = .init(seed: 0xA51C)
        let variants: [JPEG.EncodeOptions] = [
            .init(subsampling: .s420, arithmetic: true),
            .init(quality: 90, subsampling: .s444, arithmetic: true, restartInterval: 2),
            .init(subsampling: .s420, progressive: true, arithmetic: true),
            .init(quality: 95, subsampling: .s422, progressive: true, arithmetic: true),
        ]

        try Self.accelerated { _ in
            let scan: JPEG.Kernel.NonzeroMask? = JPEG.Kernel.nonzeroMask
            guard scan != nil else {
                return
            }

            for (width, height): (Int, Int) in [(8, 8), (33, 17), (133, 101)] {
                var pixels: [UInt8] = .init(repeating: 0, count: width * height * 3)
                for i: Int in pixels.indices {
                    pixels[i] = .init(truncatingIfNeeded: i / 5 + .init(generator.next() >> 59))
                }
                let image: JPEG.Image = .init(
                    width: width, height: height, format: .rgb,
                    stride: width * 3, pixels: pixels
                )

                for options: JPEG.EncodeOptions in variants {
                    JPEG.Kernel.nonzeroMask = scan
                    let actual: [UInt8] = try JPEG.encode(image, options: options)

                    JPEG.Kernel.nonzeroMask = nil
                    let expected: [UInt8] = try JPEG.encode(image, options: options)

                    #expect(
                        actual == expected,
                        "\(width)x\(height) progressive \(options.progressive) quality \(options.quality)"
                    )
                }
            }
        }
    }
}
