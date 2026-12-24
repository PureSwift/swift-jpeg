extension JPEG {
    /// The replaceable implementations of the routines that dominate the
    /// profile.
    ///
    /// A shared library is built once and runs on whatever the user has. Built
    /// for the baseline instruction set it leaves most of a modern register
    /// file idle; built for AVX2 it crashes on anything older. The way out is
    /// to detect the processor at run time and call into whichever kernel it
    /// can execute — which is what libjpeg-turbo does, and what this seam
    /// exists for.
    ///
    /// The engine cannot do the detecting. It imports nothing, and there is no
    /// way to issue `cpuid` from Swift without either inline assembly, which
    /// Swift does not have, or a C shim, which would be an import. So the
    /// engine holds function pointers that default to its own portable code,
    /// and a separate target that *is* allowed to import things replaces them.
    /// Nothing here depends on that ever happening: with no accelerator
    /// installed the defaults are the implementations that were always used.
    ///
    /// These are `@convention(c)` so that an implementation can be written in
    /// something other than Swift.
    public enum Kernel {
        /// Transforms 64 dequantized coefficients into 64 samples.
        ///
        /// -   Parameters:
        ///     -   coefficients: 64 dequantized coefficients, row-major.
        ///     -   precision: The sample precision, in bits.
        ///     -   samples: Where to write 64 samples, row-major.
        public typealias InverseTransform = @convention(c) (
            _ coefficients: UnsafePointer<Int32>,
            _ precision: Int32,
            _ samples: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// Transforms 64 samples into 64 coefficients.
        public typealias ForwardTransform = @convention(c) (
            _ samples: UnsafePointer<UInt16>,
            _ precision: Int32,
            _ coefficients: UnsafeMutablePointer<Int32>
        ) -> Void

        /// Converts interleaved YCbCr samples to packed 8-bit RGB.
        ///
        /// The whole image in one call rather than a pixel or a row at a time.
        /// A per-pixel seam would spend more on the indirect call than on the
        /// nine multiplies it dispatches to, and a vector kernel needs a run of
        /// pixels to be worth entering at all.
        ///
        /// -   Parameters:
        ///     -   interleaved: `3 * count` samples: y, cb, cr per pixel.
        ///     -   count: The number of pixels.
        ///     -   shift: How far to shift a sample right to narrow it to eight
        ///         bits. Negative shifts left. Samples are truncated to eight
        ///         bits after shifting, not clamped.
        ///     -   rgb: Where to write `3 * count` bytes: r, g, b per pixel.
        public typealias ColorTransform = @convention(c) (
            _ interleaved: UnsafePointer<UInt16>,
            _ count: Int,
            _ shift: Int32,
            _ rgb: UnsafeMutablePointer<UInt8>
        ) -> Void

        /// Converts packed 8-bit color to interleaved YCbCr samples.
        ///
        /// The encoding direction of ``ColorTransform``, and the same shape of
        /// work: nine multiplies and three clamps per pixel with no dependency
        /// between pixels.
        ///
        /// The channel offsets are parameters because a caller handing pixels
        /// to a JPEG encoder has them in whatever order their own framework
        /// uses, and copying a megapixel image into RGB order first to satisfy
        /// this would cost more than the conversion.
        ///
        /// -   Parameters:
        ///     -   pixels: `count` pixels, `size` bytes apart.
        ///     -   size: The distance between pixels, in bytes.
        ///     -   red: The offset of the red channel within a pixel.
        ///     -   green: The offset of the green channel.
        ///     -   blue: The offset of the blue channel.
        ///     -   count: The number of pixels.
        ///     -   interleaved: Where to write `3 * count` samples: y, cb, cr
        ///         per pixel.
        public typealias ForwardColorTransform = @convention(c) (
            _ pixels: UnsafePointer<UInt8>,
            _ size: Int32,
            _ red: Int32,
            _ green: Int32,
            _ blue: Int32,
            _ count: Int,
            _ interleaved: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// Dequantizes 64 levels and inverse transforms them in one call.
        ///
        /// -   Parameters:
        ///     -   levels: 64 quantized coefficients, row-major.
        ///     -   factors: The 64 quantization factors, row-major.
        ///     -   precision: The sample precision, in bits.
        ///     -   samples: Where to write 64 samples, row-major.
        public typealias DequantizeInverseTransform = @convention(c) (
            _ levels: UnsafePointer<Int16>,
            _ factors: UnsafePointer<UInt16>,
            _ precision: Int32,
            _ samples: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// Produces one row of 2x-upsampled chroma for a plane that is halved
        /// vertically too — 4:2:0, the case that dominates everything anything
        /// decodes.
        ///
        /// Pair `i` interpolates source columns `i - 1`, `i` and `i + 1` of the
        /// two rows, with `(v0, v1)` weighting the rows `(1, 3)` or `(3, 1)` by
        /// which side of the source pair the output row falls on. The output is
        /// `2 * pairs` samples, contiguous. Reads one column each side of the
        /// pairs, so the pointers must sit in the interior of their rows.
        ///
        /// An implementation must match the engine's arithmetic bit for bit —
        /// this is the collapsed integer blend, not a filter with roundings to
        /// disagree about.
        ///
        /// -   Parameters:
        ///     -   above: The source row above the output row, at the first
        ///         pair's center column.
        ///     -   below: The source row below it, likewise.
        ///     -   pairs: How many output pairs to produce.
        ///     -   v0: The weight of `above`, 1 or 3.
        ///     -   v1: The weight of `below`, the other one.
        ///     -   out: Where to write `2 * pairs` samples.
        public typealias UpsamplePairs = @convention(c) (
            _ above: UnsafePointer<UInt16>,
            _ below: UnsafePointer<UInt16>,
            _ pairs: Int,
            _ v0: Int32,
            _ v1: Int32,
            _ out: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// The inverse transform in use.
        ///
        /// Assign before decoding. Replacing it while a decode is in flight is
        /// a data race like any other; this is a process-wide setting to be
        /// configured once at startup, which is why installation is a separate,
        /// explicit step rather than something that happens lazily on first
        /// use.
        public nonisolated(unsafe)
        static var inverseTransform: InverseTransform = Self.portableInverse

        /// The forward transform in use.
        public nonisolated(unsafe)
        static var forwardTransform: ForwardTransform = Self.portableForward

        /// The color transform in use.
        public nonisolated(unsafe)
        static var colorTransform: ColorTransform = Self.portableColor

        /// The encoding color transform in use.
        public nonisolated(unsafe)
        static var forwardColorTransform: ForwardColorTransform = Self.portableForwardColor

        /// The upsampling row kernel in use, or nil for none.
        ///
        /// Optional where the other four default to portable implementations,
        /// and deliberately so. Those work at block or image granularity, and
        /// the portable code behind the pointer is exactly what the engine
        /// would run anyway. This one works at row granularity into a
        /// *contiguous* buffer, and the engine's output is interleaved — so
        /// using any row kernel costs a scatter from that buffer afterward.
        /// The trade pays when the arithmetic gets vector-cheap and not
        /// before, so the engine's inline loop is the portable implementation
        /// and nil is how it knows to use it.
        public nonisolated(unsafe)
        static var upsamplePairs: UpsamplePairs? = nil

        /// The fused dequantize-and-transform in use, or nil for none.
        ///
        /// Optional for the reason ``upsamplePairs`` is, and not the reason
        /// the four defaulted entries are. Those name work the engine has to
        /// do either way, so a portable implementation behind the pointer is
        /// exactly what it would have run. This one names *two* steps the
        /// engine performs separately, and fusing them is only worth a
        /// dispatch when the multiply gets vector-cheap — the engine does not
        /// vectorize its dequantize loop and cannot be made to from Swift, so
        /// there is no portable twin to put here. Nil means dequantize and
        /// transform in two steps, which is what the engine has always done.
        ///
        /// Full size only. A reduced-scale decode transforms fewer
        /// coefficients per block and takes the engine's own path regardless.
        public nonisolated(unsafe)
        static var dequantizeInverseTransform: DequantizeInverseTransform? = nil

        /// Forward transforms 64 samples and quantizes them in one call.
        ///
        /// The encoding mirror of ``DequantizeInverseTransform``, and it reads
        /// its block in place: eight rows of eight samples, `stride` apart,
        /// so the plane itself is the source and nothing is staged first.
        ///
        /// `levels[i]` is the forward transform's coefficient `c`, quantized
        /// as `sign(c) * (((|c| + addends[i]) * multipliers[i]) >> 32)` —
        /// the engine's reciprocal quantizer with both tables 32 bits wide.
        ///
        /// -   Parameters:
        ///     -   samples: The block's first sample.
        ///     -   stride: The distance between rows, in samples.
        ///     -   precision: The sample precision, in bits.
        ///     -   multipliers: 64 reciprocal multipliers, row-major.
        ///     -   addends: 64 rounding addends, row-major.
        ///     -   levels: Where to write 64 quantized levels, row-major.
        public typealias ForwardTransformQuantize = @convention(c) (
            _ samples: UnsafePointer<UInt16>,
            _ stride: Int,
            _ precision: Int32,
            _ multipliers: UnsafePointer<UInt32>,
            _ addends: UnsafePointer<UInt32>,
            _ levels: UnsafeMutablePointer<Int16>
        ) -> Void

        /// The fused transform-and-quantize in use, or nil for none.
        ///
        /// Optional for the reason ``dequantizeInverseTransform`` is: it names
        /// two steps the engine performs separately, and fusing them pays
        /// only when the arithmetic gets vector-cheap. The engine's quantizer
        /// is a 64-bit multiply per coefficient that Swift does not vectorize,
        /// so there is no portable twin, and nil means transform and quantize
        /// in two steps as the engine always has.
        ///
        /// Used only for a table whose multipliers all fit 32 bits, which is
        /// every table without a factor of 1 in it.
        public nonisolated(unsafe)
        static var forwardTransformQuantize: ForwardTransformQuantize? = nil

        /// Converts YCbCr samples held a component to a row into packed
        /// 8-bit RGB.
        ///
        /// ``ColorTransform`` with its input in the layout the decoder
        /// actually has. The planes of a decoded image are separate, so
        /// feeding the interleaved form means writing all three into one
        /// buffer a sample at a time, only for the kernel to pull them apart
        /// again. This takes them as they are.
        ///
        /// -   Parameters:
        ///     -   y: `count` luma samples.
        ///     -   cb: `count` blue-difference samples.
        ///     -   cr: `count` red-difference samples.
        ///     -   count: The number of pixels.
        ///     -   shift: As for ``ColorTransform``.
        ///     -   rgb: Where to write `3 * count` bytes: r, g, b per pixel.
        public typealias PlanarColorTransform = @convention(c) (
            _ y: UnsafePointer<UInt16>,
            _ cb: UnsafePointer<UInt16>,
            _ cr: UnsafePointer<UInt16>,
            _ count: Int,
            _ shift: Int32,
            _ rgb: UnsafeMutablePointer<UInt8>
        ) -> Void

        /// The planar colour conversion in use, or nil for none.
        ///
        /// Nil means a decode to pixels interleaves its planes and goes
        /// through ``colorTransform``, as it always has. It is optional, not
        /// defaulted to a portable loop, so that a platform with a vector
        /// kernel for the interleaved form and none for this one keeps the
        /// vector kernel.
        ///
        /// Must write exactly the bytes ``colorTransform`` writes for the
        /// same samples.
        public nonisolated(unsafe)
        static var planarColorTransform: PlanarColorTransform? = nil

        /// Converts packed 8-bit color to YCbCr samples, a component to a
        /// row.
        ///
        /// ``ForwardColorTransform`` writing where the encoder wants the
        /// samples. The planes of an image being encoded are separate, so the
        /// interleaved form's output has to be taken apart again a sample at
        /// a time.
        ///
        /// -   Parameters: As for ``ForwardColorTransform``, with `y`, `cb`
        ///     and `cr` each taking `count` samples.
        public typealias PlanarForwardColorTransform = @convention(c) (
            _ pixels: UnsafePointer<UInt8>,
            _ size: Int32,
            _ red: Int32,
            _ green: Int32,
            _ blue: Int32,
            _ count: Int,
            _ y: UnsafeMutablePointer<UInt16>,
            _ cb: UnsafeMutablePointer<UInt16>,
            _ cr: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// The planar encoding colour conversion in use, or nil for none.
        ///
        /// Nil means an encode from pixels goes through
        /// ``forwardColorTransform`` and the interleaved tier. Must write
        /// exactly the samples that one does.
        public nonisolated(unsafe)
        static var planarForwardColorTransform: PlanarForwardColorTransform? = nil

        /// Averages 2×2 boxes of samples: `out[i]` is
        /// `(above[2i] + above[2i + 1] + below[2i] + below[2i + 1] + 2) >> 2`.
        ///
        /// What chroma subsampling by two each way is. Samples must be below
        /// `1 << 14`, which every precision the transform codes is.
        public typealias BoxPairs = @convention(c) (
            _ above: UnsafePointer<UInt16>,
            _ below: UnsafePointer<UInt16>,
            _ count: Int,
            _ out: UnsafeMutablePointer<UInt16>
        ) -> Void

        /// The box filter in use, or nil for the engine's own loop.
        public nonisolated(unsafe)
        static var boxPairs: BoxPairs? = nil

        /// Reports which of a block's 64 coefficients are nonzero.
        ///
        /// Bit `i` of the result is set exactly when `block[i]` is not zero,
        /// in the row-major order the block is stored in.
        public typealias NonzeroMask = @convention(c) (
            _ block: UnsafePointer<Int16>
        ) -> UInt64

        /// The nonzero-coefficient scan in use, or nil for none.
        ///
        /// The entropy encoder needs to know where a block's nonzero
        /// coefficients are, and a typical block has a dozen among 64. Asked
        /// one position at a time that is 63 tests; a vector compare answers
        /// for sixteen positions at once. Nil means the engine's own loop.
        public nonisolated(unsafe)
        static var nonzeroMask: NonzeroMask? = nil

        /// A description of the installed kernels, for diagnostics.
        ///
        /// There is no way to tell from a decoded image which kernel produced
        /// it — that is the whole point, they agree — so a program that wants
        /// to report what it is running needs to be told.
        public nonisolated(unsafe)
        static var description: String = "portable"
    }
}

extension JPEG.Kernel {
    /// The portable inverse transform: the factored one written in Swift.
    private static let portableInverse: InverseTransform = { coefficients, precision, samples in
        JPEG.IDCT.transform8(
            .init(start: coefficients, count: 64),
            precision: .init(precision),
            into: .init(start: samples, count: 64)
        )
    }

    /// The portable forward transform.
    private static let portableForward: ForwardTransform = { samples, precision, coefficients in
        JPEG.FDCT.transform8(
            .init(start: samples, count: 64),
            precision: .init(precision),
            into: .init(start: coefficients, count: 64)
        )
    }

    /// The portable color transform.
    ///
    /// Kept here rather than in `Format.swift` so that this file holds the
    /// definition every accelerated kernel has to agree with, and so that the
    /// arithmetic a vector kernel reimplements can be read against it in one
    /// place.
    private static let portableColor: ColorTransform = { interleaved, count, shift, rgb in
        let scale: Int = .init(shift)
        for i: Int in 0 ..< count {
            let base: Int = 3 * i
            let color: JPEG.YCbCr = .init(
                y: JPEG.YCbCr.narrow(interleaved[base], by: scale),
                cb: JPEG.YCbCr.narrow(interleaved[base + 1], by: scale),
                cr: JPEG.YCbCr.narrow(interleaved[base + 2], by: scale)
            )
            let pixel: JPEG.RGB = color.rgb
            rgb[base] = pixel.r
            rgb[base + 1] = pixel.g
            rgb[base + 2] = pixel.b
        }
    }

    /// The portable encoding color transform.
    private static let portableForwardColor: ForwardColorTransform = {
        pixels, size, red, green, blue, count, interleaved in
        let size: Int = .init(size)
        let red: Int = .init(red)
        let green: Int = .init(green)
        let blue: Int = .init(blue)
        for i: Int in 0 ..< count {
            let pixel: UnsafePointer<UInt8> = pixels + i * size
            let color: JPEG.YCbCr = .init(
                .init(pixel[red], pixel[green], pixel[blue])
            )
            let base: Int = 3 * i
            interleaved[base] = .init(color.y)
            interleaved[base + 1] = .init(color.cb)
            interleaved[base + 2] = .init(color.cr)
        }
    }

    /// Restores the portable kernels.
    ///
    /// Mainly for tests, which need to check an accelerated kernel against the
    /// one it replaced and so must be able to get back to it.
    /// Dequantizes a block and inverse-transforms it to eight rows of bytes.
    ///
    /// The eight-bit form of ``DequantizeInverseTransform``: the same
    /// transform and the same rounding, with each sample stored as the byte
    /// an eight-bit image holds it in, and the rows written where they
    /// belong rather than to a scratch block that is then copied.
    ///
    /// -   Parameters:
    ///     -   levels: 64 quantized coefficients in row-major order.
    ///     -   factors: 64 quantization factors in row-major order.
    ///     -   rows: The first of the eight rows of eight samples.
    ///     -   stride: The distance in bytes from one row to the next.
    public typealias InverseTransformBytes = @convention(c) (
        _ levels: UnsafePointer<Int16>,
        _ factors: UnsafePointer<UInt16>,
        _ rows: UnsafeMutablePointer<UInt8>,
        _ stride: Int
    ) -> Void

    /// Doubles a run of eight-bit samples in both directions.
    ///
    /// The eight-bit form of ``UpsamplePairs``, with the same contract: for
    /// each `k` below `pairs` it writes two samples, the first blending
    /// columns `k - 1` and `k` with weights 1 and 3, the second blending
    /// columns `k` and `k + 1` with weights 3 and 1, each column being
    /// `v0` times the row above plus `v1` times the row below, and the sum
    /// rounded to a sixteenth. It reads one sample before each pointer and
    /// one past `pairs`.
    public typealias UpsamplePairsBytes = @convention(c) (
        _ above: UnsafePointer<UInt8>,
        _ below: UnsafePointer<UInt8>,
        _ pairs: Int,
        _ v0: Int32,
        _ v1: Int32,
        _ out: UnsafeMutablePointer<UInt8>
    ) -> Void

    /// Converts a row of eight-bit Y, Cb and Cr, each in its own run, to
    /// packed RGB.
    ///
    /// Exactly `count` pixels are read and exactly `3 * count` bytes
    /// written.
    public typealias ColorTransformBytes = @convention(c) (
        _ y: UnsafePointer<UInt8>,
        _ cb: UnsafePointer<UInt8>,
        _ cr: UnsafePointer<UInt8>,
        _ count: Int,
        _ rgb: UnsafeMutablePointer<UInt8>
    ) -> Void

    public nonisolated(unsafe)
    static var inverseTransformBytes: InverseTransformBytes = Self.portableInverseBytes

    public nonisolated(unsafe)
    static var upsamplePairsBytes: UpsamplePairsBytes = Self.portableUpsamplePairsBytes

    public nonisolated(unsafe)
    static var colorTransformBytes: ColorTransformBytes = Self.portableColorBytes

    private static let portableInverseBytes: InverseTransformBytes = {
        levels, factors, rows, stride in
        withUnsafeTemporaryAllocation(of: Int32.self, capacity: 64) { coefficients in
            withUnsafeTemporaryAllocation(of: UInt16.self, capacity: 64) { samples in
                for z: Int in 0 ..< 64 {
                    coefficients[z] = .init(levels[z]) &* .init(factors[z])
                }
                JPEG.IDCT.transform8(.init(coefficients), precision: 8, into: samples)
                for y: Int in 0 ..< 8 {
                    let row: UnsafeMutablePointer<UInt8> = rows + y * stride
                    for x: Int in 0 ..< 8 {
                        row[x] = .init(truncatingIfNeeded: samples[y << 3 | x])
                    }
                }
            }
        }
    }

    private static let portableUpsamplePairsBytes: UpsamplePairsBytes = {
        above, below, pairs, v0, v1, out in
        var previous: Int32 = v0 * .init(above[-1]) + v1 * .init(below[-1])
        var current: Int32 = v0 * .init(above[0]) + v1 * .init(below[0])
        for k: Int in 0 ..< pairs {
            let next: Int32 = v0 * .init(above[k + 1]) + v1 * .init(below[k + 1])
            out[2 * k] = .init(truncatingIfNeeded: (previous + 3 * current + 8) >> 4)
            out[2 * k + 1] = .init(truncatingIfNeeded: (3 * current + next + 8) >> 4)
            previous = current
            current = next
        }
    }

    private static let portableColorBytes: ColorTransformBytes = { y, cb, cr, count, rgb in
        for i: Int in 0 ..< count {
            let pixel: JPEG.RGB = JPEG.YCbCr.init(y: y[i], cb: cb[i], cr: cr[i]).rgb
            rgb[3 * i] = pixel.r
            rgb[3 * i + 1] = pixel.g
            rgb[3 * i + 2] = pixel.b
        }
    }

    /// Converts a row of pixels to eight-bit Y, Cb and Cr, each in its own
    /// run.
    ///
    /// The eight-bit form of ``PlanarForwardColorTransform``. Exactly
    /// `count` pixels are read, and exactly `count` bytes written to each
    /// run.
    public typealias ForwardColorTransformBytes = @convention(c) (
        _ pixels: UnsafePointer<UInt8>,
        _ size: Int32,
        _ red: Int32,
        _ green: Int32,
        _ blue: Int32,
        _ count: Int,
        _ y: UnsafeMutablePointer<UInt8>,
        _ cb: UnsafeMutablePointer<UInt8>,
        _ cr: UnsafeMutablePointer<UInt8>
    ) -> Void

    /// Averages two rows of eight-bit samples in twos: each output is the
    /// mean of a two by two box, rounded half up.
    ///
    /// The eight-bit form of ``BoxPairs``. It reads `2 * count` samples of
    /// each row and writes `count`.
    public typealias BoxPairsBytes = @convention(c) (
        _ above: UnsafePointer<UInt8>,
        _ below: UnsafePointer<UInt8>,
        _ count: Int,
        _ out: UnsafeMutablePointer<UInt8>
    ) -> Void

    /// Forward-transforms a block of eight-bit samples and quantizes it.
    ///
    /// The eight-bit form of ``ForwardTransformQuantize``: eight rows of
    /// eight bytes, `stride` apart, and the table
    /// ``JPEG/Table/Quantization/scaled`` makes — 64 multipliers, 64
    /// scales and 64 addends, with
    ///
    ///     level  ==  (((magnitude + addend) * multiplier >> 13) * scale) >> 15
    ///
    /// The coefficients of eight-bit samples fit sixteen bits, and so
    /// does every step of that, which is what lets a kernel quantize
    /// sixteen to a register.
    ///
    /// The levels are written in zigzag order, the order they are coded
    /// in, where every other kernel here keeps a block in rows; the table
    /// stays in rows. What comes back is a mask with bit `z` set when the
    /// level at zigzag position `z` is not zero. A block goes from this
    /// straight to the entropy coder, which wants exactly those two things
    /// and would otherwise work them out a coefficient at a time.
    public typealias ForwardTransformQuantizeBytes = @convention(c) (
        _ samples: UnsafePointer<UInt8>,
        _ stride: Int,
        _ reciprocals: UnsafePointer<UInt16>,
        _ levels: UnsafeMutablePointer<Int16>
    ) -> UInt64

    public nonisolated(unsafe)
    static var forwardColorTransformBytes: ForwardColorTransformBytes =
        Self.portableForwardColorBytes

    public nonisolated(unsafe)
    static var boxPairsBytes: BoxPairsBytes = Self.portableBoxPairsBytes

    public nonisolated(unsafe)
    static var forwardTransformQuantizeBytes: ForwardTransformQuantizeBytes =
        Self.portableForwardQuantizeBytes

    private static let portableForwardColorBytes: ForwardColorTransformBytes = {
        pixels, size, red, green, blue, count, y, cb, cr in
        let size: Int = .init(size)
        let red: Int = .init(red)
        let green: Int = .init(green)
        let blue: Int = .init(blue)
        for i: Int in 0 ..< count {
            let pixel: UnsafePointer<UInt8> = pixels + i * size
            let color: JPEG.YCbCr = .init(.init(pixel[red], pixel[green], pixel[blue]))
            y[i] = color.y
            cb[i] = color.cb
            cr[i] = color.cr
        }
    }

    private static let portableBoxPairsBytes: BoxPairsBytes = { above, below, count, out in
        for i: Int in 0 ..< count {
            let total: Int32 = .init(above[2 * i]) + .init(above[2 * i + 1])
                + .init(below[2 * i]) + .init(below[2 * i + 1])
            out[i] = .init(truncatingIfNeeded: (total + 2) >> 2)
        }
    }

    private static let portableForwardQuantizeBytes: ForwardTransformQuantizeBytes = {
        samples, stride, reciprocals, levels in
        withUnsafeTemporaryAllocation(of: UInt16.self, capacity: 64) { wide in
            withUnsafeTemporaryAllocation(of: Int32.self, capacity: 64) { coefficients in
                for y: Int in 0 ..< 8 {
                    let row: UnsafePointer<UInt8> = samples + y * stride
                    for x: Int in 0 ..< 8 {
                        wide[y << 3 | x] = .init(row[x])
                    }
                }
                JPEG.FDCT.transform8(.init(wide), precision: 8, into: coefficients)
                // The quotient `FDCT.quantize(_:by:into:)` makes, by the
                // two multiplications of the scaled table.
                var mask: UInt64 = 0
                for z: Int in 0 ..< 64 {
                    let index: Int = JPEG.zigzag[z]
                    let coefficient: Int32 = coefficients[index]
                    let numerator: UInt32 =
                        coefficient.magnitude &+ .init(reciprocals[128 + index])
                    let scaled: UInt32 = (numerator &* .init(reciprocals[index])) &>> 13
                    let magnitude: UInt32 = (scaled &* .init(reciprocals[64 + index])) &>> 15
                    let level: Int16 = .init(
                        truncatingIfNeeded: coefficient < 0 ? -Int64(magnitude) : .init(magnitude)
                    )
                    levels[z] = level
                    if level != 0 {
                        mask |= 1 &<< UInt64(z)
                    }
                }
                return mask
            }
        }
    }

    public static func reset() {
        Self.inverseTransform = Self.portableInverse
        Self.forwardTransform = Self.portableForward
        Self.colorTransform = Self.portableColor
        Self.forwardColorTransform = Self.portableForwardColor
        Self.upsamplePairs = nil
        Self.dequantizeInverseTransform = nil
        Self.forwardTransformQuantize = nil
        Self.nonzeroMask = nil
        Self.planarColorTransform = nil
        Self.planarForwardColorTransform = nil
        Self.boxPairs = nil
        Self.inverseTransformBytes = Self.portableInverseBytes
        Self.upsamplePairsBytes = Self.portableUpsamplePairsBytes
        Self.colorTransformBytes = Self.portableColorBytes
        Self.forwardColorTransformBytes = Self.portableForwardColorBytes
        Self.boxPairsBytes = Self.portableBoxPairsBytes
        Self.forwardTransformQuantizeBytes = Self.portableForwardQuantizeBytes
        Self.description = "portable"
    }
}
