extension JPEG.Layout {
    /// Builds a layout for encoding.
    ///
    /// The decoding initializer derives everything from a frame header that
    /// already exists. Encoding has no header yet, so the geometry is stated
    /// directly here and the header is generated from it later.
    ///
    /// -   Parameters:
    ///     -   format: The color format. Its component list fixes the plane
    ///         order.
    ///     -   sampling: One sampling factor pair per plane, in the format's
    ///         component order.
    ///     -   selectors: One quantization table slot per plane.
    public init(
        format: Format,
        process: JPEG.Process,
        width: Int,
        height: Int,
        sampling: [JPEG.Component.Sampling],
        selectors: [JPEG.Table.Quantization.Key]
    ) throws(JPEG.Failure) {
        let keys: [JPEG.Component.Key] = format.components
        guard sampling.count == keys.count, selectors.count == keys.count else {
            throw .encoding(.unsupportedProcess(process))
        }
        guard 1 ... 65535 ~= width, 1 ... 65535 ~= height else {
            throw .encoding(.imageTooLarge(width: width, height: height))
        }

        var residents: [JPEG.Component.Key: Int] = [:]
        for (plane, key): (Int, JPEG.Component.Key) in keys.enumerated() {
            residents[key] = plane
        }

        self.init(
            format: format,
            process: process,
            width: width,
            height: height,
            planes: zip(sampling, selectors).map {
                .init(sampling: $0, selector: $1)
            },
            keys: keys,
            residents: residents,
            scale: .init(
                x: sampling.map { $0.x }.max() ?? 1,
                y: sampling.map { $0.y }.max() ?? 1
            )
        )
    }
}

extension JPEG.Data.Rectangular {
    /// Creates an image from interleaved samples.
    ///
    /// -   Parameter values:
    ///     `layout.planes.count` samples per pixel, row-major.
    public init(layout: JPEG.Layout<Format>, values: [UInt16]) {
        precondition(values.count == layout.width * layout.height * layout.planes.count)
        self.init(
            width: layout.width,
            height: layout.height,
            layout: layout,
            values: values
        )
    }
}

extension JPEG.Data.Rectangular {
    /// Subsamples each component down to its own resolution.
    ///
    /// Averaging, not point sampling. Discarding three of every four chroma
    /// samples aliases badly on saturated edges, and the cost of the box filter
    /// is negligible against the transform that follows.
    ///
    /// Planes come out padded to whole 8×8 blocks. The padding replicates the
    /// last real sample rather than being left at zero, because a hard step to
    /// black at the edge costs real bits: the transform would have to encode a
    /// discontinuity that is not in the image.
    ///
    /// One plane at a time, which reads the interleaved image once per plane —
    /// three passes over six megabytes on a megapixel image, and a stride of
    /// three samples touches every cache line whichever component it is after,
    /// so no pass reuses what the others fetched. Filling the planes a
    /// horizontal band at a time instead was tried, with the column tables
    /// built once ahead of the bands. It works: last-level read misses fall
    /// 57%, 3.93M to 1.69M over ten encodes.
    ///
    /// It bought 0.75% — 56.05 to 56.47 Mpixel/s — against 0.82% more
    /// instructions for the band bookkeeping. So the source reads are not what
    /// this function is waiting on, and the banding was not kept: it costs a
    /// file-scope type to carry the tables and a second loop nest, which is a
    /// lot of structure for nothing measurable.
    ///
    /// Recorded because the cache figure is genuinely large and invites the
    /// change. On a machine with less memory bandwidth than this one, or under
    /// load, the trade may go the other way — but it should be measured there
    /// rather than assumed from the miss count.
    public func subsampled() -> JPEG.Data.Planar<Format> {
        let stride: Int = self.layout.planes.count
        let planes: [JPEG.Data.Planar<Format>.Plane] =
            self.values.withUnsafeBufferPointer { values in
                self.layout.planes.indices.map { plane in
                    Self.subsampled(
                        plane: plane, of: self.layout,
                        from: values.baseAddress! + plane,
                        stride: stride, pitch: self.width * stride,
                        width: self.width, height: self.height
                    )
                }
            }
        return .init(planes: planes, layout: self.layout, metadata: self.metadata)
    }

    /// Builds one plane of the subsampled image from full-resolution
    /// samples `stride` apart, in rows `pitch` apart.
    ///
    /// The spacing is a parameter so that one implementation serves two
    /// sources: an interleaved image, where a component is every third
    /// sample, and a component held in a buffer of its own, where the stride
    /// is one. Both get the same averages because both run this code.
    static func subsampled(
        plane: Int,
        of layout: JPEG.Layout<Format>,
        from source: UnsafePointer<UInt16>,
        stride: Int,
        pitch: Int,
        width: Int,
        height: Int
    ) -> JPEG.Data.Planar<Format>.Plane {
        let scale: JPEG.Component.Sampling = layout.scale
        // Only for a component in a buffer of its own: the kernel reads
        // adjacent samples. And only where a row sum fits its signed lanes.
        let boxes: JPEG.Kernel.BoxPairs? =
            stride == 1 && layout.format.precision <= 14 ? JPEG.Kernel.boxPairs : nil
        do {
            do {
                let sampling: JPEG.Component.Sampling = layout.planes[plane].sampling
                let blocks: (x: Int, y: Int) = layout.blocks(plane: plane)
                var output: JPEG.Data.Planar<Format>.Plane = .init(
                    size: (x: blocks.x * 8, y: blocks.y * 8)
                )

                // The component's own resolution, before block padding. Samples
                // beyond it repeat the edge.
                let extent: (x: Int, y: Int) = layout.samples(plane: plane)

                // The horizontal box for each output column, and the clamped
                // source index of each sample in it. Both depend only on x, and
                // computing them per pixel meant two integer divisions and a
                // clamp for every sample of every plane — on a megapixel image
                // that was the dominant cost of the whole encoder.
                let size: (x: Int, y: Int) = output.size
                var spans: [(start: Int, end: Int)] = []
                spans.reserveCapacity(size.x)
                for x: Int in 0 ..< size.x {
                    let column: Int = Swift.min(x, extent.x - 1)
                    let x0: Int = column * scale.x / sampling.x
                    let x1: Int = Swift.max(x0 + 1, (column + 1) * scale.x / sampling.x)
                    spans.append((
                        start: Swift.min(x0, width - 1),
                        end: Swift.min(Swift.max(x1, x0 + 1), width)
                    ))
                }

                // The leading run of columns whose boxes are all the same width
                // and advance by that width. Everything after it is the
                // narrower boxes at the right edge, where the last one would
                // otherwise run off the image, plus the block padding that
                // repeats them.
                //
                // Knowing that run lets the two box shapes every real image
                // uses be written out as straight-line code. The general loop
                // below is correct for any sampling ratio, but it pays for that
                // generality on every sample: two nested loops whose lengths
                // the optimizer cannot see are one and two, a table lookup for
                // the column, and an integer division by a count it cannot know
                // is one or four.
                let uniform: Int = spans.isEmpty ? 0 : spans[0].end - spans[0].start
                var prefix: Int = 0
                while prefix < spans.count,
                      spans[prefix].end - spans[prefix].start == uniform,
                      spans[prefix].start == prefix * uniform {
                    prefix += 1
                }

                do {
                    output.withUnsafeMutableSamples { samples in
                        for y: Int in 0 ..< size.y {
                            let row: Int = Swift.min(y, extent.y - 1)
                            let y0: Int = Swift.min(
                                row * scale.y / sampling.y, height - 1
                            )
                            let y1: Int = Swift.min(
                                Swift.max((row + 1) * scale.y / sampling.y, y0 + 1),
                                height
                            )

                            let base: Int = y * size.x
                            var x: Int = 0

                            if uniform == 1, y1 - y0 == 1 {
                                // One source sample per output sample: the luma
                                // plane of every subsampled image, and every
                                // plane of an unsubsampled one. A strided read,
                                // with the averaging gone rather than performed
                                // over a box of one.
                                //
                                // The mirror of the scatter in
                                // ``JPEG/Data/Planar/interleaved()``, which is
                                // strided on the other side, and it takes the
                                // same treatment for the same reason: two
                                // pointers walked forward rather than an index
                                // recomputed, unrolled eight ways because the
                                // body is one load and one store and the loop
                                // around it was most of the cost. Eight and not
                                // more, for the reason recorded there — past
                                // that the instruction count keeps falling and
                                // the wall clock does not.
                                var source: UnsafePointer<UInt16> =
                                    source + y0 * pitch
                                var destination: UnsafeMutablePointer<UInt16> =
                                    samples.baseAddress! + base
                                while x + 8 <= prefix {
                                    destination[0] = source[0]
                                    destination[1] = source[stride]
                                    destination[2] = source[2 * stride]
                                    destination[3] = source[3 * stride]
                                    destination[4] = source[4 * stride]
                                    destination[5] = source[5 * stride]
                                    destination[6] = source[6 * stride]
                                    destination[7] = source[7 * stride]
                                    destination += 8
                                    source += 8 * stride
                                    x += 8
                                }
                                while x < prefix {
                                    destination.pointee = source.pointee
                                    destination += 1
                                    source += stride
                                    x += 1
                                }
                            } else if uniform == 2, y1 - y0 == 2,
                                      let boxes: JPEG.Kernel.BoxPairs = boxes
                            {
                                // The same boxes as the loop below, by the
                                // kernel.
                                let above: UnsafePointer<UInt16> = source + y0 * pitch
                                boxes(above, above + pitch, prefix, samples.baseAddress! + base)
                                x = prefix
                            } else if uniform == 2, y1 - y0 == 2 {
                                // A 2x2 box: the chroma planes of a 4:2:0
                                // image, which is the overwhelming majority of
                                // what anything encodes. Four samples, a
                                // rounding term and a shift — the division by
                                // four the general loop cannot avoid is the
                                // single most expensive instruction in it.
                                //
                                // Pointers rather than indices, and four
                                // outputs per iteration, as the copy above and
                                // its mirror in the decoder. The four sums are
                                // independent, which is what lets a wide core
                                // overlap them; one at a time behind a loop
                                // test they were serialized on the counter.
                                // Four rather than eight: with four loads and
                                // an add tree per output the body is already
                                // wide, and eight measured worse — 1744.7M
                                // instructions for the whole encode against
                                // 1740.7M — where the copies above and in the
                                // decoder, whose bodies are a load and a store,
                                // wanted eight.
                                var above: UnsafePointer<UInt16> =
                                    source + y0 * pitch
                                var below: UnsafePointer<UInt16> = above + pitch
                                var out: UnsafeMutablePointer<UInt16> = samples.baseAddress! + base
                                let step: Int = 2 * stride

                                @inline(__always)
                                func box(_ i: Int) -> UInt16 {
                                    let total: Int32 =
                                        .init(above[i * step]) + .init(above[i * step + stride])
                                        + .init(below[i * step]) + .init(below[i * step + stride])
                                    return .init(truncatingIfNeeded: (total + 2) >> 2)
                                }

                                while x + 4 <= prefix {
                                    out[0] = box(0)
                                    out[1] = box(1)
                                    out[2] = box(2)
                                    out[3] = box(3)
                                    out += 4
                                    above += 4 * step
                                    below += 4 * step
                                    x += 4
                                }
                                while x < prefix {
                                    out.pointee = box(0)
                                    out += 1
                                    above += step
                                    below += step
                                    x += 1
                                }
                            }

                            // Whatever the specialized loops did not cover: the
                            // narrower boxes at the right and bottom edges, and
                            // any sampling ratio other than one or two.
                            while x < size.x {
                                let span: (start: Int, end: Int) = spans[x]

                                var total: Int = 0
                                var count: Int = 0
                                for sy: Int in y0 ..< y1 {
                                    let offset: Int = sy * pitch
                                    for sx: Int in span.start ..< span.end {
                                        total += .init(
                                            source[offset + sx * stride]
                                        )
                                        count += 1
                                    }
                                }

                                samples[base + x] = .init(
                                    truncatingIfNeeded: (total + count / 2) / count
                                )
                                x += 1
                            }
                        }
                    }
                }

                return output
            }
        }
    }
}

extension JPEG.Data.Planar {
    /// Transforms and quantizes every block.
    ///
    /// -   Parameter quanta:
    ///     The quantization tables, keyed by slot. Every plane's selector must
    ///     be present.
    public func transformed(
        quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization]
    ) throws(JPEG.Failure) -> JPEG.Data.Spectral<Format> {
        var spectral: JPEG.Data.Spectral<Format> = .init(layout: self.layout)
        spectral.quanta = quanta
        spectral.metadata = self.metadata

        let precision: Int = self.layout.format.precision
        // Read once for the image rather than once per block: this is a
        // mutable global, and the dynamic exclusivity check Swift puts on a
        // read of one is pure overhead at block granularity. The mirror of the
        // hoist in `decomposed(scale:)`.
        let kernel: JPEG.Kernel.ForwardTransform = JPEG.Kernel.forwardTransform
        let fused: JPEG.Kernel.ForwardTransformQuantize? = JPEG.Kernel.forwardTransformQuantize

        for plane: Int in self.layout.planes.indices {
            let selector: JPEG.Table.Quantization.Key = self.layout.planes[plane].selector
            guard let table: JPEG.Table.Quantization = quanta[selector] else {
                throw .encoding(.undefinedQuantizationTable(selector))
            }

            let blocks: (x: Int, y: Int) = spectral.planes[plane].blocks
            let extent: (x: Int, y: Int) = self.planes[plane].size
            // Once per plane, not once per block: this is what lets the inner
            // loop multiply instead of divide.
            let reciprocal: JPEG.Table.Quantization.Reciprocal? =
                table.reciprocal(precision: precision)

            // The fused kernel, when one is installed and this table fits it.
            // It reads each block where it lies in the plane and writes its
            // levels where they belong in the row of blocks, so none of the
            // three scratch blocks below is involved and nothing is copied in
            // either direction.
            if  let fused: JPEG.Kernel.ForwardTransformQuantize = fused,
                let narrowed: (multipliers: [UInt32], addends: [UInt32]) =
                    reciprocal?.narrowed
            {
                self.planes[plane].withUnsafeSamples { source in
                narrowed.multipliers.withUnsafeBufferPointer { multipliers in
                narrowed.addends.withUnsafeBufferPointer { addends in
                    for by: Int in 0 ..< blocks.y {
                        spectral.planes[plane].withBlockRow(by) { destination in
                            let row: UnsafePointer<UInt16> =
                                source.baseAddress! + by * 8 * extent.x
                            for bx: Int in 0 ..< blocks.x {
                                fused(
                                    row + bx * 8,
                                    extent.x,
                                    .init(precision),
                                    multipliers.baseAddress!,
                                    addends.baseAddress!,
                                    destination.baseAddress! + bx * 64
                                )
                            }
                        }
                    }
                }
                }
                }
                continue
            }

            // Three scratch blocks for the whole plane. The array-returning
            // transform and quantize allocate one each per block, and a
            // megapixel image is twenty-odd thousand blocks per plane.
            withUnsafeTemporaryAllocation(of: UInt16.self, capacity: 64) { samples in
            withUnsafeTemporaryAllocation(of: Int32.self, capacity: 64) { coefficients in
            withUnsafeTemporaryAllocation(of: Int16.self, capacity: 64) { levels in
                self.planes[plane].withUnsafeSamples { source in
                    for by: Int in 0 ..< blocks.y {
                        for bx: Int in 0 ..< blocks.x {
                            // The plane is padded to whole blocks, so every
                            // block is inside it and the row offsets are a
                            // straight multiply. Each row of the block is eight
                            // contiguous samples in the plane, so it moves as
                            // one 16-byte copy rather than eight indexed loads.
                            for row: Int in 0 ..< 8 {
                                let base: Int = (by * 8 + row) * extent.x + bx * 8
                                UnsafeMutableRawPointer(samples.baseAddress! + row * 8)
                                    .copyMemory(
                                        from: source.baseAddress! + base,
                                        byteCount: 16
                                    )
                            }

                            kernel(
                                samples.baseAddress!,
                                .init(precision),
                                coefficients.baseAddress!
                            )
                            if let reciprocal: JPEG.Table.Quantization.Reciprocal =
                                reciprocal
                            {
                                JPEG.FDCT.quantize(
                                    .init(coefficients), by: reciprocal, into: levels
                                )
                            } else {
                                JPEG.FDCT.quantize(
                                    .init(coefficients), by: table, into: levels
                                )
                            }

                            spectral.planes[plane].withBlockRow(by) { destination in
                                let base: Int = bx * 64
                                for z: Int in 0 ..< 64 {
                                    destination[base + z] = levels[z]
                                }
                            }
                        }
                    }
                }
            }
            }
            }
        }

        return spectral
    }
}

extension JPEG.Data.Rectangular {
    /// Subsamples, transforms and quantizes in one step.
    public func spectral(
        quanta: [JPEG.Table.Quantization.Key: JPEG.Table.Quantization]
    ) throws(JPEG.Failure) -> JPEG.Data.Spectral<Format> {
        try self.subsampled().transformed(quanta: quanta)
    }
}
