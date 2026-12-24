import CTurboJPEG
import JPEG

/// The 12- and 16-bit entry points.
///
/// The precision a JPEG can carry is fixed by its coding process, not chosen
/// freely. T.81 gives the DCT-based processes 8 or 12 bits and reserves
/// everything wider for the lossless process, which is a predictive codec
/// sharing almost nothing with them but the marker structure.
///
/// So 12-bit compression is real work here — it needs the extended sequential
/// process and Huffman tables the Annex K samples cannot supply — while 16-bit
/// is refused. Refusing is the correct answer rather than a shortcut: there is
/// no conforming 16-bit DCT JPEG to produce.

extension Instance {
    /// Compresses samples of the given precision.
    ///
    /// Shared by the 12- and 8-bit paths, which differ only in the width of the
    /// caller's buffer and the process that width implies.
    ///
    /// Inlined into each of its callers, which is what makes it code for
    /// that caller's sample type. Left to itself it was compiled once for
    /// any type, and moved every sample by asking the type how.
    @inline(__always)
    fileprivate func compress<Sample>(
        _ srcBuf: UnsafePointer<Sample>?,
        width: Int32,
        pitch: Int32,
        height: Int32,
        pixelFormat: Int32,
        precision: Int,
        jpegBuf: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
        jpegSize: UnsafeMutablePointer<Int>?,
        sample: (Sample) -> UInt16
    ) -> Int32 {
        self.clearError()

        guard let srcBuf: UnsafePointer<Sample> = srcBuf, width >= 1, height >= 1 else {
            return self.fail("source buffer must not be NULL and the size must be positive")
        }
        guard let jpegSize: UnsafeMutablePointer<Int> = jpegSize,
              let jpegBuf: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?> = jpegBuf
        else {
            return self.fail("destination buffer and size pointers must not be NULL")
        }
        guard let format: PixelFormat = .init(pixelFormat) else {
            return self.fail("unsupported pixel format \(pixelFormat)")
        }

        let requested: Int32 = self.parameter(TJPARAM_SUBSAMP, default: TJSAMP_444.rawValue)
        guard let sampling: Subsampling = .init(requested) else {
            return self.fail("unsupported subsampling \(requested)")
        }
        let gray: Bool = sampling.isGray || format.isGray

        // Pitch is in samples here, not bytes, because the caller's buffer is
        // an array of a wider type.
        let stride: Int = pitch == 0 ? .init(width) * format.size : .init(pitch)
        guard stride >= .init(width) * format.size else {
            return self.fail("pitch \(pitch) is smaller than one row")
        }

        // 16-bit samples exist only in the lossless process, so asking for
        // them is asking for it whether or not the flag was set.
        let lossless: Bool = self.parameter(TJPARAM_LOSSLESS) != 0 || precision == 16

        do {
            let layout: JPEG.Layout<JPEG.Common> = try .init(
                format: gray
                    ? .y(1, precision: precision)
                    : lossless
                        ? .rgb(82, 71, 66, precision: precision)
                        : .ycc(1, 2, 3, precision: precision),
                process: lossless
                    ? .lossless(coding: .huffman, differential: false)
                    : self.parameter(TJPARAM_PROGRESSIVE) != 0
                        ? .progressive(coding: .huffman, differential: false)
                        : precision == 8
                            ? .baseline
                            : .extended(coding: .huffman, differential: false),
                width: .init(width),
                height: .init(height),
                sampling: gray
                    ? [.init(x: 1, y: 1)]
                    : [sampling.luma, .init(x: 1, y: 1), .init(x: 1, y: 1)],
                selectors: gray ? [0] : [0, 1, 1]
            )

            let planes: Int = gray ? 1 : 3
            let ceiling: UInt16 = .init((1 << precision) - 1)
            var values: [UInt16] = .init(
                repeating: 0, count: .init(width) * .init(height) * planes
            )

            // A row at a time. Color conversion is defined on 8-bit values,
            // so wider samples are narrowed for the conversion and the
            // result widened back, which costs precision in the chroma
            // channels and none in luma. Narrowed, a row is bytes, and goes
            // through the kernel that converts bytes: this was once a
            // conversion a pixel at a time, by a function called for each.
            //
            // It was also a write of three samples a pixel into room for
            // one, when the pixels had colour and no chroma was wanted, and
            // the last pixel's went past the end.
            let across: Int = .init(width)
            let shift: UInt16 = .init(precision - 8)
            let convert: JPEG.Kernel.ForwardColorTransformBytes =
                JPEG.Kernel.forwardColorTransformBytes
            let scratch: UnsafeMutablePointer<UInt8> = .allocate(capacity: 6 * across)
            defer {
                scratch.deallocate()
            }
            let packed: UnsafeMutablePointer<UInt8> = scratch
            let luma: UnsafeMutablePointer<UInt8> = scratch + 3 * across
            let blueness: UnsafeMutablePointer<UInt8> = luma + across
            let redness: UnsafeMutablePointer<UInt8> = blueness + across

            values.withUnsafeMutableBufferPointer { (values: inout UnsafeMutableBufferPointer<UInt16>) in
            let values: UnsafeMutablePointer<UInt16> = values.baseAddress!
            for y: Int in 0 ..< Int(height) {
                let row: UnsafePointer<Sample> = srcBuf + y * stride
                let out: UnsafeMutablePointer<UInt16> = values + y * across * planes

                if format.isGray {
                    for x: Int in 0 ..< across {
                        out[x] = Swift.min(sample(row[x * format.size]), ceiling)
                    }
                    continue
                }
                if lossless, !gray {
                    // Channels pass through untouched, which is what makes
                    // the round trip exact.
                    for x: Int in 0 ..< across {
                        let pixel: UnsafePointer<Sample> = row + x * format.size
                        out[3 * x] = Swift.min(sample(pixel[format.red]), ceiling)
                        out[3 * x + 1] = Swift.min(sample(pixel[format.green]), ceiling)
                        out[3 * x + 2] = Swift.min(sample(pixel[format.blue]), ceiling)
                    }
                    continue
                }

                for x: Int in 0 ..< across {
                    let pixel: UnsafePointer<Sample> = row + x * format.size
                    packed[3 * x] = .init(truncatingIfNeeded: sample(pixel[format.red]) >> shift)
                    packed[3 * x + 1] =
                        .init(truncatingIfNeeded: sample(pixel[format.green]) >> shift)
                    packed[3 * x + 2] =
                        .init(truncatingIfNeeded: sample(pixel[format.blue]) >> shift)
                }
                convert(packed, 3, 0, 1, 2, across, luma, blueness, redness)
                if gray {
                    for x: Int in 0 ..< across {
                        out[x] = .init(luma[x]) << shift
                    }
                } else {
                    for x: Int in 0 ..< across {
                        out[3 * x] = .init(luma[x]) << shift
                        out[3 * x + 1] = .init(blueness[x]) << shift
                        out[3 * x + 2] = .init(redness[x]) << shift
                    }
                }
            }
            }

            var encoded: [UInt8] = []
            if lossless {
                encoded = try self.compressLossless(
                    values: values, width: .init(width), height: .init(height),
                    precision: precision, gray: gray
                )
            } else {
                let image: JPEG.Data.Rectangular<JPEG.Common> =
                    .init(layout: layout, values: values)
                try image.compress(
                    stream: &encoded,
                    quality: .init(self.parameter(TJPARAM_QUALITY, default: 95)),
                    progressive: self.parameter(TJPARAM_PROGRESSIVE) != 0,
                    metadata: self.compressionMetadata
                )
            }

            if self.parameter(TJPARAM_NOREALLOC) != 0, let destination = jpegBuf.pointee {
                guard encoded.count <= jpegSize.pointee else {
                    return self.fail(
                        "buffer of \(jpegSize.pointee) bytes is too small for \(encoded.count)"
                    )
                }
                destination.update(from: encoded, count: encoded.count)
            } else {
                guard let allocation: UnsafeMutableRawPointer = tj3Alloc(encoded.count) else {
                    return self.fail("could not allocate \(encoded.count) bytes")
                }
                let destination: UnsafeMutablePointer<UInt8> =
                    allocation.bindMemory(to: UInt8.self, capacity: encoded.count)
                destination.update(from: encoded, count: encoded.count)
                jpegBuf.pointee = destination
            }
            jpegSize.pointee = encoded.count
            return 0
        } catch {
            return self.fail(error)
        }
    }

    /// Decompresses into samples of the given width.
    ///
    /// Inlined into each of its callers, which is what makes it code for
    /// that caller's sample type. Left to itself it was compiled once for
    /// any type, and moved every sample by asking the type how.
    @inline(__always)
    fileprivate func decompress<Sample>(
        _ jpegBuf: UnsafePointer<UInt8>?,
        _ jpegSize: Int,
        dstBuf: UnsafeMutablePointer<Sample>?,
        pitch: Int32,
        pixelFormat: Int32,
        precision: Int,
        store: (UInt16) -> Sample
    ) -> Int32 {
        self.clearError()

        guard let jpegBuf: UnsafePointer<UInt8> = jpegBuf, jpegSize > 0 else {
            return self.fail("JPEG buffer must not be NULL or empty")
        }
        guard let dstBuf: UnsafeMutablePointer<Sample> = dstBuf else {
            return self.fail("destination buffer must not be NULL")
        }
        guard let format: PixelFormat = .init(pixelFormat) else {
            return self.fail("unsupported pixel format \(pixelFormat)")
        }

        do {
            let image: JPEG.Data.Rectangular<JPEG.Common> = try self.decode(jpegBuf, jpegSize)
            let coded: Int = image.layout.format.precision
            guard coded == precision else {
                return self.fail(
                    "the image has \(coded)-bit samples, not \(precision)-bit"
                )
            }

            let stride: Int = pitch == 0 ? image.width * format.size : .init(pitch)
            guard stride >= image.width * format.size else {
                return self.fail("pitch \(pitch) is smaller than one row")
            }

            // The samples are read from the image's own array, and what
            // does not change from one pixel to the next is found once.
            // `image[x:y:_]` says the same thing and costs a call into
            // another module for every sample, a generic one, which has to
            // look up what type it is being called on each time.
            let shift: UInt16 = .init(precision - 8)
            let width: Int = image.width
            let planes: Int = image.stride
            let stored: Bool
            if case .rgb = image.layout.format {
                stored = true
            } else {
                stored = false
            }
            let opaque: Sample = store(UInt16((1 << precision) - 1))
            // Y, Cb and Cr are converted a row at a time, narrowed to the
            // bytes the conversion is defined on, by the kernel that
            // converts bytes.
            let convert: JPEG.Kernel.ColorTransformBytes = JPEG.Kernel.colorTransformBytes
            let scratch: UnsafeMutablePointer<UInt8> = .allocate(capacity: 6 * width)
            defer {
                scratch.deallocate()
            }
            let luma: UnsafeMutablePointer<UInt8> = scratch
            let blueness: UnsafeMutablePointer<UInt8> = luma + width
            let redness: UnsafeMutablePointer<UInt8> = blueness + width
            let packed: UnsafeMutablePointer<UInt8> = redness + width

            image.values.withUnsafeBufferPointer { (values: UnsafeBufferPointer<UInt16>) in
            guard let values: UnsafePointer<UInt16> = values.baseAddress else {
                return
            }
            for y: Int in 0 ..< image.height {
                let row: UnsafeMutablePointer<Sample> = dstBuf + y * stride
                let from: UnsafePointer<UInt16> = values + y * width * planes

                if format.isGray {
                    for x: Int in 0 ..< width {
                        row[x * format.size] = store(from[x * planes])
                    }
                    continue
                }

                if stored, planes >= 3 {
                    // Stored as RGB, so the samples are already what the
                    // caller wants at full width — no narrowing, no
                    // transform, nothing lost.
                    for x: Int in 0 ..< width {
                        let pixel: UnsafeMutablePointer<Sample> = row + x * format.size
                        pixel[format.red] = store(from[x * planes])
                        pixel[format.green] = store(from[x * planes + 1])
                        pixel[format.blue] = store(from[x * planes + 2])
                    }
                } else if planes < 3 {
                    // One component: each channel is the sample, at the
                    // precision the conversion would have left it.
                    for x: Int in 0 ..< width {
                        let pixel: UnsafeMutablePointer<Sample> = row + x * format.size
                        let narrow: UInt8 = .init(truncatingIfNeeded: from[x * planes] >> shift)
                        let value: Sample = store(UInt16(narrow) << shift)
                        pixel[format.red] = value
                        pixel[format.green] = value
                        pixel[format.blue] = value
                    }
                } else {
                    for x: Int in 0 ..< width {
                        luma[x] = .init(truncatingIfNeeded: from[x * planes] >> shift)
                        blueness[x] = .init(truncatingIfNeeded: from[x * planes + 1] >> shift)
                        redness[x] = .init(truncatingIfNeeded: from[x * planes + 2] >> shift)
                    }
                    convert(luma, blueness, redness, width, packed)
                    for x: Int in 0 ..< width {
                        let pixel: UnsafeMutablePointer<Sample> = row + x * format.size
                        pixel[format.red] = store(UInt16(packed[3 * x]) << shift)
                        pixel[format.green] = store(UInt16(packed[3 * x + 1]) << shift)
                        pixel[format.blue] = store(UInt16(packed[3 * x + 2]) << shift)
                    }
                }
                if let alpha: Int = format.alpha {
                    for x: Int in 0 ..< width {
                        row[x * format.size + alpha] = opaque
                    }
                }
            }
            }
            return 0
        } catch {
            return self.fail(error)
        }
    }
}

@c @implementation
public func tj3Compress12(
    _ handle: tjhandle?,
    _ srcBuf: UnsafePointer<Int16>?,
    _ width: Int32,
    _ pitch: Int32,
    _ height: Int32,
    _ pixelFormat: Int32,
    _ jpegBuf: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ jpegSize: UnsafeMutablePointer<Int>?
) -> Int32 {
    guard let instance: Instance = Instance.borrow(handle) else {
        return -1
    }
    // 12-bit samples arrive in a signed type but are unsigned values; a
    // negative one is out of range and clamps to zero rather than wrapping to
    // something enormous.
    return instance.compress(
        srcBuf, width: width, pitch: pitch, height: height, pixelFormat: pixelFormat,
        precision: 12, jpegBuf: jpegBuf, jpegSize: jpegSize,
        sample: { UInt16(Swift.max($0, 0)) }
    )
}

@c @implementation
public func tj3Decompress12(
    _ handle: tjhandle?,
    _ jpegBuf: UnsafePointer<UInt8>?,
    _ jpegSize: Int,
    _ dstBuf: UnsafeMutablePointer<Int16>?,
    _ pitch: Int32,
    _ pixelFormat: Int32
) -> Int32 {
    guard let instance: Instance = Instance.borrow(handle) else {
        return -1
    }
    return instance.decompress(
        jpegBuf, jpegSize, dstBuf: dstBuf, pitch: pitch, pixelFormat: pixelFormat,
        precision: 12, store: { Int16(truncatingIfNeeded: $0) }
    )
}

@c @implementation
public func tj3Compress16(
    _ handle: tjhandle?,
    _ srcBuf: UnsafePointer<UInt16>?,
    _ width: Int32,
    _ pitch: Int32,
    _ height: Int32,
    _ pixelFormat: Int32,
    _ jpegBuf: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ jpegSize: UnsafeMutablePointer<Int>?
) -> Int32 {
    guard let instance: Instance = Instance.borrow(handle) else {
        return -1
    }
    return instance.compress(
        srcBuf, width: width, pitch: pitch, height: height, pixelFormat: pixelFormat,
        precision: 16, jpegBuf: jpegBuf, jpegSize: jpegSize,
        sample: { $0 }
    )
}

@c @implementation
public func tj3Decompress16(
    _ handle: tjhandle?,
    _ jpegBuf: UnsafePointer<UInt8>?,
    _ jpegSize: Int,
    _ dstBuf: UnsafeMutablePointer<UInt16>?,
    _ pitch: Int32,
    _ pixelFormat: Int32
) -> Int32 {
    guard let instance: Instance = Instance.borrow(handle) else {
        return -1
    }
    return instance.decompress(
        jpegBuf, jpegSize, dstBuf: dstBuf, pitch: pitch, pixelFormat: pixelFormat,
        precision: 16, store: { $0 }
    )
}
