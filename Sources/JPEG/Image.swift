extension JPEG {
    /// Where the channels of a packed 8-bit pixel sit.
    ///
    /// Every framework that hands out pixels has its own channel order, and
    /// they differ in nothing else. So a format is described by its offsets
    /// rather than named by a case, and one loop reads or writes any of them —
    /// including ones this library has never heard of, which a caller can
    /// describe with ``init(size:red:green:blue:alpha:)``.
    public struct PixelFormat: Sendable, Hashable {
        /// Bytes per pixel.
        public let size: Int
        /// The byte offset of the red channel within a pixel.
        public let red: Int
        /// The byte offset of the green channel.
        public let green: Int
        /// The byte offset of the blue channel.
        public let blue: Int
        /// The byte offset of the alpha channel, or `nil` if there is none.
        ///
        /// A four-byte format with no alpha has a padding byte instead. The
        /// difference is observable: decoding sets alpha to opaque and leaves
        /// padding untouched.
        public let alpha: Int?

        /// Describes a pixel layout.
        ///
        /// A one-byte format is a single luminance channel, and its three
        /// color offsets are all zero.
        public init(size: Int, red: Int, green: Int, blue: Int, alpha: Int? = nil) {
            precondition(size >= 1)
            precondition(0 ..< size ~= red && 0 ..< size ~= green && 0 ..< size ~= blue)
            precondition(alpha.map { 0 ..< size ~= $0 } ?? true)
            precondition(size == 1 || (red != green && green != blue && red != blue))
            self.size = size
            self.red = red
            self.green = green
            self.blue = blue
            self.alpha = alpha
        }

        /// Whether this format carries a single luminance channel.
        public var isGray: Bool {
            self.size == 1
        }

        /// Red, green, blue: three bytes.
        public static let rgb: Self = .init(size: 3, red: 0, green: 1, blue: 2)
        /// Blue, green, red: three bytes.
        public static let bgr: Self = .init(size: 3, red: 2, green: 1, blue: 0)
        /// Red, green, blue, alpha.
        public static let rgba: Self = .init(size: 4, red: 0, green: 1, blue: 2, alpha: 3)
        /// Blue, green, red, alpha.
        public static let bgra: Self = .init(size: 4, red: 2, green: 1, blue: 0, alpha: 3)
        /// Alpha, red, green, blue.
        public static let argb: Self = .init(size: 4, red: 1, green: 2, blue: 3, alpha: 0)
        /// Alpha, blue, green, red.
        public static let abgr: Self = .init(size: 4, red: 3, green: 2, blue: 1, alpha: 0)
        /// One byte of luminance.
        public static let gray: Self = .init(size: 1, red: 0, green: 0, blue: 0)

        /// Whether this is exactly ``rgb``, the layout the color kernel writes.
        var isPackedRGB: Bool {
            self.size == 3 && self.red == 0 && self.green == 1 && self.blue == 2
        }

        /// Whether every byte of a pixel is a channel, so that writing the
        /// channels initializes the whole pixel.
        var isDense: Bool {
            self.size == 1 || self.size == 3 || self.alpha != nil && self.size == 4
        }
    }

    /// A chroma subsampling arrangement to encode with.
    public enum Subsampling: Sendable, Hashable {
        /// 4:4:4 — chroma at full resolution.
        case s444
        /// 4:2:2 — chroma halved horizontally.
        case s422
        /// 4:2:0 — chroma halved in both directions.
        case s420
        /// Luminance only.
        case gray

        /// The luminance sampling factors. Chrominance is `(1, 1)`.
        var luma: JPEG.Component.Sampling {
            switch self {
            case .s444, .gray:  return .init(x: 1, y: 1)
            case .s422:         return .init(x: 2, y: 1)
            case .s420:         return .init(x: 2, y: 2)
            }
        }
    }

    /// An image as packed 8-bit pixels.
    ///
    /// What a caller who wants to put a JPEG on a screen, or take one off it,
    /// is holding. The three tiers under ``Data`` are the codec's own view of
    /// an image and each is the right tool for something; this is the view
    /// from outside, and ``decode(_:as:scale:)`` and ``encode(_:options:)``
    /// are the two calls that convert between it and a file's bytes.
    public struct Image: Sendable {
        /// The image width, in pixels.
        public let width: Int
        /// The image height, in pixels.
        public let height: Int
        /// The layout of a pixel.
        public let format: PixelFormat
        /// The distance between the starts of consecutive rows, in bytes.
        ///
        /// At least `width * format.size`, and more when rows are padded.
        public let stride: Int
        /// The pixels, row-major from the top.
        public let pixels: [UInt8]
        /// The metadata segments decoded with the image, or to encode with it.
        public var metadata: [JPEG.Metadata]

        /// Creates an image from pixels.
        ///
        /// -   Parameter stride:
        ///     The row stride in bytes, or `nil` for rows with no padding.
        public init(
            width: Int,
            height: Int,
            format: PixelFormat,
            stride: Int? = nil,
            pixels: [UInt8],
            metadata: [JPEG.Metadata] = []
        ) {
            let stride: Int = stride ?? width * format.size
            precondition(width > 0 && height > 0)
            precondition(stride >= width * format.size)
            precondition(pixels.count >= stride * (height - 1) + width * format.size)
            self.width = width
            self.height = height
            self.format = format
            self.stride = stride
            self.pixels = pixels
            self.metadata = metadata
        }
    }

    /// What a JPEG's headers say about it, read without decoding it.
    public struct Info: Sendable {
        /// The frame header.
        public let frame: JPEG.Header.Frame
        /// The metadata segments that precede the first scan, in stream order.
        public let metadata: [JPEG.Metadata]

        /// The image width, in pixels.
        public var width: Int {
            self.frame.width
        }

        /// The image height, in pixels.
        ///
        /// Zero for the rare stream that defers its height to a segment after
        /// the first scan; only decoding it finds out.
        public var height: Int {
            self.frame.height
        }

        /// The sample precision, in bits.
        public var precision: Int {
            self.frame.precision
        }

        /// The coding process.
        public var process: JPEG.Process {
            self.frame.process
        }

        /// The chroma subsampling, if it is one of the named arrangements.
        public var subsampling: JPEG.Subsampling? {
            let sampling: [JPEG.Component.Sampling] = self.frame.order.compactMap {
                self.frame.components[$0]?.sampling
            }
            guard sampling.count == 3 else {
                return sampling.count == 1 ? .gray : nil
            }
            guard sampling[1] == .init(x: 1, y: 1), sampling[2] == sampling[1] else {
                return nil
            }
            switch (sampling[0].x, sampling[0].y) {
            case (1, 1):    return .s444
            case (2, 1):    return .s422
            case (2, 2):    return .s420
            default:        return nil
            }
        }

        /// The size ``JPEG/decode(_:as:scale:)`` produces at `scale` eighths.
        public func size(scale n: Int = 8) -> (width: Int, height: Int) {
            if case .lossless = self.process {
                return (self.width, self.height)
            }
            return ((self.width * n + 7) / 8, (self.height * n + 7) / 8)
        }
    }

    /// The choices an encode has to make.
    public struct EncodeOptions: Sendable {
        /// A rating from 1 through 100, on the IJG curve.
        public var quality: Int
        /// The chroma subsampling. Ignored for a gray image, which has no
        /// chroma to subsample.
        public var subsampling: JPEG.Subsampling
        /// Whether to write a progressive image.
        public var progressive: Bool
        /// Whether to use arithmetic coding in place of Huffman coding.
        ///
        /// About a tenth smaller, and unreadable by most software.
        public var arithmetic: Bool
        /// MCUs between restart markers, or 0 for none.
        public var restartInterval: Int
        /// Whether to build Huffman tables from the image's own statistics.
        ///
        /// Smaller output for a second pass over the coefficients. A
        /// progressive image always does this and an arithmetic one has no
        /// tables, so it only changes a sequential Huffman encode.
        public var optimizeHuffman: Bool
        /// Segments to write after the image's own metadata.
        public var metadata: [JPEG.Metadata]

        public init(
            quality: Int = 85,
            subsampling: JPEG.Subsampling = .s420,
            progressive: Bool = false,
            arithmetic: Bool = false,
            restartInterval: Int = 0,
            optimizeHuffman: Bool = false,
            metadata: [JPEG.Metadata] = []
        ) {
            self.quality = quality
            self.subsampling = subsampling
            self.progressive = progressive
            self.arithmetic = arithmetic
            self.restartInterval = restartInterval
            self.optimizeHuffman = optimizeHuffman
            self.metadata = metadata
        }
    }
}

// MARK: - inspecting

extension JPEG {
    /// Reads a JPEG's headers without decoding it.
    ///
    /// Stops at the first scan, so the cost is that of the segments before
    /// it and does not grow with the image.
    public static func inspect(_ bytes: [UInt8]) throws(JPEG.Failure) -> Info {
        var stream: JPEG.Bytestream.Cursor = .init(bytes)
        try stream.start()

        var frame: JPEG.Header.Frame?
        var metadata: [JPEG.Metadata] = []

        loop:
        while true {
            let (marker, data): (JPEG.Marker, [UInt8]) = try stream.segment()
            switch marker {
            case .frame(let process):
                guard frame == nil else {
                    throw .decoding(.duplicateFrameHeader)
                }
                frame = try .parse(data, process: process)
            case .application(let n):
                metadata.append(.parse(application: n, data: data))
            case .comment:
                metadata.append(.comment(data: data))
            case .scan, .end:
                break loop
            default:
                continue loop
            }
        }

        guard let frame: JPEG.Header.Frame = frame else {
            throw .decoding(.missingFrameHeader)
        }
        return .init(frame: frame, metadata: metadata)
    }
}

// MARK: - decoding

extension JPEG {
    /// Decodes a JPEG to packed pixels.
    ///
    /// Any process this library reads — sequential, progressive, arithmetic,
    /// lossless — and any precision, narrowed to eight bits.
    ///
    /// -   Parameters:
    ///     -   bytes: The whole file.
    ///     -   format: The pixel layout to produce.
    ///     -   scale: The output size in eighths of the coded size, 1 through
    ///         8. A reduced size is produced by transforming fewer
    ///         coefficients rather than by resampling, so it is faster as
    ///         well as smaller. A lossless image has no coefficients and is
    ///         always decoded at full size; the result's dimensions say what
    ///         was produced.
    public static func decode(
        _ bytes: [UInt8],
        as format: PixelFormat = .rgb,
        scale: Int = 8
    ) throws(JPEG.Failure) -> Image {
        if scale == 8, let direct: JPEG.BandDecoder = .init(bytes) {
            // The common case, a row of MCUs at a time: see `BandDecoder`.
            let stride: Int = direct.width * format.size
            let count: Int = stride * direct.height
            var failure: JPEG.Failure?
            var pixels: [UInt8]
            if format.isDense {
                pixels = .init(unsafeUninitializedCapacity: count) { buffer, initialized in
                    do throws(JPEG.Failure) {
                        try direct.decode(
                            bytes, as: format, into: buffer.baseAddress!, stride: stride
                        )
                    } catch {
                        failure = error
                    }
                    // Whatever the outcome: the bytes need no initializing,
                    // and on failure the array is dropped unread.
                    initialized = count
                }
            } else {
                pixels = .init(repeating: 0, count: count)
                do throws(JPEG.Failure) {
                    try pixels.withUnsafeMutableBufferPointer { (buffer) throws(JPEG.Failure) in
                        try direct.decode(
                            bytes, as: format, into: buffer.baseAddress!, stride: stride
                        )
                    }
                } catch {
                    failure = error
                }
            }
            if let failure: JPEG.Failure = failure {
                throw failure
            }
            return .init(
                width: direct.width,
                height: direct.height,
                format: format,
                stride: stride,
                pixels: pixels,
                metadata: direct.metadata
            )
        }

        let samples: JPEG.Decoded = try Self.samples(bytes, scale: scale)
        let stride: Int = samples.width * format.size
        let count: Int = stride * samples.height

        let pixels: [UInt8]
        if format.isDense {
            // Every byte of every pixel is a channel and every channel is
            // written, so zeroing the buffer first would be a wasted pass.
            pixels = .init(unsafeUninitializedCapacity: count) { buffer, initialized in
                samples.write(as: format, into: buffer.baseAddress!, stride: stride)
                initialized = count
            }
        } else {
            // A padding byte is deliberately left alone by the writer, so it
            // has to hold something defined before the writer runs.
            var zeroed: [UInt8] = .init(repeating: 0, count: count)
            zeroed.withUnsafeMutableBufferPointer {
                samples.write(as: format, into: $0.baseAddress!, stride: stride)
            }
            pixels = zeroed
        }

        return .init(
            width: samples.width,
            height: samples.height,
            format: format,
            stride: stride,
            pixels: pixels,
            metadata: samples.metadata
        )
    }

    /// Decodes a JPEG into a buffer the caller owns.
    ///
    /// For writing straight into a texture, a bitmap context or a row-padded
    /// surface without an intermediate array. ``inspect(_:)`` and
    /// ``Info/size(scale:)`` give the dimensions to allocate for.
    ///
    /// -   Parameters:
    ///     -   buffer: Where to write. Must hold `stride * (height - 1) +
    ///         width * format.size` bytes; a buffer that does not is a
    ///         programming error and traps rather than overrunning.
    ///     -   stride: The distance between the starts of consecutive rows,
    ///         in bytes. Bytes past the end of a row's pixels are not touched.
    ///
    /// -   Returns:
    ///     The size of the image written, and its metadata.
    @discardableResult
    public static func decode(
        _ bytes: [UInt8],
        as format: PixelFormat = .rgb,
        scale: Int = 8,
        into buffer: UnsafeMutableRawBufferPointer,
        stride: Int
    ) throws(JPEG.Failure) -> (width: Int, height: Int, metadata: [JPEG.Metadata]) {
        if scale == 8, let direct: JPEG.BandDecoder = .init(bytes) {
            precondition(stride >= direct.width * format.size)
            precondition(
                buffer.count >= stride * (direct.height - 1) + direct.width * format.size
            )
            try direct.decode(
                bytes, as: format,
                into: buffer.baseAddress!.assumingMemoryBound(to: UInt8.self),
                stride: stride
            )
            return (direct.width, direct.height, direct.metadata)
        }

        let samples: JPEG.Decoded = try Self.samples(bytes, scale: scale)
        precondition(stride >= samples.width * format.size)
        precondition(
            buffer.count >= stride * (samples.height - 1) + samples.width * format.size
        )
        samples.write(
            as: format,
            into: buffer.baseAddress!.assumingMemoryBound(to: UInt8.self),
            stride: stride
        )
        return (samples.width, samples.height, samples.metadata)
    }

    /// Decodes a JPEG into a span the caller owns.
    ///
    /// The same as the pointer form, with the lifetime and the bounds held by
    /// the compiler instead of by the caller.
    /// Decodes a JPEG into rows the caller addresses directly.
    ///
    /// The form for a caller that already knows the image's size and has
    /// its own idea of where each row goes — a C interface handing over a
    /// pointer and a pitch. Row `y` is written at `rows + y * stride`, and
    /// the stride may be negative: point `rows` at the last row of a buffer
    /// and the image comes out bottom-up.
    ///
    /// Nothing here can check the memory. The caller guarantees that every
    /// row of the decoded size — ``Info/size(scale:)`` says what that is —
    /// lies inside something it owns.
    @discardableResult
    public static func decode(
        _ bytes: [UInt8],
        as format: PixelFormat = .rgb,
        scale: Int = 8,
        rows: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) -> (width: Int, height: Int, metadata: [JPEG.Metadata]) {
        if scale == 8, let direct: JPEG.BandDecoder = .init(bytes) {
            try direct.decode(bytes, as: format, into: rows, stride: stride)
            return (direct.width, direct.height, direct.metadata)
        }

        let samples: JPEG.Decoded = try Self.samples(bytes, scale: scale)
        samples.write(as: format, into: rows, stride: stride)
        return (samples.width, samples.height, samples.metadata)
    }

    /// Decodes a JPEG held as memory into rows the caller owns.
    ///
    /// ``decode(_:as:scale:rows:stride:)`` for a file that is not in an
    /// array, such as one a C caller handed over or one mapped from disk.
    /// The common case reads it where it lies. Anything else is decoded
    /// from an array of it, as if the caller had made one.
    @discardableResult
    public static func decode(
        _ bytes: UnsafeBufferPointer<UInt8>,
        as format: PixelFormat = .rgb,
        scale: Int = 8,
        rows: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) -> (width: Int, height: Int, metadata: [JPEG.Metadata]) {
        if scale == 8, let direct: JPEG.BandDecoder = .init(bytes) {
            try direct.decode(bytes, as: format, into: rows, stride: stride)
            return (direct.width, direct.height, direct.metadata)
        }
        return try Self.decode(
            [UInt8](bytes), as: format, scale: scale, rows: rows, stride: stride
        )
    }

    @available(macOS 26.0, iOS 26.0, macCatalyst 26.0, tvOS 26.0, watchOS 26.0, visionOS 26.0, *)
    @discardableResult
    public static func decode(
        _ bytes: [UInt8],
        as format: PixelFormat = .rgb,
        scale: Int = 8,
        into span: inout MutableSpan<UInt8>,
        stride: Int
    ) throws(JPEG.Failure) -> (width: Int, height: Int, metadata: [JPEG.Metadata]) {
        try span.withUnsafeMutableBytes {
            (buffer: UnsafeMutableRawBufferPointer) throws(JPEG.Failure) in
            try Self.decode(bytes, as: format, scale: scale, into: buffer, stride: stride)
        }
    }

    /// Decodes to interleaved samples, by whichever codec the stream needs.
    ///
    /// The lossless process shares the container with the others and nothing
    /// else, so which decoder to run has to be known before either starts.
    private static func samples(
        _ bytes: [UInt8],
        scale: Int
    ) throws(JPEG.Failure) -> JPEG.Decoded {
        precondition(1 ... 8 ~= scale)
        if case .lossless = try Self.inspect(bytes).process {
            return .samples(try JPEG.Data.Lossless<JPEG.Common>.decompress(bytes).rectangular())
        }
        let spectral: JPEG.Data.Spectral<JPEG.Common> = try .decompress(bytes)
        // What `BandDecoder` could not read of the file it may still write:
        // the tiers have read the coefficients, and it has the faster way
        // from those to pixels.
        if scale == 8, let direct: JPEG.BandDecoder = .init(spectral) {
            return .bands(direct)
        }
        let planar: JPEG.Data.Planar<JPEG.Common> = spectral.decomposed(scale: scale)
        // Read once for the image, like every other kernel.
        if  case .ycc = planar.layout.format, planar.planes.count == 3,
            let kernel: JPEG.Kernel.PlanarColorTransform = JPEG.Kernel.planarColorTransform
        {
            return .planes(planar, kernel)
        }
        return .samples(planar.interleaved())
    }
}

extension JPEG {
    /// A decoded image on its way to pixels, in whichever tier it stopped.
    ///
    /// A YCbCr image stops at its planes when there is a kernel that
    /// converts from them, which skips the interleaved tier: six bytes a
    /// pixel written a sample at a time and read back once. Everything else
    /// — and everything, when no such kernel is installed — is interleaved
    /// as before.
    enum Decoded {
        case planes(JPEG.Data.Planar<JPEG.Common>, JPEG.Kernel.PlanarColorTransform)
        case samples(JPEG.Data.Rectangular<JPEG.Common>)
        /// Coefficients the tiers read, to be written out a band at a time.
        case bands(JPEG.BandDecoder)

        var width: Int {
            switch self {
            case .bands(let direct):        return direct.width
            case .planes(let planar, _):    return planar.layout.width
            case .samples(let samples):     return samples.width
            }
        }

        var height: Int {
            switch self {
            case .bands(let direct):        return direct.height
            case .planes(let planar, _):    return planar.layout.height
            case .samples(let samples):     return samples.height
            }
        }

        var metadata: [JPEG.Metadata] {
            switch self {
            case .bands(let direct):        return direct.metadata
            case .planes(let planar, _):    return planar.metadata
            case .samples(let samples):     return samples.metadata
            }
        }

        func write(
            as format: JPEG.PixelFormat,
            into output: UnsafeMutablePointer<UInt8>,
            stride: Int
        ) {
            switch self {
            case .bands(let direct):
                direct.write(as: format, into: output, stride: stride)
            case .planes(let planar, let kernel):
                planar.write(as: format, into: output, stride: stride, kernel: kernel)
            case .samples(let samples):
                samples.write(as: format, into: output, stride: stride)
            }
        }
    }
}

extension JPEG.Data.Planar where Format == JPEG.Common {
    /// Writes a three-plane YCbCr image as packed pixels, without
    /// interleaving it first.
    ///
    /// The bytes ``JPEG/Data/Rectangular/write(as:into:stride:)`` writes for
    /// `self.interleaved()`, and the tests hold it to that. Two things make
    /// it so. A plane below full resolution is brought up to it by the same
    /// code that interleaving runs, writing to a buffer of its own instead of
    /// every third element of a shared one. And the kernel is required to
    /// agree with the interleaved one byte for byte.
    ///
    /// A plane already at full resolution is read where it lies. That is
    /// the luma plane of every image and all three of an unsubsampled one,
    /// which then allocates nothing here at all.
    func write(
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int,
        kernel: JPEG.Kernel.PlanarColorTransform
    ) {
        let width: Int = self.layout.width
        let height: Int = self.layout.height
        let scale: Int = self.layout.format.precision - 8

        // Gray wants luma and nothing else, so the chroma planes are never
        // brought up to size for it.
        let needed: Range<Int> = format.isGray ? 0 ..< 1 : 0 ..< 3
        var raised: [[UInt16]] = .init(repeating: [], count: 3)
        for plane: Int in needed where !self.isFullResolution(plane: plane) {
            raised[plane] = .init(unsafeUninitializedCapacity: width * height) {
                buffer, initialized in
                self.fill(
                    plane: plane, into: buffer, width: width, height: height,
                    stride: 1, pitch: width, offset: 0
                )
                initialized = width * height
            }
        }

        /// Runs `body` on a plane's first sample and the distance between
        /// its rows.
        func with(_ plane: Int, _ body: (UnsafePointer<UInt16>, Int) -> Void) {
            if self.isFullResolution(plane: plane) {
                let pitch: Int = self.planes[plane].size.x
                self.planes[plane].withUnsafeSamples { body($0.baseAddress!, pitch) }
            } else {
                raised[plane].withUnsafeBufferPointer { body($0.baseAddress!, width) }
            }
        }

        guard width > 0, height > 0 else {
            return
        }

        if format.isGray {
            with(0) { (luma: UnsafePointer<UInt16>, pitch: Int) in
                for y: Int in 0 ..< height {
                    let row: UnsafePointer<UInt16> = luma + y * pitch
                    let pixels: UnsafeMutablePointer<UInt8> = output + y * stride
                    for x: Int in 0 ..< width {
                        pixels[x] = JPEG.YCbCr.narrow(row[x], by: scale)
                    }
                }
            }
            return
        }

        let size: Int = format.size
        let red: Int = format.red
        let green: Int = format.green
        let blue: Int = format.blue
        let alpha: Int? = format.alpha
        let packed: Bool = format.isPackedRGB

        with(0) { (luma: UnsafePointer<UInt16>, lumaPitch: Int) in
            with(1) { (cb: UnsafePointer<UInt16>, cbPitch: Int) in
                with(2) { (cr: UnsafePointer<UInt16>, crPitch: Int) in
                    if packed {
                        for y: Int in 0 ..< height {
                            kernel(
                                luma + y * lumaPitch, cb + y * cbPitch, cr + y * crPitch,
                                width, .init(scale), output + y * stride
                            )
                        }
                        return
                    }

                    // Any other layout goes through a row of RGB and is
                    // spread from there, exactly as the interleaved writer
                    // does it.
                    withUnsafeTemporaryAllocation(of: UInt8.self, capacity: 3 * width) {
                        scratch in
                        let rgb: UnsafeMutablePointer<UInt8> = scratch.baseAddress!
                        for y: Int in 0 ..< height {
                            kernel(
                                luma + y * lumaPitch, cb + y * cbPitch, cr + y * crPitch,
                                width, .init(scale), rgb
                            )
                            var pixel: UnsafeMutablePointer<UInt8> = output + y * stride
                            if let alpha: Int = alpha {
                                for x: Int in 0 ..< width {
                                    pixel[red] = rgb[3 * x]
                                    pixel[green] = rgb[3 * x + 1]
                                    pixel[blue] = rgb[3 * x + 2]
                                    pixel[alpha] = 0xFF
                                    pixel += size
                                }
                            } else {
                                for x: Int in 0 ..< width {
                                    pixel[red] = rgb[3 * x]
                                    pixel[green] = rgb[3 * x + 1]
                                    pixel[blue] = rgb[3 * x + 2]
                                    pixel += size
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

extension JPEG {
    /// What an image's samples mean, which decides how a pixel is made from
    /// them and is fixed for the whole image.
    ///
    /// Out here rather than inside the function that switches on it because a
    /// type cannot be nested in a generic context.
    enum PixelSource {
        case ycc, rgb, luminance
    }
}

extension JPEG.Data.Rectangular where Format == JPEG.Common {
    /// Writes this image as packed pixels.
    ///
    /// -   Parameters:
    ///     -   output: The first byte of the first row.
    ///     -   stride: The distance between rows, in bytes.
    func write(
        as format: JPEG.PixelFormat,
        into output: UnsafeMutablePointer<UInt8>,
        stride: Int
    ) {
        let width: Int = self.width
        let height: Int = self.height
        let planes: Int = self.stride
        let scale: Int = self.layout.format.precision - 8

        let source: JPEG.PixelSource
        switch self.layout.format {
        case .ycc:              source = .ycc
        case .rgb:              source = .rgb
        // No color meaning is defined for a nonconforming format, so its
        // first component stands in for luminance — the same reading
        // `unpack(as:)` gives it.
        case .y, .nonconforming: source = .luminance
        }

        self.values.withUnsafeBufferPointer { values in
            let input: UnsafePointer<UInt16> = values.baseAddress!

            if format.isGray {
                for y: Int in 0 ..< height {
                    let row: UnsafePointer<UInt16> = input + y * width * planes
                    let pixels: UnsafeMutablePointer<UInt8> = output + y * stride
                    switch source {
                    case .ycc, .luminance:
                        // Luminance is the first component either way.
                        for x: Int in 0 ..< width {
                            pixels[x] = JPEG.YCbCr.narrow(row[x * planes], by: scale)
                        }
                    case .rgb:
                        for x: Int in 0 ..< width {
                            pixels[x] = JPEG.YCbCr(
                                .init(
                                    JPEG.YCbCr.narrow(row[3 * x], by: scale),
                                    JPEG.YCbCr.narrow(row[3 * x + 1], by: scale),
                                    JPEG.YCbCr.narrow(row[3 * x + 2], by: scale)
                                )
                            ).y
                        }
                    }
                }
                return
            }

            // Read once for the image: a mutable global costs an exclusivity
            // check per read.
            let kernel: JPEG.Kernel.ColorTransform = JPEG.Kernel.colorTransform

            if source == .ycc, format.isPackedRGB {
                // The kernel's own output layout, so it writes the caller's
                // rows directly — the whole image in one call when the rows
                // are contiguous.
                if stride == 3 * width {
                    kernel(input, width * height, .init(scale), output)
                } else {
                    for y: Int in 0 ..< height {
                        kernel(input + y * width * 3, width, .init(scale), output + y * stride)
                    }
                }
                return
            }

            let size: Int = format.size
            let red: Int = format.red
            let green: Int = format.green
            let blue: Int = format.blue
            let alpha: Int? = format.alpha

            // Every other layout goes by way of a row of packed RGB: the
            // kernel produces that at vector speed, and placing three bytes
            // per pixel afterward is cheap next to converting them one pixel
            // at a time.
            withUnsafeTemporaryAllocation(of: UInt8.self, capacity: 3 * width) { scratch in
                let rgb: UnsafeMutablePointer<UInt8> = scratch.baseAddress!
                for y: Int in 0 ..< height {
                    let row: UnsafePointer<UInt16> = input + y * width * planes
                    switch source {
                    case .ycc:
                        kernel(row, width, .init(scale), rgb)
                    case .rgb:
                        for i: Int in 0 ..< 3 * width {
                            rgb[i] = JPEG.YCbCr.narrow(row[i], by: scale)
                        }
                    case .luminance:
                        for x: Int in 0 ..< width {
                            let value: UInt8 = JPEG.YCbCr.narrow(row[x * planes], by: scale)
                            rgb[3 * x] = value
                            rgb[3 * x + 1] = value
                            rgb[3 * x + 2] = value
                        }
                    }

                    var pixel: UnsafeMutablePointer<UInt8> = output + y * stride
                    if let alpha: Int = alpha {
                        for x: Int in 0 ..< width {
                            pixel[red] = rgb[3 * x]
                            pixel[green] = rgb[3 * x + 1]
                            pixel[blue] = rgb[3 * x + 2]
                            pixel[alpha] = 0xFF
                            pixel += size
                        }
                    } else {
                        for x: Int in 0 ..< width {
                            pixel[red] = rgb[3 * x]
                            pixel[green] = rgb[3 * x + 1]
                            pixel[blue] = rgb[3 * x + 2]
                            pixel += size
                        }
                    }
                }
            }
        }
    }
}

// MARK: - encoding

extension JPEG {
    /// Encodes packed pixels as a JPEG.
    ///
    /// A gray image is written with one component whatever
    /// ``EncodeOptions/subsampling`` says, and a color image asked for
    /// ``Subsampling/gray`` has its chroma discarded. Alpha is ignored: JPEG
    /// has nowhere to put it.
    public static func encode(
        _ image: Image,
        options: EncodeOptions = .init()
    ) throws(JPEG.Failure) -> [UInt8] {
        var stream: [UInt8] = []
        try Self.encode(image, options: options, stream: &stream)
        return stream
    }

    /// Encodes packed pixels as a JPEG, into a byte destination.
    public static func encode<Destination>(
        _ image: Image,
        options: EncodeOptions = .init(),
        stream: inout Destination
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        let gray: Bool = image.format.isGray || options.subsampling == .gray
        do {
            let encoded: Bool = try image.pixels.withUnsafeBufferPointer {
                (pixels) throws(JPEG.Failure) -> Bool in
                // The common case, a row of MCUs at a time: see
                // `BandEncoder`.
                if try JPEG.BandEncoder.encode(
                    pixels: pixels.baseAddress!,
                    width: image.width,
                    height: image.height,
                    stride: image.stride,
                    format: image.format,
                    metadata: image.metadata,
                    options: options,
                    stream: &stream
                ) {
                    return true
                }
                guard !gray else {
                    return false
                }
                return try Self.encode(
                    planesOf: pixels.baseAddress!,
                    width: image.width,
                    height: image.height,
                    stride: image.stride,
                    format: image.format,
                    metadata: image.metadata,
                    options: options,
                    stream: &stream
                )
            }
            if encoded {
                return
            }
        }
        let samples: [UInt16] = image.pixels.withUnsafeBufferPointer {
            Self.samples(
                of: $0.baseAddress!,
                width: image.width,
                height: image.height,
                stride: image.stride,
                format: image.format,
                gray: gray
            )
        }
        try Self.encode(
            samples: samples,
            width: image.width,
            height: image.height,
            gray: gray,
            metadata: image.metadata,
            options: options,
            stream: &stream
        )
    }

    /// Encodes pixels the caller owns as a JPEG, into a byte destination.
    ///
    /// For encoding straight from a framebuffer or a bitmap context without
    /// copying it into an array first.
    ///
    /// -   Parameters:
    ///     -   pixels: The pixels, row-major from the top. Must hold `stride *
    ///         (height - 1) + width * format.size` bytes; one that does not is
    ///         a programming error and traps rather than reading past it.
    ///     -   stride: The distance between the starts of consecutive rows,
    ///         in bytes.
    public static func encode<Destination>(
        pixels: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        stride: Int,
        format: PixelFormat,
        options: EncodeOptions = .init(),
        stream: inout Destination
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        precondition(width > 0 && height > 0)
        precondition(stride >= width * format.size)
        precondition(pixels.count >= stride * (height - 1) + width * format.size)

        let gray: Bool = format.isGray || options.subsampling == .gray
        if try JPEG.BandEncoder.encode(
            pixels: pixels.baseAddress!.assumingMemoryBound(to: UInt8.self),
            width: width,
            height: height,
            stride: stride,
            format: format,
            metadata: [],
            options: options,
            stream: &stream
        ) {
            return
        }
        if !gray, try Self.encode(
            planesOf: pixels.baseAddress!.assumingMemoryBound(to: UInt8.self),
            width: width,
            height: height,
            stride: stride,
            format: format,
            metadata: [],
            options: options,
            stream: &stream
        ) {
            return
        }
        let samples: [UInt16] = Self.samples(
            of: pixels.baseAddress!.assumingMemoryBound(to: UInt8.self),
            width: width,
            height: height,
            stride: stride,
            format: format,
            gray: gray
        )
        try Self.encode(
            samples: samples,
            width: width,
            height: height,
            gray: gray,
            metadata: [],
            options: options,
            stream: &stream
        )
    }

    /// Converts packed pixels to the interleaved samples the encoder takes:
    /// luminance alone if `gray`, YCbCr otherwise.
    private static func samples(
        of pixels: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        format: PixelFormat,
        gray: Bool
    ) -> [UInt16] {
        let planes: Int = gray ? 1 : 3
        let count: Int = width * height * planes
        let size: Int = format.size
        let red: Int = format.red
        let green: Int = format.green
        let blue: Int = format.blue
        let kernel: JPEG.Kernel.ForwardColorTransform = JPEG.Kernel.forwardColorTransform

        // Uninitialized: each branch below writes `planes` samples for every
        // pixel of every row.
        return .init(unsafeUninitializedCapacity: count) { values, initialized in
            let output: UnsafeMutablePointer<UInt16> = values.baseAddress!
            for y: Int in 0 ..< height {
                let row: UnsafePointer<UInt8> = pixels + y * stride
                let base: UnsafeMutablePointer<UInt16> = output + y * width * planes

                if !gray {
                    // Through the kernel seam, a row at a time, because the
                    // caller's rows may be padded and the kernel takes a run
                    // of pixels at a fixed spacing.
                    kernel(row, .init(size), .init(red), .init(green), .init(blue), width, base)
                } else if format.isGray {
                    // Already luminance.
                    for x: Int in 0 ..< width {
                        base[x] = .init(row[x])
                    }
                } else {
                    for x: Int in 0 ..< width {
                        let pixel: UnsafePointer<UInt8> = row + x * size
                        base[x] = .init(
                            JPEG.YCbCr(.init(pixel[red], pixel[green], pixel[blue])).y
                        )
                    }
                }
            }
            initialized = count
        }
    }

    /// Encodes pixels by way of their planes, without the interleaved tier,
    /// if there is a kernel that converts straight to planes.
    ///
    /// The bytes the interleaved route writes, and the tests hold it to
    /// that. Each component is converted into a full-resolution buffer of
    /// its own and reduced from there by the code the interleaved route
    /// reduces it with, reading every sample where that one reads every
    /// third.
    ///
    /// -   Returns: Whether it encoded the image. False means no such kernel
    ///     is installed and nothing was written.
    private static func encode<Destination>(
        planesOf pixels: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        format: PixelFormat,
        metadata: [JPEG.Metadata],
        options: EncodeOptions,
        stream: inout Destination
    ) throws(JPEG.Failure) -> Bool where Destination: JPEG.Bytestream.Destination {
        guard let kernel: JPEG.Kernel.PlanarForwardColorTransform =
            JPEG.Kernel.planarForwardColorTransform
        else {
            return false
        }

        // The process the interleaved route arrives at for these options,
        // since the layout built here is the one that gets encoded.
        let coding: JPEG.Coding = options.arithmetic ? .arithmetic : .huffman
        let process: JPEG.Process = options.progressive
            ? .progressive(coding: coding, differential: false)
            : options.arithmetic ? .extended(coding: coding, differential: false) : .baseline
        let chroma: JPEG.Component.Sampling = .init(x: 1, y: 1)
        let layout: JPEG.Layout<JPEG.Common> = try .init(
            format: .ycc(1, 2, 3, precision: 8),
            process: process,
            width: width,
            height: height,
            sampling: [options.subsampling.luma, chroma, chroma],
            selectors: [0, 1, 1]
        )

        // One buffer, the three components end to end and not interleaved:
        // all of y, then all of cb, then all of cr.
        let count: Int = width * height
        let full: [UInt16] = .init(unsafeUninitializedCapacity: 3 * count) {
            buffer, initialized in
            let y: UnsafeMutablePointer<UInt16> = buffer.baseAddress!
            for row: Int in 0 ..< height {
                kernel(
                    pixels + row * stride,
                    .init(format.size), .init(format.red),
                    .init(format.green), .init(format.blue),
                    width,
                    y + row * width,
                    y + count + row * width,
                    y + 2 * count + row * width
                )
            }
            // Every row of every component was written above.
            initialized = 3 * count
        }

        let planes: [JPEG.Data.Planar<JPEG.Common>.Plane] = full.withUnsafeBufferPointer {
            full in
            (0 ..< 3).map { plane in
                JPEG.Data.Rectangular<JPEG.Common>.subsampled(
                    plane: plane, of: layout, from: full.baseAddress! + plane * count,
                    stride: 1, pitch: width, width: width, height: height
                )
            }
        }

        let image: JPEG.Data.Planar<JPEG.Common> = .init(
            planes: planes, layout: layout, metadata: metadata
        )
        try image.compress(
            stream: &stream,
            quality: options.quality,
            restartInterval: options.restartInterval,
            progressive: options.progressive,
            arithmetic: options.arithmetic,
            optimize: options.optimizeHuffman,
            metadata: options.metadata
        )
        return true
    }

    private static func encode<Destination>(
        samples: [UInt16],
        width: Int,
        height: Int,
        gray: Bool,
        metadata: [JPEG.Metadata],
        options: EncodeOptions,
        stream: inout Destination
    ) throws(JPEG.Failure) where Destination: JPEG.Bytestream.Destination {
        let chroma: JPEG.Component.Sampling = .init(x: 1, y: 1)
        // The process named here is a placeholder: `compress` works out the
        // real one from the options and rebuilds the layout around it.
        let layout: JPEG.Layout<JPEG.Common> = gray
            ? try .init(
                format: .y(1, precision: 8),
                process: .baseline,
                width: width,
                height: height,
                sampling: [chroma],
                selectors: [0]
            )
            : try .init(
                format: .ycc(1, 2, 3, precision: 8),
                process: .baseline,
                width: width,
                height: height,
                sampling: [options.subsampling.luma, chroma, chroma],
                selectors: [0, 1, 1]
            )

        var image: JPEG.Data.Rectangular<JPEG.Common> = .init(layout: layout, values: samples)
        image.metadata = metadata
        try image.compress(
            stream: &stream,
            quality: options.quality,
            restartInterval: options.restartInterval,
            progressive: options.progressive,
            arithmetic: options.arithmetic,
            optimize: options.optimizeHuffman,
            metadata: options.metadata
        )
    }
}
