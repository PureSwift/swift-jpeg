#include "include/jpeg_accel.h"

/* AVX2 YCbCr to RGB conversion.
 *
 * Eight pixels per iteration. The arithmetic is trivially parallel — nine
 * multiplies and three clamps per pixel, with no dependency between pixels —
 * so the whole problem is getting the data into and out of the registers.
 *
 * Both ends are three-channel interleaved, which is the one layout a vector
 * unit is bad at: eight pixels are twenty-four uint16_t in and twenty-four
 * uint8_t out, and neither divides the register width. So the loads are three
 * 128-bit reads shuffled into three planes, and the stores are three planes
 * shuffled back into a 16-byte write and an 8-byte one. Twenty-four bytes
 * exactly, which is why there is no tail-overrun to guard: the vector body
 * never writes a byte the scalar tail would also write.
 *
 * The clamp is free. Both narrowing packs saturate, and saturating from int32
 * to int16 to uint8 lands on exactly 0 ... 255 — the same result as the
 * portable min-of-max, without the compare.
 */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

#include <immintrin.h>

#define TARGET_AVX2 __attribute__((target("avx2")))

/* JFIF §7 in 16-bit fixed point. The same constants as Format.swift, which is
 * what makes the two agree exactly rather than approximately. */
#define HALF 32768
#define CR_TO_R 91881
#define CB_TO_G (-22554)
#define CR_TO_G (-46802)
#define CB_TO_B 116130

/* The two bytes of one uint16_t lane, and a lane that shuffles in as zero.
 * pshufb zeroes a destination byte whose index has its high bit set. */
#define S(i) (char)((i) * 2), (char)((i) * 2 + 1)
#define Z (char)-1, (char)-1
/* A byte lane that shuffles in as zero, for the eight-bit shuffles. */
#define N (char)-1

/* Splits twenty-four interleaved samples into three planes of eight. */
TARGET_AVX2 static inline void deinterleave(const uint16_t *p, __m128i *y,
                                            __m128i *cb, __m128i *cr) {
    const __m128i v0 = _mm_loadu_si128((const __m128i *)p);
    const __m128i v1 = _mm_loadu_si128((const __m128i *)(p + 8));
    const __m128i v2 = _mm_loadu_si128((const __m128i *)(p + 16));

    /* Each plane takes three lanes from the first vector, three from the
     * second and two from the third, or a permutation of that — the period of
     * the interleave is three and the period of the register is eight, so the
     * pattern only repeats every twenty-four samples. */
    *y = _mm_or_si128(
        _mm_or_si128(
            _mm_shuffle_epi8(v0, _mm_setr_epi8(S(0), S(3), S(6), Z, Z, Z, Z, Z)),
            _mm_shuffle_epi8(v1, _mm_setr_epi8(Z, Z, Z, S(1), S(4), S(7), Z, Z))),
        _mm_shuffle_epi8(v2, _mm_setr_epi8(Z, Z, Z, Z, Z, Z, S(2), S(5))));

    *cb = _mm_or_si128(
        _mm_or_si128(
            _mm_shuffle_epi8(v0, _mm_setr_epi8(S(1), S(4), S(7), Z, Z, Z, Z, Z)),
            _mm_shuffle_epi8(v1, _mm_setr_epi8(Z, Z, Z, S(2), S(5), Z, Z, Z))),
        _mm_shuffle_epi8(v2, _mm_setr_epi8(Z, Z, Z, Z, Z, S(0), S(3), S(6))));

    *cr = _mm_or_si128(
        _mm_or_si128(
            _mm_shuffle_epi8(v0, _mm_setr_epi8(S(2), S(5), Z, Z, Z, Z, Z, Z)),
            _mm_shuffle_epi8(v1, _mm_setr_epi8(Z, Z, S(0), S(3), S(6), Z, Z, Z))),
        _mm_shuffle_epi8(v2, _mm_setr_epi8(Z, Z, Z, Z, Z, S(1), S(4), S(7))));
}

/* Descales by sixteen places, clamps to 0 ... 255 and packs into the low eight
 * bytes. Both packs saturate, which is where the clamp comes from. */
TARGET_AVX2 static inline __m128i pack(__m256i v) {
    const __m256i shifted = _mm256_srai_epi32(v, 16);
    const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(shifted),
                                          _mm256_extracti128_si256(shifted, 1));
    return _mm_packus_epi16(words, words);
}

/* Converts eight pixels whose components are already in a register each,
 * and writes their twenty-four bytes. Shared by the interleaved and the
 * planar loops so that the two cannot come to differ. */
TARGET_AVX2 static inline void convert8(__m128i y16, __m128i cb16, __m128i cr16,
                                        int32_t left, int32_t right,
                                        uint8_t *out) {
    /* Narrowing is a shift each way rather than a branch on the sign, so the
     * loop body is the same instructions whatever the precision was. One of
     * the two counts is always zero. */
    const __m128i up = _mm_cvtsi32_si128(left);
    const __m128i down = _mm_cvtsi32_si128(right);
    const __m128i byte = _mm_set1_epi16(0x00FF);

    const __m256i half = _mm256_set1_epi32(HALF);
    const __m256i bias = _mm256_set1_epi32(128);
    const __m256i crToR = _mm256_set1_epi32(CR_TO_R);
    const __m256i cbToG = _mm256_set1_epi32(CB_TO_G);
    const __m256i crToG = _mm256_set1_epi32(CR_TO_G);
    const __m256i cbToB = _mm256_set1_epi32(CB_TO_B);

    y16 = _mm_and_si128(_mm_srl_epi16(_mm_sll_epi16(y16, up), down), byte);
    cb16 = _mm_and_si128(_mm_srl_epi16(_mm_sll_epi16(cb16, up), down), byte);
    cr16 = _mm_and_si128(_mm_srl_epi16(_mm_sll_epi16(cr16, up), down), byte);

    const __m256i y = _mm256_add_epi32(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(y16), 16), half);
    const __m256i cb = _mm256_sub_epi32(_mm256_cvtepu16_epi32(cb16), bias);
    const __m256i cr = _mm256_sub_epi32(_mm256_cvtepu16_epi32(cr16), bias);

    const __m128i r = pack(
        _mm256_add_epi32(y, _mm256_mullo_epi32(cr, crToR)));
    const __m128i g = pack(_mm256_add_epi32(
        y, _mm256_add_epi32(_mm256_mullo_epi32(cb, cbToG),
                            _mm256_mullo_epi32(cr, crToG))));
    const __m128i b = pack(
        _mm256_add_epi32(y, _mm256_mullo_epi32(cb, cbToB)));

    _mm_storeu_si128(
        (__m128i *)out,
        _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(r, _mm_setr_epi8(0, N, N, 1, N, N, 2, N, N,
                                                   3, N, N, 4, N, N, 5)),
                _mm_shuffle_epi8(g, _mm_setr_epi8(N, 0, N, N, 1, N, N, 2, N,
                                                   N, 3, N, N, 4, N, N))),
            _mm_shuffle_epi8(b, _mm_setr_epi8(N, N, 0, N, N, 1, N, N, 2, N,
                                               N, 3, N, N, 4, N))));
    _mm_storel_epi64(
        (__m128i *)(out + 16),
        _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(r, _mm_setr_epi8(N, N, 6, N, N, 7, N, N, N,
                                                   N, N, N, N, N, N, N)),
                _mm_shuffle_epi8(g, _mm_setr_epi8(5, N, N, 6, N, N, 7, N, N,
                                                   N, N, N, N, N, N, N))),
            _mm_shuffle_epi8(b, _mm_setr_epi8(N, 5, N, N, 6, N, N, 7, N, N,
                                               N, N, N, N, N, N))));
}

TARGET_AVX2 static void ycc_to_rgb_avx2(const uint16_t *interleaved,
                                        ptrdiff_t count, int32_t left,
                                        int32_t right, uint8_t *rgb) {
    for (ptrdiff_t i = 0; i < count; i += 8) {
        __m128i y16, cb16, cr16;
        deinterleave(interleaved + 3 * i, &y16, &cb16, &cr16);
        convert8(y16, cb16, cr16, left, right, rgb + 3 * i);
    }
}

/* The planar form has nothing to pull apart: three loads and it is where the
 * interleaved form gets to after nine shuffles. */
TARGET_AVX2 static void ycc_planar_to_rgb_avx2(const uint16_t *y,
                                               const uint16_t *cb,
                                               const uint16_t *cr,
                                               ptrdiff_t count, int32_t left,
                                               int32_t right, uint8_t *rgb) {
    for (ptrdiff_t i = 0; i < count; i += 8) {
        convert8(_mm_loadu_si128((const __m128i *)(y + i)),
                 _mm_loadu_si128((const __m128i *)(cb + i)),
                 _mm_loadu_si128((const __m128i *)(cr + i)),
                 left, right, rgb + 3 * i);
    }
}

/* The encoding direction. Same constants, transposed. */
#define R_TO_Y 19595
#define G_TO_Y 38470
#define B_TO_Y 7471
#define R_TO_CB (-11059)
#define G_TO_CB (-21709)
#define B_TO_CB 32768
#define R_TO_CR 32768
#define G_TO_CR (-27439)
#define B_TO_CR (-5329)

/* Builds the pair of shuffle masks that gathers one channel of eight pixels
 * into the low eight bytes of a register.
 *
 * The masks depend on the caller's pixel layout, so they are computed rather
 * than written out — once per call, which is nothing against a megapixel, and it
 * covers every channel order and both pixel sizes with one piece of code
 * instead of a table of twelve. */
static void channel_masks(int32_t size, int32_t offset, char *low, char *high) {
    for (int j = 0; j < 16; j++) {
        low[j] = N;
        high[j] = N;
    }
    for (int j = 0; j < 8; j++) {
        const int at = offset + j * size;
        if (at < 16) {
            low[j] = (char)at;
        } else {
            high[j] = (char)(at - 16);
        }
    }
}

/* Clamps to 0 ... 255 and packs into eight 16-bit lanes.
 *
 * Explicit min and max rather than relying on the pack to saturate: the pack
 * saturates at 65535, and what is wanted is 255. */
TARGET_AVX2 static inline __m128i clamp16(__m256i v) {
    const __m256i floored = _mm256_max_epi32(v, _mm256_setzero_si256());
    const __m256i capped = _mm256_min_epi32(floored, _mm256_set1_epi32(255));
    return _mm_packus_epi32(_mm256_castsi256_si128(capped),
                            _mm256_extracti128_si256(capped, 1));
}

/* One loop for both output layouts. With `cbRow` null the three components
 * are interleaved into `interleaved`; otherwise that is the luma row and the
 * other two have rows of their own. The arithmetic above the stores is
 * shared, so the two layouts cannot hold different samples. */
TARGET_AVX2 static void rgb_to_ycc_avx2(const uint8_t *pixels, int32_t size,
                                        int32_t red, int32_t green, int32_t blue,
                                        ptrdiff_t count, uint16_t *interleaved,
                                        uint16_t *cbRow, uint16_t *crRow) {
    char low[16], high[16];
    channel_masks(size, red, low, high);
    const __m128i redLow = _mm_loadu_si128((const __m128i *)low);
    const __m128i redHigh = _mm_loadu_si128((const __m128i *)high);
    channel_masks(size, green, low, high);
    const __m128i greenLow = _mm_loadu_si128((const __m128i *)low);
    const __m128i greenHigh = _mm_loadu_si128((const __m128i *)high);
    channel_masks(size, blue, low, high);
    const __m128i blueLow = _mm_loadu_si128((const __m128i *)low);
    const __m128i blueHigh = _mm_loadu_si128((const __m128i *)high);

    const __m256i half = _mm256_set1_epi32(HALF);
    const __m256i bias = _mm256_set1_epi32(128);

    for (ptrdiff_t i = 0; i < count; i += 8) {
        const uint8_t *p = pixels + i * size;
        const __m128i v0 = _mm_loadu_si128((const __m128i *)p);
        /* Eight pixels are 24 bytes at three per pixel and 32 at four. Reading
         * sixteen more would run past the buffer in the first case, on the last
         * iteration, so the narrower load is not an optimization. */
        const __m128i v1 = size == 3
            ? _mm_loadl_epi64((const __m128i *)(p + 16))
            : _mm_loadu_si128((const __m128i *)(p + 16));

        const __m256i r = _mm256_cvtepu8_epi32(
            _mm_or_si128(_mm_shuffle_epi8(v0, redLow),
                         _mm_shuffle_epi8(v1, redHigh)));
        const __m256i g = _mm256_cvtepu8_epi32(
            _mm_or_si128(_mm_shuffle_epi8(v0, greenLow),
                         _mm_shuffle_epi8(v1, greenHigh)));
        const __m256i b = _mm256_cvtepu8_epi32(
            _mm_or_si128(_mm_shuffle_epi8(v0, blueLow),
                         _mm_shuffle_epi8(v1, blueHigh)));

        const __m256i luma = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(r, _mm256_set1_epi32(R_TO_Y)),
                             _mm256_mullo_epi32(g, _mm256_set1_epi32(G_TO_Y))),
            _mm256_add_epi32(_mm256_mullo_epi32(b, _mm256_set1_epi32(B_TO_Y)),
                             half));
        const __m256i blueDiff = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(r, _mm256_set1_epi32(R_TO_CB)),
                             _mm256_mullo_epi32(g, _mm256_set1_epi32(G_TO_CB))),
            _mm256_mullo_epi32(b, _mm256_set1_epi32(B_TO_CB)));
        const __m256i redDiff = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(r, _mm256_set1_epi32(R_TO_CR)),
                             _mm256_mullo_epi32(g, _mm256_set1_epi32(G_TO_CR))),
            _mm256_mullo_epi32(b, _mm256_set1_epi32(B_TO_CR)));

        /* Chrominance is biased by 128 so that a naturally signed difference
         * fits an unsigned sample, which is why a gray pixel comes out as
         * (y, 128, 128) rather than (y, 0, 0). */
        const __m128i y = clamp16(_mm256_srai_epi32(luma, 16));
        const __m128i cb = clamp16(_mm256_add_epi32(
            _mm256_srai_epi32(_mm256_add_epi32(blueDiff, half), 16), bias));
        const __m128i cr = clamp16(_mm256_add_epi32(
            _mm256_srai_epi32(_mm256_add_epi32(redDiff, half), 16), bias));

        if (cbRow) {
            _mm_storeu_si128((__m128i *)(interleaved + i), y);
            _mm_storeu_si128((__m128i *)(cbRow + i), cb);
            _mm_storeu_si128((__m128i *)(crRow + i), cr);
            continue;
        }

        /* Back to three-channel interleaved: the inverse of the deinterleave at
         * the top of this file, and forty-eight bytes exactly. */
        uint16_t *out = interleaved + 3 * i;
        _mm_storeu_si128(
            (__m128i *)out,
            _mm_or_si128(
                _mm_or_si128(
                    _mm_shuffle_epi8(y, _mm_setr_epi8(S(0), Z, Z, S(1), Z, Z, S(2), Z)),
                    _mm_shuffle_epi8(cb, _mm_setr_epi8(Z, S(0), Z, Z, S(1), Z, Z, S(2)))),
                _mm_shuffle_epi8(cr, _mm_setr_epi8(Z, Z, S(0), Z, Z, S(1), Z, Z))));
        _mm_storeu_si128(
            (__m128i *)(out + 8),
            _mm_or_si128(
                _mm_or_si128(
                    _mm_shuffle_epi8(y, _mm_setr_epi8(Z, S(3), Z, Z, S(4), Z, Z, S(5))),
                    _mm_shuffle_epi8(cb, _mm_setr_epi8(Z, Z, S(3), Z, Z, S(4), Z, Z))),
                _mm_shuffle_epi8(cr, _mm_setr_epi8(S(2), Z, Z, S(3), Z, Z, S(4), Z))));
        _mm_storeu_si128(
            (__m128i *)(out + 16),
            _mm_or_si128(
                _mm_or_si128(
                    _mm_shuffle_epi8(y, _mm_setr_epi8(Z, Z, S(6), Z, Z, S(7), Z, Z)),
                    _mm_shuffle_epi8(cb, _mm_setr_epi8(S(5), Z, Z, S(6), Z, Z, S(7), Z))),
                _mm_shuffle_epi8(cr, _mm_setr_epi8(Z, S(5), Z, Z, S(6), Z, Z, S(7)))));
    }
}

#endif

/* The tail, and the whole thing on a processor without AVX2.
 *
 * A transcription of the portable Swift, kept here rather than called back into
 * it because the tail is at most seven pixels and a cross-language call to
 * convert them would cost more than converting them. */
static inline int32_t narrow(uint16_t sample, int32_t left, int32_t right) {
    /* The intermediate is truncated to sixteen bits before the right shift, and
     * to eight after, because that is what the engine's narrowing does — a
     * sample wider than the format claims is a malformed image, not a value to
     * clamp. */
    return (int32_t)((uint16_t)((uint16_t)(sample << left) >> right) & 0xFFu);
}

static inline uint8_t clamp(int32_t value) {
    if (value < 0) {
        return 0;
    }
    if (value > 255) {
        return 255;
    }
    return (uint8_t)value;
}

static void ycc_to_rgb_scalar(const uint16_t *interleaved, ptrdiff_t count,
                              int32_t left, int32_t right, uint8_t *rgb) {
    for (ptrdiff_t i = 0; i < count; ++i) {
        const uint16_t *p = interleaved + 3 * i;
        const int32_t y = (narrow(p[0], left, right) << 16) | 32768;
        const int32_t cb = narrow(p[1], left, right) - 128;
        const int32_t cr = narrow(p[2], left, right) - 128;

        uint8_t *out = rgb + 3 * i;
        out[0] = clamp((y + 91881 * cr) >> 16);
        out[1] = clamp((y - 22554 * cb - 46802 * cr) >> 16);
        out[2] = clamp((y + 116130 * cb) >> 16);
    }
}

static void rgb_to_ycc_scalar(const uint8_t *pixels, int32_t size, int32_t red,
                              int32_t green, int32_t blue, ptrdiff_t count,
                              uint16_t *interleaved) {
    for (ptrdiff_t i = 0; i < count; ++i) {
        const uint8_t *p = pixels + i * size;
        const int32_t r = p[red], g = p[green], b = p[blue];

        const int32_t y = 19595 * r + 38470 * g + 7471 * b + 32768;
        const int32_t cb = -11059 * r - 21709 * g + 32768 * b;
        const int32_t cr = 32768 * r - 27439 * g - 5329 * b;

        uint16_t *out = interleaved + 3 * i;
        out[0] = clamp(y >> 16);
        out[1] = clamp(((cb + 32768) >> 16) + 128);
        out[2] = clamp(((cr + 32768) >> 16) + 128);
    }
}

void jpeg_accel_rgb_to_ycc_avx2(const uint8_t *pixels, int32_t size, int32_t red,
                                int32_t green, int32_t blue, ptrdiff_t count,
                                uint16_t *interleaved) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    /* Only the two pixel sizes TurboJPEG defines. Anything else falls to the
     * scalar loop rather than being computed wrongly, which is what a kernel
     * that assumed a size would do. */
    if (size == 3 || size == 4) {
        const ptrdiff_t vectored = count & ~(ptrdiff_t)7;
        if (vectored > 0) {
            rgb_to_ycc_avx2(pixels, size, red, green, blue, vectored, interleaved,
                            0, 0);
        }
        rgb_to_ycc_scalar(pixels + (ptrdiff_t)size * vectored, size, red, green,
                          blue, count - vectored, interleaved + 3 * vectored);
        return;
    }
#endif
    rgb_to_ycc_scalar(pixels, size, red, green, blue, count, interleaved);
}

void jpeg_accel_rgb_to_ycc_planar_avx2(const uint8_t *pixels, int32_t size,
                                       int32_t red, int32_t green, int32_t blue,
                                       ptrdiff_t count, uint16_t *y,
                                       uint16_t *cb, uint16_t *cr) {
    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    if (size == 3 || size == 4) {
        done = count & ~(ptrdiff_t)7;
        if (done > 0) {
            rgb_to_ycc_avx2(pixels, size, red, green, blue, done, y, cb, cr);
        }
    }
#endif
    for (ptrdiff_t i = done; i < count; ++i) {
        uint16_t pixel[3];
        rgb_to_ycc_scalar(pixels + (ptrdiff_t)size * i, size, red, green, blue,
                          1, pixel);
        y[i] = pixel[0];
        cb[i] = pixel[1];
        cr[i] = pixel[2];
    }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
/* Eight boxes an iteration. The two rows are added lane for lane, and a
 * multiply-add by ones then sums each adjacent pair of lanes into 32 bits —
 * which is the horizontal half of the box. That instruction reads its lanes
 * as signed, so a row sum has to stay under 1 << 15: hence the bound on the
 * samples. */
TARGET_AVX2 static void box_pairs_avx2(const uint16_t *above,
                                       const uint16_t *below, ptrdiff_t count,
                                       uint16_t *out) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i two = _mm256_set1_epi32(2);
    for (ptrdiff_t i = 0; i < count; i += 8) {
        const __m256i rows = _mm256_add_epi16(
            _mm256_loadu_si256((const __m256i *)(above + 2 * i)),
            _mm256_loadu_si256((const __m256i *)(below + 2 * i)));
        const __m256i boxes = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rows, ones), two), 2);
        _mm_storeu_si128((__m128i *)(out + i),
                         _mm_packus_epi32(_mm256_castsi256_si128(boxes),
                                          _mm256_extracti128_si256(boxes, 1)));
    }
}
#endif

void jpeg_accel_box_pairs_avx2(const uint16_t *above, const uint16_t *below,
                               ptrdiff_t count, uint16_t *out) {
    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    done = count & ~(ptrdiff_t)7;
    if (done > 0) {
        box_pairs_avx2(above, below, done, out);
    }
#endif
    for (ptrdiff_t i = done; i < count; ++i) {
        const int32_t total = (int32_t)above[2 * i] + above[2 * i + 1] +
                              below[2 * i] + below[2 * i + 1];
        out[i] = (uint16_t)((total + 2) >> 2);
    }
}

void jpeg_accel_ycc_planar_to_rgb_avx2(const uint16_t *y, const uint16_t *cb,
                                       const uint16_t *cr, ptrdiff_t count,
                                       int32_t shift, uint8_t *rgb) {
    const int32_t left = shift < 0 ? -shift : 0;
    const int32_t right = shift > 0 ? shift : 0;

    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    done = count & ~(ptrdiff_t)7;
    if (done > 0) {
        ycc_planar_to_rgb_avx2(y, cb, cr, done, left, right, rgb);
    }
#endif
    /* The tail, through the scalar form: at most seven pixels where the
     * vector loop ran, so gathering them costs nothing that matters. */
    for (ptrdiff_t i = done; i < count; ++i) {
        const uint16_t pixel[3] = {y[i], cb[i], cr[i]};
        ycc_to_rgb_scalar(pixel, 1, left, right, rgb + 3 * i);
    }
}

void jpeg_accel_ycc_to_rgb_avx2(const uint16_t *interleaved, ptrdiff_t count,
                                int32_t shift, uint8_t *rgb) {
    const int32_t left = shift < 0 ? -shift : 0;
    const int32_t right = shift > 0 ? shift : 0;

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    const ptrdiff_t vectored = count & ~(ptrdiff_t)7;
    if (vectored > 0) {
        ycc_to_rgb_avx2(interleaved, vectored, left, right, rgb);
    }
    ycc_to_rgb_scalar(interleaved + 3 * vectored, count - vectored, left, right,
                      rgb + 3 * vectored);
#else
    ycc_to_rgb_scalar(interleaved, count, left, right, rgb);
#endif
}

/* Eight-bit Y, Cb and Cr, each in its own run, to packed RGB: sixteen pixels
 * an iteration, in 16-bit lanes.
 *
 * The conversion is defined with 16 fractional bits, and its coefficients do
 * not fit a signed word — 1.402 is 91881. What makes 16-bit lanes possible is
 * splitting each coefficient into a whole part, which is an add, and a
 * fraction that does fit:
 *
 *     R = Y + Cr     + ((26345 * Cr + 32768) >> 16)        1.402 = 1 + 0.402
 *     B = Y + 2 * Cb + ((-14942 * Cb + 32768) >> 16)       1.772 = 2 - 0.228
 *     G = Y - Cr     + ((-22554 * Cb + 18734 * Cr + 32768) >> 16)
 *                                                  -0.714 = -1 + 0.286
 *
 * These are the same integers as the definition's: the whole part times
 * 65536 passes through the shift untouched.
 *
 * The high-half multiply drops the low 16 bits without rounding, so the
 * rounded one-term products are formed as libjpeg-turbo forms them: multiply
 * twice the chroma, which leaves one bit below the point, then add one and
 * halve. A floor of a floor is the floor of the whole, so that is exactly
 * (c * k + 32768) >> 16. The two-term product for green goes through the
 * multiply-and-add, which keeps all 32 bits. */
static void ycc_rows_to_rgb_scalar(const uint8_t *y, const uint8_t *cb,
                                   const uint8_t *cr, ptrdiff_t count,
                                   uint8_t *rgb) {
    for (ptrdiff_t i = 0; i < count; ++i) {
        const int32_t luma = ((int32_t)y[i] << 16) + 32768;
        const int32_t u = (int32_t)cb[i] - 128;
        const int32_t v = (int32_t)cr[i] - 128;
        const int32_t r = (luma + 91881 * v) >> 16;
        const int32_t g = (luma - 22554 * u - 46802 * v) >> 16;
        const int32_t b = (luma + 116130 * u) >> 16;
        rgb[3 * i] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
        rgb[3 * i + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
        rgb[3 * i + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
    }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

/* Sixteen words, saturated to sixteen bytes in order. */
TARGET_AVX2 static inline __m128i narrow16(__m256i v) {
    return _mm256_castsi256_si128(
        _mm256_permute4x64_epi64(_mm256_packus_epi16(v, v), 0xD8));
}

TARGET_AVX2 static void ycc_rows_to_rgb_vector(const uint8_t *y,
                                               const uint8_t *cb,
                                               const uint8_t *cr,
                                               ptrdiff_t count, uint8_t *rgb) {
    const __m256i bias = _mm256_set1_epi16(128);
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i crToR = _mm256_set1_epi16(26345);
    const __m256i cbToB = _mm256_set1_epi16(-14942);
    const __m256i toG = _mm256_set1_epi32((int)(((uint32_t)18734 << 16)
                                                | (uint16_t)-22554));
    const __m256i half = _mm256_set1_epi32(32768);

    /* Where each byte of the 48 comes from: byte p is channel p % 3 of
     * pixel p / 3. */
    const __m128i r0 = _mm_setr_epi8(0, N, N, 1, N, N, 2, N, N, 3, N, N, 4, N, N, 5);
    const __m128i g0 = _mm_setr_epi8(N, 0, N, N, 1, N, N, 2, N, N, 3, N, N, 4, N, N);
    const __m128i b0 = _mm_setr_epi8(N, N, 0, N, N, 1, N, N, 2, N, N, 3, N, N, 4, N);
    const __m128i r1 = _mm_setr_epi8(N, N, 6, N, N, 7, N, N, 8, N, N, 9, N, N, 10, N);
    const __m128i g1 = _mm_setr_epi8(5, N, N, 6, N, N, 7, N, N, 8, N, N, 9, N, N, 10);
    const __m128i b1 = _mm_setr_epi8(N, 5, N, N, 6, N, N, 7, N, N, 8, N, N, 9, N, N);
    const __m128i r2 = _mm_setr_epi8(N, 11, N, N, 12, N, N, 13, N, N, 14, N, N, 15, N, N);
    const __m128i g2 = _mm_setr_epi8(N, N, 11, N, N, 12, N, N, 13, N, N, 14, N, N, 15, N);
    const __m128i b2 = _mm_setr_epi8(10, N, N, 11, N, N, 12, N, N, 13, N, N, 14, N, N, 15);

    for (ptrdiff_t i = 0; i < count; i += 16) {
        const __m256i luma = _mm256_cvtepu8_epi16(
            _mm_loadu_si128((const __m128i *)(y + i)));
        const __m256i u = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(cb + i))),
            bias);
        const __m256i v = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(cr + i))),
            bias);

        const __m256i red = _mm256_add_epi16(
            _mm256_add_epi16(luma, v),
            _mm256_srai_epi16(
                _mm256_add_epi16(
                    _mm256_mulhi_epi16(_mm256_slli_epi16(v, 1), crToR), one),
                1));
        const __m256i blue = _mm256_add_epi16(
            _mm256_add_epi16(luma, _mm256_slli_epi16(u, 1)),
            _mm256_srai_epi16(
                _mm256_add_epi16(
                    _mm256_mulhi_epi16(_mm256_slli_epi16(u, 1), cbToB), one),
                1));
        /* Cb and Cr side by side in each 32-bit lane, for the multiply-and-
         * add. The unpacks split each half of the register and the pack
         * joins it again in the order it had. */
        const __m256i low = _mm256_srai_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(u, v), toG), half),
            16);
        const __m256i high = _mm256_srai_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(u, v), toG), half),
            16);
        const __m256i green = _mm256_add_epi16(_mm256_sub_epi16(luma, v),
                                               _mm256_packs_epi32(low, high));

        const __m128i r = narrow16(red);
        const __m128i g = narrow16(green);
        const __m128i b = narrow16(blue);
        uint8_t *out = rgb + 3 * i;
        _mm_storeu_si128(
            (__m128i *)out,
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, r0),
                                      _mm_shuffle_epi8(g, g0)),
                         _mm_shuffle_epi8(b, b0)));
        _mm_storeu_si128(
            (__m128i *)(out + 16),
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, r1),
                                      _mm_shuffle_epi8(g, g1)),
                         _mm_shuffle_epi8(b, b1)));
        _mm_storeu_si128(
            (__m128i *)(out + 32),
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, r2),
                                      _mm_shuffle_epi8(g, g2)),
                         _mm_shuffle_epi8(b, b2)));
    }
}

#endif

void jpeg_accel_ycc_rows_to_rgb_avx2(const uint8_t *y, const uint8_t *cb,
                                     const uint8_t *cr, ptrdiff_t count,
                                     uint8_t *rgb) {
    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    done = count & ~(ptrdiff_t)15;
    if (done > 0) {
        ycc_rows_to_rgb_vector(y, cb, cr, done, rgb);
    }
#endif
    ycc_rows_to_rgb_scalar(y + done, cb + done, cr + done, count - done,
                           rgb + 3 * done);
}

/* Pixels to eight-bit Y, Cb and Cr, each in its own run: sixteen pixels an
 * iteration, the sums in 32-bit lanes formed by the multiply-and-add.
 *
 * The multiply-and-add takes signed words, and three of the nine
 * coefficients are not: green's weight in luma is 38470, and blue's in Cb
 * and red's in Cr are 32768. Green's is halved and added twice, once in a
 * pair with red and once with blue; the other two are a shift.
 *
 *     Y  = (19595 R + 19235 G) + (19235 G + 7471 B)            + half >> 16
 *     Cb = (-11059 R - 21709 G) + (B << 15)                    + half >> 16, + 128
 *     Cr = (-27439 G - 5329 B)  + (R << 15)                    + half >> 16, + 128
 *
 * No sum leaves 32 bits and none is rounded before the last shift, so these
 * are the definition's integers.
 *
 * A pixel of three or four bytes is taken apart with byte shuffles whose
 * masks are worked out from the layout on entry: sixteen pixels are three
 * or four registers of sixteen bytes, and each channel is gathered from
 * all of them. */
static void rgb_rows_to_ycc_scalar(const uint8_t *pixels, int32_t size,
                                   int32_t red, int32_t green, int32_t blue,
                                   ptrdiff_t count, uint8_t *y, uint8_t *cb,
                                   uint8_t *cr) {
    for (ptrdiff_t i = 0; i < count; ++i) {
        const int32_t r = pixels[i * size + red];
        const int32_t g = pixels[i * size + green];
        const int32_t b = pixels[i * size + blue];
        const int32_t luma = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
        const int32_t u =
            ((-11059 * r - 21709 * g + 32768 * b + 32768) >> 16) + 128;
        const int32_t v =
            ((32768 * r - 27439 * g - 5329 * b + 32768) >> 16) + 128;
        y[i] = (uint8_t)(luma < 0 ? 0 : luma > 255 ? 255 : luma);
        cb[i] = (uint8_t)(u < 0 ? 0 : u > 255 ? 255 : u);
        cr[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

/* For one channel of sixteen pixels of `size` bytes: which byte of which of
 * the `size` registers each comes from. */
static void gather_masks(int32_t size, int32_t offset, char masks[4][16]) {
    for (int k = 0; k < 4; k++) {
        for (int j = 0; j < 16; j++) {
            masks[k][j] = N;
        }
    }
    for (int j = 0; j < 16; j++) {
        const int at = offset + j * size;
        masks[at >> 4][j] = (char)(at & 15);
    }
}

TARGET_AVX2 static inline __m256i gather16(const __m128i *source, int32_t size,
                                           const __m128i *masks) {
    __m128i bytes = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(source[0], masks[0]),
                     _mm_shuffle_epi8(source[1], masks[1])),
        _mm_shuffle_epi8(source[2], masks[2]));
    if (size == 4) {
        bytes = _mm_or_si128(bytes, _mm_shuffle_epi8(source[3], masks[3]));
    }
    return _mm256_cvtepu8_epi16(bytes);
}

/* Two halves of 32-bit sums to sixteen bytes in order, with `bias` added to
 * the words between. */
TARGET_AVX2 static inline __m128i narrow32(__m256i low, __m256i high,
                                           __m256i bias) {
    const __m256i words = _mm256_add_epi16(
        _mm256_packs_epi32(_mm256_srai_epi32(low, 16),
                           _mm256_srai_epi32(high, 16)),
        bias);
    return _mm256_castsi256_si128(
        _mm256_permute4x64_epi64(_mm256_packus_epi16(words, words), 0xD8));
}

TARGET_AVX2 static void rgb_rows_to_ycc_vector(const uint8_t *pixels,
                                               int32_t size, int32_t red,
                                               int32_t green, int32_t blue,
                                               ptrdiff_t count, uint8_t *y,
                                               uint8_t *cb, uint8_t *cr) {
    char raw[4][16];
    __m128i redMasks[4], greenMasks[4], blueMasks[4];
    gather_masks(size, red, raw);
    for (int k = 0; k < 4; k++) {
        redMasks[k] = _mm_loadu_si128((const __m128i *)raw[k]);
    }
    gather_masks(size, green, raw);
    for (int k = 0; k < 4; k++) {
        greenMasks[k] = _mm_loadu_si128((const __m128i *)raw[k]);
    }
    gather_masks(size, blue, raw);
    for (int k = 0; k < 4; k++) {
        blueMasks[k] = _mm_loadu_si128((const __m128i *)raw[k]);
    }

#define PAIR(first, second) \
    _mm256_set1_epi32((int)(((uint32_t)(uint16_t)(second) << 16) \
                            | (uint16_t)(first)))
    const __m256i lumaRG = PAIR(19595, 19235);
    const __m256i lumaGB = PAIR(19235, 7471);
    const __m256i cbRG = PAIR(-11059, -21709);
    const __m256i crGB = PAIR(-27439, -5329);
#undef PAIR
    const __m256i half = _mm256_set1_epi32(32768);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i bias = _mm256_set1_epi16(128);

    for (ptrdiff_t i = 0; i < count; i += 16) {
        const uint8_t *p = pixels + i * size;
        __m128i source[4];
        source[0] = _mm_loadu_si128((const __m128i *)p);
        source[1] = _mm_loadu_si128((const __m128i *)(p + 16));
        source[2] = _mm_loadu_si128((const __m128i *)(p + 32));
        source[3] = size == 4 ? _mm_loadu_si128((const __m128i *)(p + 48))
                              : _mm_setzero_si128();
        const __m256i r = gather16(source, size, redMasks);
        const __m256i g = gather16(source, size, greenMasks);
        const __m256i b = gather16(source, size, blueMasks);

        /* Each unpack splits the two halves of the register the same way,
         * and the pack in `narrow32` joins them again in order. */
        const __m256i rgLow = _mm256_unpacklo_epi16(r, g);
        const __m256i rgHigh = _mm256_unpackhi_epi16(r, g);
        const __m256i gbLow = _mm256_unpacklo_epi16(g, b);
        const __m256i gbHigh = _mm256_unpackhi_epi16(g, b);
        const __m256i rLow = _mm256_unpacklo_epi16(r, zero);
        const __m256i rHigh = _mm256_unpackhi_epi16(r, zero);
        const __m256i bLow = _mm256_unpacklo_epi16(b, zero);
        const __m256i bHigh = _mm256_unpackhi_epi16(b, zero);

        const __m256i lumaLow = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rgLow, lumaRG),
                             _mm256_madd_epi16(gbLow, lumaGB)),
            half);
        const __m256i lumaHigh = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rgHigh, lumaRG),
                             _mm256_madd_epi16(gbHigh, lumaGB)),
            half);
        const __m256i cbLow = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rgLow, cbRG),
                             _mm256_slli_epi32(bLow, 15)),
            half);
        const __m256i cbHigh = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rgHigh, cbRG),
                             _mm256_slli_epi32(bHigh, 15)),
            half);
        const __m256i crLow = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(gbLow, crGB),
                             _mm256_slli_epi32(rLow, 15)),
            half);
        const __m256i crHigh = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(gbHigh, crGB),
                             _mm256_slli_epi32(rHigh, 15)),
            half);

        _mm_storeu_si128((__m128i *)(y + i), narrow32(lumaLow, lumaHigh, zero));
        _mm_storeu_si128((__m128i *)(cb + i), narrow32(cbLow, cbHigh, bias));
        _mm_storeu_si128((__m128i *)(cr + i), narrow32(crLow, crHigh, bias));
    }
}

/* Two rows of bytes averaged in two by two boxes, sixteen outputs an
 * iteration. The unsigned-by-signed multiply-and-add with a weight of one
 * sums each horizontal pair into a word. */
TARGET_AVX2 static void box_pairs_bytes_vector(const uint8_t *above,
                                               const uint8_t *below,
                                               ptrdiff_t count, uint8_t *out) {
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i two = _mm256_set1_epi16(2);
    for (ptrdiff_t i = 0; i < count; i += 16) {
        const __m256i a = _mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(above + 2 * i)), ones);
        const __m256i b = _mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(below + 2 * i)), ones);
        const __m256i mean = _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(a, b), two), 2);
        _mm_storeu_si128(
            (__m128i *)(out + i),
            _mm256_castsi256_si128(_mm256_permute4x64_epi64(
                _mm256_packus_epi16(mean, mean), 0xD8)));
    }
}

#endif

void jpeg_accel_rgb_rows_to_ycc_avx2(const uint8_t *pixels, int32_t size,
                                     int32_t red, int32_t green, int32_t blue,
                                     ptrdiff_t count, uint8_t *y, uint8_t *cb,
                                     uint8_t *cr) {
    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    if (size == 3 || size == 4) {
        done = count & ~(ptrdiff_t)15;
        if (done > 0) {
            rgb_rows_to_ycc_vector(pixels, size, red, green, blue, done, y, cb,
                                   cr);
        }
    }
#endif
    rgb_rows_to_ycc_scalar(pixels + done * size, size, red, green, blue,
                           count - done, y + done, cb + done, cr + done);
}

void jpeg_accel_box_pairs_bytes_avx2(const uint8_t *above, const uint8_t *below,
                                     ptrdiff_t count, uint8_t *out) {
    ptrdiff_t done = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    done = count & ~(ptrdiff_t)15;
    if (done > 0) {
        box_pairs_bytes_vector(above, below, done, out);
    }
#endif
    for (ptrdiff_t i = done; i < count; ++i) {
        out[i] = (uint8_t)((above[2 * i] + above[2 * i + 1] + below[2 * i]
                            + below[2 * i + 1] + 2) >> 2);
    }
}
