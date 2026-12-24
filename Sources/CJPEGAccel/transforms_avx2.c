#include "include/jpeg_accel.h"
#include <cpufeatures.h>

/* AVX2 transform kernels.
 *
 * Written with intrinsics and a function-level target attribute rather than as
 * a separate assembly file or a separately-flagged compilation unit. The
 * attribute is what makes runtime dispatch possible without either: the file
 * compiles for the baseline, these two functions compile for AVX2, and nothing
 * calls them unless cpuid says it may. Building the whole library for AVX2
 * instead would need per-target compiler flags, which in SwiftPM means
 * unsafeFlags, which would stop the package being usable as a dependency at
 * all.
 *
 * The algorithm is the same Loeffler-Ligtenberg-Moschytz factorization the
 * portable Swift kernels use, so the two can be read against each other. What
 * differs is the shape of the data: a vector holds one row of eight 32-bit
 * values, and the eight rows are eight vectors, so a pass that combines rows
 * is free and a pass that combines columns needs a transpose first.
 */

int jpeg_accel_avx2_available(void) {
    return (jpeg_cpu_features() & JPEG_CPU_AVX2) != 0;
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

#include <immintrin.h>

#define CONST_BITS 13
#define PASS_BITS 2
/* The factored form computes the transform eight times larger than T.81
 * defines it; the forward kernel sheds that at the end. See FDCTFast.swift. */
#define SCALE_BITS 3

#define FIX_0_298631336 2446
#define FIX_0_390180644 3196
#define FIX_0_541196100 4433
#define FIX_0_765366865 6270
#define FIX_0_899976223 7373
#define FIX_1_175875602 9633
#define FIX_1_501321110 12299
#define FIX_1_847759065 15137
#define FIX_1_961570560 16069
#define FIX_2_053119869 16819
#define FIX_2_562915447 20995
#define FIX_3_072711026 25172

#define TARGET_AVX2 __attribute__((target("avx2")))

/* Round to nearest, `bits` places down. */
TARGET_AVX2 static inline __m256i descale(__m256i x, int bits) {
    const __m256i rounding = _mm256_set1_epi32(1 << (bits - 1));
    return _mm256_srai_epi32(_mm256_add_epi32(x, rounding), bits);
}

TARGET_AVX2 static inline __m256i mul(__m256i x, int32_t k) {
    return _mm256_mullo_epi32(x, _mm256_set1_epi32(k));
}

/* Transpose eight vectors of eight 32-bit values.
 *
 * The separable transform needs one pass along each axis, and a vector holds
 * one axis. This is the cost of turning the other one into the cheap case.
 */
TARGET_AVX2 static inline void transpose8(__m256i *r) {
    __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    __m256i s0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i s1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i s2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i s3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i s4 = _mm256_unpacklo_epi64(t4, t6);
    __m256i s5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i s6 = _mm256_unpacklo_epi64(t5, t7);
    __m256i s7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256(s0, s4, 0x20);
    r[1] = _mm256_permute2x128_si256(s1, s5, 0x20);
    r[2] = _mm256_permute2x128_si256(s2, s6, 0x20);
    r[3] = _mm256_permute2x128_si256(s3, s7, 0x20);
    r[4] = _mm256_permute2x128_si256(s0, s4, 0x31);
    r[5] = _mm256_permute2x128_si256(s1, s5, 0x31);
    r[6] = _mm256_permute2x128_si256(s2, s6, 0x31);
    r[7] = _mm256_permute2x128_si256(s3, s7, 0x31);
}

/* One 8-point inverse transform across eight vectors.
 *
 * `d` is read as the eight frequencies and overwritten with the eight spatial
 * values, descaled by `drop`.
 */
TARGET_AVX2 static inline void idct_pass(__m256i *d, int drop) {
    /* Even part: the four even frequencies form a 4-point transform that
     * needs two multiplies. */
    __m256i e1 = mul(_mm256_add_epi32(d[2], d[6]), FIX_0_541196100);
    __m256i e2 = _mm256_sub_epi32(e1, mul(d[6], FIX_1_847759065));
    __m256i e3 = _mm256_add_epi32(e1, mul(d[2], FIX_0_765366865));
    __m256i e0 = _mm256_slli_epi32(_mm256_add_epi32(d[0], d[4]), CONST_BITS);
    __m256i ex = _mm256_slli_epi32(_mm256_sub_epi32(d[0], d[4]), CONST_BITS);

    __m256i t10 = _mm256_add_epi32(e0, e3);
    __m256i t13 = _mm256_sub_epi32(e0, e3);
    __m256i t11 = _mm256_add_epi32(ex, e2);
    __m256i t12 = _mm256_sub_epi32(ex, e2);

    /* Odd part: the inputs are combined pairwise first and the two rotations
     * they share are evaluated once. */
    __m256i z1 = _mm256_add_epi32(d[7], d[1]);
    __m256i z2 = _mm256_add_epi32(d[5], d[3]);
    __m256i z3 = _mm256_add_epi32(d[7], d[3]);
    __m256i z4 = _mm256_add_epi32(d[5], d[1]);
    __m256i z5 = mul(_mm256_add_epi32(z3, z4), FIX_1_175875602);

    __m256i o0 = mul(d[7], FIX_0_298631336);
    __m256i o1 = mul(d[5], FIX_2_053119869);
    __m256i o2 = mul(d[3], FIX_3_072711026);
    __m256i o3 = mul(d[1], FIX_1_501321110);

    z1 = mul(z1, -FIX_0_899976223);
    z2 = mul(z2, -FIX_2_562915447);
    z3 = _mm256_add_epi32(mul(z3, -FIX_1_961570560), z5);
    z4 = _mm256_add_epi32(mul(z4, -FIX_0_390180644), z5);

    o0 = _mm256_add_epi32(o0, _mm256_add_epi32(z1, z3));
    o1 = _mm256_add_epi32(o1, _mm256_add_epi32(z2, z4));
    o2 = _mm256_add_epi32(o2, _mm256_add_epi32(z2, z3));
    o3 = _mm256_add_epi32(o3, _mm256_add_epi32(z1, z4));

    __m256i r0 = descale(_mm256_add_epi32(t10, o3), drop);
    __m256i r7 = descale(_mm256_sub_epi32(t10, o3), drop);
    __m256i r1 = descale(_mm256_add_epi32(t11, o2), drop);
    __m256i r6 = descale(_mm256_sub_epi32(t11, o2), drop);
    __m256i r2 = descale(_mm256_add_epi32(t12, o1), drop);
    __m256i r5 = descale(_mm256_sub_epi32(t12, o1), drop);
    __m256i r3 = descale(_mm256_add_epi32(t13, o0), drop);
    __m256i r4 = descale(_mm256_sub_epi32(t13, o0), drop);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

TARGET_AVX2
/* The transform proper, once the coefficients are in registers.
 *
 * Shared by the two entry points below, which differ only in how they reach
 * this point: one loads dequantized coefficients, the other dequantizes on the
 * way in. Everything after the load is identical, so it is written once. */
TARGET_AVX2 static inline void idct8_body(__m256i *d, int32_t precision,
                                          uint16_t *samples) {
    /* A vector is one row of frequencies, so combining vectors is the column
     * pass. The row pass has to combine lanes, which is what the transpose is
     * for; the second transpose puts the result back in row order. */
    idct_pass(d, CONST_BITS - PASS_BITS);
    transpose8(d);
    idct_pass(d, CONST_BITS + PASS_BITS + 3);
    transpose8(d);

    /* T.81 A.3.1 level shift, then clamp into the sample range. Clamping is
     * not defensive: a lossily quantized block routinely reconstructs a few
     * counts outside it. */
    const __m256i shift = _mm256_set1_epi32(1 << (precision - 1));
    const __m256i floor = _mm256_setzero_si256();
    const __m256i ceiling = _mm256_set1_epi32((1 << precision) - 1);

    for (int i = 0; i < 8; i += 2) {
        __m256i a = _mm256_add_epi32(d[i], shift);
        __m256i b = _mm256_add_epi32(d[i + 1], shift);
        a = _mm256_min_epi32(_mm256_max_epi32(a, floor), ceiling);
        b = _mm256_min_epi32(_mm256_max_epi32(b, floor), ceiling);

        /* packus interleaves the two 128-bit halves; the permute undoes that
         * so the store lays down row i followed by row i + 1. */
        __m256i packed = _mm256_packus_epi32(a, b);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256((__m256i *)(samples + i * 8), packed);
    }
}

TARGET_AVX2
void jpeg_accel_idct8_avx2(const int32_t *JPEG_NONNULL coefficients,
                           int32_t precision, uint16_t *JPEG_NONNULL samples) {
    __m256i d[8];
    for (int i = 0; i < 8; i++) {
        d[i] = _mm256_loadu_si256((const __m256i *)(coefficients + i * 8));
    }
    idct8_body(d, precision, samples);
}

/* Dequantize and transform in one pass.
 *
 * The multiply is eight lanes at a time and the 64 intermediate coefficients
 * never reach memory. Splitting the two costs a scalar multiply per
 * coefficient — Swift does not vectorize that loop, which was checked by
 * disassembling it — plus a 256-byte store and reload of the block between
 * them.
 *
 * A level is at most 32767 in magnitude and a factor at most 65535, so the
 * product is at most 2147385345 and fits a signed 32-bit lane. That is the
 * same bound the scalar path already relies on. */
TARGET_AVX2
void jpeg_accel_dequantize_idct8_avx2(const int16_t *JPEG_NONNULL levels,
                                      const uint16_t *JPEG_NONNULL factors,
                                      int32_t precision,
                                      uint16_t *JPEG_NONNULL samples) {
    __m256i d[8];
    for (int i = 0; i < 8; i++) {
        const __m256i level = _mm256_cvtepi16_epi32(
            _mm_loadu_si128((const __m128i *)(levels + i * 8)));
        const __m256i factor = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(factors + i * 8)));
        d[i] = _mm256_mullo_epi32(level, factor);
    }
    idct8_body(d, precision, samples);
}

/* One 8-point forward transform across eight vectors. */
TARGET_AVX2 static inline void fdct_pass(__m256i *d, int evenDrop, int oddDrop,
                                         int evenShift) {
    /* The transform of a sequence splits into the transform of its symmetric
     * part, giving the even frequencies, and its antisymmetric part, giving
     * the odd. */
    __m256i s0 = _mm256_add_epi32(d[0], d[7]);
    __m256i a7 = _mm256_sub_epi32(d[0], d[7]);
    __m256i s1 = _mm256_add_epi32(d[1], d[6]);
    __m256i a6 = _mm256_sub_epi32(d[1], d[6]);
    __m256i s2 = _mm256_add_epi32(d[2], d[5]);
    __m256i a5 = _mm256_sub_epi32(d[2], d[5]);
    __m256i s3 = _mm256_add_epi32(d[3], d[4]);
    __m256i a4 = _mm256_sub_epi32(d[3], d[4]);

    __m256i t10 = _mm256_add_epi32(s0, s3);
    __m256i t13 = _mm256_sub_epi32(s0, s3);
    __m256i t11 = _mm256_add_epi32(s1, s2);
    __m256i t12 = _mm256_sub_epi32(s1, s2);

    __m256i r0, r4;
    if (evenShift > 0) {
        r0 = _mm256_slli_epi32(_mm256_add_epi32(t10, t11), evenShift);
        r4 = _mm256_slli_epi32(_mm256_sub_epi32(t10, t11), evenShift);
    } else {
        r0 = descale(_mm256_add_epi32(t10, t11), -evenShift);
        r4 = descale(_mm256_sub_epi32(t10, t11), -evenShift);
    }

    __m256i z1 = mul(_mm256_add_epi32(t12, t13), FIX_0_541196100);
    __m256i r2 = descale(_mm256_add_epi32(z1, mul(t13, FIX_0_765366865)), evenDrop);
    __m256i r6 = descale(_mm256_sub_epi32(z1, mul(t12, FIX_1_847759065)), evenDrop);

    __m256i y1 = _mm256_add_epi32(a4, a7);
    __m256i y2 = _mm256_add_epi32(a5, a6);
    __m256i y3 = _mm256_add_epi32(a4, a6);
    __m256i y4 = _mm256_add_epi32(a5, a7);
    __m256i y5 = mul(_mm256_add_epi32(y3, y4), FIX_1_175875602);

    __m256i o4 = mul(a4, FIX_0_298631336);
    __m256i o5 = mul(a5, FIX_2_053119869);
    __m256i o6 = mul(a6, FIX_3_072711026);
    __m256i o7 = mul(a7, FIX_1_501321110);

    y1 = mul(y1, -FIX_0_899976223);
    y2 = mul(y2, -FIX_2_562915447);
    y3 = _mm256_add_epi32(mul(y3, -FIX_1_961570560), y5);
    y4 = _mm256_add_epi32(mul(y4, -FIX_0_390180644), y5);

    __m256i r7 = descale(_mm256_add_epi32(o4, _mm256_add_epi32(y1, y3)), oddDrop);
    __m256i r5 = descale(_mm256_add_epi32(o5, _mm256_add_epi32(y2, y4)), oddDrop);
    __m256i r3 = descale(_mm256_add_epi32(o6, _mm256_add_epi32(y2, y3)), oddDrop);
    __m256i r1 = descale(_mm256_add_epi32(o7, _mm256_add_epi32(y1, y4)), oddDrop);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

TARGET_AVX2
void jpeg_accel_fdct8_avx2(const uint16_t *JPEG_NONNULL samples,
                           int32_t precision, int32_t *JPEG_NONNULL coefficients) {
    const __m256i level = _mm256_set1_epi32(1 << (precision - 1));

    __m256i d[8];
    for (int i = 0; i < 8; i++) {
        /* Widen eight samples to 32 bits and recenter them on zero. */
        __m128i raw = _mm_loadu_si128((const __m128i *)(samples + i * 8));
        d[i] = _mm256_sub_epi32(_mm256_cvtepu16_epi32(raw), level);
    }

    /* The portable kernel runs the row pass first, and the order matters for
     * the rounding, so this transposes up front to make rows the cheap axis
     * rather than reordering the passes. */
    transpose8(d);
    fdct_pass(d, CONST_BITS - PASS_BITS, CONST_BITS - PASS_BITS, PASS_BITS);
    transpose8(d);
    fdct_pass(d, CONST_BITS + PASS_BITS + SCALE_BITS,
              CONST_BITS + PASS_BITS + SCALE_BITS, -(PASS_BITS + SCALE_BITS));

    for (int i = 0; i < 8; i++) {
        _mm256_storeu_si256((__m256i *)(coefficients + i * 8), d[i]);
    }
}

TARGET_AVX2
void jpeg_accel_fdct8_quantize_avx2(const uint16_t *JPEG_NONNULL samples,
                                    intptr_t stride, int32_t precision,
                                    const uint32_t *JPEG_NONNULL multipliers,
                                    const uint32_t *JPEG_NONNULL addends,
                                    int16_t *JPEG_NONNULL levels) {
    const __m256i level = _mm256_set1_epi32(1 << (precision - 1));

    __m256i d[8];
    for (int i = 0; i < 8; i++) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(samples + i * stride));
        d[i] = _mm256_sub_epi32(_mm256_cvtepu16_epi32(raw), level);
    }

    /* The transform exactly as `jpeg_accel_fdct8_avx2` runs it. */
    transpose8(d);
    fdct_pass(d, CONST_BITS - PASS_BITS, CONST_BITS - PASS_BITS, PASS_BITS);
    transpose8(d);
    fdct_pass(d, CONST_BITS + PASS_BITS + SCALE_BITS,
              CONST_BITS + PASS_BITS + SCALE_BITS, -(PASS_BITS + SCALE_BITS));

    for (int i = 0; i < 8; i++) {
        const __m256i multiplier =
            _mm256_loadu_si256((const __m256i *)(multipliers + i * 8));
        const __m256i addend =
            _mm256_loadu_si256((const __m256i *)(addends + i * 8));

        /* `(|c| + addend) * multiplier >> 32`, eight at a time. AVX2 multiplies
         * 32 by 32 to 64 only on the even lanes, so the odd lanes are shifted
         * down, multiplied the same way, and their high halves — which already
         * sit in the odd positions — are blended back in. */
        const __m256i numerator =
            _mm256_add_epi32(_mm256_abs_epi32(d[i]), addend);
        const __m256i even =
            _mm256_srli_epi64(_mm256_mul_epu32(numerator, multiplier), 32);
        const __m256i odd =
            _mm256_mul_epu32(_mm256_srli_epi64(numerator, 32),
                             _mm256_srli_epi64(multiplier, 32));
        const __m256i magnitude = _mm256_blend_epi32(even, odd, 0xAA);

        /* The coefficient's sign back on. A zero coefficient quantizes to a
         * zero magnitude, so that `sign` zeroes its lane changes nothing. */
        const __m256i signed32 = _mm256_sign_epi32(magnitude, d[i]);

        /* Narrow to 16 bits. The pack works within each 128-bit half, so the
         * two halves' results are gathered into the low one afterward. A level
         * always fits: it is no larger than the coefficient it came from. */
        const __m256i packed = _mm256_permute4x64_epi64(
            _mm256_packs_epi32(signed32, signed32), 0x08);
        _mm_storeu_si128((__m128i *)(levels + i * 8),
                         _mm256_castsi256_si128(packed));
    }
}

TARGET_AVX2
uint64_t jpeg_accel_nonzero_mask_avx2(const int16_t *JPEG_NONNULL block) {
    const __m256i zero = _mm256_setzero_si256();

    /* Sixteen coefficients to a register, each lane all ones where its
     * coefficient is zero. */
    const __m256i a = _mm256_cmpeq_epi16(
        _mm256_loadu_si256((const __m256i *)(block)), zero);
    const __m256i b = _mm256_cmpeq_epi16(
        _mm256_loadu_si256((const __m256i *)(block + 16)), zero);
    const __m256i c = _mm256_cmpeq_epi16(
        _mm256_loadu_si256((const __m256i *)(block + 32)), zero);
    const __m256i d = _mm256_cmpeq_epi16(
        _mm256_loadu_si256((const __m256i *)(block + 48)), zero);

    /* Narrow each lane to a byte so one movemask reads 32 of them. The pack
     * interleaves its two operands by 128-bit half, so the quarters are put
     * back in order before the mask is taken. */
    const __m256i low = _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8);
    const __m256i high = _mm256_permute4x64_epi64(_mm256_packs_epi16(c, d), 0xD8);

    const uint64_t zeros =
        (uint64_t)(uint32_t)_mm256_movemask_epi8(low) |
        (uint64_t)(uint32_t)_mm256_movemask_epi8(high) << 32;
    return ~zeros;
}

/* The same transform to eight rows of bytes, written where they belong.
 *
 * An eight-bit image stores its samples as bytes, and the caller that wants
 * them that way was getting sixteen-bit ones in a scratch block and copying
 * them out a row at a time. The arithmetic is unchanged: the two packs
 * saturate, first to a signed word and then to an unsigned byte, and a value
 * saturated twice in that order is the value clamped to 0...255, which is
 * what the sixteen-bit form does with a min and a max.
 *
 * Two rows are packed together. Within each half of the register the first
 * pack leaves four samples of one row beside four of the next, so the bytes
 * come out as the halves of two rows, and one unpack puts the halves of each
 * row side by side. */
TARGET_AVX2
void jpeg_accel_dequantize_idct8_bytes_avx2(const int16_t *JPEG_NONNULL levels,
                                            const uint16_t *JPEG_NONNULL factors,
                                            uint8_t *JPEG_NONNULL rows,
                                            ptrdiff_t stride) {
    __m256i d[8];
    for (int i = 0; i < 8; i++) {
        const __m256i level = _mm256_cvtepi16_epi32(
            _mm_loadu_si128((const __m128i *)(levels + i * 8)));
        const __m256i factor = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(factors + i * 8)));
        d[i] = _mm256_mullo_epi32(level, factor);
    }
    idct_pass(d, CONST_BITS - PASS_BITS);
    transpose8(d);
    idct_pass(d, CONST_BITS + PASS_BITS + 3);
    transpose8(d);

    const __m256i shift = _mm256_set1_epi32(128);
    for (int i = 0; i < 8; i += 2) {
        const __m256i a = _mm256_add_epi32(d[i], shift);
        const __m256i b = _mm256_add_epi32(d[i + 1], shift);
        const __m256i words = _mm256_packs_epi32(a, b);
        const __m256i bytes = _mm256_packus_epi16(words, words);
        const __m128i both = _mm_unpacklo_epi32(
            _mm256_castsi256_si128(bytes), _mm256_extracti128_si256(bytes, 1));
        _mm_storel_epi64((__m128i *)(rows + i * stride), both);
        _mm_storel_epi64((__m128i *)(rows + (i + 1) * stride),
                         _mm_srli_si128(both, 8));
    }
}

/* The forward transform in sixteen-bit lanes, two rows to a register.
 *
 * Eight-bit samples keep the whole transform within a word. A sample less
 * its level is at most 128; the first pass gives at most eight of them
 * scaled by four, which is 4096; and the second pass adds and subtracts no
 * more than eight of those before anything is multiplied. So a row of the
 * block is eight words, half a register, and a register holds two rows.
 * That halves what the transposes cost against eight registers of 32-bit
 * lanes, and they were the larger part of this kernel.
 *
 * The products do need 32 bits. The multiply-and-add that takes a pair of
 * words by a pair of constants forms `a * j + b * k` in one step, and
 * every output of the pass is such a sum once its terms are gathered:
 *
 *     z1 + t13 * c     with z1 = (t12 + t13) * k    is  t13 * (k + c) + t12 * k
 *
 * and likewise through the odd half. No product is rounded before its sum
 * is, so these are the integers `fdct_pass` gives, by a different order of
 * exact additions.
 *
 * `WORDS` is that pair of constants as one 32-bit lane, and `halves` a
 * register with one pair in its low half and another in its high, since
 * the two rows a register holds want different ones. */
#define WORDS(j, k) ((int)(((uint32_t)(uint16_t)(k) << 16) | (uint16_t)(j)))

TARGET_AVX2 static inline __m256i halves(int lowJ, int lowK,
                                         int highJ, int highK) {
    return _mm256_setr_epi32(WORDS(lowJ, lowK), WORDS(lowJ, lowK),
                             WORDS(lowJ, lowK), WORDS(lowJ, lowK),
                             WORDS(highJ, highK), WORDS(highJ, highK),
                             WORDS(highJ, highK), WORDS(highJ, highK));
}

/* The low and high four sums of each row, descaled and packed back to
 * words. The pack works within each half, which is within each row. */
TARGET_AVX2 static inline __m256i narrow(__m256i low, __m256i high, int drop) {
    return _mm256_packs_epi32(descale(low, drop), descale(high, drop));
}

/* Transpose eight rows of eight words, held two to a register.
 *
 * In: rows (0|4), (1|5), (2|6), (3|7). The unpacks work within each half,
 * so with a row and the row four below it side by side, two rounds of them
 * leave each register holding a quarter of two columns in each half, and
 * one permute of its four quarters finishes both columns.
 *
 * Out: columns (0|1), (3|2), (7|6), (4|5), which is the order the pass
 * wants them in, and costs nothing here but the choice of permute. */
TARGET_AVX2 static inline void transpose_paired(__m256i *d) {
    const __m256i t0 = _mm256_unpacklo_epi16(d[0], d[1]);
    const __m256i t1 = _mm256_unpackhi_epi16(d[0], d[1]);
    const __m256i t2 = _mm256_unpacklo_epi16(d[2], d[3]);
    const __m256i t3 = _mm256_unpackhi_epi16(d[2], d[3]);
    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    d[0] = _mm256_permute4x64_epi64(u0, 0xD8);
    d[1] = _mm256_permute4x64_epi64(u1, 0x8D);
    d[2] = _mm256_permute4x64_epi64(u3, 0x8D);
    d[3] = _mm256_permute4x64_epi64(u2, 0xD8);
}

/* One 8-point forward transform across eight vectors of eight words.
 *
 * In: vectors (0|1), (3|2), (7|6), (4|5). Paired so, the first butterflies
 * are whole-register additions: the first and third give `s0`, `s1` and
 * `a7`, `a6`, the second and fourth `s3`, `s2` and `a4`, `a5`, and those
 * in turn give `t10`, `t11` and `t13`, `t12`. From there each output needs
 * two values that share a register, so one copy with its halves exchanged
 * is made of each, and interleaving a register with its exchanged copy
 * gives `(a, b)` pairs in one half and `(b, a)` pairs in the other, which
 * the constants are written to match.
 *
 * Out: vectors (0|4), (1|5), (2|6), (7|3). */
TARGET_AVX2 static inline void fdct_pass_paired(__m256i *d, int drop,
                                                int evenShift) {
    const __m256i s01 = _mm256_add_epi16(d[0], d[2]);
    const __m256i a76 = _mm256_sub_epi16(d[0], d[2]);
    const __m256i s32 = _mm256_add_epi16(d[1], d[3]);
    const __m256i a45 = _mm256_sub_epi16(d[1], d[3]);
    const __m256i t1011 = _mm256_add_epi16(s01, s32);
    const __m256i t1312 = _mm256_sub_epi16(s01, s32);

    /* `t11 + t10` beside `t10 - t11`: the exchanged copy, plus the
     * original with its high half negated. */
    const __m256i flip = _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1,
                                           -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i both = _mm256_add_epi16(
        _mm256_permute4x64_epi64(t1011, 0x4E), _mm256_sign_epi16(t1011, flip));
    __m256i r04;
    if (evenShift > 0) {
        r04 = _mm256_slli_epi16(both, evenShift);
    } else {
        r04 = _mm256_srai_epi16(
            _mm256_add_epi16(
                both, _mm256_set1_epi16((short)(1 << (-evenShift - 1)))),
            -evenShift);
    }

    const __m256i t1213 = _mm256_permute4x64_epi64(t1312, 0x4E);
    const __m256i even = halves(
        FIX_0_541196100 + FIX_0_765366865, FIX_0_541196100,
        FIX_0_541196100 - FIX_1_847759065, FIX_0_541196100);
    const __m256i r26 = narrow(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(t1312, t1213), even),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(t1312, t1213), even), drop);

    /* `a4 + a6` beside `a5 + a7`, and the two terms they give, each of
     * which goes to two outputs: one that sits in a low half and one in a
     * high. So each term is formed in both halves at once. */
    const __m256i sums =
        _mm256_add_epi16(a45, _mm256_permute4x64_epi64(a76, 0x4E));
    const __m256i exchanged = _mm256_permute4x64_epi64(sums, 0x4E);
    const __m256i sumsLow = _mm256_unpacklo_epi16(sums, exchanged);
    const __m256i sumsHigh = _mm256_unpackhi_epi16(sums, exchanged);
    const __m256i k3 = halves(
        FIX_1_175875602 - FIX_1_961570560, FIX_1_175875602,
        FIX_1_175875602, FIX_1_175875602 - FIX_1_961570560);
    const __m256i k4 = halves(
        FIX_1_175875602, FIX_1_175875602 - FIX_0_390180644,
        FIX_1_175875602 - FIX_0_390180644, FIX_1_175875602);
    const __m256i y3Low = _mm256_madd_epi16(sumsLow, k3);
    const __m256i y3High = _mm256_madd_epi16(sumsHigh, k3);
    const __m256i y4Low = _mm256_madd_epi16(sumsLow, k4);
    const __m256i y4High = _mm256_madd_epi16(sumsHigh, k4);

    /* `(a4, a7)` pairs in the low half and `(a5, a6)` in the high, as the
     * registers already lie. */
    const __m256i oddLow = _mm256_unpacklo_epi16(a45, a76);
    const __m256i oddHigh = _mm256_unpackhi_epi16(a45, a76);
    const __m256i k73 = halves(
        FIX_0_298631336 - FIX_0_899976223, -FIX_0_899976223,
        -FIX_2_562915447, FIX_3_072711026 - FIX_2_562915447);
    const __m256i k15 = halves(
        -FIX_0_899976223, FIX_1_501321110 - FIX_0_899976223,
        FIX_2_053119869 - FIX_2_562915447, -FIX_2_562915447);
    const __m256i r73 = narrow(
        _mm256_add_epi32(_mm256_madd_epi16(oddLow, k73), y3Low),
        _mm256_add_epi32(_mm256_madd_epi16(oddHigh, k73), y3High), drop);
    const __m256i r15 = narrow(
        _mm256_add_epi32(_mm256_madd_epi16(oddLow, k15), y4Low),
        _mm256_add_epi32(_mm256_madd_epi16(oddHigh, k15), y4High), drop);

    d[0] = r04; d[1] = r15; d[2] = r26; d[3] = r73;
}

/* The fused forward transform and quantizer, from eight rows of bytes.
 *
 * The rows are loaded a row and the row four below it to a register,
 * transposed, transformed, transposed and transformed again, by the two
 * functions above. The first pass leaves its last register with its halves
 * the wrong way round for the transpose, and one permute rights it; after
 * the second pass the same four registers are regrouped as rows (0|1),
 * (2|3), (4|5), (6|7), which is the order the quantizer's tables are in.
 *
 * The quantizer is two multiplications that each keep a high half. With
 * `n` the magnitude plus its addend, the table gives a multiplier and a
 * scale for which
 *
 *     ((n * multiplier >> 13) * scale) >> 15
 *
 * is `n` divided by the factor. `n` is under 4096, so sixteen times it
 * still fits a word, and the high half of that by the multiplier is the
 * product less twelve bits; the high half of that by the scale drops one
 * more with the scale's fifteen.
 *
 * The levels are then put in zigzag order, which is the order they are
 * coded in, and the ones that are not zero are marked in the mask handed
 * back. A coder that had them in rows would look each one's place up; here
 * the rows of output are gathered from the rows that feed them by byte
 * shuffles, whose masks are the zigzag written out. Two rows of output are
 * gathered at once, the first with the last and so inward, because the
 * zigzag is the same read from either end: where one draws on three rows
 * the other draws on three, and each shuffle serves both. `ROWS` puts the
 * two source rows a shuffle wants into one register. */
#define N ((char)0x80)
#define ROWS(n, a, b) _mm256_permute2x128_si256( \
    (n)[(a) >> 1], (n)[(b) >> 1], ((a) & 1) | ((((b) & 1) | 2) << 4))

TARGET_AVX2
uint64_t jpeg_accel_fdct8_quantize_bytes_avx2(const uint8_t *JPEG_NONNULL samples,
                                              ptrdiff_t stride,
                                              const uint16_t *JPEG_NONNULL reciprocals,
                                              int16_t *JPEG_NONNULL levels) {
    const __m256i level = _mm256_set1_epi16(128);
    __m256i d[4];
    for (int i = 0; i < 4; i++) {
        const __m128i both = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i *)(samples + i * stride)),
            _mm_loadl_epi64((const __m128i *)(samples + (i + 4) * stride)));
        d[i] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(both), level);
    }

    transpose_paired(d);
    fdct_pass_paired(d, CONST_BITS - PASS_BITS, PASS_BITS);
    d[3] = _mm256_permute4x64_epi64(d[3], 0x4E);
    transpose_paired(d);
    fdct_pass_paired(d, CONST_BITS + PASS_BITS + SCALE_BITS,
                     -(PASS_BITS + SCALE_BITS));

    __m256i n[4];
    n[0] = _mm256_permute2x128_si256(d[0], d[1], 0x20);
    n[1] = _mm256_permute2x128_si256(d[2], d[3], 0x30);
    n[2] = _mm256_permute2x128_si256(d[0], d[1], 0x31);
    n[3] = _mm256_permute2x128_si256(d[2], d[3], 0x21);

    for (int i = 0; i < 4; i++) {
        const __m256i value = n[i];
        const __m256i multiplier =
            _mm256_loadu_si256((const __m256i *)(reciprocals + i * 16));
        const __m256i scale =
            _mm256_loadu_si256((const __m256i *)(reciprocals + 64 + i * 16));
        const __m256i addend =
            _mm256_loadu_si256((const __m256i *)(reciprocals + 128 + i * 16));

        const __m256i m = _mm256_add_epi16(_mm256_abs_epi16(value), addend);
        const __m256i magnitude = _mm256_mulhi_epu16(
            _mm256_mulhi_epu16(_mm256_slli_epi16(m, 4), multiplier), scale);
        n[i] = _mm256_sign_epi16(magnitude, value);
    }

    const __m256i z07 = _mm256_or_si256(
        _mm256_or_si256(
        _mm256_shuffle_epi8(
            ROWS(n, 0, 5),
            _mm256_setr_epi8(0, 1, 2, 3, N, N, N, N, N, N, 4, 5, 6, 7, N, N,
                             N, N, N, N, N, N, N, N, 14, 15, N, N, N, N, N, N)),
        _mm256_shuffle_epi8(
            ROWS(n, 1, 6),
            _mm256_setr_epi8(N, N, N, N, 0, 1, N, N, 2, 3, N, N, N, N, 4, 5,
                             10, 11, N, N, N, N, 12, 13, N, N, 14, 15, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 2, 7),
            _mm256_setr_epi8(N, N, N, N, N, N, 0, 1, N, N, N, N, N, N, N, N,
                             N, N, 8, 9, 10, 11, N, N, N, N, N, N, 12, 13, 14, 15)));
    const __m256i z16 = _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_shuffle_epi8(
            ROWS(n, 0, 4),
            _mm256_setr_epi8(N, N, N, N, N, N, N, N, N, N, N, N, 8, 9, 10, 11,
                             N, N, N, N, N, N, N, N, 12, 13, N, N, 14, 15, N, N)),
        _mm256_shuffle_epi8(
            ROWS(n, 1, 6),
            _mm256_setr_epi8(N, N, N, N, N, N, N, N, N, N, 6, 7, N, N, N, N,
                             N, N, N, N, 8, 9, N, N, N, N, N, N, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 2, 3),
            _mm256_setr_epi8(2, 3, N, N, N, N, N, N, 4, 5, N, N, N, N, N, N,
                             N, N, N, N, N, N, N, N, N, N, 14, 15, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 3, 7),
            _mm256_setr_epi8(N, N, 0, 1, N, N, 2, 3, N, N, N, N, N, N, N, N,
                             4, 5, 6, 7, N, N, N, N, N, N, N, N, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 4, 5),
            _mm256_setr_epi8(N, N, N, N, 0, 1, N, N, N, N, N, N, N, N, N, N,
                             N, N, N, N, N, N, 10, 11, N, N, N, N, N, N, 12, 13)));
    const __m256i z25 = _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_shuffle_epi8(
            ROWS(n, 1, 1),
            _mm256_setr_epi8(8, 9, N, N, N, N, N, N, N, N, N, N, N, N, N, N,
                             N, N, N, N, 14, 15, N, N, N, N, N, N, N, N, N, N)),
        _mm256_shuffle_epi8(
            ROWS(n, 2, 3),
            _mm256_setr_epi8(N, N, 6, 7, N, N, N, N, N, N, N, N, N, N, N, N,
                             10, 11, N, N, N, N, N, N, 12, 13, N, N, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 3, 2),
            _mm256_setr_epi8(N, N, N, N, 4, 5, N, N, N, N, N, N, N, N, N, N,
                             N, N, 12, 13, N, N, 14, 15, N, N, N, N, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 4, 5),
            _mm256_setr_epi8(N, N, N, N, N, N, 2, 3, N, N, N, N, N, N, 4, 5,
                             N, N, N, N, N, N, N, N, N, N, N, N, 8, 9, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 5, 4),
            _mm256_setr_epi8(N, N, N, N, N, N, N, N, 0, 1, N, N, 2, 3, N, N,
                             N, N, N, N, N, N, N, N, N, N, 10, 11, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 6, 6),
            _mm256_setr_epi8(N, N, N, N, N, N, N, N, N, N, 0, 1, N, N, N, N,
                             N, N, N, N, N, N, N, N, N, N, N, N, N, N, 6, 7)));
    const __m256i z34 = _mm256_or_si256(
        _mm256_or_si256(
        _mm256_or_si256(
        _mm256_shuffle_epi8(
            ROWS(n, 0, 4),
            _mm256_setr_epi8(N, N, N, N, N, N, 12, 13, 14, 15, N, N, N, N, N, N,
                             6, 7, N, N, N, N, N, N, N, N, N, N, N, N, 8, 9)),
        _mm256_shuffle_epi8(
            ROWS(n, 1, 5),
            _mm256_setr_epi8(N, N, N, N, 10, 11, N, N, N, N, 12, 13, N, N, N, N,
                             N, N, 4, 5, N, N, N, N, N, N, N, N, 6, 7, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 2, 6),
            _mm256_setr_epi8(N, N, 8, 9, N, N, N, N, N, N, N, N, 10, 11, N, N,
                             N, N, N, N, 2, 3, N, N, N, N, 4, 5, N, N, N, N))),
        _mm256_shuffle_epi8(
            ROWS(n, 3, 7),
            _mm256_setr_epi8(6, 7, N, N, N, N, N, N, N, N, N, N, N, N, 8, 9,
                             N, N, N, N, N, N, 0, 1, 2, 3, N, N, N, N, N, N)));

    _mm_storeu_si128((__m128i *)(levels + 0), _mm256_castsi256_si128(z07));
    _mm_storeu_si128((__m128i *)(levels + 8), _mm256_castsi256_si128(z16));
    _mm_storeu_si128((__m128i *)(levels + 16), _mm256_castsi256_si128(z25));
    _mm_storeu_si128((__m128i *)(levels + 24), _mm256_castsi256_si128(z34));
    _mm_storeu_si128((__m128i *)(levels + 32), _mm256_extracti128_si256(z34, 1));
    _mm_storeu_si128((__m128i *)(levels + 40), _mm256_extracti128_si256(z25, 1));
    _mm_storeu_si128((__m128i *)(levels + 48), _mm256_extracti128_si256(z16, 1));
    _mm_storeu_si128((__m128i *)(levels + 56), _mm256_extracti128_si256(z07, 1));

    /* A byte to a level, set where it is zero. The packs work within each
     * half, so one mask has rows 0 and 1 below rows 7 and 6, and the other
     * rows 2 and 3 below rows 5 and 4; the upper sixteen bits of each are
     * two rows in the wrong order, which exchanging the two bytes rights. */
    const __m256i zero = _mm256_setzero_si256();
    const uint32_t outer = (uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(
        _mm256_cmpeq_epi16(z07, zero), _mm256_cmpeq_epi16(z16, zero)));
    const uint32_t inner = (uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(
        _mm256_cmpeq_epi16(z25, zero), _mm256_cmpeq_epi16(z34, zero)));
    const uint64_t zeros = (uint64_t)(outer & 0xFFFF)
        | (uint64_t)(inner & 0xFFFF) << 16
        | (uint64_t)__builtin_bswap16((uint16_t)(inner >> 16)) << 32
        | (uint64_t)__builtin_bswap16((uint16_t)(outer >> 16)) << 48;
    return ~zeros;
}

#undef ROWS
#undef WORDS
#undef N

#else

uint64_t jpeg_accel_nonzero_mask_avx2(const int16_t *JPEG_NONNULL block) {
    (void)block;
    return 0;
}

void jpeg_accel_fdct8_quantize_avx2(const uint16_t *JPEG_NONNULL samples,
                                    intptr_t stride, int32_t precision,
                                    const uint32_t *JPEG_NONNULL multipliers,
                                    const uint32_t *JPEG_NONNULL addends,
                                    int16_t *JPEG_NONNULL levels) {
    (void)samples; (void)stride; (void)precision;
    (void)multipliers; (void)addends; (void)levels;
}

void jpeg_accel_idct8_avx2(const int32_t *JPEG_NONNULL coefficients,
                           int32_t precision, uint16_t *JPEG_NONNULL samples) {
    (void)coefficients; (void)precision; (void)samples;
}

void jpeg_accel_dequantize_idct8_avx2(const int16_t *JPEG_NONNULL levels,
                                      const uint16_t *JPEG_NONNULL factors,
                                      int32_t precision,
                                      uint16_t *JPEG_NONNULL samples) {
    (void)levels; (void)factors; (void)precision; (void)samples;
}

void jpeg_accel_fdct8_avx2(const uint16_t *JPEG_NONNULL samples,
                           int32_t precision, int32_t *JPEG_NONNULL coefficients) {
    (void)samples; (void)precision; (void)coefficients;
}

void jpeg_accel_dequantize_idct8_bytes_avx2(const int16_t *JPEG_NONNULL levels,
                                            const uint16_t *JPEG_NONNULL factors,
                                            uint8_t *JPEG_NONNULL rows,
                                            ptrdiff_t stride) {
    (void)levels; (void)factors; (void)rows; (void)stride;
}

uint64_t jpeg_accel_fdct8_quantize_bytes_avx2(const uint8_t *JPEG_NONNULL samples,
                                              ptrdiff_t stride,
                                              const uint16_t *JPEG_NONNULL reciprocals,
                                              int16_t *JPEG_NONNULL levels) {
    (void)samples; (void)stride; (void)reciprocals; (void)levels;
    return 0;
}

#endif
