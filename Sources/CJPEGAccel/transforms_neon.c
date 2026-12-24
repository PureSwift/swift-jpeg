#include "include/jpeg_accel.h"
#include <cpufeatures.h>

/* NEON transform kernels.
 *
 * The same Loeffler-Ligtenberg-Moschytz factorization as the AVX2 and portable
 * kernels. Kept as a separate implementation rather than shared with the AVX2
 * one through macros: the two differ in register width, in how a transpose is
 * expressed, and in which operations exist at all, and a version abstracted
 * over those differences would be harder to check against the algorithm than
 * either of them is now.
 *
 * The width is the main difference. A NEON register holds four 32-bit lanes
 * where an AVX2 register holds eight, so a row of the block is a pair of
 * registers rather than one. That pair is what `v8` is, and the helpers below
 * exist so the transform itself reads the same as the AVX2 version.
 *
 * There is no runtime detection to do. NEON is mandatory on AArch64, so if
 * this compiles for the target it can run.
 */

int jpeg_accel_neon_available(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return (jpeg_cpu_features() & JPEG_CPU_NEON) != 0;
#else
    return 0;
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

#define CONST_BITS 13
#define PASS_BITS 2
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

/* Eight 32-bit lanes across two registers. */
typedef struct {
    int32x4_t lo;
    int32x4_t hi;
} v8;

static inline v8 v_add(v8 a, v8 b) {
    v8 r = { vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi) };
    return r;
}

static inline v8 v_sub(v8 a, v8 b) {
    v8 r = { vsubq_s32(a.lo, b.lo), vsubq_s32(a.hi, b.hi) };
    return r;
}

static inline v8 v_mul(v8 a, int32_t k) {
    const int32x4_t v = vdupq_n_s32(k);
    v8 r = { vmulq_s32(a.lo, v), vmulq_s32(a.hi, v) };
    return r;
}

static inline v8 v_shl(v8 a, int n) {
    const int32x4_t v = vdupq_n_s32(n);
    v8 r = { vshlq_s32(a.lo, v), vshlq_s32(a.hi, v) };
    return r;
}

/* Round to nearest, `bits` places down.
 *
 * A negative shift count is how NEON spells a right shift when the amount is
 * not a compile-time constant, which it is not here — the two passes descale
 * by different amounts through the same code.
 */
static inline v8 v_descale(v8 a, int bits) {
    const int32x4_t rounding = vdupq_n_s32(1 << (bits - 1));
    const int32x4_t shift = vdupq_n_s32(-bits);
    v8 r = {
        vshlq_s32(vaddq_s32(a.lo, rounding), shift),
        vshlq_s32(vaddq_s32(a.hi, rounding), shift),
    };
    return r;
}

/* Transpose four rows of four 32-bit values. */
static inline void transpose4(int32x4_t *a, int32x4_t *b,
                              int32x4_t *c, int32x4_t *d) {
    int32x4x2_t t0 = vtrnq_s32(*a, *b);
    int32x4x2_t t1 = vtrnq_s32(*c, *d);
    *a = vcombine_s32(vget_low_s32(t0.val[0]), vget_low_s32(t1.val[0]));
    *b = vcombine_s32(vget_low_s32(t0.val[1]), vget_low_s32(t1.val[1]));
    *c = vcombine_s32(vget_high_s32(t0.val[0]), vget_high_s32(t1.val[0]));
    *d = vcombine_s32(vget_high_s32(t0.val[1]), vget_high_s32(t1.val[1]));
}

/* Transpose the 8x8 block.
 *
 * With four-wide registers the block is four 4x4 quadrants. Transposing the
 * whole thing is transposing each quadrant and then exchanging the two
 * off-diagonal ones, because the transpose of a block matrix swaps those.
 */
static inline void transpose8(v8 *r) {
    int32x4_t a0 = r[0].lo, a1 = r[1].lo, a2 = r[2].lo, a3 = r[3].lo;
    int32x4_t b0 = r[0].hi, b1 = r[1].hi, b2 = r[2].hi, b3 = r[3].hi;
    int32x4_t c0 = r[4].lo, c1 = r[5].lo, c2 = r[6].lo, c3 = r[7].lo;
    int32x4_t d0 = r[4].hi, d1 = r[5].hi, d2 = r[6].hi, d3 = r[7].hi;

    transpose4(&a0, &a1, &a2, &a3);
    transpose4(&b0, &b1, &b2, &b3);
    transpose4(&c0, &c1, &c2, &c3);
    transpose4(&d0, &d1, &d2, &d3);

    r[0].lo = a0; r[1].lo = a1; r[2].lo = a2; r[3].lo = a3;
    r[0].hi = c0; r[1].hi = c1; r[2].hi = c2; r[3].hi = c3;
    r[4].lo = b0; r[5].lo = b1; r[6].lo = b2; r[7].lo = b3;
    r[4].hi = d0; r[5].hi = d1; r[6].hi = d2; r[7].hi = d3;
}

/* One 8-point inverse transform across the eight rows. */
static inline void idct_pass(v8 *d, int drop) {
    v8 e1 = v_mul(v_add(d[2], d[6]), FIX_0_541196100);
    v8 e2 = v_sub(e1, v_mul(d[6], FIX_1_847759065));
    v8 e3 = v_add(e1, v_mul(d[2], FIX_0_765366865));
    v8 e0 = v_shl(v_add(d[0], d[4]), CONST_BITS);
    v8 ex = v_shl(v_sub(d[0], d[4]), CONST_BITS);

    v8 t10 = v_add(e0, e3);
    v8 t13 = v_sub(e0, e3);
    v8 t11 = v_add(ex, e2);
    v8 t12 = v_sub(ex, e2);

    v8 z1 = v_add(d[7], d[1]);
    v8 z2 = v_add(d[5], d[3]);
    v8 z3 = v_add(d[7], d[3]);
    v8 z4 = v_add(d[5], d[1]);
    v8 z5 = v_mul(v_add(z3, z4), FIX_1_175875602);

    v8 o0 = v_mul(d[7], FIX_0_298631336);
    v8 o1 = v_mul(d[5], FIX_2_053119869);
    v8 o2 = v_mul(d[3], FIX_3_072711026);
    v8 o3 = v_mul(d[1], FIX_1_501321110);

    z1 = v_mul(z1, -FIX_0_899976223);
    z2 = v_mul(z2, -FIX_2_562915447);
    z3 = v_add(v_mul(z3, -FIX_1_961570560), z5);
    z4 = v_add(v_mul(z4, -FIX_0_390180644), z5);

    o0 = v_add(o0, v_add(z1, z3));
    o1 = v_add(o1, v_add(z2, z4));
    o2 = v_add(o2, v_add(z2, z3));
    o3 = v_add(o3, v_add(z1, z4));

    v8 r0 = v_descale(v_add(t10, o3), drop);
    v8 r7 = v_descale(v_sub(t10, o3), drop);
    v8 r1 = v_descale(v_add(t11, o2), drop);
    v8 r6 = v_descale(v_sub(t11, o2), drop);
    v8 r2 = v_descale(v_add(t12, o1), drop);
    v8 r5 = v_descale(v_sub(t12, o1), drop);
    v8 r3 = v_descale(v_add(t13, o0), drop);
    v8 r4 = v_descale(v_sub(t13, o0), drop);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

void jpeg_accel_idct8_neon(const int32_t *JPEG_NONNULL coefficients,
                           int32_t precision, uint16_t *JPEG_NONNULL samples) {
    v8 d[8];
    for (int i = 0; i < 8; i++) {
        d[i].lo = vld1q_s32(coefficients + i * 8);
        d[i].hi = vld1q_s32(coefficients + i * 8 + 4);
    }

    idct_pass(d, CONST_BITS - PASS_BITS);
    transpose8(d);
    idct_pass(d, CONST_BITS + PASS_BITS + 3);
    transpose8(d);

    const int32x4_t shift = vdupq_n_s32(1 << (precision - 1));
    const int32x4_t ceiling = vdupq_n_s32((1 << precision) - 1);

    for (int i = 0; i < 8; i++) {
        int32x4_t lo = vminq_s32(vaddq_s32(d[i].lo, shift), ceiling);
        int32x4_t hi = vminq_s32(vaddq_s32(d[i].hi, shift), ceiling);
        /* The narrowing saturates at zero on its own, so the lower clamp is
         * the store rather than an instruction of its own. */
        vst1q_u16(samples + i * 8,
                  vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi)));
    }
}

/* One 8-point forward transform across the eight rows. */
static inline void fdct_pass(v8 *d, int drop, int evenShift) {
    v8 s0 = v_add(d[0], d[7]);
    v8 a7 = v_sub(d[0], d[7]);
    v8 s1 = v_add(d[1], d[6]);
    v8 a6 = v_sub(d[1], d[6]);
    v8 s2 = v_add(d[2], d[5]);
    v8 a5 = v_sub(d[2], d[5]);
    v8 s3 = v_add(d[3], d[4]);
    v8 a4 = v_sub(d[3], d[4]);

    v8 t10 = v_add(s0, s3);
    v8 t13 = v_sub(s0, s3);
    v8 t11 = v_add(s1, s2);
    v8 t12 = v_sub(s1, s2);

    v8 r0, r4;
    if (evenShift > 0) {
        r0 = v_shl(v_add(t10, t11), evenShift);
        r4 = v_shl(v_sub(t10, t11), evenShift);
    } else {
        r0 = v_descale(v_add(t10, t11), -evenShift);
        r4 = v_descale(v_sub(t10, t11), -evenShift);
    }

    v8 z1 = v_mul(v_add(t12, t13), FIX_0_541196100);
    v8 r2 = v_descale(v_add(z1, v_mul(t13, FIX_0_765366865)), drop);
    v8 r6 = v_descale(v_sub(z1, v_mul(t12, FIX_1_847759065)), drop);

    v8 y1 = v_add(a4, a7);
    v8 y2 = v_add(a5, a6);
    v8 y3 = v_add(a4, a6);
    v8 y4 = v_add(a5, a7);
    v8 y5 = v_mul(v_add(y3, y4), FIX_1_175875602);

    v8 o4 = v_mul(a4, FIX_0_298631336);
    v8 o5 = v_mul(a5, FIX_2_053119869);
    v8 o6 = v_mul(a6, FIX_3_072711026);
    v8 o7 = v_mul(a7, FIX_1_501321110);

    y1 = v_mul(y1, -FIX_0_899976223);
    y2 = v_mul(y2, -FIX_2_562915447);
    y3 = v_add(v_mul(y3, -FIX_1_961570560), y5);
    y4 = v_add(v_mul(y4, -FIX_0_390180644), y5);

    v8 r7 = v_descale(v_add(o4, v_add(y1, y3)), drop);
    v8 r5 = v_descale(v_add(o5, v_add(y2, y4)), drop);
    v8 r3 = v_descale(v_add(o6, v_add(y2, y3)), drop);
    v8 r1 = v_descale(v_add(o7, v_add(y1, y4)), drop);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

void jpeg_accel_fdct8_neon(const uint16_t *JPEG_NONNULL samples,
                           int32_t precision, int32_t *JPEG_NONNULL coefficients) {
    const int32x4_t level = vdupq_n_s32(1 << (precision - 1));

    v8 d[8];
    for (int i = 0; i < 8; i++) {
        uint16x8_t raw = vld1q_u16(samples + i * 8);
        d[i].lo = vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(raw))), level);
        d[i].hi = vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(raw))), level);
    }

    /* The portable kernel runs the row pass first and the order affects the
     * rounding, so this transposes up front rather than reordering the passes. */
    transpose8(d);
    fdct_pass(d, CONST_BITS - PASS_BITS, PASS_BITS);
    transpose8(d);
    fdct_pass(d, CONST_BITS + PASS_BITS + SCALE_BITS, -(PASS_BITS + SCALE_BITS));

    for (int i = 0; i < 8; i++) {
        vst1q_s32(coefficients + i * 8, d[i].lo);
        vst1q_s32(coefficients + i * 8 + 4, d[i].hi);
    }
}

/* Dequantize and inverse-transform to eight rows of bytes, written where
 * they belong: the eight-bit form a band decoder wants.
 *
 * The passes are the ones above. The store narrows twice with saturation,
 * to a signed word and then an unsigned byte, which clamps to 0...255 as
 * the sixteen-bit form's min and narrowing do. */
void jpeg_accel_dequantize_idct8_bytes_neon(const int16_t *JPEG_NONNULL levels,
                                            const uint16_t *JPEG_NONNULL factors,
                                            uint8_t *JPEG_NONNULL rows,
                                            ptrdiff_t stride) {
    v8 d[8];
    for (int i = 0; i < 8; i++) {
        const int16x8_t level = vld1q_s16(levels + i * 8);
        const uint16x8_t factor = vld1q_u16(factors + i * 8);
        d[i].lo = vmulq_s32(
            vmovl_s16(vget_low_s16(level)),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(factor))));
        d[i].hi = vmulq_s32(
            vmovl_s16(vget_high_s16(level)),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(factor))));
    }

    idct_pass(d, CONST_BITS - PASS_BITS);
    transpose8(d);
    idct_pass(d, CONST_BITS + PASS_BITS + 3);
    transpose8(d);

    const int32x4_t shift = vdupq_n_s32(128);
    for (int i = 0; i < 8; i++) {
        const int16x8_t words =
            vcombine_s16(vqmovn_s32(vaddq_s32(d[i].lo, shift)),
                         vqmovn_s32(vaddq_s32(d[i].hi, shift)));
        vst1_u8(rows + i * stride, vqmovun_s16(words));
    }
}

/* The forward transform and the quantizer in one, from eight rows of bytes:
 * what a band encoder wants of a block.
 *
 * The passes are `fdct_pass_words`, below. Each row of coefficients is
 * divided by its factors, as a multiplication by a reciprocal that comes
 * in halves
 * `h` and `l`: with `n` the magnitude plus an addend,
 *
 *     (n * (h << 16 | l)) >> 32  ==  (n * h + ((n * l) >> 16)) >> 16
 *
 * and the widening multiply gives both products four lanes at a time.
 *
 * The levels are then put in zigzag order, the order they are coded in,
 * and the ones that are not zero are marked in the mask handed back. Each
 * row of output is a table lookup into the first four rows of levels and
 * another into the last four, with an index out of range giving zero, so
 * the two are joined with an OR. The tables are the zigzag written out in
 * bytes. */
static const uint8_t zigzag_low[8][16] = {
    {  0,   1,   2,   3,  16,  17,  32,  33,  18,  19,   4,   5,   6,   7,  20,  21},
    { 34,  35,  48,  49, 255, 255,  50,  51,  36,  37,  22,  23,   8,   9,  10,  11},
    { 24,  25,  38,  39,  52,  53, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
    { 54,  55,  40,  41,  26,  27,  12,  13,  14,  15,  28,  29,  42,  43,  56,  57},
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
    { 58,  59,  44,  45,  30,  31,  46,  47,  60,  61, 255, 255, 255, 255, 255, 255},
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255,  62,  63, 255, 255, 255, 255},
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
};

static const uint8_t zigzag_high[8][16] = {
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
    {255, 255, 255, 255,   0,   1, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
    {255, 255, 255, 255, 255, 255,   2,   3,  16,  17,  32,  33,  18,  19,   4,   5},
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
    {  6,   7,  20,  21,  34,  35,  48,  49,  50,  51,  36,  37,  22,  23,   8,   9},
    {255, 255, 255, 255, 255, 255, 255, 255, 255, 255,  10,  11,  24,  25,  38,  39},
    { 52,  53,  54,  55,  40,  41,  26,  27,  12,  13, 255, 255,  14,  15,  28,  29},
    { 42,  43,  56,  57,  58,  59,  44,  45,  30,  31,  46,  47,  60,  61,  62,  63},
};

static inline uint16x4_t quantize4(uint16x4_t n, uint16x4_t high,
                                   uint16x4_t low) {
    return vshrn_n_u32(vsraq_n_u32(vmull_u16(n, high), vmull_u16(n, low), 16),
                       16);
}

/* Transpose eight rows of eight words. */
static inline void transpose8_words(int16x8_t *r) {
    const int16x8_t a0 = vtrn1q_s16(r[0], r[1]);
    const int16x8_t a1 = vtrn2q_s16(r[0], r[1]);
    const int16x8_t a2 = vtrn1q_s16(r[2], r[3]);
    const int16x8_t a3 = vtrn2q_s16(r[2], r[3]);
    const int16x8_t a4 = vtrn1q_s16(r[4], r[5]);
    const int16x8_t a5 = vtrn2q_s16(r[4], r[5]);
    const int16x8_t a6 = vtrn1q_s16(r[6], r[7]);
    const int16x8_t a7 = vtrn2q_s16(r[6], r[7]);

    const int32x4_t b0 =
        vtrn1q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
    const int32x4_t b2 =
        vtrn2q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
    const int32x4_t b1 =
        vtrn1q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
    const int32x4_t b3 =
        vtrn2q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
    const int32x4_t b4 =
        vtrn1q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
    const int32x4_t b6 =
        vtrn2q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
    const int32x4_t b5 =
        vtrn1q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));
    const int32x4_t b7 =
        vtrn2q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));

#define JOIN(which, x, y) \
    vreinterpretq_s16_s64(which(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y)))
    r[0] = JOIN(vtrn1q_s64, b0, b4);
    r[4] = JOIN(vtrn2q_s64, b0, b4);
    r[1] = JOIN(vtrn1q_s64, b1, b5);
    r[5] = JOIN(vtrn2q_s64, b1, b5);
    r[2] = JOIN(vtrn1q_s64, b2, b6);
    r[6] = JOIN(vtrn2q_s64, b2, b6);
    r[3] = JOIN(vtrn1q_s64, b3, b7);
    r[7] = JOIN(vtrn2q_s64, b3, b7);
#undef JOIN
}

/* `a * j + b * k + c`, rounded to nearest `bits` places down, for words:
 * the widening multiplies make the sum in 32 bits and the rounding narrow
 * brings it back. `c` may be absent. */
static inline int16x8_t dot_words(int16x8_t a, int16_t j, int16x8_t b,
                                  int16_t k, const int32x4_t *c_low,
                                  const int32x4_t *c_high, int bits) {
    int32x4_t low = vmull_n_s16(vget_low_s16(a), j);
    int32x4_t high = vmull_high_n_s16(a, j);
    low = vmlal_n_s16(low, vget_low_s16(b), k);
    high = vmlal_high_n_s16(high, b, k);
    if (c_low) {
        low = vaddq_s32(low, *c_low);
        high = vaddq_s32(high, *c_high);
    }
    const int32x4_t shift = vdupq_n_s32(-bits);
    return vcombine_s16(vmovn_s32(vrshlq_s32(low, shift)),
                        vmovn_s32(vrshlq_s32(high, shift)));
}

/* One 8-point forward transform across eight rows of words.
 *
 * `fdct_pass` again, and the same integers out of it, for values that fit
 * sixteen bits, which those of eight-bit samples do: a sample less its
 * level is at most 128, the first pass gives at most eight of them scaled
 * by four, and the second multiplies sums of no more than four of those.
 * The lanes are half as wide, so a row is one register and not two.
 *
 * Every output is a sum of two or four products, once its terms are
 * gathered:
 *
 *     z1 + t13 * c     with z1 = (t12 + t13) * k    is  t13 * (k + c) + t12 * k
 *
 * and likewise through the odd half. No product is rounded before its sum
 * is, so nothing differs but the order of exact additions. */
static inline void fdct_pass_words(int16x8_t *d, int drop, int evenShift) {
    const int16x8_t s0 = vaddq_s16(d[0], d[7]);
    const int16x8_t a7 = vsubq_s16(d[0], d[7]);
    const int16x8_t s1 = vaddq_s16(d[1], d[6]);
    const int16x8_t a6 = vsubq_s16(d[1], d[6]);
    const int16x8_t s2 = vaddq_s16(d[2], d[5]);
    const int16x8_t a5 = vsubq_s16(d[2], d[5]);
    const int16x8_t s3 = vaddq_s16(d[3], d[4]);
    const int16x8_t a4 = vsubq_s16(d[3], d[4]);

    const int16x8_t t10 = vaddq_s16(s0, s3);
    const int16x8_t t13 = vsubq_s16(s0, s3);
    const int16x8_t t11 = vaddq_s16(s1, s2);
    const int16x8_t t12 = vsubq_s16(s1, s2);

    /* A rounding shift by a negative count is a rounding shift right; by a
     * positive one it is a plain shift left. */
    const int16x8_t even = vdupq_n_s16((int16_t)evenShift);
    const int16x8_t r0 = vrshlq_s16(vaddq_s16(t10, t11), even);
    const int16x8_t r4 = vrshlq_s16(vsubq_s16(t10, t11), even);

    const int16x8_t r2 = dot_words(
        t13, FIX_0_541196100 + FIX_0_765366865, t12, FIX_0_541196100, 0, 0, drop);
    const int16x8_t r6 = dot_words(
        t13, FIX_0_541196100, t12, FIX_0_541196100 - FIX_1_847759065, 0, 0, drop);

    const int16x8_t z3 = vaddq_s16(a4, a6);
    const int16x8_t z4 = vaddq_s16(a5, a7);
    int32x4_t y3_low = vmull_n_s16(vget_low_s16(z3), FIX_1_175875602 - FIX_1_961570560);
    int32x4_t y3_high = vmull_high_n_s16(z3, FIX_1_175875602 - FIX_1_961570560);
    y3_low = vmlal_n_s16(y3_low, vget_low_s16(z4), FIX_1_175875602);
    y3_high = vmlal_high_n_s16(y3_high, z4, FIX_1_175875602);
    int32x4_t y4_low = vmull_n_s16(vget_low_s16(z3), FIX_1_175875602);
    int32x4_t y4_high = vmull_high_n_s16(z3, FIX_1_175875602);
    y4_low = vmlal_n_s16(y4_low, vget_low_s16(z4), FIX_1_175875602 - FIX_0_390180644);
    y4_high = vmlal_high_n_s16(y4_high, z4, FIX_1_175875602 - FIX_0_390180644);

    const int16x8_t r7 = dot_words(a4, FIX_0_298631336 - FIX_0_899976223, a7,
                                   -FIX_0_899976223, &y3_low, &y3_high, drop);
    const int16x8_t r1 = dot_words(a4, -FIX_0_899976223, a7,
                                   FIX_1_501321110 - FIX_0_899976223, &y4_low,
                                   &y4_high, drop);
    const int16x8_t r5 = dot_words(a5, FIX_2_053119869 - FIX_2_562915447, a6,
                                   -FIX_2_562915447, &y4_low, &y4_high, drop);
    const int16x8_t r3 = dot_words(a5, -FIX_2_562915447, a6,
                                   FIX_3_072711026 - FIX_2_562915447, &y3_low,
                                   &y3_high, drop);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

uint64_t jpeg_accel_fdct8_quantize_bytes_neon(const uint8_t *JPEG_NONNULL samples,
                                              ptrdiff_t stride,
                                              const uint16_t *JPEG_NONNULL reciprocals,
                                              int16_t *JPEG_NONNULL levels) {
    const int16x8_t level = vdupq_n_s16(128);
    int16x8_t d[8];
    for (int i = 0; i < 8; i++) {
        d[i] = vsubq_s16(
            vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples + i * stride))),
            level);
    }

    transpose8_words(d);
    fdct_pass_words(d, CONST_BITS - PASS_BITS, PASS_BITS);
    transpose8_words(d);
    fdct_pass_words(d, CONST_BITS + PASS_BITS + SCALE_BITS,
                    -(PASS_BITS + SCALE_BITS));

    uint8x16x4_t front, back;
    for (int i = 0; i < 8; i++) {
        const int16x8_t value = d[i];
        const uint16x8_t high = vld1q_u16(reciprocals + i * 8);
        const uint16x8_t low = vld1q_u16(reciprocals + 64 + i * 8);
        const uint16x8_t n =
            vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(value)),
                      vld1q_u16(reciprocals + 128 + i * 8));
        const uint16x8_t magnitude = vcombine_u16(
            quantize4(vget_low_u16(n), vget_low_u16(high), vget_low_u16(low)),
            quantize4(vget_high_u16(n), vget_high_u16(high),
                      vget_high_u16(low)));
        const int16x8_t sign = vshrq_n_s16(value, 15);
        const uint8x16_t row = vreinterpretq_u8_s16(vsubq_s16(
            veorq_s16(vreinterpretq_s16_u16(magnitude), sign), sign));
        if (i < 4) {
            front.val[i] = row;
        } else {
            back.val[i - 4] = row;
        }
    }

    /* A bit for each word of a row, to add up into a byte of the mask. */
    static const uint16_t weights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint16x8_t weight = vld1q_u16(weights);
    uint64_t mask = 0;
    for (int i = 0; i < 8; i++) {
        const uint16x8_t row = vreinterpretq_u16_u8(
            vorrq_u8(vqtbl4q_u8(front, vld1q_u8(zigzag_low[i])),
                     vqtbl4q_u8(back, vld1q_u8(zigzag_high[i]))));
        vst1q_u16((uint16_t *)(levels + i * 8), row);
        mask |= (uint64_t)vaddvq_u16(vandq_u16(vtstq_u16(row, row), weight))
                << (8 * i);
    }
    return mask;
}

#else

void jpeg_accel_idct8_neon(const int32_t *JPEG_NONNULL coefficients,
                           int32_t precision, uint16_t *JPEG_NONNULL samples) {
    (void)coefficients; (void)precision; (void)samples;
}

void jpeg_accel_fdct8_neon(const uint16_t *JPEG_NONNULL samples,
                           int32_t precision, int32_t *JPEG_NONNULL coefficients) {
    (void)samples; (void)precision; (void)coefficients;
}

void jpeg_accel_dequantize_idct8_bytes_neon(const int16_t *JPEG_NONNULL levels,
                                            const uint16_t *JPEG_NONNULL factors,
                                            uint8_t *JPEG_NONNULL rows,
                                            ptrdiff_t stride) {
    (void)levels; (void)factors; (void)rows; (void)stride;
}

uint64_t jpeg_accel_fdct8_quantize_bytes_neon(const uint8_t *JPEG_NONNULL samples,
                                              ptrdiff_t stride,
                                              const uint16_t *JPEG_NONNULL reciprocals,
                                              int16_t *JPEG_NONNULL levels) {
    (void)samples; (void)stride; (void)reciprocals; (void)levels;
    return 0;
}

#endif
