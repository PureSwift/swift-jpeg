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

/* The clamp and the store of sixteen-bit samples, from a block the two
 * passes have been run on. */
static inline void store_words(const v8 *d, int32_t precision,
                               uint16_t *JPEG_NONNULL samples) {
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
    store_words(d, precision, samples);
}

/* The sums of `idct_sums4`, below, for four lanes whose rows four to seven
 * are zero.
 *
 * Every term of the pass that has one of those rows as a factor is zero,
 * and this is the pass with those terms left out: the same products and the
 * same sums of what remains, so the same integers, by nine multiplications
 * where the pass has fourteen. `d6` gone, `e2` is `e1`; `d4` gone, `ex` is
 * `e0`; and of the odd half only what `d1` and `d3` reach is left. */
static inline void idct_sparse_sums4(int32x4_t d0, int32x4_t d1, int32x4_t d2,
                                     int32x4_t d3, int32x4_t rounding,
                                     int32x4_t *s) {
    const int32x4_t e1 = vmulq_n_s32(d2, FIX_0_541196100);
    const int32x4_t e3 = vmlaq_n_s32(e1, d2, FIX_0_765366865);
    const int32x4_t e0 = vaddq_s32(vshlq_n_s32(d0, CONST_BITS), rounding);

    const int32x4_t t10 = vaddq_s32(e0, e3);
    const int32x4_t t13 = vsubq_s32(e0, e3);
    const int32x4_t t11 = vaddq_s32(e0, e1);
    const int32x4_t t12 = vsubq_s32(e0, e1);

    const int32x4_t z5 = vmulq_n_s32(vaddq_s32(d3, d1), FIX_1_175875602);
    const int32x4_t z3 = vmlsq_n_s32(z5, d3, FIX_1_961570560);
    const int32x4_t z4 = vmlsq_n_s32(z5, d1, FIX_0_390180644);

    const int32x4_t o0 = vmlsq_n_s32(z3, d1, FIX_0_899976223);
    const int32x4_t o1 = vmlsq_n_s32(z4, d3, FIX_2_562915447);
    const int32x4_t o2 =
        vmlaq_n_s32(z3, d3, FIX_3_072711026 - FIX_2_562915447);
    const int32x4_t o3 =
        vmlaq_n_s32(z4, d1, FIX_1_501321110 - FIX_0_899976223);

    s[0] = vaddq_s32(t10, o3);
    s[7] = vsubq_s32(t10, o3);
    s[1] = vaddq_s32(t11, o2);
    s[6] = vsubq_s32(t11, o2);
    s[2] = vaddq_s32(t12, o1);
    s[5] = vsubq_s32(t12, o1);
    s[3] = vaddq_s32(t13, o0);
    s[4] = vsubq_s32(t13, o0);
}

/* The eight sums of `idct_pass` for four lanes, each with its rounding in
 * it and its bits not yet dropped.
 *
 * They are the pass's integers. A sum of 32-bit products that wraps is the
 * same sum however its terms are grouped, so the terms are grouped for the
 * fewest instructions: a product is added to what it is added to by the
 * instruction that forms it, the two products a pair of rows shares are
 * one product of a difference of constants, and the rounding goes in once
 * for each pair of outputs and not once for each. That is 36 instructions
 * for four lanes where the pass has 60 for eight halves of them. */
static inline void idct_sums4(const int32x4_t *d, int32x4_t rounding,
                              int32x4_t *s) {
    const int32x4_t e1 = vmulq_n_s32(vaddq_s32(d[2], d[6]), FIX_0_541196100);
    const int32x4_t e2 = vmlsq_n_s32(e1, d[6], FIX_1_847759065);
    const int32x4_t e3 = vmlaq_n_s32(e1, d[2], FIX_0_765366865);
    const int32x4_t e0 = vaddq_s32(
        vshlq_n_s32(vaddq_s32(d[0], d[4]), CONST_BITS), rounding);
    const int32x4_t ex = vaddq_s32(
        vshlq_n_s32(vsubq_s32(d[0], d[4]), CONST_BITS), rounding);

    const int32x4_t t10 = vaddq_s32(e0, e3);
    const int32x4_t t13 = vsubq_s32(e0, e3);
    const int32x4_t t11 = vaddq_s32(ex, e2);
    const int32x4_t t12 = vsubq_s32(ex, e2);

    const int32x4_t z3 = vaddq_s32(d[7], d[3]);
    const int32x4_t z4 = vaddq_s32(d[5], d[1]);
    const int32x4_t z5 = vmulq_n_s32(vaddq_s32(z3, z4), FIX_1_175875602);
    const int32x4_t y3 = vmlsq_n_s32(z5, z3, FIX_1_961570560);
    const int32x4_t y4 = vmlsq_n_s32(z5, z4, FIX_0_390180644);

    const int32x4_t o0 = vmlsq_n_s32(
        vmlaq_n_s32(y3, d[7], FIX_0_298631336 - FIX_0_899976223),
        d[1], FIX_0_899976223);
    const int32x4_t o1 = vmlsq_n_s32(
        vmlaq_n_s32(y4, d[5], FIX_2_053119869 - FIX_2_562915447),
        d[3], FIX_2_562915447);
    const int32x4_t o2 = vmlsq_n_s32(
        vmlaq_n_s32(y3, d[3], FIX_3_072711026 - FIX_2_562915447),
        d[5], FIX_2_562915447);
    const int32x4_t o3 = vmlsq_n_s32(
        vmlaq_n_s32(y4, d[1], FIX_1_501321110 - FIX_0_899976223),
        d[7], FIX_0_899976223);

    s[0] = vaddq_s32(t10, o3);
    s[7] = vsubq_s32(t10, o3);
    s[1] = vaddq_s32(t11, o2);
    s[6] = vsubq_s32(t11, o2);
    s[2] = vaddq_s32(t12, o1);
    s[5] = vsubq_s32(t12, o1);
    s[3] = vaddq_s32(t13, o0);
    s[4] = vsubq_s32(t13, o0);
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


/* Four levels by their factors. A level is a signed word and a factor an
 * unsigned one, so each is widened its own way and the product taken in 32
 * bits, which it fits. */
static inline int32x4_t dequantize4(int16x4_t level, uint16x4_t factor) {
    return vmulq_s32(vmovl_s16(level), vreinterpretq_s32_u32(vmovl_u16(factor)));
}

/* Dequantizes a block and runs both passes on it, leaving its rows in `w`
 * as words, each a sample less its level shift and times four.
 *
 * Nearly half the blocks of a photograph that have anything but a DC term
 * have nothing outside their first four rows and columns, the low
 * frequencies. For those the first pass has four lanes to do and not eight,
 * the other four being zero before it and after, and each pass is
 * `idct_sparse_sums4`: under half the work of the two full passes, for the
 * same integers. A block is tested for it by the bits of its levels, which
 * are in registers already.
 *
 * The second pass drops eighteen bits of a 32-bit sum, and what is left is
 * fourteen. The first sixteen go by a narrowing shift, which makes words of
 * the sums; the block is turned back as eight registers of words and not
 * sixteen of 32-bit lanes; and the last two go where the samples are
 * clamped and stored, by a shift there. A shift of sixteen and then of two
 * is a shift of eighteen. */
static inline void dequantize_passes(const int16_t *JPEG_NONNULL levels,
                                     const uint16_t *JPEG_NONNULL factors,
                                     int16x8_t *w) {
    const int32x4_t first = vdupq_n_s32(1 << (CONST_BITS - PASS_BITS - 1));
    const int32x4_t second = vdupq_n_s32(1 << (CONST_BITS + PASS_BITS + 2));

    int16x8_t level[8];
    for (int i = 0; i < 8; i++) {
        level[i] = vld1q_s16(levels + i * 8);
    }
    const uint64x2_t upper = vreinterpretq_u64_s16(
        vorrq_s16(vorrq_s16(level[0], level[1]), vorrq_s16(level[2], level[3])));
    const uint64x2_t lower = vreinterpretq_u64_s16(
        vorrq_s16(vorrq_s16(level[4], level[5]), vorrq_s16(level[6], level[7])));

    if ((vgetq_lane_u64(upper, 1) | vgetq_lane_u64(lower, 0) |
         vgetq_lane_u64(lower, 1)) == 0) {
        int32x4_t c[8];
        idct_sparse_sums4(
            dequantize4(vget_low_s16(level[0]), vld1_u16(factors)),
            dequantize4(vget_low_s16(level[1]), vld1_u16(factors + 8)),
            dequantize4(vget_low_s16(level[2]), vld1_u16(factors + 16)),
            dequantize4(vget_low_s16(level[3]), vld1_u16(factors + 24)),
            first, c);
        for (int i = 0; i < 8; i++) {
            c[i] = vshrq_n_s32(c[i], CONST_BITS - PASS_BITS);
        }
        /* The block transposed has its first four rows in `c`, the low half
         * of each from rows zero to three and the high from four to seven,
         * and nothing in its last four. */
        transpose4(&c[0], &c[1], &c[2], &c[3]);
        transpose4(&c[4], &c[5], &c[6], &c[7]);
        int32x4_t low[8], high[8];
        idct_sparse_sums4(c[0], c[1], c[2], c[3], second, low);
        idct_sparse_sums4(c[4], c[5], c[6], c[7], second, high);
        for (int i = 0; i < 8; i++) {
            w[i] = vcombine_s16(vshrn_n_s32(low[i], 16),
                                vshrn_n_s32(high[i], 16));
        }
    } else {
        int32x4_t low[8], high[8], a[8], b[8];
        v8 d[8];
        for (int i = 0; i < 8; i++) {
            const uint16x8_t factor = vld1q_u16(factors + i * 8);
            low[i] = dequantize4(vget_low_s16(level[i]), vget_low_u16(factor));
            high[i] = dequantize4(vget_high_s16(level[i]), vget_high_u16(factor));
        }
        idct_sums4(low, first, a);
        idct_sums4(high, first, b);
        for (int i = 0; i < 8; i++) {
            d[i].lo = vshrq_n_s32(a[i], CONST_BITS - PASS_BITS);
            d[i].hi = vshrq_n_s32(b[i], CONST_BITS - PASS_BITS);
        }
        transpose8(d);
        for (int i = 0; i < 8; i++) {
            low[i] = d[i].lo;
            high[i] = d[i].hi;
        }
        idct_sums4(low, second, a);
        idct_sums4(high, second, b);
        for (int i = 0; i < 8; i++) {
            w[i] = vcombine_s16(vshrn_n_s32(a[i], 16), vshrn_n_s32(b[i], 16));
        }
    }
    transpose8_words(w);
}

/* Dequantizes and transforms in one call, as `jpeg_accel_dequantize_idct8_avx2`
 * does: the levels are widened and multiplied in the registers the transform
 * then works in, and never stored between.
 *
 * A sample is clamped before its level shift is added and not after, to
 * the shift either side of zero, which is the same sample and is in words
 * at every precision: the shift of sixteen bits is 32768, and added to a
 * word as an unsigned one it wraps to where it should be. */
void jpeg_accel_dequantize_idct8_neon(const int16_t *JPEG_NONNULL levels,
                                      const uint16_t *JPEG_NONNULL factors,
                                      int32_t precision,
                                      uint16_t *JPEG_NONNULL samples) {
    int16x8_t w[8];
    dequantize_passes(levels, factors, w);

    const int32_t half = (int32_t)1 << (precision - 1);
    const int16x8_t least = vdupq_n_s16((int16_t)-half);
    const int16x8_t most = vdupq_n_s16((int16_t)(half - 1));
    const uint16x8_t shift = vdupq_n_u16((uint16_t)half);
    for (int i = 0; i < 8; i++) {
        const int16x8_t sample =
            vminq_s16(vmaxq_s16(vshrq_n_s16(w[i], 2), least), most);
        vst1q_u16(samples + i * 8,
                  vaddq_u16(vreinterpretq_u16_s16(sample), shift));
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

/* Four coefficients to four levels: `(|c| + addend) * multiplier >> 32`,
 * with the coefficient's sign put back. The widening multiply gives the
 * 64-bit products whole, and the narrowing shift takes their high halves. A
 * level always fits a word, being no larger than its coefficient, and the
 * narrowing saturates as the AVX2 kernel's pack does.
 *
 * The sign of zero is zero, so a coefficient of zero gives a level of zero
 * whatever its addend and multiplier come to. With the tables the engine
 * makes they come to zero anyway; the mask is there so that this is the
 * stated formula for any table, as the AVX2 kernel is. */
static inline int16x4_t quantize4(int32x4_t c, uint32x4_t multiplier,
                                  uint32x4_t addend) {
    const uint32x4_t numerator =
        vaddq_u32(vreinterpretq_u32_s32(vabsq_s32(c)), addend);
    const uint32x4_t magnitude = vcombine_u32(
        vshrn_n_u64(vmull_u32(vget_low_u32(numerator), vget_low_u32(multiplier)),
                    32),
        vshrn_n_u64(vmull_high_u32(numerator, multiplier), 32));
    const int32x4_t kept =
        vreinterpretq_s32_u32(vandq_u32(magnitude, vtstq_s32(c, c)));
    const int32x4_t sign = vshrq_n_s32(c, 31);
    return vqmovn_s32(vsubq_s32(veorq_s32(kept, sign), sign));
}

/* Transforms and quantizes in one call, as `jpeg_accel_fdct8_quantize_avx2`
 * does: the transform exactly as `jpeg_accel_fdct8_neon` runs it, on rows
 * read `stride` samples apart, and the levels out as words. */
void jpeg_accel_fdct8_quantize_neon(const uint16_t *JPEG_NONNULL samples,
                                    intptr_t stride, int32_t precision,
                                    const uint32_t *JPEG_NONNULL multipliers,
                                    const uint32_t *JPEG_NONNULL addends,
                                    int16_t *JPEG_NONNULL levels) {
    const int32x4_t level = vdupq_n_s32(1 << (precision - 1));

    v8 d[8];
    for (int i = 0; i < 8; i++) {
        uint16x8_t raw = vld1q_u16(samples + i * stride);
        d[i].lo = vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(raw))), level);
        d[i].hi = vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(raw))), level);
    }

    transpose8(d);
    fdct_pass(d, CONST_BITS - PASS_BITS, PASS_BITS);
    transpose8(d);
    fdct_pass(d, CONST_BITS + PASS_BITS + SCALE_BITS, -(PASS_BITS + SCALE_BITS));

    for (int i = 0; i < 8; i++) {
        vst1q_s16(levels + i * 8,
                  vcombine_s16(quantize4(d[i].lo, vld1q_u32(multipliers + i * 8),
                                         vld1q_u32(addends + i * 8)),
                               quantize4(d[i].hi,
                                         vld1q_u32(multipliers + i * 8 + 4),
                                         vld1q_u32(addends + i * 8 + 4))));
    }
}

/* Which of eight rows of words are not zero, a bit to each in order. Each
 * word that is not zero becomes a byte holding the bit of its place in its
 * row, two rows to a register; adding neighbours three times over then
 * leaves each row's eight bits in one byte, and the eight bytes in order in
 * half a register. */
static inline uint64_t nonzero_rows(const uint16x8_t *rows) {
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                        1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t weight = vld1q_u8(weights);
    uint8x16_t marks[4];
    for (int i = 0; i < 4; i++) {
        marks[i] = vandq_u8(
            vuzp1q_u8(
                vreinterpretq_u8_u16(vtstq_u16(rows[2 * i], rows[2 * i])),
                vreinterpretq_u8_u16(vtstq_u16(rows[2 * i + 1], rows[2 * i + 1]))),
            weight);
    }
    const uint8x16_t fours =
        vpaddq_u8(vpaddq_u8(marks[0], marks[1]), vpaddq_u8(marks[2], marks[3]));
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(fours, fours)), 0);
}

uint64_t jpeg_accel_nonzero_mask_neon(const int16_t *JPEG_NONNULL block) {
    uint16x8_t rows[8];
    for (int i = 0; i < 8; i++) {
        rows[i] = vreinterpretq_u16_s16(vld1q_s16(block + i * 8));
    }
    return nonzero_rows(rows);
}

/* Dequantize and inverse-transform to eight rows of bytes, written where
 * they belong: the eight-bit form a band decoder wants.
 *
 * The passes are the ones above. The level shift goes in times four, as
 * the words are, with saturation; and the narrowing shift that drops the
 * last two bits saturates to a byte, which is the clamp to 0...255. A word
 * the addition saturates is one whose sample is far above 255 either way. */
void jpeg_accel_dequantize_idct8_bytes_neon(const int16_t *JPEG_NONNULL levels,
                                            const uint16_t *JPEG_NONNULL factors,
                                            uint8_t *JPEG_NONNULL rows,
                                            ptrdiff_t stride) {
    int16x8_t w[8];
    dequantize_passes(levels, factors, w);

    const int16x8_t shift = vdupq_n_s16(128 << 2);
    for (int i = 0; i < 8; i++) {
        vst1_u8(rows + i * stride,
                vqshrun_n_s16(vqaddq_s16(w[i], shift), 2));
    }
}

/* The forward transform and the quantizer in one, from eight rows of bytes:
 * what a band encoder wants of a block.
 *
 * The passes are `fdct_pass_words`, below. Each row of coefficients is
 * divided by its factors in two multiplications that each keep a high
 * half. With `n` the magnitude plus its addend, the table gives a
 * multiplier and a scale for which
 *
 *     ((n * multiplier >> 13) * scale) >> 15
 *
 * is `n` divided by the factor. The doubling multiply keeps the product
 * less fifteen bits, so `n` goes in times four, which fits because `n` is
 * under 4096, and the scale as it is.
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

/* Eight sums rounded to nearest and brought back to words, as each pass
 * drops its bits.
 *
 * The first pass drops 11, which a rounding narrow does in one step. The
 * second drops 18, more than a narrowing shift can: it narrows by 16
 * without rounding and then drops the last two with rounding, which is the
 * same integer, since
 *
 *     floor((floor(x / 2^16) + 2) / 4)  ==  floor((x + 2^17) / 2^18)
 *
 * and what the 16 leave fits a word because the answer does. */
static inline int16x8_t narrow_words(int32x4_t low, int32x4_t high, int second) {
    if (second) {
        return vrshrq_n_s16(
            vshrn_high_n_s32(vshrn_n_s32(low, 16), high, 16),
            CONST_BITS + PASS_BITS + SCALE_BITS - 16);
    }
    return vrshrn_high_n_s32(vrshrn_n_s32(low, CONST_BITS - PASS_BITS), high,
                             CONST_BITS - PASS_BITS);
}

/* `a * j + b * k + c`, rounded and narrowed as its pass does: the widening
 * multiplies make the sum in 32 bits. `c` may be absent. */
static inline int16x8_t dot_words(int16x8_t a, int16_t j, int16x8_t b,
                                  int16_t k, const int32x4_t *c_low,
                                  const int32x4_t *c_high, int second) {
    int32x4_t low = vmull_n_s16(vget_low_s16(a), j);
    int32x4_t high = vmull_high_n_s16(a, j);
    low = vmlal_n_s16(low, vget_low_s16(b), k);
    high = vmlal_high_n_s16(high, b, k);
    if (c_low) {
        low = vaddq_s32(low, *c_low);
        high = vaddq_s32(high, *c_high);
    }
    return narrow_words(low, high, second);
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
static inline void fdct_pass_words(int16x8_t *d, int second, int evenShift) {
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
        t13, FIX_0_541196100 + FIX_0_765366865, t12, FIX_0_541196100, 0, 0, second);
    const int16x8_t r6 = dot_words(
        t13, FIX_0_541196100, t12, FIX_0_541196100 - FIX_1_847759065, 0, 0, second);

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
                                   -FIX_0_899976223, &y3_low, &y3_high, second);
    const int16x8_t r1 = dot_words(a4, -FIX_0_899976223, a7,
                                   FIX_1_501321110 - FIX_0_899976223, &y4_low,
                                   &y4_high, second);
    const int16x8_t r5 = dot_words(a5, FIX_2_053119869 - FIX_2_562915447, a6,
                                   -FIX_2_562915447, &y4_low, &y4_high, second);
    const int16x8_t r3 = dot_words(a5, -FIX_2_562915447, a6,
                                   FIX_3_072711026 - FIX_2_562915447, &y3_low,
                                   &y3_high, second);

    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
    d[4] = r4; d[5] = r5; d[6] = r6; d[7] = r7;
}

uint64_t jpeg_accel_fdct8_quantize_bytes_neon(const uint8_t *JPEG_NONNULL samples,
                                              ptrdiff_t stride,
                                              const uint16_t *JPEG_NONNULL reciprocals,
                                              int16_t *JPEG_NONNULL levels) {
    /* The first pass runs along the rows, so it wants the block by
     * columns, and the bytes are cheaper to turn than the words they
     * become: two rows to a register, exchanged by ones, by twos and then
     * by fours. */
    const uint8x16_t a = vcombine_u8(vld1_u8(samples), vld1_u8(samples + 4 * stride));
    const uint8x16_t b =
        vcombine_u8(vld1_u8(samples + stride), vld1_u8(samples + 5 * stride));
    const uint8x16_t c =
        vcombine_u8(vld1_u8(samples + 2 * stride), vld1_u8(samples + 6 * stride));
    const uint8x16_t e =
        vcombine_u8(vld1_u8(samples + 3 * stride), vld1_u8(samples + 7 * stride));

    const uint16x8_t t0 = vreinterpretq_u16_u8(vtrn1q_u8(a, b));
    const uint16x8_t t1 = vreinterpretq_u16_u8(vtrn2q_u8(a, b));
    const uint16x8_t t2 = vreinterpretq_u16_u8(vtrn1q_u8(c, e));
    const uint16x8_t t3 = vreinterpretq_u16_u8(vtrn2q_u8(c, e));

    const uint32x4_t u0 = vreinterpretq_u32_u16(vtrn1q_u16(t0, t2));
    const uint32x4_t u2 = vreinterpretq_u32_u16(vtrn2q_u16(t0, t2));
    const uint32x4_t u1 = vreinterpretq_u32_u16(vtrn1q_u16(t1, t3));
    const uint32x4_t u3 = vreinterpretq_u32_u16(vtrn2q_u16(t1, t3));

    /* Columns 0 and 1, 4 and 5, 2 and 3, 6 and 7. */
    const uint8x16_t c01 = vreinterpretq_u8_u32(vuzp1q_u32(u0, u1));
    const uint8x16_t c45 = vreinterpretq_u8_u32(vuzp2q_u32(u0, u1));
    const uint8x16_t c23 = vreinterpretq_u8_u32(vuzp1q_u32(u2, u3));
    const uint8x16_t c67 = vreinterpretq_u8_u32(vuzp2q_u32(u2, u3));

    /* Widened and brought about zero in the one subtraction. */
    const uint8x16_t level = vdupq_n_u8(128);
    int16x8_t d[8];
    d[0] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c01), vget_low_u8(level)));
    d[1] = vreinterpretq_s16_u16(vsubl_high_u8(c01, level));
    d[2] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c23), vget_low_u8(level)));
    d[3] = vreinterpretq_s16_u16(vsubl_high_u8(c23, level));
    d[4] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c45), vget_low_u8(level)));
    d[5] = vreinterpretq_s16_u16(vsubl_high_u8(c45, level));
    d[6] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c67), vget_low_u8(level)));
    d[7] = vreinterpretq_s16_u16(vsubl_high_u8(c67, level));

    fdct_pass_words(d, 0, PASS_BITS);
    transpose8_words(d);
    fdct_pass_words(d, 1, -(PASS_BITS + SCALE_BITS));

    uint8x16x4_t front, back;
    for (int i = 0; i < 8; i++) {
        const int16x8_t value = d[i];
        const int16x8_t multiplier =
            vreinterpretq_s16_u16(vld1q_u16(reciprocals + i * 8));
        const int16x8_t scale =
            vreinterpretq_s16_u16(vld1q_u16(reciprocals + 64 + i * 8));
        const int16x8_t n = vaddq_s16(
            vabsq_s16(value),
            vreinterpretq_s16_u16(vld1q_u16(reciprocals + 128 + i * 8)));
        const int16x8_t magnitude = vqdmulhq_s16(
            vqdmulhq_s16(vshlq_n_s16(n, 2), multiplier), scale);
        const int16x8_t sign = vshrq_n_s16(value, 15);
        const uint8x16_t row =
            vreinterpretq_u8_s16(vsubq_s16(veorq_s16(magnitude, sign), sign));
        if (i < 4) {
            front.val[i] = row;
        } else {
            back.val[i - 4] = row;
        }
    }

    /* Four of the eight rows of output draw on one half of the block
     * alone — the first and fourth on its first four rows, the fifth and
     * last on its last four — and take one lookup, not two. */
    uint16x8_t rows[8];
    for (int i = 0; i < 8; i++) {
        uint8x16_t row;
        if (i == 0 || i == 3) {
            row = vqtbl4q_u8(front, vld1q_u8(zigzag_low[i]));
        } else if (i == 4 || i == 7) {
            row = vqtbl4q_u8(back, vld1q_u8(zigzag_high[i]));
        } else {
            row = vorrq_u8(vqtbl4q_u8(front, vld1q_u8(zigzag_low[i])),
                           vqtbl4q_u8(back, vld1q_u8(zigzag_high[i])));
        }
        rows[i] = vreinterpretq_u16_u8(row);
        vst1q_u16((uint16_t *)(levels + i * 8), rows[i]);
    }

    return nonzero_rows(rows);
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

void jpeg_accel_dequantize_idct8_neon(const int16_t *JPEG_NONNULL levels,
                                      const uint16_t *JPEG_NONNULL factors,
                                      int32_t precision,
                                      uint16_t *JPEG_NONNULL samples) {
    (void)levels; (void)factors; (void)precision; (void)samples;
}

void jpeg_accel_fdct8_quantize_neon(const uint16_t *JPEG_NONNULL samples,
                                    intptr_t stride, int32_t precision,
                                    const uint32_t *JPEG_NONNULL multipliers,
                                    const uint32_t *JPEG_NONNULL addends,
                                    int16_t *JPEG_NONNULL levels) {
    (void)samples; (void)stride; (void)precision; (void)multipliers;
    (void)addends; (void)levels;
}

uint64_t jpeg_accel_nonzero_mask_neon(const int16_t *JPEG_NONNULL block) {
    (void)block;
    return 0;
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
