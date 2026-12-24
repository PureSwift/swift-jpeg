#include "include/jpeg_accel.h"

/* NEON 4:2:0 chroma upsampling on bytes, eight output pairs per iteration.
 *
 * Each output sample is the four samples around it weighted nine, three,
 * three and one. That factors into a vertical blend of the two rows, giving
 * a column, and a horizontal blend of two columns; a column is at most
 * 4 * 255, and the weighted sum at most 16 * 255 + 8, so 16-bit lanes hold
 * everything. Each column is formed once and used by the samples either
 * side of it.
 *
 * The interleaving store writes the even and the odd samples of the eight
 * pairs alternately, which is the order they are wanted in. */

static void upsample_pairs_bytes_scalar(const uint8_t *above,
                                        const uint8_t *below, ptrdiff_t pairs,
                                        int32_t v0, int32_t v1, uint8_t *out) {
    if (pairs <= 0) {
        return;
    }
    int32_t previous = v0 * above[-1] + v1 * below[-1];
    int32_t current = v0 * above[0] + v1 * below[0];
    for (ptrdiff_t i = 0; i < pairs; i++) {
        const int32_t next = v0 * above[i + 1] + v1 * below[i + 1];
        out[2 * i] = (uint8_t)((previous + 3 * current + 8) >> 4);
        out[2 * i + 1] = (uint8_t)((3 * current + next + 8) >> 4);
        previous = current;
        current = next;
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

static inline uint16x8_t column8(const uint8_t *above, const uint8_t *below,
                                 uint8x8_t w0, uint8x8_t w1) {
    return vmlal_u8(vmull_u8(vld1_u8(above), w0), vld1_u8(below), w1);
}

void jpeg_accel_upsample_pairs_bytes_neon(const uint8_t *above,
                                          const uint8_t *below, ptrdiff_t pairs,
                                          int32_t v0, int32_t v1,
                                          uint8_t *out) {
    const uint8x8_t w0 = vdup_n_u8((uint8_t)v0);
    const uint8x8_t w1 = vdup_n_u8((uint8_t)v1);
    const uint16x8_t eight = vdupq_n_u16(8);
    ptrdiff_t i = 0;
    /* Columns i-1, i and i+1 of eight pairs. The last load ends at column
     * i + 8, which is at most `pairs`: the one column past the last pair
     * that the caller guarantees. */
    for (; i + 8 <= pairs; i += 8) {
        const uint16x8_t previous =
            column8(above + i - 1, below + i - 1, w0, w1);
        const uint16x8_t current = column8(above + i, below + i, w0, w1);
        const uint16x8_t next = column8(above + i + 1, below + i + 1, w0, w1);
        const uint16x8_t tripled =
            vaddq_u16(vaddq_u16(current, vshlq_n_u16(current, 1)), eight);
        uint8x8x2_t pair;
        pair.val[0] = vshrn_n_u16(vaddq_u16(previous, tripled), 4);
        pair.val[1] = vshrn_n_u16(vaddq_u16(tripled, next), 4);
        vst2_u8(out + 2 * i, pair);
    }
    upsample_pairs_bytes_scalar(above + i, below + i, pairs - i, v0, v1,
                                out + 2 * i);
}

#else

void jpeg_accel_upsample_pairs_bytes_neon(const uint8_t *above,
                                          const uint8_t *below, ptrdiff_t pairs,
                                          int32_t v0, int32_t v1,
                                          uint8_t *out) {
    upsample_pairs_bytes_scalar(above, below, pairs, v0, v1, out);
}

#endif

/* The same filter on sixteen-bit samples, which is what the tiers hold: the
 * contract of `jpeg_accel_upsample_pairs_avx2`, eight pairs an iteration.
 * A sample here can be as wide as its lane, so the sums are taken in 32
 * bits, four to a register, and narrowed by dropping the high half as the
 * scalar form's cast does. */
static void upsample_pairs_scalar(const uint16_t *above, const uint16_t *below,
                                  ptrdiff_t pairs, int32_t v0, int32_t v1,
                                  uint16_t *out) {
    for (ptrdiff_t i = 0; i < pairs; i++) {
        const int32_t a3 = 3 * above[i];
        const int32_t b3 = 3 * below[i];
        out[2 * i] = (uint16_t)((v0 * (above[i - 1] + a3)
                               + v1 * (below[i - 1] + b3) + 8) >> 4);
        out[2 * i + 1] = (uint16_t)((v0 * (a3 + above[i + 1])
                                   + v1 * (b3 + below[i + 1]) + 8) >> 4);
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)

/* Four output samples: `(v0 * (side + 3 * a) + v1 * (other + 3 * b) + 8) >> 4`
 * where `a3` and `b3` are the tripled centres already. */
static inline uint16x4_t blend4(uint32x4_t a3, uint16x4_t aSide, uint32x4_t b3,
                                uint16x4_t bSide, uint32x4_t w0, uint32x4_t w1) {
    const uint32x4_t total = vmlaq_u32(
        vmulq_u32(vaddw_u16(a3, aSide), w0), vaddw_u16(b3, bSide), w1);
    return vmovn_u32(vshrq_n_u32(vaddq_u32(total, vdupq_n_u32(8)), 4));
}

void jpeg_accel_upsample_pairs_neon(const uint16_t *above,
                                    const uint16_t *below, ptrdiff_t pairs,
                                    int32_t v0, int32_t v1, uint16_t *out) {
    const uint32x4_t w0 = vdupq_n_u32((uint32_t)v0);
    const uint32x4_t w1 = vdupq_n_u32((uint32_t)v1);
    ptrdiff_t i = 0;
    /* As on bytes: the last load ends at sample i + 8, at most `pairs`. */
    for (; i + 8 <= pairs; i += 8) {
        const uint16x8_t am1 = vld1q_u16(above + i - 1);
        const uint16x8_t a0 = vld1q_u16(above + i);
        const uint16x8_t ap1 = vld1q_u16(above + i + 1);
        const uint16x8_t bm1 = vld1q_u16(below + i - 1);
        const uint16x8_t b0 = vld1q_u16(below + i);
        const uint16x8_t bp1 = vld1q_u16(below + i + 1);

        const uint32x4_t a3lo = vmulq_n_u32(vmovl_u16(vget_low_u16(a0)), 3);
        const uint32x4_t a3hi = vmulq_n_u32(vmovl_high_u16(a0), 3);
        const uint32x4_t b3lo = vmulq_n_u32(vmovl_u16(vget_low_u16(b0)), 3);
        const uint32x4_t b3hi = vmulq_n_u32(vmovl_high_u16(b0), 3);

        uint16x8x2_t pair;
        pair.val[0] = vcombine_u16(
            blend4(a3lo, vget_low_u16(am1), b3lo, vget_low_u16(bm1), w0, w1),
            blend4(a3hi, vget_high_u16(am1), b3hi, vget_high_u16(bm1), w0, w1));
        pair.val[1] = vcombine_u16(
            blend4(a3lo, vget_low_u16(ap1), b3lo, vget_low_u16(bp1), w0, w1),
            blend4(a3hi, vget_high_u16(ap1), b3hi, vget_high_u16(bp1), w0, w1));
        vst2q_u16(out + 2 * i, pair);
    }
    upsample_pairs_scalar(above + i, below + i, pairs - i, v0, v1, out + 2 * i);
}

#else

void jpeg_accel_upsample_pairs_neon(const uint16_t *above,
                                    const uint16_t *below, ptrdiff_t pairs,
                                    int32_t v0, int32_t v1, uint16_t *out) {
    upsample_pairs_scalar(above, below, pairs, v0, v1, out);
}

#endif
