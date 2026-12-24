#include "include/jpeg_accel.h"

/* NEON YCbCr to RGB conversion.
 *
 * Much shorter than the AVX2 version, and for one reason: NEON has a
 * three-channel deinterleaving load and a three-channel interleaving store.
 * `vld3q_u16` and `vst3_u8` are the whole of what took nine shuffles and six
 * ors at each end there. The arithmetic in between is the same nine multiplies
 * and the same fixed-point constants.
 *
 * The register is half as wide, so a block of eight pixels is two vectors of
 * four 32-bit lanes rather than one of eight. That costs a little of the
 * advantage back, but not the deinterleave — the load produces eight pixels
 * whatever the arithmetic width is.
 *
 * As on AVX2, the clamp is free: the two narrowing moves that pack the result
 * saturate, and int32 to int16 to uint8 saturates to exactly 0 ... 255.
 */

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

/* JFIF §7 in 16-bit fixed point. The same constants as Format.swift, which is
 * what makes the two agree exactly rather than approximately. */
#define HALF 32768
#define CR_TO_R 91881
#define CB_TO_G (-22554)
#define CR_TO_G (-46802)
#define CB_TO_B 116130

/* Converts four pixels held as three 32-bit vectors. */
static inline void convert4(int32x4_t y32, int32x4_t cb32, int32x4_t cr32,
                            int32x4_t *r, int32x4_t *g, int32x4_t *b) {
    const int32x4_t y = vaddq_s32(vshlq_n_s32(y32, 16), vdupq_n_s32(HALF));
    const int32x4_t cb = vsubq_s32(cb32, vdupq_n_s32(128));
    const int32x4_t cr = vsubq_s32(cr32, vdupq_n_s32(128));

    *r = vmlaq_n_s32(y, cr, CR_TO_R);
    *g = vmlaq_n_s32(vmlaq_n_s32(y, cb, CB_TO_G), cr, CR_TO_G);
    *b = vmlaq_n_s32(y, cb, CB_TO_B);
}

/* Descales both halves by sixteen places and packs them into eight clamped
 * bytes. Both narrowing moves saturate, which is where the clamp comes from. */
static inline uint8x8_t pack(int32x4_t lo, int32x4_t hi) {
    return vqmovun_s16(vcombine_s16(vqmovn_s32(vshrq_n_s32(lo, 16)),
                                    vqmovn_s32(vshrq_n_s32(hi, 16))));
}

static void ycc_to_rgb_neon(const uint16_t *interleaved, ptrdiff_t count,
                            int32_t shift, uint8_t *rgb) {
    /* One shift instruction covers both directions: a negative count on
     * `vshlq_u16` is a logical right shift, so the loop body does not branch on
     * the sign of the precision correction. */
    const int16x8_t by = vdupq_n_s16((int16_t)-shift);
    const uint16x8_t byte = vdupq_n_u16(0x00FF);

    for (ptrdiff_t i = 0; i < count; i += 8) {
        const uint16x8x3_t in = vld3q_u16(interleaved + 3 * i);

        const uint16x8_t y = vandq_u16(vshlq_u16(in.val[0], by), byte);
        const uint16x8_t cb = vandq_u16(vshlq_u16(in.val[1], by), byte);
        const uint16x8_t cr = vandq_u16(vshlq_u16(in.val[2], by), byte);

        int32x4_t rlo, glo, blo, rhi, ghi, bhi;
        convert4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(cb))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(cr))),
                 &rlo, &glo, &blo);
        convert4(vreinterpretq_s32_u32(vmovl_high_u16(y)),
                 vreinterpretq_s32_u32(vmovl_high_u16(cb)),
                 vreinterpretq_s32_u32(vmovl_high_u16(cr)),
                 &rhi, &ghi, &bhi);

        uint8x8x3_t out;
        out.val[0] = pack(rlo, rhi);
        out.val[1] = pack(glo, ghi);
        out.val[2] = pack(blo, bhi);
        vst3_u8(rgb + 3 * i, out);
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

/* Clamps four lanes to 0 ... 255 and narrows them.
 *
 * Explicit min and max rather than a saturating narrow: the saturating one stops
 * at 65535 and what is wanted is 255, since these are 8-bit samples in 16-bit
 * storage. */
static inline uint16x4_t clamp4(int32x4_t v) {
    const int32x4_t capped = vminq_s32(vmaxq_s32(v, vdupq_n_s32(0)),
                                       vdupq_n_s32(255));
    return vmovn_u32(vreinterpretq_u32_s32(capped));
}

/* Converts four pixels held as three 32-bit vectors. */
static inline void forward4(int32x4_t r, int32x4_t g, int32x4_t b,
                            int32x4_t *y, int32x4_t *cb, int32x4_t *cr) {
    const int32x4_t half = vdupq_n_s32(HALF);
    *y = vaddq_s32(
        vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(r, R_TO_Y), g, G_TO_Y), b, B_TO_Y),
        half);
    // Chrominance takes its rounding term at the shift instead, and is biased by
    // 128 there, so that a naturally signed difference fits an unsigned sample.
    *cb = vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(r, R_TO_CB), g, G_TO_CB), b, B_TO_CB);
    *cr = vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(r, R_TO_CR), g, G_TO_CR), b, B_TO_CR);
}

static void rgb_to_ycc_neon(const uint8_t *pixels, int32_t size, int32_t red,
                            int32_t green, int32_t blue, ptrdiff_t count,
                            uint16_t *interleaved) {
    const int32x4_t half = vdupq_n_s32(HALF);
    const int32x4_t bias = vdupq_n_s32(128);

    for (ptrdiff_t i = 0; i < count; i += 8) {
        const uint8_t *p = pixels + i * size;

        // Three- and four-channel deinterleaving loads, which is what makes
        // this direction as cheap as the other one on this architecture. The
        // channel order is then a selection among what was loaded rather than a
        // shuffle, since the offsets are fixed for the whole image.
        uint8x8_t channels[4];
        if (size == 3) {
            const uint8x8x3_t in = vld3_u8(p);
            channels[0] = in.val[0];
            channels[1] = in.val[1];
            channels[2] = in.val[2];
            channels[3] = in.val[0];
        } else {
            const uint8x8x4_t in = vld4_u8(p);
            channels[0] = in.val[0];
            channels[1] = in.val[1];
            channels[2] = in.val[2];
            channels[3] = in.val[3];
        }

        const uint16x8_t r16 = vmovl_u8(channels[red]);
        const uint16x8_t g16 = vmovl_u8(channels[green]);
        const uint16x8_t b16 = vmovl_u8(channels[blue]);

        int32x4_t ylo, cblo, crlo, yhi, cbhi, crhi;
        forward4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r16))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g16))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16))),
                 &ylo, &cblo, &crlo);
        forward4(vreinterpretq_s32_u32(vmovl_high_u16(r16)),
                 vreinterpretq_s32_u32(vmovl_high_u16(g16)),
                 vreinterpretq_s32_u32(vmovl_high_u16(b16)),
                 &yhi, &cbhi, &crhi);

        uint16x8x3_t out;
        out.val[0] = vcombine_u16(clamp4(vshrq_n_s32(ylo, 16)),
                                  clamp4(vshrq_n_s32(yhi, 16)));
        out.val[1] = vcombine_u16(
            clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(cblo, half), 16), bias)),
            clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(cbhi, half), 16), bias)));
        out.val[2] = vcombine_u16(
            clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(crlo, half), 16), bias)),
            clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(crhi, half), 16), bias)));
        vst3q_u16(interleaved + 3 * i, out);
    }
}

#endif

/* The tail, and the whole thing on a processor without NEON.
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

static inline uint16_t clampSample(int32_t value) {
    if (value < 0) {
        return 0;
    }
    if (value > 255) {
        return 255;
    }
    return (uint16_t)value;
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
        out[0] = clampSample(y >> 16);
        out[1] = clampSample(((cb + 32768) >> 16) + 128);
        out[2] = clampSample(((cr + 32768) >> 16) + 128);
    }
}

void jpeg_accel_rgb_to_ycc_neon(const uint8_t *pixels, int32_t size, int32_t red,
                                int32_t green, int32_t blue, ptrdiff_t count,
                                uint16_t *interleaved) {
#if defined(__aarch64__) || defined(_M_ARM64)
    /* Only the two pixel sizes TurboJPEG defines have a deinterleaving load.
     * Anything else falls to the scalar loop rather than being computed wrongly,
     * which is what a kernel that assumed a size would do. */
    if (size == 3 || size == 4) {
        const ptrdiff_t vectored = count & ~(ptrdiff_t)7;
        if (vectored > 0) {
            rgb_to_ycc_neon(pixels, size, red, green, blue, vectored, interleaved);
        }
        rgb_to_ycc_scalar(pixels + (ptrdiff_t)size * vectored, size, red, green,
                          blue, count - vectored, interleaved + 3 * vectored);
        return;
    }
#endif
    rgb_to_ycc_scalar(pixels, size, red, green, blue, count, interleaved);
}

void jpeg_accel_ycc_to_rgb_neon(const uint16_t *interleaved, ptrdiff_t count,
                                int32_t shift, uint8_t *rgb) {
#if defined(__aarch64__) || defined(_M_ARM64)
    const ptrdiff_t vectored = count & ~(ptrdiff_t)7;
    if (vectored > 0) {
        ycc_to_rgb_neon(interleaved, vectored, shift, rgb);
    }
    interleaved += 3 * vectored;
    rgb += 3 * vectored;
    count -= vectored;
#endif
    ycc_to_rgb_scalar(interleaved, count, shift < 0 ? -shift : 0,
                      shift > 0 ? shift : 0, rgb);
}

/* The three kernels below are the ones above with each component in a run
 * of its own, which is how the tiers hold an image that is not being
 * interleaved on the way: the contracts of the AVX2 kernels of the same
 * names. The arithmetic is the interleaved kernels', lane for lane; only
 * the loads and stores differ. */
void jpeg_accel_ycc_planar_to_rgb_neon(const uint16_t *y, const uint16_t *cb,
                                       const uint16_t *cr, ptrdiff_t count,
                                       int32_t shift, uint8_t *rgb) {
    ptrdiff_t done = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const int16x8_t by = vdupq_n_s16((int16_t)-shift);
    const uint16x8_t byte = vdupq_n_u16(0x00FF);
    for (; done + 8 <= count; done += 8) {
        const uint16x8_t y8 = vandq_u16(vshlq_u16(vld1q_u16(y + done), by), byte);
        const uint16x8_t cb8 =
            vandq_u16(vshlq_u16(vld1q_u16(cb + done), by), byte);
        const uint16x8_t cr8 =
            vandq_u16(vshlq_u16(vld1q_u16(cr + done), by), byte);

        int32x4_t rlo, glo, blo, rhi, ghi, bhi;
        convert4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y8))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(cb8))),
                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(cr8))),
                 &rlo, &glo, &blo);
        convert4(vreinterpretq_s32_u32(vmovl_high_u16(y8)),
                 vreinterpretq_s32_u32(vmovl_high_u16(cb8)),
                 vreinterpretq_s32_u32(vmovl_high_u16(cr8)),
                 &rhi, &ghi, &bhi);

        uint8x8x3_t out;
        out.val[0] = pack(rlo, rhi);
        out.val[1] = pack(glo, ghi);
        out.val[2] = pack(blo, bhi);
        vst3_u8(rgb + 3 * done, out);
    }
#endif
    const int32_t left = shift < 0 ? -shift : 0;
    const int32_t right = shift > 0 ? shift : 0;
    for (ptrdiff_t i = done; i < count; ++i) {
        const uint16_t pixel[3] = {y[i], cb[i], cr[i]};
        ycc_to_rgb_scalar(pixel, 1, left, right, rgb + 3 * i);
    }
}

void jpeg_accel_rgb_to_ycc_planar_neon(const uint8_t *pixels, int32_t size,
                                       int32_t red, int32_t green, int32_t blue,
                                       ptrdiff_t count, uint16_t *y,
                                       uint16_t *cb, uint16_t *cr) {
    ptrdiff_t done = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    if (size == 3 || size == 4) {
        const int32x4_t half = vdupq_n_s32(HALF);
        const int32x4_t bias = vdupq_n_s32(128);
        for (; done + 8 <= count; done += 8) {
            const uint8_t *p = pixels + done * size;
            uint8x8_t channels[4];
            if (size == 3) {
                const uint8x8x3_t in = vld3_u8(p);
                channels[0] = in.val[0];
                channels[1] = in.val[1];
                channels[2] = in.val[2];
                channels[3] = in.val[0];
            } else {
                const uint8x8x4_t in = vld4_u8(p);
                channels[0] = in.val[0];
                channels[1] = in.val[1];
                channels[2] = in.val[2];
                channels[3] = in.val[3];
            }

            const uint16x8_t r16 = vmovl_u8(channels[red]);
            const uint16x8_t g16 = vmovl_u8(channels[green]);
            const uint16x8_t b16 = vmovl_u8(channels[blue]);

            int32x4_t ylo, cblo, crlo, yhi, cbhi, crhi;
            forward4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r16))),
                     vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g16))),
                     vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16))),
                     &ylo, &cblo, &crlo);
            forward4(vreinterpretq_s32_u32(vmovl_high_u16(r16)),
                     vreinterpretq_s32_u32(vmovl_high_u16(g16)),
                     vreinterpretq_s32_u32(vmovl_high_u16(b16)),
                     &yhi, &cbhi, &crhi);

            vst1q_u16(y + done, vcombine_u16(clamp4(vshrq_n_s32(ylo, 16)),
                                             clamp4(vshrq_n_s32(yhi, 16))));
            vst1q_u16(cb + done, vcombine_u16(
                clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(cblo, half), 16), bias)),
                clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(cbhi, half), 16), bias))));
            vst1q_u16(cr + done, vcombine_u16(
                clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(crlo, half), 16), bias)),
                clamp4(vaddq_s32(vshrq_n_s32(vaddq_s32(crhi, half), 16), bias))));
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

/* Eight boxes an iteration. Adding neighbours into lanes twice as wide is
 * the horizontal half of a box and has room for any sample; the rounding
 * narrowing shift is the `+ 2` and the `>> 2` and the cast. */
void jpeg_accel_box_pairs_neon(const uint16_t *above, const uint16_t *below,
                               ptrdiff_t count, uint16_t *out) {
    ptrdiff_t done = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; done + 8 <= count; done += 8) {
        const uint32x4_t low = vaddq_u32(vpaddlq_u16(vld1q_u16(above + 2 * done)),
                                         vpaddlq_u16(vld1q_u16(below + 2 * done)));
        const uint32x4_t high =
            vaddq_u32(vpaddlq_u16(vld1q_u16(above + 2 * done + 8)),
                      vpaddlq_u16(vld1q_u16(below + 2 * done + 8)));
        vst1q_u16(out + done,
                  vcombine_u16(vrshrn_n_u32(low, 2), vrshrn_n_u32(high, 2)));
    }
#endif
    for (ptrdiff_t i = done; i < count; ++i) {
        const int32_t total = (int32_t)above[2 * i] + above[2 * i + 1] +
                              below[2 * i] + below[2 * i + 1];
        out[i] = (uint16_t)((total + 2) >> 2);
    }
}


/* Eight-bit Y, Cb and Cr, each in its own run, to packed RGB: eight pixels
 * an iteration in 16-bit lanes.
 *
 * The coefficients are split as in the AVX2 kernel, into a whole part that
 * is an add and a fraction that fits a signed word:
 *
 *     R = Y + Cr     + ((26345 * Cr + 32768) >> 16)
 *     B = Y + 2 * Cb + ((-14942 * Cb + 32768) >> 16)
 *     G = Y - Cr     + ((-22554 * Cb + 18734 * Cr + 32768) >> 16)
 *
 * Here the rounded products need no trick: the widening multiply keeps all
 * 32 bits and the rounding narrowing shift is exactly (x + 32768) >> 16. */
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

#if defined(__aarch64__) || defined(_M_ARM64)

static inline int16x8_t rounded(int16x8_t x, int16_t k) {
    return vcombine_s16(vrshrn_n_s32(vmull_n_s16(vget_low_s16(x), k), 16),
                        vrshrn_n_s32(vmull_n_s16(vget_high_s16(x), k), 16));
}

#endif

void jpeg_accel_ycc_rows_to_rgb_neon(const uint8_t *y, const uint8_t *cb,
                                     const uint8_t *cr, ptrdiff_t count,
                                     uint8_t *rgb) {
    ptrdiff_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const int16x8_t bias = vdupq_n_s16(128);
    for (; i + 8 <= count; i += 8) {
        const int16x8_t luma = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(y + i)));
        const int16x8_t u = vsubq_s16(
            vreinterpretq_s16_u16(vmovl_u8(vld1_u8(cb + i))), bias);
        const int16x8_t v = vsubq_s16(
            vreinterpretq_s16_u16(vmovl_u8(vld1_u8(cr + i))), bias);

        const int16x8_t red =
            vaddq_s16(vaddq_s16(luma, v), rounded(v, 26345));
        const int16x8_t blue = vaddq_s16(
            vaddq_s16(luma, vshlq_n_s16(u, 1)), rounded(u, -14942));
        const int16x8_t mixed = vcombine_s16(
            vrshrn_n_s32(vmlal_n_s16(vmull_n_s16(vget_low_s16(u), -22554),
                                     vget_low_s16(v), 18734),
                         16),
            vrshrn_n_s32(vmlal_n_s16(vmull_n_s16(vget_high_s16(u), -22554),
                                     vget_high_s16(v), 18734),
                         16));
        const int16x8_t green = vaddq_s16(vsubq_s16(luma, v), mixed);

        uint8x8x3_t pixels;
        pixels.val[0] = vqmovun_s16(red);
        pixels.val[1] = vqmovun_s16(green);
        pixels.val[2] = vqmovun_s16(blue);
        vst3_u8(rgb + 3 * i, pixels);
    }
#endif
    ycc_rows_to_rgb_scalar(y + i, cb + i, cr + i, count - i, rgb + 3 * i);
}

/* Pixels to eight-bit Y, Cb and Cr, each in its own run, sixteen pixels an
 * iteration.
 *
 * The sums are formed in 32-bit lanes by widening multiplies and are the
 * definition's integers: luma's weights are all positive and fit an
 * unsigned word, and the weight of 32768 in each chroma is a widening
 * shift. The rounding narrow adds the half and drops sixteen bits in one
 * instruction. */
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

#if defined(__aarch64__) || defined(_M_ARM64)

/* Eight pixels, a channel to a register of bytes. */
static inline void forward_bytes8(uint8x8_t r8, uint8x8_t g8, uint8x8_t b8,
                                  uint8_t *y, uint8_t *cb, uint8_t *cr) {
    const uint16x8_t r = vmovl_u8(r8);
    const uint16x8_t g = vmovl_u8(g8);
    const uint16x8_t b = vmovl_u8(b8);

    uint32x4_t lumaLow = vmull_n_u16(vget_low_u16(r), 19595);
    lumaLow = vmlal_n_u16(lumaLow, vget_low_u16(g), 38470);
    lumaLow = vmlal_n_u16(lumaLow, vget_low_u16(b), 7471);
    uint32x4_t lumaHigh = vmull_high_n_u16(r, 19595);
    lumaHigh = vmlal_high_n_u16(lumaHigh, g, 38470);
    lumaHigh = vmlal_high_n_u16(lumaHigh, b, 7471);
    vst1_u8(y, vqmovn_u16(vcombine_u16(vrshrn_n_u32(lumaLow, 16),
                                       vrshrn_n_u32(lumaHigh, 16))));

    /* The chroma in unsigned arithmetic. The 128 a difference is carried
     * about, and the half that rounds it, start the sum, which then never
     * goes below zero: the two subtractions take at most 255 * 32768 from
     * a start of 257 * 32768. So the products are taken away as they
     * come, and one plain narrowing shift is the rounding. The top of the
     * range is 256, which the saturating narrow brings to 255.
     *
     * The channel whose weight is a half is shifted, not multiplied. The
     * cores this runs on multiply in one place and shift in two. */
    const uint32x4_t start = vdupq_n_u32((128u << 16) + 32768u);

    uint32x4_t cbLow = vaddq_u32(start, vshll_n_u16(vget_low_u16(b), 15));
    cbLow = vmlsl_n_u16(cbLow, vget_low_u16(r), 11059);
    cbLow = vmlsl_n_u16(cbLow, vget_low_u16(g), 21709);
    uint32x4_t cbHigh = vaddq_u32(start, vshll_high_n_u16(b, 15));
    cbHigh = vmlsl_high_n_u16(cbHigh, r, 11059);
    cbHigh = vmlsl_high_n_u16(cbHigh, g, 21709);
    vst1_u8(cb, vqmovn_u16(vshrn_high_n_u32(vshrn_n_u32(cbLow, 16), cbHigh, 16)));

    uint32x4_t crLow = vaddq_u32(start, vshll_n_u16(vget_low_u16(r), 15));
    crLow = vmlsl_n_u16(crLow, vget_low_u16(g), 27439);
    crLow = vmlsl_n_u16(crLow, vget_low_u16(b), 5329);
    uint32x4_t crHigh = vaddq_u32(start, vshll_high_n_u16(r, 15));
    crHigh = vmlsl_high_n_u16(crHigh, g, 27439);
    crHigh = vmlsl_high_n_u16(crHigh, b, 5329);
    vst1_u8(cr, vqmovn_u16(vshrn_high_n_u32(vshrn_n_u32(crLow, 16), crHigh, 16)));
}

#endif

void jpeg_accel_rgb_rows_to_ycc_neon(const uint8_t *pixels, int32_t size,
                                     int32_t red, int32_t green, int32_t blue,
                                     ptrdiff_t count, uint8_t *y, uint8_t *cb,
                                     uint8_t *cr) {
    ptrdiff_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    if (size == 3 || size == 4) {
        for (; i + 16 <= count; i += 16) {
            const uint8_t *p = pixels + i * size;
            uint8x16_t channels[4];
            if (size == 3) {
                const uint8x16x3_t in = vld3q_u8(p);
                channels[0] = in.val[0];
                channels[1] = in.val[1];
                channels[2] = in.val[2];
                channels[3] = in.val[0];
            } else {
                const uint8x16x4_t in = vld4q_u8(p);
                channels[0] = in.val[0];
                channels[1] = in.val[1];
                channels[2] = in.val[2];
                channels[3] = in.val[3];
            }
            forward_bytes8(vget_low_u8(channels[red]),
                           vget_low_u8(channels[green]),
                           vget_low_u8(channels[blue]), y + i, cb + i, cr + i);
            forward_bytes8(vget_high_u8(channels[red]),
                           vget_high_u8(channels[green]),
                           vget_high_u8(channels[blue]), y + i + 8, cb + i + 8,
                           cr + i + 8);
        }
    }
#endif
    rgb_rows_to_ycc_scalar(pixels + i * size, size, red, green, blue, count - i,
                           y + i, cb + i, cr + i);
}

/* Two rows of bytes averaged in two by two boxes, sixteen outputs an
 * iteration: a pairwise widening add sums each horizontal pair, and the
 * rounding narrow adds the two and drops two bits. */
void jpeg_accel_box_pairs_bytes_neon(const uint8_t *above, const uint8_t *below,
                                     ptrdiff_t count, uint8_t *out) {
    ptrdiff_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; i + 16 <= count; i += 16) {
        const uint16x8_t low = vaddq_u16(vpaddlq_u8(vld1q_u8(above + 2 * i)),
                                         vpaddlq_u8(vld1q_u8(below + 2 * i)));
        const uint16x8_t high =
            vaddq_u16(vpaddlq_u8(vld1q_u8(above + 2 * i + 16)),
                      vpaddlq_u8(vld1q_u8(below + 2 * i + 16)));
        vst1q_u8(out + i,
                 vcombine_u8(vrshrn_n_u16(low, 2), vrshrn_n_u16(high, 2)));
    }
#endif
    for (; i < count; ++i) {
        out[i] = (uint8_t)((above[2 * i] + above[2 * i + 1] + below[2 * i]
                            + below[2 * i + 1] + 2) >> 2);
    }
}
