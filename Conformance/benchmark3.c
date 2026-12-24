/* benchmark3.c - time one library through the TurboJPEG 3 C ABI
 *
 * benchmark.c again, for what the 2.x API cannot ask for: arithmetic
 * coding, twelve-bit samples, and lossless files. It is a separate program
 * because a libturbojpeg.so.0 from a distribution is usually 2.x and has
 * none of the functions this one calls, so it would not load there at all.
 * benchmark.sh runs it where a libjpeg-turbo 3 has been built to run it
 * against.
 *
 * The same picture, the same rule that each library decodes the file it
 * encoded itself, the same header-then-decompress timing, the same minimum
 * of several runs, and the same line of output a case.
 *
 * The lossy cases must come back resembling what went in, to the same
 * tolerance as benchmark.c allows, scaled to the sample. The lossless
 * cases must come back exactly.
 *
 *   usage: benchmark3 <label>
 */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "turbojpeg.h"

/* The header this is compiled against may be newer than the library it is
 * run against, and where it is, it turns tj3Init into a call that says so,
 * which an older library does not have. The plain function is in every
 * libjpeg-turbo 3. */
#ifdef tj3Init
#undef tj3Init
#endif
tjhandle tj3Init(int initType);

enum { SIDE = 1024, REPS = 10 };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* The picture benchmark.c makes: smooth gradients with texture on top. */
static void picture(unsigned char *rgb) {
    unsigned int state = 0x1234567u;
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            const int noise = (int)(state & 31) - 16;
            const int wave = ((x / 16) ^ (y / 16)) & 1 ? 24 : 0;
            int r = x * 255 / SIDE + noise;
            int g = y * 255 / SIDE + wave + noise / 2;
            int b = (x + y) * 255 / (2 * SIDE) - wave / 2;
            unsigned char *p = rgb + 3 * (y * SIDE + x);
            p[0] = (unsigned char)(r < 0 ? 0 : r > 255 ? 255 : r);
            p[1] = (unsigned char)(g < 0 ? 0 : g > 255 ? 255 : g);
            p[2] = (unsigned char)(b < 0 ? 0 : b > 255 ? 255 : b);
        }
    }
}

struct shape {
    const char *name;
    int precision;
    int subsampling;
    int progressive;
    int arithmetic;
    int lossless;
    int optimize;
};

static int measure(const char *label, const struct shape *shape,
                   const void *pixels, void *out) {
    tjhandle compressor = tj3Init(TJINIT_COMPRESS);
    tjhandle decompressor = tj3Init(TJINIT_DECOMPRESS);
    if (!compressor || !decompressor) {
        fprintf(stderr, "%s: could not create a handle\n", label);
        return 1;
    }
    if (tj3Set(compressor, TJPARAM_SUBSAMP, shape->subsampling) != 0 ||
        tj3Set(compressor, TJPARAM_QUALITY, 85) != 0 ||
        tj3Set(compressor, TJPARAM_PROGRESSIVE, shape->progressive) != 0 ||
        tj3Set(compressor, TJPARAM_ARITHMETIC, shape->arithmetic) != 0 ||
        tj3Set(compressor, TJPARAM_OPTIMIZE, shape->optimize) != 0 ||
        tj3Set(compressor, TJPARAM_LOSSLESS, shape->lossless) != 0 ||
        (shape->lossless && tj3Set(compressor, TJPARAM_LOSSLESSPSV, 1) != 0)) {
        fprintf(stderr, "%s: %s: %s\n", label, shape->name,
                tj3GetErrorStr(compressor));
        return 1;
    }

    unsigned char *jpeg = NULL;
    size_t size = 0;
    double encode = 1e9, decode = 1e9;

    for (int i = 0; i < REPS; ++i) {
        const double start = now();
        int status;
        switch (shape->precision) {
        case 8:
            status = tj3Compress8(compressor, pixels, SIDE, 0, SIDE, TJPF_RGB,
                                  &jpeg, &size);
            break;
        case 12:
            status = tj3Compress12(compressor, pixels, SIDE, 0, SIDE, TJPF_RGB,
                                   &jpeg, &size);
            break;
        default:
            status = tj3Compress16(compressor, pixels, SIDE, 0, SIDE, TJPF_RGB,
                                   &jpeg, &size);
            break;
        }
        if (status != 0) {
            fprintf(stderr, "%s: %s: compress: %s\n", label, shape->name,
                    tj3GetErrorStr(compressor));
            return 1;
        }
        const double elapsed = now() - start;
        if (elapsed < encode) encode = elapsed;
    }

    for (int i = 0; i < REPS; ++i) {
        const double start = now();
        int status = tj3DecompressHeader(decompressor, jpeg, size);
        if (status == 0 &&
            (tj3Get(decompressor, TJPARAM_JPEGWIDTH) != SIDE ||
             tj3Get(decompressor, TJPARAM_JPEGHEIGHT) != SIDE ||
             tj3Get(decompressor, TJPARAM_PRECISION) != shape->precision)) {
            fprintf(stderr, "%s: %s: the header is not the file's\n", label,
                    shape->name);
            return 1;
        }
        if (status == 0) {
            switch (shape->precision) {
            case 8:
                status = tj3Decompress8(decompressor, jpeg, size, out, 0, TJPF_RGB);
                break;
            case 12:
                status = tj3Decompress12(decompressor, jpeg, size, out, 0, TJPF_RGB);
                break;
            default:
                status = tj3Decompress16(decompressor, jpeg, size, out, 0, TJPF_RGB);
                break;
            }
        }
        if (status != 0) {
            fprintf(stderr, "%s: %s: decompress: %s\n", label, shape->name,
                    tj3GetErrorStr(decompressor));
            return 1;
        }
        const double elapsed = now() - start;
        if (elapsed < decode) decode = elapsed;
    }

    /* A decode that returned without writing the picture would be very
     * fast. */
    long error = 0;
    for (long i = 0; i < 3L * SIDE * SIDE; ++i) {
        if (shape->precision == 8) {
            error += labs((long)((const unsigned char *)out)[i] -
                          (long)((const unsigned char *)pixels)[i]);
        } else if (shape->precision == 12) {
            error += labs((long)((const short *)out)[i] -
                          (long)((const short *)pixels)[i]);
        } else {
            error += labs((long)((const unsigned short *)out)[i] -
                          (long)((const unsigned short *)pixels)[i]);
        }
    }
    const double mean = (double)error / (3.0 * SIDE * SIDE);
    const double allowed =
        shape->lossless ? 0.0 : 8.0 * (double)(1 << (shape->precision - 8));
    if (mean > allowed) {
        fprintf(stderr, "%s: %s: round trip is off by %.2f a sample\n", label,
                shape->name, mean);
        return 1;
    }

    const double megapixels = (double)SIDE * SIDE / 1e6;
    printf("%-14s %-10s decode %.4f s %7.2f Mpixel/s   encode %.4f s %7.2f Mpixel/s"
           "   %lu bytes\n",
           label, shape->name, decode, megapixels / decode, encode,
           megapixels / encode, (unsigned long)size);

    tj3Free(jpeg);
    tj3Destroy(compressor);
    tj3Destroy(decompressor);
    return 0;
}

int main(int argc, char **argv) {
    const char *label = argc > 1 ? argv[1] : "library";

    const long count = 3L * SIDE * SIDE;
    unsigned char *rgb = malloc((size_t)count);
    short *twelve = malloc((size_t)count * sizeof(short));
    unsigned short *sixteen = malloc((size_t)count * sizeof(unsigned short));
    void *out = malloc((size_t)count * sizeof(unsigned short));
    if (!rgb || !twelve || !sixteen || !out) {
        return 1;
    }
    picture(rgb);

    /* The same picture at the deeper precisions: each sample with its own
     * high bits repeated below it, so that it spans the whole range and
     * the low bits are not all zero. */
    for (long i = 0; i < count; ++i) {
        twelve[i] = (short)(rgb[i] << 4 | rgb[i] >> 4);
        sixteen[i] = (unsigned short)(rgb[i] << 8 | rgb[i]);
    }

    static const struct shape shapes[] = {
        /* name          bits  sampling    prog  arith  lossless  optimize */
        { "optimized",   8,  TJSAMP_420, 0,    0,     0,        1 },
        { "arith",       8,  TJSAMP_420, 0,    1,     0,        0 },
        { "arith-prog",  8,  TJSAMP_420, 1,    1,     0,        0 },
        { "12bit",       12, TJSAMP_420, 0,    0,     0,        0 },
        { "12bit-prog",  12, TJSAMP_420, 1,    0,     0,        0 },
        { "lossless",    8,  TJSAMP_444, 0,    0,     1,        0 },
        { "lossless16",  16, TJSAMP_444, 0,    0,     1 },
    };

    int status = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        const struct shape *shape = &shapes[i];
        const void *pixels = shape->precision == 8 ? (const void *)rgb
            : shape->precision == 12 ? (const void *)twelve
            : (const void *)sixteen;
        status |= measure(label, shape, pixels, out);
    }

    free(rgb);
    free(twelve);
    free(sixteen);
    free(out);
    return status;
}
