/* benchmark.c - time one library through the TurboJPEG C ABI
 *
 * The same program measures this library and libjpeg-turbo, and which one it
 * measures is decided by the dynamic linker: it is linked against
 * libturbojpeg.so.0 and runs against whichever the loader finds first. That
 * is the only comparison between the two that is like for like, because it
 * is the one a program switching from one to the other would experience.
 *
 * It uses the 2.x API and nothing later, since that is what every
 * libturbojpeg.so.0 a distribution ships has.
 *
 * Each library decodes the file it encoded itself. The two files are not the
 * same bytes — the tables and rounding differ — but they are the same picture
 * at the same quality and sampling, and their sizes are printed so that a
 * difference in the work asked of the decoder is visible.
 *
 * Decoding is timed as header-then-decompress, the documented pattern, and
 * not as the decompress call alone.
 *
 * Times are the minimum of several runs, as in the Swift benchmark and for
 * the same reason: on a shared machine the minimum is the run that was
 * interrupted least, and the mean is a measurement of the interruptions.
 *
 *   usage: benchmark <label>
 */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "turbojpeg.h"

enum { SIDE = 1024, REPS = 20 };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Smooth gradients with texture on top: enough low-frequency content to code
 * like a photograph and enough detail that the entropy coder has work to do.
 * Deterministic, so both libraries are handed the same pixels. */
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

static int measure(const char *label, const char *name, int subsampling,
                   int flags, const unsigned char *rgb, unsigned char *out) {
    tjhandle compressor = tjInitCompress();
    tjhandle decompressor = tjInitDecompress();
    if (!compressor || !decompressor) {
        fprintf(stderr, "%s: could not create a handle\n", label);
        return 1;
    }

    unsigned char *jpeg = NULL;
    unsigned long size = 0;
    double encode = 1e9, decode = 1e9;

    for (int i = 0; i < REPS; ++i) {
        const double start = now();
        if (tjCompress2(compressor, rgb, SIDE, 0, SIDE, TJPF_RGB, &jpeg, &size,
                        subsampling, 85, flags) != 0) {
            fprintf(stderr, "%s: compress: %s\n", label, tjGetErrorStr());
            return 1;
        }
        const double elapsed = now() - start;
        if (elapsed < encode) encode = elapsed;
    }

    for (int i = 0; i < REPS; ++i) {
        int width = 0, height = 0, sampling = 0, colorspace = 0;
        const double start = now();
        if (tjDecompressHeader3(decompressor, jpeg, size, &width, &height,
                                &sampling, &colorspace) != 0 ||
            width != SIDE || height != SIDE ||
            tjDecompress2(decompressor, jpeg, size, out, SIDE, 0, SIDE,
                          TJPF_RGB, 0) != 0) {
            fprintf(stderr, "%s: decompress: %s\n", label, tjGetErrorStr());
            return 1;
        }
        const double elapsed = now() - start;
        if (elapsed < decode) decode = elapsed;
    }

    /* A decode that returned without writing the picture would be very fast.
     * The round trip has to resemble what went in. */
    long error = 0;
    for (long i = 0; i < 3L * SIDE * SIDE; ++i) {
        error += labs((long)out[i] - (long)rgb[i]);
    }
    const double mean = (double)error / (3.0 * SIDE * SIDE);
    if (mean > 8.0) {
        fprintf(stderr, "%s: round trip is off by %.2f a sample\n", label, mean);
        return 1;
    }

    const double megapixels = (double)SIDE * SIDE / 1e6;
    printf("%-14s %-10s decode %.4f s %7.2f Mpixel/s   encode %.4f s %7.2f Mpixel/s"
           "   %lu bytes\n",
           label, name, decode, megapixels / decode, encode, megapixels / encode,
           size);

    tjFree(jpeg);
    tjDestroy(compressor);
    tjDestroy(decompressor);
    return 0;
}

int main(int argc, char **argv) {
    const char *label = argc > 1 ? argv[1] : "library";

    unsigned char *rgb = malloc(3 * SIDE * SIDE);
    unsigned char *out = malloc(3 * SIDE * SIDE);
    if (!rgb || !out) {
        return 1;
    }
    picture(rgb);

    int status = 0;
    status |= measure(label, "4:2:0", TJSAMP_420, 0, rgb, out);
    status |= measure(label, "4:4:4", TJSAMP_444, 0, rgb, out);

    /* Progressive, which is as far from the common case as the 2.x API
     * reaches: arithmetic coding, twelve-bit samples and lossless files can
     * only be asked for through the 3.x API, which a libturbojpeg.so.0 from
     * a distribution does not have. The flag is given to the compressor
     * alone; a decompressor finds out from the file. */
    status |= measure(label, "4:2:0-prog", TJSAMP_420, TJFLAG_PROGRESSIVE, rgb, out);
    status |= measure(label, "4:4:4-prog", TJSAMP_444, TJFLAG_PROGRESSIVE, rgb, out);

    free(rgb);
    free(out);
    return status;
}
