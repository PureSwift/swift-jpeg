#!/bin/sh
# benchmark.sh - time this library beside libjpeg-turbo, through the C ABI
#
# One C program, run twice. It is linked against libturbojpeg.so.0, so with
# the build directory first on the loader's path it runs against this
# library, and without it against whatever the system has installed. Nothing
# else differs between the two runs: not the program, not the compiler flags,
# not the pixels.
#
# The second run happens only where a system libturbojpeg.so.0 exists. Where
# there is none this prints this library's figures and says so, and that is
# not a failure — the comparison is extra, and a machine without the other
# library is not broken.
#
# A second program, benchmark3.c, times what only the 3.x API can ask for:
# arithmetic coding, twelve-bit samples, lossless files. A distribution's
# libturbojpeg.so.0 is usually 2.x and cannot run it, so it runs only when
# TURBOJPEG3_DIR names a directory holding a libjpeg-turbo 3 built for the
# purpose, against that and against this library, and its cases join the
# others below.
#
# Nothing here fails on a time. See the note on the performance job in
# .github/workflows/ci.yml for why.
#
#   usage: Conformance/benchmark.sh [build-directory]

set -e

root=$(cd "$(dirname "$0")/.." && pwd)
build="${1:-$root/.build/conformance}"

cc="${CC:-cc}"
command -v "$cc" >/dev/null || cc=clang
command -v "$cc" >/dev/null || { echo "no C compiler found; set CC" >&2; exit 1; }

cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSWIFT_JPEG_BUILD_C_ABI=ON >/dev/null
cmake --build "$build" >/dev/null

"$cc" -std=c99 -O2 -Wall -Wextra \
    -I "$root/Sources/CTurboJPEG/include" \
    -o "$build/benchmark" "$root/Conformance/benchmark.c" \
    -L "$build" -lturbojpeg
if [ -n "$TURBOJPEG3_DIR" ]; then
    "$cc" -std=c99 -O2 -Wall -Wextra \
        -I "$root/Sources/CTurboJPEG/include" \
        -o "$build/benchmark3" "$root/Conformance/benchmark3.c" \
        -L "$build" -lturbojpeg
fi

ours="$build/benchmark.ours.txt"
theirs="$build/benchmark.theirs.txt"

# The other library is the loader's default, unless TURBOJPEG_DIR names a
# directory holding one — for a machine where it is unpacked and not
# installed.
#
# Asking the loader, not looking in directories: where a distribution puts
# the library varies, and the loader's answer is the one that decides what
# the second run would actually measure.
if [ -n "$TURBOJPEG_DIR" ]; then
    other="$TURBOJPEG_DIR"
elif [ -n "$TURBOJPEG3_DIR" ] && ! { command -v ldconfig >/dev/null && ldconfig -p | grep -q 'libturbojpeg\.so\.0'; }; then
    # No other to run the first program against but the one built for the
    # second, which has the 2.x API as well.
    other="$TURBOJPEG3_DIR"
elif command -v ldconfig >/dev/null && ldconfig -p | grep -q 'libturbojpeg\.so\.0'; then
    other=""
else
    LD_LIBRARY_PATH="$build" DYLD_LIBRARY_PATH="$build" "$build/benchmark" swift-jpeg
    echo "no system libturbojpeg.so.0; libjpeg-turbo was not measured"
    exit 0
fi

# What ran them. A ratio depends on the processor more than a time does:
# the two libraries lean on different instructions, and a runner is whatever
# machine the pool handed out.
if [ -r /proc/cpuinfo ]; then
    echo "processor      $(sed -n 's/^model name[^:]*: *//p; s/^CPU part[^:]*: */part /p' /proc/cpuinfo | head -1)"
fi

# Three rounds, the two libraries taking turns, and each case keeps its best
# time. One round is already a minimum of twenty runs, but twenty runs take a
# third of a second, and a neighbour on a shared machine can be busy for
# longer than that. Taking turns means such a spell has to recur in every
# round, at the same case, to reach the ratio.
: > "$ours"
: > "$theirs"
for round in 1 2 3; do
    LD_LIBRARY_PATH="$build" DYLD_LIBRARY_PATH="$build" "$build/benchmark" swift-jpeg | tee -a "$ours"
    LD_LIBRARY_PATH="$other" "$build/benchmark" libjpeg-turbo | tee -a "$theirs"
    if [ -n "$TURBOJPEG3_DIR" ]; then
        LD_LIBRARY_PATH="$build" DYLD_LIBRARY_PATH="$build" "$build/benchmark3" swift-jpeg | tee -a "$ours"
        LD_LIBRARY_PATH="$TURBOJPEG3_DIR" "$build/benchmark3" libjpeg-turbo-3 | tee -a "$theirs"
    fi
done

# The figure that matters: how fast this library is as a fraction of the
# other, case by case. 1.00 is parity and the aim is 0.90.
#
# This is the one thing here that can fail. A time on a shared machine means
# little, but both libraries were just timed within the same few seconds, so
# their ratio is steady — and benchmark.floor records, for each case, a ratio
# this library has already reached. Falling below 85% of that is a
# regression and not noise. The floor only ever goes up, by hand, when a
# change has earned it.
echo
awk -v arch="$(uname -m)" -v floors="$root/Conformance/benchmark.floor" '
    BEGIN {
        while ((getline line < floors) > 0) {
            if (line ~ /^#/ || line == "") continue
            split(line, f, " ")
            floor[f[1] " " f[2] " " f[3]] = f[4]
        }
    }
    # label case "decode" seconds "s" rate "Mpixel/s" "encode" seconds ...
    FNR == NR {
        if (!($2 in decode) || $4 < decode[$2]) decode[$2] = $4
        if (!($2 in encode) || $9 < encode[$2]) encode[$2] = $9
        next
    }
    {
        if (!($2 in theirDecode)) order[++cases] = $2
        if (!($2 in theirDecode) || $4 < theirDecode[$2]) theirDecode[$2] = $4
        if (!($2 in theirEncode) || $9 < theirEncode[$2]) theirEncode[$2] = $9
    }
    function report(name, direction, ratio,    key, verdict) {
        key = arch " " name " " direction
        verdict = ""
        if (key in floor) {
            verdict = sprintf("  (floor %.2f)", floor[key])
            if (ratio < 0.85 * floor[key]) {
                verdict = verdict "  REGRESSED"
                failed = 1
            }
        }
        printf "ratio          %-10s %s %.2f of libjpeg-turbo%s\n", name, direction, ratio, verdict
    }
    END {
        for (i = 1; i <= cases; ++i) {
            report(order[i], "decode", theirDecode[order[i]] / decode[order[i]])
            report(order[i], "encode", theirEncode[order[i]] / encode[order[i]])
        }
        exit failed
    }
' "$ours" "$theirs"
