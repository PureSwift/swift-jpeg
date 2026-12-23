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

LD_LIBRARY_PATH="$build" DYLD_LIBRARY_PATH="$build" "$build/benchmark" swift-jpeg

# Asking the loader, not looking in directories: where a distribution puts
# the library varies, and the loader's answer is the one that decides what
# the second run would actually measure.
if command -v ldconfig >/dev/null && ldconfig -p | grep -q 'libturbojpeg\.so\.0'; then
    "$build/benchmark" libjpeg-turbo
else
    echo "no system libturbojpeg.so.0; libjpeg-turbo was not measured"
fi
