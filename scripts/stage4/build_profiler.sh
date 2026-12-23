#!/bin/bash
# Build into a new private directory. Reference the installed runtime in place.
set -euo pipefail
: "${WEDGE_CUPTI_ROOT:?set WEDGE_CUPTI_ROOT to the qualified cuda_cupti installation}"
: "${WEDGE_CUDA_ROOT:?set WEDGE_CUDA_ROOT to the CUDA target directory}"
target=$1
source_file="$(dirname "$(realpath "$0")")/cuda_trace.cpp"
library=$(realpath "$WEDGE_CUPTI_ROOT/lib/libcupti.so.12")
echo "fccdc5fcc7c32f8cf4b3ed9b17f7f187a185a6fa0a5bcc06e3434cbd1687c808  $library" | sha256sum -c -
umask 077
mkdir -m 700 "$target"
ln -s "$library" "$target/libcupti.so.12"
g++ -O2 -Wall -Wextra -std=c++17 -fPIC -shared -pthread \
    -I"$WEDGE_CUPTI_ROOT/include" -I"$WEDGE_CUDA_ROOT/include" "$source_file" \
    -L"$target" -Wl,--disable-new-dtags,-rpath,'$ORIGIN' -l:libcupti.so.12 \
    -o "$target/wedge-trace.so"
sha256sum "$source_file" "$target/wedge-trace.so" "$library"
ldd "$target/wedge-trace.so"
