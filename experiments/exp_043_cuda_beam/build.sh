#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
work=$(mktemp -d build/compile.XXXXXX)
trap 'rm -rf "$work"' EXIT
linker=$(command -v g++ || command -v g++-13)
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC --shared --cudart shared dynamics.cu -o "$work/libdynamics.so"
rustc --edition 2021 --crate-type cdylib -O search.rs -C linker="$linker" -L native="$work" -l dylib=dynamics -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$work/libsearch.so"
mv "$work/libdynamics.so" "$work/libsearch.so" build/
