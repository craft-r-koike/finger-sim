#!/usr/bin/env bash
# Linux x86-64 / Ubuntu. Run in a new, dedicated directory. No sudo or global installation.
set -euo pipefail
usage() {
    echo "usage: bash build-febio-linux.sh /absolute/new-directory-without-spaces [--contact|--contact16|--visibility|--visibility16|--quadrature|--section|--trace|--paired|--variation|--compression|--distortion|--precision|--pip]" >&2
    exit 2
}
if [[ $# -lt 1 || $# -gt 2 || $1 != /* || $1 == *[[:space:]]* || -e $1 ]]; then usage; fi
# Patch order is part of the build. The constitutive and two-pass options
# are independent branches after section integration. --pip includes both.
patches=()
if [[ $# == 2 ]]; then
    section=(contact quadrature lattice section)
    case $2 in
        --contact)    patches=(contact) ;;
        --contact16)  patches=(contact contact16) ;;
        --visibility) patches=(contact visibility) ;;
        --visibility16) patches=(contact visibility contact16) ;;
        --quadrature) patches=(contact quadrature lattice) ;;
        --section)    patches=("${section[@]}") ;;
        --trace)      patches=("${section[@]}" trace) ;;
        --paired)     patches=("${section[@]}" paired) ;;
        --variation)  patches=("${section[@]}" paired variation) ;;
        --precision)  patches=("${section[@]}" paired variation precision) ;;
        --compression) patches=("${section[@]}" compression) ;;
        --distortion) patches=("${section[@]}" compression distortion) ;;
        --pip)        patches=("${section[@]}" paired variation precision compression distortion) ;;
        *) usage ;;
    esac
    command -v patch >/dev/null
fi
tools=$(cd "$(dirname "$0")" && pwd)
[[ "$(uname -m)" == x86_64 ]]
for tool in python3 curl tar cmake g++ make sha256sum; do command -v "$tool" >/dev/null; done
mkdir -p "$1"
cd "$1"
mkdir tmp cache
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PIP_CACHE_DIR="$PWD/cache/pip"

curl -fsSL https://codeload.github.com/febiosoftware/FEBio/tar.gz/refs/tags/v4.13 -o src.tar.gz
echo 'efc08104762a05f79b25fb3038bbb0f8ef84a7ae97e897983fc5a98b42e52f31  src.tar.gz' | sha256sum --check
tar xzf src.tar.gz
for name in "${patches[@]}"; do
    case $name in
        section) cp "$tools/febio-4.13-section.hpp" FEBio-4.13/FEBioMech/FSSection.hpp ;;
        visibility) cp "$tools/febio-4.13-visibility.hpp" FEBio-4.13/FEBioMech/FSVisibility.hpp ;;
        variation) cp "$tools/febio-4.13-variation.hpp" FEBio-4.13/FEBioMech/FSVariation.hpp ;;
    esac
    patch --batch --forward --fuzz=0 -p1 -d FEBio-4.13 < "$tools/febio-4.13-$name.patch"
    (cd FEBio-4.13 && sha256sum --check "$tools/febio-4.13-$name.sha256")
done
python3 -m pip install --disable-pip-version-check --ignore-installed --no-deps --only-binary=:all: \
    --prefix "$PWD/intel" intel-openmp==2025.3.0 mkl-include==2025.3.0 mkl-static==2025.3.0
intel="$PWD/intel"
if [[ -d "$intel/local/include" ]]; then intel="$intel/local"; fi
[[ -f "$intel/include/mkl.h" && -f "$intel/lib/libmkl_core.a" && -f "$intel/lib/libiomp5.so" ]]
cmake -S FEBio-4.13 -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/solver" \
    -DSET_DEVCOMMIT=OFF -DUSE_STATIC_STDLIBS=OFF -DUSE_MKL=ON -DMKL_INC="$intel/include" \
    -DMKL_OMP_LIB="$intel/lib/libiomp5.so" -DMKL_LIB_DIR="$intel/lib" \
    -DUSE_ZLIB=OFF -DUSE_MMG=OFF -DUSE_HYPRE=OFF -DUSE_FFTW=OFF -DUSE_NLOPT=OFF \
    -DUSE_LEVMAR=OFF -DUSE_SUPERLU_MT=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed $intel/lib/libiomp5.so"
cmake --build build -j "${BUILD_JOBS:-2}"
cmake --install build
cp "$intel/lib/libiomp5.so" solver/lib/
cp FEBio-4.13/LICENSE solver/LICENSE.FEBio
for name in "${patches[@]}"; do
    case $name in
        section|variation|visibility) cp "$tools/febio-4.13-$name.hpp" solver/ ;;
    esac
    cp "$tools/febio-4.13-$name.patch" "$tools/febio-4.13-$name.sha256" solver/
done
cat > solver/run <<'WRAPPER'
#!/bin/sh
base=$(dirname "$(readlink -f "$0")")
export LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$base/bin/febio4" "$@"
WRAPPER
chmod 755 solver/run
solver/run -info </dev/null > info.txt 2>&1
grep 'FEBio version.*4\.13\.0' info.txt
grep -i 'Default linear solver: pardiso' info.txt
(cd solver && sha256sum bin/febio4 lib/*.so > SHA256SUMS)
if [[ $# == 2 ]]; then
    echo "FEBIO4_CONTACT=$PWD/solver/run"
else
    echo "FEBIO4=$PWD/solver/run"
fi
