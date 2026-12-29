#!/usr/bin/env bash
# Build only the local numerical kernels in a fresh directory. No system changes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: bash tools/sheath/build.sh /path/to/new/build}
sdk=${FEBIO_CONTACT_ROOT:-"$HOME/.local/opt/fingersim/febio-4.13-contact-r5"}
eigen=${EIGEN_DIR:-/usr/include/eigen3}
cxx=${CXX:-c++}
if [[ ! -f "$sdk/include/FEBioMech/FESlidingElasticInterface.h" || ! -f "$sdk/lib/libnumcore.so" || ! -f "$sdk/lib/libiomp5.so" ]]; then
  echo 'Set FEBIO_CONTACT_ROOT to the FEBio 4.13 contact R5 installation (see README.md).' >&2
  exit 2
fi
if [[ ! -f "$eigen/Eigen/Dense" ]]; then
  echo 'Set EIGEN_DIR to the directory containing Eigen/Dense.' >&2
  exit 2
fi
if ! cmp -s "$here/../febio-4.13-contact.patch" "$sdk/febio-4.13-contact.patch"; then
  echo 'The installed FEBio contact patch does not match this project.' >&2
  exit 2
fi
mkdir "$out"
out=$(cd "$out" && pwd)
sdk=$(cd "$sdk" && pwd)
flags=(-std=c++17 -shared -fPIC -DNDEBUG)
"$cxx" "${flags[@]}" -O3 -march=native -DEIGEN_NO_DEBUG -I"$eigen" "$here/kernel.cpp" -L"$sdk/lib" -lnumcore -lfecore -liomp5 -o "$out/safe.so"
"$cxx" "${flags[@]}" -O3 -march=native -DEIGEN_NO_DEBUG -I"$eigen" "$here/bounds.cpp" -o "$out/bounds.so"
"$cxx" "${flags[@]}" -O2 -I"$sdk/include" "$here/profile.cpp" -L"$sdk/lib" -lfebiomech -lfecore -liomp5 -o "$out/profile.so"
{
  printf 'export LD_LIBRARY_PATH=%q:${LD_LIBRARY_PATH:-}\n' "$sdk/lib"
  printf 'export FINGERSIM_CONTACT_KERNEL=%q\n' "$out/safe.so"
  printf 'export SHEATH_BOUNDS=%q\n' "$out/bounds.so"
  printf 'export SHEATH_PROFILE=%q\n' "$out/profile.so"
  printf 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1\n'
} > "$out/env.sh"
printf 'source %q\n' "$out/env.sh"
