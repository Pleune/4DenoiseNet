#!/usr/bin/env bash
# Activate a python that can import REAL torch in this environment.
#
# Why this exists
# ---------------
# `flake.nix` pins torch 2.10.0+xpu (an Intel XPU wheel) and pulls in the whole
# oneAPI runtime, but its `nix build` of the devShell compiles ~40 unrelated
# python packages from source (opencv, astropy, av, grpcio, ...), and the
# `pkgs.fetchurl` copy of the wheel in the store is TRUNCATED (244 MB of a real
# 787 MB file -- `unzip` and python's `zipfile` both call it corrupt).
#
# So instead: download the real wheel once, unpack it, add its directory to
# PYTHONPATH, and add the oneAPI + libstdc++ libraries it links against to
# LD_LIBRARY_PATH.  Everything here came from the nix store or
# download.pytorch.org; nothing is built.
#
# Usage
# -----
#   source tools/torch_env.sh          # exports PYTHONPATH/LD_LIBRARY_PATH
#   python -c 'import torch; print(torch.__version__)'
#
# NOTE: the network/XPU device is NOT visible in every environment.  This script
# only guarantees that `import torch` works and that CPU computation does; check
# `torch.xpu.is_available()` before promising GPU training.

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"

TORCH_DIR="${FOURDENOISE_TORCH_DIR:-/tmp/td/ext}"
WHEEL_URL="https://download.pytorch.org/whl/xpu/torch-2.10.0%2Bxpu-cp312-cp312-linux_x86_64.whl"

# A python with torch's pure-python deps (typing_extensions, sympy, networkx,
# jinja2, filelock, fsspec, setuptools) -- none of them have compiled bits.
DEP_PY="${FOURDENOISE_DEP_PY:-/tmp/pyenv-tt/bin/python3}"

if [ ! -d "$TORCH_DIR/torch" ]; then
  echo "torch not unpacked at $TORCH_DIR; fetching (~790 MB)..." >&2
  mkdir -p "$TORCH_DIR"
  WHEEL="$TORCH_DIR/torch-xpu.whl"
  [ -f "$WHEEL" ] || curl -fsSL -o "$WHEEL" "$WHEEL_URL" || {
    echo "download failed; set FOURDENOISE_TORCH_DIR to an existing unpacked copy" >&2
    return 1 2>/dev/null || exit 1
  }
  "${FOURDENOISE_PY:-python3}" - "$WHEEL" "$TORCH_DIR" <<'PY' || return 1 2>/dev/null
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])
print("unpacked torch into", sys.argv[2])
PY
fi

# torch links against libsycl/libOpenCL (from the oneAPI runtime) and
# libstdc++ (from gcc), both of which are in the nix store.  Resolve them by
# glob rather than hardcoding a hash, since the store paths move between nixpkgs
# revisions.
_oneapi="$(ls -d /nix/store/*-intel-oneapi-runtime-2025.3 2>/dev/null | head -1)"
_gcclib="$(ls -d /nix/store/*-gcc-*-lib/lib 2>/dev/null | head -1)"

export PYTHONPATH="$TORCH_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${_oneapi:+$_oneapi/lib}${_gcclib:+:$_gcclib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ -x "$DEP_PY" ] && [ "${VIRTUAL_ENV:-}" = "" ]; then
  # Put the dep interpreter's bin first so `python` resolves to it.
  PATH="$(dirname "$DEP_PY"):$PATH"
  export PATH
fi

echo "torch env: torch dir $TORCH_DIR" >&2
echo "           python    $(command -v python3 || command -v python)" >&2
echo "           oneapi    ${_oneapi:-<missing>}" >&2
