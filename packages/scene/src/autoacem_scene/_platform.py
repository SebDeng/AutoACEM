"""What a view's bits depend on besides the package, the preset and the seed: the platform.

A view regenerates bit for bit on the platform that made it; across platforms its spec,
draws, instance tree and visibility labels are the same, and its images differ by
roundings. So every view records the platform it ran on
(``meta["platform"]``), and a dataset manifest records its ``key``.

``platform_info()`` returns, computed once per process:

- ``key``: a short stable name of everything below that can change a view's bits, as
  ``<system>-<machine>-<12 hex digits>``: the system and machine, the C library (glibc's
  version) or the macOS version (Apple's libm ships with it), Python's implementation and
  major.minor version, NumPy's version, its SIMD baseline and the dispatched features it
  actually uses (which ``NPY_DISABLE_CPU_FEATURES`` switches off), the BLAS NumPy was
  built with and the kernels and threads it runs (below), the environment variables
  below, and the CPU model where the BLAS picks its kernels by it unseen: on macOS
  (Accelerate picks per Apple chip) and wherever the BLAS's active kernels cannot be read.
  Not in it: the kernel release, the host, Python's patch release (CPython's float
  arithmetic does not change within a minor version; the full version is recorded), and
  the CPU model where the kernels that run are read and keyed (two CPUs that run the same
  kernels give the same bits).
- ``os`` (system, release, and ``libc`` or ``macos``), ``machine``, ``python`` (the full
  version), ``python_implementation``, ``numpy``;
- ``cpu``: ``model`` (macOS: ``machdep.cpu.brand_string``; Linux: ``/proc/cpuinfo``'s
  model name) and, on macOS, ``family`` (``hw.cpufamily``);
- ``simd``: ``baseline``, ``dispatched`` (what this NumPy can dispatch) and ``active``
  (those the CPU has and the environment left on);
- ``blas``: NumPy's build configuration (name, version, OpenBLAS's configuration string,
  which names the build's target, not the kernels that run) and, read from the loaded
  OpenBLAS itself, ``core`` (the kernels it picked at load time, by CPU unless
  ``OPENBLAS_CORETYPE`` forces them: ``openblas_get_corename``), ``threads``
  (``openblas_get_num_threads``: with more than one, a long dot product sums in another
  order) and ``library`` (its file name); None where the BLAS is not an OpenBLAS this
  process can read (Accelerate, a system BLAS);
- ``env``: ``NPY_DISABLE_CPU_FEATURES``, ``NPY_ENABLE_CPU_FEATURES``, the BLAS thread
  variables and ``OPENBLAS_CORETYPE`` (None where unset).
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import io
import json
import os
import platform
import sys
from typing import Any

import numpy as np

#: The environment variables that choose NumPy's kernels and the BLAS's threads and kernels.
ENV_VARS = (
    "NPY_DISABLE_CPU_FEATURES",
    "NPY_ENABLE_CPU_FEATURES",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_CORETYPE",
)

#: OpenBLAS's exported names carry a prefix and a suffix by build (scipy-openblas64, the
#: NumPy wheels': ``scipy_`` and ``64_``).
_OPENBLAS_PREFIXES = ("scipy_", "")
_OPENBLAS_SUFFIXES = ("64_", "", "_64")


def _simd() -> dict[str, list[str]]:
    try:
        from numpy._core._multiarray_umath import (  # type: ignore[attr-defined]
            __cpu_baseline__,
            __cpu_dispatch__,
            __cpu_features__,
        )
    except ImportError:  # NumPy 1.x
        from numpy.core._multiarray_umath import (  # type: ignore[attr-defined,no-redef]
            __cpu_baseline__,
            __cpu_dispatch__,
            __cpu_features__,
        )
    return {
        "baseline": [str(f) for f in __cpu_baseline__],
        "dispatched": [str(f) for f in __cpu_dispatch__],
        "active": [str(f) for f in __cpu_dispatch__ if __cpu_features__.get(f, False)],
    }


def _mapped_paths(lines: Any) -> set[str]:
    """The files of ``/proc/<pid>/maps`` lines (address, perms, offset, dev, inode, path)."""
    paths = set()
    for line in lines:
        parts = line.split(None, 5)
        if len(parts) == 6 and parts[5].startswith("/"):
            paths.add(parts[5].strip())
    return paths


def _loaded_libraries() -> list[str]:
    """The paths of the shared libraries this process has loaded (Linux: ``/proc/self/maps``;
    macOS: dyld's image list); [] where neither can be read."""
    paths: set[str] = set()
    with contextlib.suppress(Exception):
        if sys.platform.startswith("linux"):
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
                paths = _mapped_paths(maps)
        elif sys.platform == "darwin":
            dyld = ctypes.CDLL(None)
            dyld._dyld_get_image_name.restype = ctypes.c_char_p
            dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
            for i in range(int(dyld._dyld_image_count())):
                name = dyld._dyld_get_image_name(i)
                if name:
                    paths.add(name.decode("utf-8", "replace"))
    return sorted(paths)


def _openblas_symbol(lib: ctypes.CDLL, name: str) -> Any:
    for prefix in _OPENBLAS_PREFIXES:
        for suffix in _OPENBLAS_SUFFIXES:
            with contextlib.suppress(AttributeError):
                return getattr(lib, f"{prefix}{name}{suffix}")
    return None


def _openblas() -> dict[str, Any]:
    """The kernels (``core``) and threads the loaded OpenBLAS runs, read from it, and its
    file name; None each where no OpenBLAS is loaded or it cannot be read."""
    out: dict[str, Any] = {"core": None, "threads": None, "library": None}
    for path in _loaded_libraries():
        if "openblas" not in os.path.basename(path).lower():
            continue
        with contextlib.suppress(Exception):
            # already loaded by NumPy: RTLD_NOLOAD returns that copy, and never loads one
            lib = ctypes.CDLL(path, mode=getattr(os, "RTLD_NOLOAD", 0))
            corename = _openblas_symbol(lib, "openblas_get_corename")
            threads = _openblas_symbol(lib, "openblas_get_num_threads")
            if corename is None:
                continue
            corename.restype, corename.argtypes = ctypes.c_char_p, []
            core = corename()
            out["core"] = core.decode("utf-8", "replace").strip() if core else None
            if threads is not None:
                threads.restype, threads.argtypes = ctypes.c_int, []
                out["threads"] = int(threads())
            out["library"] = os.path.basename(path)
            break
    return out


def _blas() -> dict[str, Any]:
    out: dict[str, Any] = {"name": None, "version": None, "openblas_config": None}
    # a record, never a reason to fail a view: what cannot be read stays None
    with contextlib.suppress(Exception), contextlib.redirect_stdout(io.StringIO()):
        config = np.show_config(mode="dicts")
        blas = (config or {}).get("Build Dependencies", {}).get("blas", {})
        out["name"] = blas.get("name")
        out["version"] = blas.get("version")
        out["openblas_config"] = blas.get("openblas configuration")
    out.update(_openblas())
    return out


def _sysctl(name: str) -> bytes | None:
    """The raw value of macOS's ``sysctlbyname(name)``, or None."""
    with contextlib.suppress(Exception):
        libc = ctypes.CDLL(None)
        size = ctypes.c_size_t(0)
        if libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) != 0:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0) != 0:
            return None
        return buf.raw[: size.value]
    return None


def _cpu() -> dict[str, Any]:
    out: dict[str, Any] = {"model": None}
    if sys.platform == "darwin":
        brand = _sysctl("machdep.cpu.brand_string")
        if brand:
            out["model"] = brand.split(b"\0", 1)[0].decode("utf-8", "replace").strip() or None
        family = _sysctl("hw.cpufamily")
        out["family"] = int.from_bytes(family, "little") if family else None
    else:
        with contextlib.suppress(Exception), open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                field, _, value = line.partition(":")
                if field.strip().lower() in ("model name", "cpu model", "hardware"):
                    out["model"] = value.strip() or None
                    break
    if out["model"] is None:
        out["model"] = platform.processor() or None
    return out


def _os() -> dict[str, Any]:
    out: dict[str, Any] = {"system": platform.system(), "release": platform.release()}
    if sys.platform == "darwin":
        out["macos"] = platform.mac_ver()[0]
    else:
        lib, version = platform.libc_ver()
        out["libc"] = f"{lib} {version}".strip() or None
    return out


def _collect() -> dict[str, Any]:
    """Everything ``platform_info`` records but the key."""
    return {
        "os": _os(),
        "machine": platform.machine(),
        "cpu": _cpu(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "simd": _simd(),
        "blas": _blas(),
        "env": {k: os.environ.get(k) for k in ENV_VARS},
    }


def _key(info: dict[str, Any]) -> str:
    """The ``key`` of a ``_collect()`` record (module docstring)."""
    system = info["os"]["system"]
    blas = info["blas"]
    # the CPU where the BLAS picks kernels by it unseen: Accelerate's per Apple chip, an
    # OpenBLAS (or another BLAS) whose active kernels this process cannot read
    cpu_keyed = system == "Darwin" or blas.get("core") is None
    minor = ".".join(str(info["python"]).split(".")[:2])
    keyed = {
        "system": system,
        "machine": info["machine"],
        "libm": info["os"].get("libc") or info["os"].get("macos"),
        "python": [info["python_implementation"], minor],
        "numpy": info["numpy"],
        "simd": [info["simd"]["baseline"], info["simd"]["active"]],
        "blas": [blas.get(k) for k in ("name", "version", "openblas_config", "core", "threads")],
        "cpu": [info["cpu"].get("model"), info["cpu"].get("family")] if cpu_keyed else None,
        "env": info["env"],
    }
    digest = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()[:12]
    return f"{str(system or 'unknown').lower()}-{info['machine'] or 'unknown'}-{digest}"


@functools.lru_cache(maxsize=1)
def _info() -> str:
    info = _collect()
    return json.dumps({"key": _key(info), **info}, sort_keys=True)


def platform_info() -> dict[str, Any]:
    """The platform this process runs on, and its ``key`` (module docstring); computed
    once per process, a fresh copy each call."""
    return json.loads(_info())
