"""Optional CuPy backend — one lazy seam for every GPU-capable helper.

CORAL's GPU array paths (mean_marker's reduction, the cell-centroid
reduction) are **opt-in** and torch-free: they run on CuPy when a caller
names a CUDA device, and on NumPy otherwise. This module is the single
place that decides which, so the policy lives in one file rather than
being re-derived per call site.

Two properties matter here.

**The import is lazy.** ``import cupy`` is a large extension module, and
``coral.features`` (imported by every CLI command) pulls in the encoders
eagerly — so an import at module scope would tax every ``coral`` run on a
machine that merely *has* CuPy, whether or not a GPU was asked for.
:func:`cupy_module` imports on first call and memoises, so the cost is
paid only by a caller that actually requested a GPU.

**The CUDA major is never probed.** Whichever CuPy the environment
provides is the one used, whether it came from the ``gpu-cu12`` /
``gpu-cu13`` extras or was already present (e.g. a RAPIDS stack). Nothing
here inspects a wheel name or asserts a CUDA version.

Deliberately **not** built on :func:`coral.utils.device.resolve_device`:
that imports torch for any non-CPU spec, and these paths are the
torch-free ones.
"""

from __future__ import annotations

import re
from contextlib import AbstractContextManager, nullcontext
from typing import Any

__all__ = [
    "CUPY_INSTALL_MSG",
    "cupy_module",
    "device_context",
    "resolve_backend",
]

_CUDA_SPEC = re.compile(r"^cuda(?::(\d+))?$")

# Sentinel distinguishing "not yet attempted" from "attempted, absent".
_UNSET = object()
_CUPY: Any = _UNSET

CUPY_INSTALL_MSG = (
    "This GPU path needs CuPy, which is not installed. Install the extra "
    "matching this machine's CUDA major — `pip install 'coral[gpu-cu12]'` "
    "(CUDA 12) or `pip install 'coral[gpu-cu13]'` (CUDA 13) — or use an "
    "environment that already provides CuPy (e.g. a RAPIDS stack). Pass "
    "device='cpu' to run the NumPy path instead."
)


def cupy_module() -> Any:  # noqa: ANN401 — the cupy module, or None
    """The CuPy module, or ``None`` when it is not installed.

    Imports on first call and memoises the outcome (including the
    failure), so repeated calls are free and no import happens until a
    caller actually asks for a GPU.

    Returns:
        The ``cupy`` module, or ``None``.

    Example:
        >>> cupy_module() is cupy_module()  # memoised either way
        True
    """
    global _CUPY  # noqa: PLW0603 — module-level memo is the point
    if _CUPY is _UNSET:
        try:
            import cupy  # noqa: PLC0415 — lazy by design
        except ImportError:  # pragma: no cover — the CPU-only install
            _CUPY = None
        else:  # pragma: no cover — only where CuPy is installed
            _CUPY = cupy
    return _CUPY


def resolve_backend(device: str | None) -> tuple[bool, int | None]:
    """Resolve a device spec to ``(use_gpu, gpu_index)``.

    A ``None`` index means "CuPy's current device" — used for a bare
    ``"cuda"``, so an ambient ``cupy.cuda.Device`` context or
    ``CUDA_VISIBLE_DEVICES`` is respected rather than overridden with 0.

    Args:
        device: ``None`` / ``"cpu"`` / ``"mps"`` for NumPy; ``"cuda"`` or
            ``"cuda:N"`` for CuPy; ``"auto"`` for CuPy when importable,
            else NumPy. Case-insensitive.

    Returns:
        ``(use_gpu, gpu_index)``.

    Raises:
        ImportError: If a CUDA device is requested but CuPy is absent.
        ValueError: If the spec is unrecognised.

    Example:
        >>> resolve_backend(None)
        (False, None)
        >>> resolve_backend("CPU")
        (False, None)
        >>> resolve_backend("cuda:1")  # doctest: +SKIP
        (True, 1)
        >>> resolve_backend("tpu")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ValueError: unknown device 'tpu' (expected ...)
    """
    spec = (device or "cpu").strip().lower()
    if spec in ("cpu", "mps"):
        return False, None
    if spec == "auto":
        return (cupy_module() is not None), None
    match = _CUDA_SPEC.match(spec)
    if match is None:
        msg = (
            f"unknown device {device!r} "
            "(expected 'cpu', 'cuda', 'cuda:N', or 'auto')"
        )
        raise ValueError(msg)
    if cupy_module() is None:
        raise ImportError(CUPY_INSTALL_MSG)
    index = match.group(1)
    return True, None if index is None else int(index)


def device_context(
    use_gpu: bool, gpu_id: int | None
) -> AbstractContextManager[Any]:
    """Enter GPU ``gpu_id``; a no-op on NumPy or on the current device.

    Args:
        use_gpu: Whether the CuPy backend was selected.
        gpu_id: The GPU index, or ``None`` for CuPy's current device.

    Returns:
        A context manager to wrap the compute in.

    Example:
        >>> with device_context(False, None):
        ...     pass
    """
    cupy = cupy_module() if use_gpu else None
    if cupy is None or gpu_id is None:
        return nullcontext()
    return cupy.cuda.Device(gpu_id)  # pragma: no cover — needs a GPU
