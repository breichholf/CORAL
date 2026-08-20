"""``MeanMarkerExtractor`` — per-marker mean intensity (no ML deps).

The authoritative baseline (Andrew, original author; reproduces
``kronos/image/spatial_image.py::run_mean_intensity_marker_extraction``)
is, per marker::

    mean = sum_nonzero(patch / scaling_factor) / (eps + count_nonzero)
         = raw_mean_nonzero / scaling_factor      # eps = 1e-6

The patch is first normalised by the image's dtype ``scaling_factor``
(``uint8 -> 255``, ``uint16 -> 65535``, float ``-> 1``, already
normalised — see :mod:`coral.dtypes`), then averaged over its **non-zero**
pixels (NOT the box area). One formula serves grid + cell:
the grid-vs-cell difference is purely the patch handed in (raw box vs
neighbour/background-masked), per ``CoralSlide.encode_features``.

**Two backends.** The default is NumPy and is bit-identical to the
baseline above. Passing ``device="cuda"`` selects an opt-in CuPy
reduction (see :meth:`MeanMarkerExtractor.forward`), which reduces in the
**integer domain** — it sums the raw pixels into a ``float64``
accumulator and divides by ``scaling_factor`` once, instead of scaling
every pixel first. That is a different rounding path, so GPU output is
**not** last-ULP identical to the NumPy baseline; it differs by ~1e-16
relative, and is in fact the more accurate of the two (integer sums are
exact in ``float64`` below 2**53). The backend that produced a feature
array is recorded in its ``.zattrs`` as ``compute_backend``.

CuPy is optional and imported softly: any CuPy provides it, whether from
the ``gpu-cu12`` / ``gpu-cu13`` extras or already present in the
environment (e.g. a RAPIDS stack).
"""

from __future__ import annotations

import re
from contextlib import AbstractContextManager, nullcontext
from typing import Any, ClassVar

import numpy as np

from coral.dtypes import scaling_factor
from coral.features import register
from coral.features.base import CoralEncoder

# Soft import: the CUDA major is fixed by whichever CuPy the environment
# provides, so never probe for a wheel name or assert a CUDA version.
try:  # pragma: no cover — only importable where CuPy is installed
    import cupy as _cp
except ImportError:  # pragma: no cover — the default, CPU-only install
    _cp = None

_EPS = 1e-6

_CUDA_SPEC = re.compile(r"^cuda(?::(\d+))?$")

_INSTALL_MSG = (
    "mean_marker's GPU path needs CuPy, which is not installed. Install "
    "the extra matching this machine's CUDA major — "
    "`pip install 'coral[gpu-cu12]'` (CUDA 12) or "
    "`pip install 'coral[gpu-cu13]'` (CUDA 13) — or use an environment "
    "that already provides CuPy (e.g. a RAPIDS stack). Pass device='cpu' "
    "to run the NumPy reduction instead."
)


@register("mean_marker")
class MeanMarkerExtractor(CoralEncoder):
    """Per-marker mean over non-zero pixels of the dtype-normalised patch.

    Marker-agnostic, no model. Output is ``(n_patches, n_markers)`` — each
    patch's per-marker ``raw_mean_nonzero / scaling_factor``, where
    ``scaling_factor`` is read from the patch dtype (uint16 -> 65535).

    ``scale = False``: the patcher hands it the **raw** box and mean_marker
    does the divide itself in ``float64`` (its reduction's numerical
    precision, which the bit-exact tie-out depends on). :meth:`transform`
    is that float64 divide; :meth:`forward` is the nonzero mean.

    Construct with ``device="cuda"`` (or ``"cuda:N"``) for the opt-in CuPy
    reduction — see the module docstring for how its rounding differs. The
    default stays on NumPy, so stored features are reproducible unless a
    GPU is asked for explicitly.

    Example:
        >>> import numpy as np
        >>> ext = MeanMarkerExtractor()
        >>> # 1 marker, 2x2 uint16 box, two zero pixels: sum 6 / count 2.
        >>> patch = np.array([[[2, 0], [4, 0]]], dtype="uint16")
        >>> out = np.asarray(ext.encode(patch[None], ["m"]))
        >>> float(round(out[0, 0] * 65535, 3))  # nonzero mean 3.0, /65535
        3.0
        >>> ext.backend
        'numpy'
    """

    name: ClassVar[str] = "mean_marker"
    # One value per marker -> stored as the array
    # features/<slug>/mean_marker/<variant> with dims (patch, marker).
    # Every encoder declares one logical output named "features"; the
    # trailing dim names the semantics ("marker" here, "feature" for CLS
    # encoders). The encoder + marker variant in the path disambiguate
    # which run produced it.
    output_schema: ClassVar[dict[str, tuple[str, ...]]] = {
        "features": ("marker",),
    }
    # The patcher gives raw pixels; mean_marker scales in its own float64.
    scale: ClassVar[bool] = False

    def __init__(self, device: str | None = None) -> None:
        """Select the compute backend from ``device``.

        Args:
            device: ``None`` / ``"cpu"`` / ``"mps"`` selects the NumPy
                reduction (the default, bit-exact baseline). ``"cuda"`` or
                ``"cuda:N"`` selects the CuPy reduction, on the current
                device or GPU ``N``. ``"auto"`` picks CuPy when it is
                importable, else NumPy.

        Raises:
            ImportError: If a CUDA device is requested but CuPy is absent.
            ValueError: If ``device`` is not a spec this encoder knows.

        Example:
            >>> MeanMarkerExtractor().backend
            'numpy'
            >>> MeanMarkerExtractor("cpu").default_batch_size
            32
        """
        self._use_gpu, self._gpu_id = self._parse_device(device)
        # The GPU path keeps only the raw batch resident (it never
        # materialises the float64 copy), so it affords a bigger batch
        # than the CPU path, where that buffer is what binds.
        self.default_batch_size = 64 if self._use_gpu else 32

    @staticmethod
    def _parse_device(device: str | None) -> tuple[bool, int | None]:
        """Resolve a device spec to ``(use_gpu, gpu_index)``.

        Deliberately does **not** call
        :func:`coral.utils.device.resolve_device`: that imports torch for
        any non-CPU spec, and mean_marker is CORAL's one torch-free
        encoder. A ``None`` index means "CuPy's current device".

        Args:
            device: The device spec (see :meth:`__init__`).

        Returns:
            ``(use_gpu, gpu_index)``.

        Raises:
            ImportError: If a CUDA device is requested but CuPy is absent.
            ValueError: If the spec is unrecognised.

        Example:
            >>> MeanMarkerExtractor._parse_device(None)
            (False, None)
            >>> MeanMarkerExtractor._parse_device("cuda:1")  # doctest: +SKIP
            (True, 1)
        """
        spec = (device or "cpu").strip().lower()
        if spec in ("cpu", "mps"):
            return False, None
        if spec == "auto":
            return (_cp is not None), None
        match = _CUDA_SPEC.match(spec)
        if match is None:
            msg = (
                f"mean_marker does not understand device {device!r} "
                "(expected 'cpu', 'cuda', 'cuda:N', or 'auto')"
            )
            raise ValueError(msg)
        if _cp is None:
            raise ImportError(_INSTALL_MSG)
        index = match.group(1)
        return True, None if index is None else int(index)

    @classmethod
    def build(cls, device: str | None = None) -> MeanMarkerExtractor:
        """Construct for a run — the CLI's build-once hook.

        Args:
            device: Forwarded to :meth:`__init__`; ``None`` keeps NumPy.

        Returns:
            A configured extractor.

        Example:
            >>> MeanMarkerExtractor.build().backend
            'numpy'
        """
        return cls(device=device)

    @property
    def backend(self) -> str:
        """``"cupy"`` when the GPU reduction is selected, else ``"numpy"``.

        Example:
            >>> MeanMarkerExtractor().backend
            'numpy'
        """
        return "cupy" if self._use_gpu else "numpy"

    def _device_ctx(self) -> AbstractContextManager[Any]:
        """Enter the selected GPU; a no-op on NumPy or the current device."""
        if not self._use_gpu or self._gpu_id is None or _cp is None:
            return nullcontext()
        return _cp.cuda.Device(self._gpu_id)

    def required_markers(self) -> list[str] | None:
        """Marker-agnostic — uses whatever markers the patches carry."""
        return None

    def marker_provenance(self) -> dict[str, list[str]]:
        """Record the reduction backend in the feature array's zattrs.

        The GPU and CPU reductions round differently (module docstring),
        so which one ran is provenance worth keeping next to the numbers.

        Returns:
            ``{"compute_backend": ["numpy"]}`` or ``["cupy"]``.

        Example:
            >>> MeanMarkerExtractor().marker_provenance()
            {'compute_backend': ['numpy']}
        """
        return {"compute_backend": [self.backend]}

    def transform(
        self,
        patches: Any,  # noqa: ANN401 — raw patch batch
        markers: list[str],
        *,
        nuclear_marker: str | None = None,
    ) -> Any:  # noqa: ANN401 — ndarray on CPU, cupy.ndarray on GPU
        """Normalise the raw patch by the image dtype ``scaling_factor``.

        Matches the KRONOS ``ImagePatcher`` ``patch /= scaling_factor``
        step in ``float64`` — the per-encoder image normalisation for
        mean-marker. ``np.true_divide(..., dtype=np.float64)`` is
        bit-identical to ``astype(np.float64) / s`` (exact widening, then
        the same correctly-rounded divide) but skips one full-size
        temporary, halving peak memory on a wide panel.

        On the GPU path this instead ships the **raw** batch to the
        device: only the raw bytes cross PCIe (a 16x49x256x256 uint16
        batch is 26 MB, not the 411 MB its float64 copy would be), and
        :meth:`forward` scales once, after the reduction.

        Args:
            patches: Raw patch batch ``(n_patches, n_markers, h, w)``.
            markers: Marker names (unused; the divisor is dtype-driven).
            nuclear_marker: Unused (marker-agnostic).

        Returns:
            The float64-normalised batch (CPU), or the raw batch on the
            device (GPU).

        Example:
            >>> import numpy as np
            >>> p = np.full((1, 1, 2, 2), 65535, dtype="uint16")
            >>> float(MeanMarkerExtractor().transform(p, ["m"]).max())
            1.0
        """
        if self._use_gpu:
            with self._device_ctx():
                return _cp.asarray(patches)
        arr = np.asarray(patches)
        return np.true_divide(arr, scaling_factor(arr.dtype), dtype=np.float64)

    def forward(
        self,
        x: Any,  # noqa: ANN401 — normalised patch batch
        markers: list[str],
        marker_emb: Any = None,  # noqa: ANN401 — unused (marker-agnostic)
    ) -> np.ndarray:
        """Per-marker ``sum / (eps + count_nonzero)`` over each patch.

        The NumPy branch is the baseline reduction, unchanged. The CuPy
        branch reduces in the **integer domain** — ``sum`` into a float64
        accumulator over the raw pixels, then one divide by
        ``scaling_factor`` — which never materialises the float64 copy.
        Counting non-zeros on the raw pixels is exact either way: a
        positive divisor cannot map a non-zero value to zero.

        Args:
            x: :meth:`transform` output — the float64-normalised patches
                ``(n_patches, n_markers, h, w)`` on CPU, or the raw
                device batch on GPU.
            markers: Marker names (unused; the mean is per-channel).
            marker_emb: Unused (marker-agnostic).

        Returns:
            ``(n_patches, n_markers)`` per-marker means (float64), always
            as a host :class:`numpy.ndarray`.

        Example:
            >>> import numpy as np
            >>> ext = MeanMarkerExtractor()
            >>> ext.forward(np.ones((2, 3, 4, 4)), ["a", "b", "c"]).shape
            (2, 3)
        """
        if not self._use_gpu:
            arr = np.asarray(x, dtype=np.float64)
            sums = arr.sum(axis=(-1, -2))
            counts = np.count_nonzero(arr, axis=(-1, -2))
            return sums / (_EPS + counts)
        with self._device_ctx():
            arr = _cp.asarray(x)
            sums = arr.sum(axis=(-1, -2), dtype=_cp.float64)
            sums /= scaling_factor(arr.dtype)
            counts = _cp.count_nonzero(arr, axis=(-1, -2))
            return _cp.asnumpy(sums / (_EPS + counts))
