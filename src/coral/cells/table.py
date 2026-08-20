"""Cell centroid table — per-cell ``(cell_id, x, y)`` at level 0.

The canonical phenotyping join key: ``cell_id`` matches the instance
mask's labels, and ``(x, y)`` are level-0 pixel centroids. Written as a
single **CSV** (what CORAL code reads and users open).

The centroids are computed in **label space** rather than per cell:
``area`` is a ``bincount`` of the flattened mask, and each centroid is a
``bincount`` of the pixel row/column indices weighted per label, divided
by that area. The reduction is exact — the weights are pixel indices, so
a per-label accumulator sums small integers bounded by roughly
``cell_area x max_dim`` (~3e8 on a whole-slide mask), far below 2**53,
where ``float64`` integer sums are exact. Order therefore does not
matter, which is what lets the row-chunked, unchunked, and CuPy forms all
agree bit-for-bit with the ``skimage.measure.regionprops`` implementation
this replaces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coral.utils.gpu import cupy_module, device_context, resolve_backend

__all__ = ["mask_to_centroids", "write_cell_table"]

_COLUMNS = ["cell_id", "x", "y", "cell_area", "slide"]

# Row blocks are sized so the float64 index weights stay near this many
# elements (~128 MB). The naive whole-image form would allocate row and
# column index arrays the size of the mask — ~14 GB on a 30k x 30k slide,
# trading the speed win for an OOM.
_WEIGHT_BUDGET = 1 << 24


def mask_to_centroids(
    mask: np.ndarray, slide: str, *, device: str | None = None
) -> pd.DataFrame:
    """Per-cell centroid table from an instance-label mask.

    Args:
        mask: 2-D int instance mask (0 = background, each cell a unique
            label).
        slide: Slide name, recorded in the ``slide`` column for
            cross-slide joins.
        device: ``None`` / ``"cpu"`` (default) runs the NumPy reduction;
            ``"cuda"`` / ``"cuda:N"`` runs the same reduction on the GPU
            via CuPy, streaming one row block at a time so a whole-slide
            mask never has to fit in device memory. Both give identical
            results (see the module docstring), so this is purely a
            speed knob.

    Returns:
        A ``DataFrame`` with columns ``cell_id, x, y, cell_area, slide``
        — one row per cell, ascending by ``cell_id``, centroids in
        level-0 pixels, area in pixels. ``cell_id`` equals the mask
        label, so the table joins straight onto the stored mask.

    Raises:
        ValueError: If ``mask`` holds a negative label.

    Example:
        >>> import numpy as np
        >>> m = np.zeros((10, 10), dtype="int32")
        >>> m[2:4, 2:4] = 1
        >>> df = mask_to_centroids(m, "demo")
        >>> (
        ...     int(df.loc[0, "cell_id"]),
        ...     float(df.loc[0, "x"]),
        ...     float(df.loc[0, "y"]),
        ...     int(df.loc[0, "cell_area"]),
        ... )
        (1, 2.5, 2.5, 4)
    """
    labels = np.asarray(mask, dtype=np.int32)
    ids, sx, sy, counts = _label_sums(labels, device)
    if not ids.size:
        # Preserve the historical all-object dtypes of the empty frame;
        # typed empty columns would be an unrelated behaviour change.
        return pd.DataFrame([], columns=_COLUMNS)
    return pd.DataFrame(
        {
            "cell_id": ids,
            "x": sx / counts,
            "y": sy / counts,
            "cell_area": counts,
            "slide": slide,
        }
    )


def _label_sums(
    labels: np.ndarray, device: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-label ``(ids, sum_x, sum_y, area)`` over an instance mask.

    Accumulates in row blocks (see ``_WEIGHT_BUDGET``) on NumPy or CuPy.
    The per-label accumulators are tiny next to the mask, so they are
    always brought back to the host before the final divide — keeping the
    arithmetic that produces the centroids identical on both backends.

    Args:
        labels: 2-D ``int32`` instance mask.
        device: Backend spec (see :func:`mask_to_centroids`).

    Returns:
        ``(ids, sum_x, sum_y, area)``, ascending by label, background
        (label 0) excluded.

    Raises:
        ValueError: If ``labels`` holds a negative value.
    """
    if not labels.size:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, np.empty(0), np.empty(0), empty_i
    if int(labels.min()) < 0:
        msg = (
            "cell mask holds negative labels; instance labels must be "
            "non-negative (0 = background)"
        )
        raise ValueError(msg)

    use_gpu, gpu_id = resolve_backend(device)
    xp: Any = cupy_module() if use_gpu else np
    height, width = labels.shape
    size = int(labels.max()) + 1
    rows = max(1, _WEIGHT_BUDGET // max(width, 1))

    with device_context(use_gpu, gpu_id):
        counts = xp.zeros(size, dtype=xp.int64)
        sum_y = xp.zeros(size, dtype=xp.float64)
        sum_x = xp.zeros(size, dtype=xp.float64)
        cols = xp.arange(width, dtype=xp.float64)
        for start in range(0, height, rows):
            stop = min(start + rows, height)
            block = xp.asarray(labels[start:stop]).ravel()
            span = stop - start
            counts += xp.bincount(block, minlength=size)
            sum_y += xp.bincount(
                block,
                weights=xp.repeat(
                    xp.arange(start, stop, dtype=xp.float64), width
                ),
                minlength=size,
            )
            sum_x += xp.bincount(
                block, weights=xp.tile(cols, span), minlength=size
            )
        if use_gpu:
            counts, sum_y, sum_x = (
                xp.asnumpy(counts),
                xp.asnumpy(sum_y),
                xp.asnumpy(sum_x),
            )

    ids = np.flatnonzero(counts)
    ids = ids[ids != 0]
    return ids, sum_x[ids], sum_y[ids], counts[ids]


def write_cell_table(df: pd.DataFrame, csv_path: str | Path) -> None:
    """Write the cell table as a single CSV (the canonical per-cell table).

    Args:
        df: The cell table (from :func:`mask_to_centroids`).
        csv_path: Destination ``.csv`` (the path CORAL reads and users open).

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> from pathlib import Path
        >>> m = np.zeros((8, 8), dtype="int32")
        >>> m[1:3, 1:3] = 1
        >>> df = mask_to_centroids(m, "demo")
        >>> with tempfile.TemporaryDirectory() as d:
        ...     write_cell_table(df, Path(d) / "c.csv")
        ...     (Path(d) / "c.csv").exists()
        True
    """
    df.to_csv(Path(csv_path), index=False)
