from __future__ import annotations

from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


TaskType = Literal["multiclass", "binary", "regression"]
Layout = Literal["as_stored", "channels_first"]

_VALID_TASK_TYPES = ("multiclass", "binary", "regression")
_VALID_LAYOUTS = ("as_stored", "channels_first")


def _is_arraylike(obj: Any) -> bool:
    """
    True for objects that already provide the ndarray surface this Dataset uses.

    Deliberately duck-typed: it must accept ``LocalViewArray``, which is lazy and
    raises on ``np.asarray()`` precisely to stop the whole dataset being copied
    into RAM.
    """
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "dtype")
        and hasattr(obj, "__getitem__")
        and getattr(obj, "ndim", None) is not None
    )


class WindowedMemmapDataset(Dataset):
    """
    Memory-efficient PyTorch dataset for windowed signal data stored on disk
    (numpy memmap, ndarray, or a lazy view such as ``LocalViewArray``).

    **Simple usage**
    ----------------
    X : array-like, shape (N, L, F)
        Windowed features as stored (time-major / channels-last).
    y : np.ndarray or pd.Series, shape (N,)
        Labels.

    >>> train_ds = WindowedMemmapDataset(X, y)
    >>> x, y = train_ds[0]

    **With splits (train/val/test)**
    --------------------------------
    Pass row indices from the dataset's published split when available. For a new
    study on a single ordinary episode partition, group the labels by source episode.
    Install the ``research`` extra to run the example below with ``GroupKFold``.

    >>> from sklearn.model_selection import GroupKFold
    >>> groups = labels["sample_id"]  # labels is the row-aligned Parquet table
    >>> train_idx, val_idx = next(GroupKFold(n_splits=2).split(y, groups=groups))

    For multi_grid double-ended line views, group by `(graph_id, result_id)` within
    the source dataset. All lines and all windows from one result belong together.

    >>> train_ds = WindowedMemmapDataset(X, y, indices=train_idx)
    >>> val_ds   = WindowedMemmapDataset(X, y, indices=val_idx)

    **Extended usage: classification tasks**
    ----------------------------------------
    task_type : {"multiclass", "binary", "regression"}
        Enables automatic label encoding and dtype handling. Any other value
        raises -- an unrecognized task type used to fall through to regression
        semantics silently.

    For multiclass, pass `class_to_idx` from the *train* split to keep
    consistent label mapping across val/test:

    >>> train_ds = WindowedMemmapDataset(X, y, task_type="multiclass")
    >>> val_ds   = WindowedMemmapDataset(
    ...     X, y,
    ...     task_type="multiclass",
    ...     class_to_idx=train_ds.class_to_idx,
    ...     indices=val_idx
    ... )

    **Layout**
    ----------
    layout : {"as_stored", "channels_first"}
        Windows are stored channels-last, ``(L, F)``, while ``torch.nn.Conv1d``
        wants ``(C, L)``. ``layout="channels_first"`` transposes during the copy
        out of the memmap.

        It is a **convenience, not an optimization.** Measured per-window copy
        cost (warm cache, isolated from I/O):

        ===========  ===========  ================
        F            as_stored    channels_first
        ===========  ===========  ================
        594          57 us        162 us  (2.8x)
        150          23 us        44 us   (1.9x)
        ===========  ===========  ================

        A transposing copy is inherently cache-hostile, and it is paid per
        sample on the CPU. **Prefer ``"as_stored"`` and permute on the GPU**
        (``x.permute(0, 2, 1)`` after transfer), which is close to free on a
        whole batch. Use ``"channels_first"`` when you want the Dataset to hand
        the model its final shape and the CPU cost is not your bottleneck.

    **HPC/GPU-safe**
    ----------------
    - Reads exactly one window per item; never materializes the dataset.
    - Copies each window out of the (read-only) memmap, so the returned tensor
      does not alias mapped pages.
    - Implements ``__getitems__`` so the DataLoader fetches a whole batch in
      one call, in ascending storage order (much better locality than
      per-sample random reads on a parallel filesystem).
    """

    X: Any
    y: np.ndarray
    idx: np.ndarray
    task_type: Optional[TaskType]
    layout: Layout
    class_to_idx: Optional[Dict[Hashable, int]]
    idx_to_class: Optional[Dict[int, Hashable]]
    num_classes: Optional[int]
    target_dtype: torch.dtype

    def __init__(
        self,
        X: Any,
        y: Any,
        indices: Optional[Sequence[int]] = None,
        task_type: Optional[TaskType] = None,
        class_to_idx: Optional[Mapping[Hashable, int]] = None,
        layout: Layout = "as_stored",
    ) -> None:
        if task_type is not None and task_type not in _VALID_TASK_TYPES:
            raise ValueError(
                f"Unknown task_type {task_type!r}. Valid values are "
                f"{_VALID_TASK_TYPES} or None. (Note: 'classification' is not a "
                "task type -- use 'multiclass' or 'binary'.)"
            )
        if layout not in _VALID_LAYOUTS:
            raise ValueError(
                f"Unknown layout {layout!r}. Valid values are {_VALID_LAYOUTS}."
            )

        # Do NOT np.asarray(X): X may be a lazy view whose whole point is that
        # converting it to an ndarray would read the entire dataset into RAM.
        if not _is_arraylike(X):
            X = np.asarray(X)

        y = np.asarray(y)
        if y.ndim > 1 and y.shape[-1] == 1:
            y = y.squeeze(-1)

        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Length mismatch: X={X.shape[0]}, y={y.shape[0]}")

        self.X = X
        self.layout = layout
        self.idx = (
            np.arange(X.shape[0], dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.task_type = task_type

        # --- label handling ---
        if task_type == "multiclass":
            if class_to_idx is None:
                classes = np.unique(y)
                self.class_to_idx = {c: i for i, c in enumerate(classes)}
            else:
                self.class_to_idx = dict(class_to_idx)

            # Vectorized map. The previous list comprehension was a Python-level
            # loop over every label -- 22M iterations for the IEEE39 local view,
            # repeated for each of train/val/test.
            mapped = pd.Series(y).map(self.class_to_idx)
            if mapped.isna().any():
                missing = pd.unique(pd.Series(y)[mapped.isna()])
                raise KeyError(
                    f"Labels not in class_to_idx: {list(missing)[:10]}"
                    + (" ..." if len(missing) > 10 else "")
                )

            self.y = mapped.to_numpy(dtype=np.int64)
            self.target_dtype = torch.long
            self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
            self.num_classes = len(self.class_to_idx)

        elif task_type == "binary":
            if y.dtype.kind in {"U", "S", "O"}:
                uniq = np.unique(y)
                if len(uniq) != 2:
                    raise ValueError(f"Binary task requires 2 labels, got {uniq}")
                bin_map: Dict[Any, float] = {uniq[0]: 0.0, uniq[1]: 1.0}
                y_num = pd.Series(y).map(bin_map).to_numpy(dtype=np.float32)
                self.class_to_idx = {uniq[0]: 0, uniq[1]: 1}
                self.idx_to_class = {0: uniq[0], 1: uniq[1]}
            else:
                y_num = y.astype(np.float32, copy=False)
                self.class_to_idx = {0.0: 0, 1.0: 1}
                self.idx_to_class = {0: 0.0, 1: 1.0}

            self.y = y_num
            self.target_dtype = torch.float32
            self.num_classes = 2

        else:
            # regression, or no special handling
            self.y = y.astype(np.float32, copy=False)
            self.target_dtype = torch.float32
            self.class_to_idx = None
            self.idx_to_class = None
            self.num_classes = None

    def __len__(self) -> int:
        return int(self.idx.shape[0])

    # ------------------------------------------------------------------ #
    # Item access
    # ------------------------------------------------------------------ #

    def _window(self, j: int) -> np.ndarray:
        """
        Copy window ``j`` out of storage as a writable, contiguous float32 array.

        The copy is required, not incidental: the backing memmap is opened
        read-only, and ``torch.from_numpy`` on a non-writable array yields a
        tensor that claims to be writable while aliasing read-only pages.
        Doing the dtype cast and the optional transpose here keeps it to a
        single copy.
        """
        row = self.X[j]
        if self.layout == "channels_first":
            # (L, C) -> (C, L), always a fresh C-contiguous copy.
            #
            # np.array() defaults to copy=True, so unlike np.ascontiguousarray it
            # cannot hand back the read-only memmap view when the transposed input
            # happens to be flagged contiguous (which it is whenever a dimension
            # is 1). order="C" makes the result contiguous for Conv1d.
            #
            # Two tempting alternatives are wrong. `.T.copy()` writes C-order from
            # a transposed source and is a cache-hostile strided gather -- 1345 us
            # vs 60 us per window at F=594. `.T.astype(f32)` is fast only because
            # astype defaults to order="K" and preserves the layout, so it returns
            # an F-ordered array without reordering anything.
            #
            # Costs ~2.8x the as_stored copy (162 us vs 57 us at F=594) -- but
            # exactly the same as the unsafe ascontiguousarray form (161.4 us),
            # so the guaranteed copy is free. See the class docstring.
            return np.array(np.asarray(row).T, dtype=np.float32, order="C")
        return np.array(row, dtype=np.float32, copy=True)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        x = torch.from_numpy(self._window(j))
        y = torch.as_tensor(self.y[j], dtype=self.target_dtype)
        return x, y

    def __getitems__(self, batch: Sequence[int]) -> List[Any]:
        """
        Batched fetch used by ``torch.utils.data`` when present.

        Reads in ascending storage order and then restores the caller's order.
        On a parallel filesystem this turns a shuffled batch from N random
        seeks into a mostly-forward scan.
        """
        pos = np.asarray(batch, dtype=np.int64)
        rows = self.idx[pos]
        order = np.argsort(rows, kind="stable")

        out: List[Any] = [None] * len(rows)
        for k in order:
            j = int(rows[k])
            out[k] = (
                torch.from_numpy(self._window(j)),
                torch.as_tensor(self.y[j], dtype=self.target_dtype),
            )
        return out
