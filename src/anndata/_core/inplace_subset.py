from __future__ import annotations

import sys
from copy import deepcopy
from functools import singledispatch
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from scipy import sparse

from .._settings import settings
from ..compat import CSArray, CSMatrix
from .aligned_mapping import _copy_value
from .index import _as_numpy_idx, _subset
from .raw import Raw, _RawViewHack

if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from ..typing import AlignedArray, Index1D
    from .anndata import AnnData
    from .index import NumpyIdx1D, SubsetIdx

# Below this kept nnz fraction, allocate tight sparse buffers one array at a time
# (smallest first) for <=1.16x (f64+i32) / <=1.25x (f32+i32) peak buffer RAM and
# guaranteed OS release on all platforms. Above it, compact in place + resize.
_INPLACE_COMPACT_MIN_KEEP_RATIO: float = 0.5
_SCIPY_TYPES = (
    (sparse.csr_matrix, sparse.csr_array),
    (sparse.csc_matrix, sparse.csc_array),
)
_HAS_REFCOUNT: bool = hasattr(sys, "getrefcount")


def _refcount_in_call(x: object) -> int:
    return sys.getrefcount(x)


# Calibrated at import time for CPython stack-borrowing portability (3.14+).
_PROBE_BOX: tuple[object] = (object(),)
_SOLE_REFCOUNT: int = _refcount_in_call(_PROBE_BOX[0]) if _HAS_REFCOUNT else -1


def _is_sole_ref(x: object) -> bool:
    """Return True if `x` has no external refs beyond its container lookup expression."""
    return _HAS_REFCOUNT and sys.getrefcount(x) == _SOLE_REFCOUNT


def _is_sole_buffer_owner(
    mat: CSMatrix | CSArray, attr: Literal["data", "indices"]
) -> bool:
    """Check that `getattr(mat, attr)` is an unshared, writeable 1-D owner or 1-to-1 view."""
    if not _is_sole_ref(getattr(mat, attr)):
        return False
    arr = getattr(mat, attr)
    if (
        type(arr) is not np.ndarray
        or arr.ndim != 1
        or not arr.flags.writeable
        or not arr.flags.c_contiguous
    ):
        return False
    if arr.flags.owndata:
        return arr.base is None
    base = arr.base
    ok = (
        type(base) is np.ndarray
        and base.ndim == 1
        and base.flags.owndata
        and base.base is None
        and base.flags.writeable
        and base.flags.c_contiguous
        and base.dtype == arr.dtype
        and base.ctypes.data == arr.ctypes.data
        and base.size >= arr.size
    )
    del base  # drop local ref before measuring `sys.getrefcount(arr.base)`
    return ok and _is_sole_ref(arr.base)


def _to_ordered_mask(idx: NumpyIdx1D, length: int) -> NDArray[np.bool_] | None:
    """Convert a strictly increasing, unique 1-D index to a bool mask, else `None`."""
    if isinstance(idx, slice):
        if idx.step is not None and idx.step < 0:
            return None
        mask = np.zeros(length, dtype=bool)
        mask[idx] = True
        return mask
    if idx.dtype == np.bool_:
        return cast("NDArray[np.bool_]", idx)
    # Widen narrow integer dtypes (e.g. int8) before adding `length`.
    pos = idx.astype(np.intp, copy=False)
    if int(pos.min(initial=0)) < 0:
        pos = np.where(pos < 0, pos + length, pos)
    if pos.size > 1 and not bool(np.all(pos[1:] > pos[:-1])):
        return None
    mask = np.zeros(length, dtype=bool)
    mask[pos] = True
    return mask


def _copy_runs_to_buffer(
    src: np.ndarray, dst: np.ndarray, src_starts: list[int], src_ends: list[int]
) -> None:
    """Copy element runs from `src` into `dst` (overlap-safe left-shift)."""
    dst_pos = 0
    for s, e in zip(src_starts, src_ends, strict=True):
        n = e - s
        if n and (dst is not src or dst_pos != s):
            dst[dst_pos : dst_pos + n] = src[s:e]
        dst_pos += n


def _shrink_buffer_inplace(
    mat: CSMatrix | CSArray, attr: Literal["data", "indices"], new_nnz: int
) -> np.ndarray:
    """Detach an owned 1-D buffer and shrink in place via `resize(..., refcheck=True)`."""
    arr: np.ndarray = getattr(mat, attr)
    owner = arr if arr.flags.owndata else arr.base
    assert isinstance(owner, np.ndarray)
    if owner.shape == (new_nnz,):
        return owner
    setattr(mat, attr, np.empty(0, dtype=arr.dtype))
    del arr
    try:
        owner.resize((new_nnz,), refcheck=True)
    except ValueError:
        return owner[:new_nnz]
    return owner


class _MajorCompactor(Protocol):
    def __call__(
        self,
        mat: object,
        mask: NDArray[np.bool_],
        *,
        axis: Literal[0, 1],
        sole_mat_ref: bool,
    ) -> object | None: ...


@singledispatch
def _get_major_compactor(mat: object, *, axis: Literal[0, 1]) -> _MajorCompactor | None:
    """Return an in-place major-axis compactor for `mat` on `axis`, or `None`.

    External backends (e.g. `cupyx.scipy.sparse` via `rapids-singlecell`) can
    register on `_get_major_compactor` to opt into zero-copy subsetting.
    Compactors must validate ownership before mutating `mat` and return `None`
    to decline in-place compaction.
    """
    return None


@_get_major_compactor.register(
    sparse.csr_matrix | sparse.csr_array | sparse.csc_matrix | sparse.csc_array
)
def _get_scipy_cs_compactor(
    mat: CSMatrix | CSArray, *, axis: Literal[0, 1]
) -> _MajorCompactor | None:
    return _compact_scipy_cs_inplace if type(mat) in _SCIPY_TYPES[axis] else None


def _compact_scipy_cs_inplace(
    mat: object,
    mask: NDArray[np.bool_],
    *,
    axis: Literal[0, 1],
    sole_mat_ref: bool,
) -> CSMatrix | CSArray | None:
    """Compact a SciPy CSR/CSC matrix or array along its major axis in place."""
    assert isinstance(mat, CSMatrix | CSArray)
    indptr = mat.indptr
    valid_layout = (
        indptr.ndim == 1
        and indptr.shape[0] == mat.shape[axis] + 1
        and int(indptr[0]) == 0
        and 0 <= int(indptr[-1]) <= min(len(mat.data), len(mat.indices))
    )
    if not (
        valid_layout
        and sole_mat_ref
        and _is_sole_buffer_owner(mat, "data")
        and _is_sole_buffer_owner(mat, "indices")
    ):
        return None

    n_keep = int(np.count_nonzero(mask))
    if n_keep == len(mask):
        return mat

    new_indptr = np.zeros(n_keep + 1, dtype=indptr.dtype)
    np.cumsum(np.diff(indptr)[mask], out=new_indptr[1:])
    new_nnz = int(new_indptr[-1])
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    src_starts, src_ends = indptr[edges[0::2]].tolist(), indptr[edges[1::2]].tolist()
    attrs: tuple[Literal["data", "indices"], ...] = ("data", "indices")

    if new_nnz < int(indptr[-1]) * _INPLACE_COMPACT_MIN_KEEP_RATIO:
        for attr in sorted(attrs, key=lambda a: getattr(mat, a).nbytes):
            old_buf: np.ndarray = getattr(mat, attr)
            new_buf = np.empty(new_nnz, dtype=old_buf.dtype)
            _copy_runs_to_buffer(old_buf, new_buf, src_starts, src_ends)
            setattr(mat, attr, new_buf)
            del old_buf
    else:
        for attr in attrs:
            buf: np.ndarray = getattr(mat, attr)
            _copy_runs_to_buffer(buf, buf, src_starts, src_ends)
            del buf
            setattr(mat, attr, _shrink_buffer_inplace(mat, attr, new_nnz))

    mat.indptr = new_indptr
    # `scipy-stubs` types `resize` as `(Never) -> None`.
    mat.resize((n_keep, mat.shape[1]) if axis == 0 else (mat.shape[0], n_keep))  # type: ignore[arg-type]
    return mat


def _build_metadata_view(
    adata: AnnData, index: Index1D, *, axis: Literal[0, 1]
) -> AnnData:
    """Create a metadata-only view without eagerly slicing `adata._raw`."""
    saved_raw = adata._raw
    adata._raw = None
    try:
        return adata[index] if axis == 0 else adata[:, index]
    finally:
        adata._raw = saved_raw


def _resolve_raw_x(
    adata: AnnData,
    *,
    axis: Literal[0, 1],
    raw_comp: _MajorCompactor | None,
    staged_raw_x: AlignedArray | None,
    sub_idx: SubsetIdx,
    mask: NDArray[np.bool_],
) -> AlignedArray:
    """Return the post-subset `raw._X`, compacting in place on `axis=0` if eligible."""
    assert adata._raw is not None
    assert adata._raw._X is not None
    if staged_raw_x is not None:
        return staged_raw_x
    if axis == 1:
        return adata._raw._X
    assert raw_comp is not None
    sole_rx = _is_sole_ref(adata._raw) and _is_sole_ref(adata._raw._X)
    out = raw_comp(adata._raw._X, mask, axis=0, sole_mat_ref=sole_rx)
    return (
        cast("AlignedArray", out)
        if out is not None
        else _copy_value(_subset(adata._raw._X, sub_idx))
    )


def _inplace_subset_axis(
    adata: AnnData, index: Index1D, *, axis: Literal[0, 1]
) -> bool:
    """Try in-place subsetting along obs (`axis=0`) or var (`axis=1`); False -> fallback."""
    if (
        adata.is_view
        or adata.isbacked
        or adata._has_raw_zarr_or_h5_array()
        or not _is_sole_ref(adata._layers)
        or (adata._raw is not None and adata._raw._X is None)
    ):
        return False

    layer_comps = {
        k: _get_major_compactor(v, axis=axis)
        for k, v in adata._layers.items()
        if v is not None
    }
    raw_comp = (
        _get_major_compactor(adata._raw._X, axis=0)
        if axis == 0 and adata._raw is not None
        else None
    )
    if not (any(layer_comps.values()) or raw_comp is not None):
        return False

    view = _build_metadata_view(adata, index, axis=axis)
    if axis == 0 and not (isinstance(view._vidx, slice) and view._vidx == slice(None)):
        return False
    idx_view = view._oidx if axis == 0 else view._vidx
    assert idx_view is not None
    mask = _to_ordered_mask(
        _as_numpy_idx(idx_view), adata.n_obs if axis == 0 else adata.n_vars
    )
    if mask is None:
        return False

    # Harvest metadata, validate uniqueness, and stage fallible copies
    # before any destructive in-place buffer mutation.
    if settings.check_uniqueness:
        view._check_uniqueness()
    obs_sub, var_sub, uns = view.obs.copy(), view.var.copy(), deepcopy(view._uns)
    obsm, varm, obsp, varp = (
        view.obsm.copy(),
        view.varm.copy(),
        view.obsp.copy(),
        view.varp.copy(),
    )
    del view

    sub_idx: SubsetIdx = (
        (idx_view, slice(None)) if axis == 0 else (slice(None), idx_view)
    )
    staged = {
        k: _copy_value(_subset(adata._layers[k], sub_idx))
        for k, comp in layer_comps.items()
        if comp is None
    }
    raw_var = adata._raw._var.copy() if adata._raw is not None else None
    raw_varm = (
        adata._raw.varm._view(
            cast("AnnData", _RawViewHack(adata._raw, slice(None))), (slice(None),)
        ).copy()
        if adata._raw is not None
        else None
    )
    staged_raw_x: AlignedArray | None = None
    if adata._raw is not None:
        assert adata._raw._X is not None
        if axis == 0 and raw_comp is None:
            staged_raw_x = _copy_value(_subset(adata._raw._X, sub_idx))
        elif axis == 1 and not (
            _is_sole_ref(adata._raw) and _is_sole_ref(adata._raw._X)
        ):
            staged_raw_x = _copy_value(adata._raw._X)

    for k, comp in layer_comps.items():
        if comp is None:
            adata._layers[k] = staged[k]
            continue
        sole = _is_sole_ref(adata._layers[k])
        out = comp(adata._layers[k], mask, axis=axis, sole_mat_ref=sole)
        adata._layers[k] = (
            cast("AlignedArray", out)
            if out is not None
            else _copy_value(_subset(adata._layers[k], sub_idx))
        )

    new_raw_x = (
        _resolve_raw_x(
            adata,
            axis=axis,
            raw_comp=raw_comp,
            staged_raw_x=staged_raw_x,
            sub_idx=sub_idx,
            mask=mask,
        )
        if adata._raw is not None
        else None
    )

    adata._obs, adata._var, adata._uns = obs_sub, var_sub, uns
    adata._obsm, adata._varm, adata._obsp, adata._varp = obsm, varm, obsp, varp
    if new_raw_x is not None:
        adata._raw = Raw(adata, X=new_raw_x, var=raw_var, varm=raw_varm)
    return True
