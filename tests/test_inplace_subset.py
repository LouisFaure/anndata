from __future__ import annotations

import gc
import os
import subprocess
import sys
import tracemalloc
import warnings
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import anndata as ad
from anndata._core.inplace_subset import (
    _get_major_compactor,
    _is_sole_buffer_owner,
    _shrink_buffer_inplace,
)
from anndata.compat import CSArray, CSMatrix
from anndata.tests.helpers import (
    as_dense_dask_array,
    assert_equal,
    gen_adata,
)
from anndata.utils import asarray

if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from anndata._core.inplace_subset import _MajorCompactor
    from anndata.typing import Index1D


@pytest.fixture(
    params=[
        np.array,
        sparse.csr_matrix,
        sparse.csc_matrix,
        sparse.csr_array,
        sparse.csc_array,
        as_dense_dask_array,
    ],
    ids=[
        "np_array",
        "scipy_csr",
        "scipy_csc",
        "scipy_csr_array",
        "scipy_csc_array",
        "dask_array",
    ],
)
def matrix_type(request):
    return request.param


def subset_dim(adata, *, obs=slice(None), var=slice(None)):
    # Should probably get used for test_inplace_subset_var and test_inplace_subset_obs
    from anndata._core.index import _subset

    return _subset(adata, (obs, var))


# TODO: Test values of .uns
def test_inplace_subset_var(matrix_type, subset_func):
    orig = gen_adata((30, 30), X_type=matrix_type)
    subset_idx = subset_func(orig.var_names)

    modified = orig.copy()
    from_view = orig[:, subset_idx].copy()
    modified._inplace_subset_var(subset_idx)

    assert_equal(asarray(from_view.X), asarray(modified.X), exact=True)
    assert_equal(from_view.obs, modified.obs, exact=True)
    assert_equal(from_view.var, modified.var, exact=True)
    for k in from_view.obsm:
        assert_equal(from_view.obsm[k], modified.obsm[k], exact=True)
        assert_equal(orig.obsm[k], modified.obsm[k], exact=True)
    for k in from_view.varm:
        assert_equal(from_view.varm[k], modified.varm[k], exact=True)
    for k in from_view.layers:
        assert_equal(from_view.layers[k], modified.layers[k], exact=True)


def test_inplace_subset_obs(matrix_type, subset_func):
    orig = gen_adata((30, 30), X_type=matrix_type)
    subset_idx = subset_func(orig.obs_names)

    modified = orig.copy()
    from_view = orig[subset_idx, :].copy()
    modified._inplace_subset_obs(subset_idx)

    assert_equal(asarray(from_view.X), asarray(modified.X), exact=True)
    assert_equal(from_view.obs, modified.obs, exact=True)
    assert_equal(from_view.var, modified.var, exact=True)
    for k in from_view.obsm:
        assert_equal(from_view.obsm[k], modified.obsm[k], exact=True)
    for k in from_view.varm:
        assert_equal(from_view.varm[k], modified.varm[k], exact=True)
        assert_equal(orig.varm[k], modified.varm[k], exact=True)
    for k in from_view.layers:
        assert_equal(from_view.layers[k], modified.layers[k], exact=True)


@pytest.mark.parametrize("dim", ["obs", "var"])
def test_inplace_subset_no_X(subset_func, dim):
    orig = gen_adata((30, 30))
    del orig.X

    subset_idx = subset_func(getattr(orig, f"{dim}_names"))

    modified = orig.copy()
    # TODO: apart from this test, `_subset` is never called with strings, lists, …
    from_view = subset_dim(orig, **{dim: subset_idx}).copy()
    getattr(modified, f"_inplace_subset_{dim}")(subset_idx)

    assert_equal(modified, from_view, exact=True)


def _as_cs(obj: object) -> CSMatrix | CSArray:
    assert isinstance(obj, CSMatrix | CSArray)
    return obj


def _csr(n_obs: int = 20, n_vars: int = 16, *, seed: int = 0) -> sparse.csr_matrix:
    dense = np.random.default_rng(seed).random((n_obs, n_vars), dtype=np.float32)
    dense[dense < 0.7] = 0
    dense[[0, 5, 6, -1], :] = 0
    dense[:, [0, 7, -1]] = 0
    return sparse.csr_matrix(dense)


def _check_parity(adata: ad.AnnData, idx: Index1D, *, axis: Literal[0, 1] = 0) -> None:
    expected = (adata[idx, :] if axis == 0 else adata[:, idx]).copy()
    (adata._inplace_subset_obs if axis == 0 else adata._inplace_subset_var)(idx)
    assert_equal(expected, adata, exact=True)


@pytest.mark.parametrize(
    ("axis", "idx", "warns"),
    [
        (0, np.zeros(20, dtype=bool), False),
        (0, slice(0, 15), False),
        (0, np.arange(20) % 5 != 0, False),
        (0, np.arange(20) % 5 == 0, False),
        (0, slice(15, 2, -2), False),
        (0, np.array([-10, -5, -1]), False),
        (0, np.array([1, 1, 3]), True),
        (1, np.arange(16) % 4 == 0, False),
    ],
)
def test_inplace_compact_index_cases(
    axis: Literal[0, 1], idx: Index1D, *, warns: bool
) -> None:
    """Index regimes not covered by `subset_func`, with layers, uns colors, and raw."""
    X = _csr(20, 16, seed=1)
    genes = [f"g{i}" for i in range(16)]
    adata = ad.AnnData(
        X=X if axis == 0 else X.tocsc(),
        obs=pd.DataFrame(
            {"cat": pd.Categorical([f"c{i % 4}" for i in range(20)])},
            index=[f"c{i}" for i in range(20)],
        ),
        var=pd.DataFrame(index=genes),
        layers={
            "dense": np.arange(320, dtype=np.float32).reshape(20, 16),
            "empty": sparse.csr_matrix((20, 16), dtype=np.float32),
        },
        varm={
            "df": pd.DataFrame(
                {"fc": pd.Categorical(["a"] * 16, categories=["a", "unused"])},
                index=genes,
            ),
            "arr": np.arange(32, dtype=np.int32).reshape(16, 2),
        },
        uns={"cat_colors": ["#111", "#222", "#333", "#444"], "nested": [1, 2]},
    )
    adata.raw = adata.copy()
    assert adata.raw is not None
    held_uns, held_raw_arr = adata.uns["nested"], adata.raw.varm["arr"]
    with pytest.warns(UserWarning, match="not unique") if warns else nullcontext():
        _check_parity(adata, idx, axis=axis)
    adata.uns["nested"].append(99)
    assert held_uns == [1, 2]
    assert adata.raw is not None
    assert adata.raw.varm["arr"] is not held_raw_arr


@pytest.mark.parametrize(
    ("cls", "axis", "dtype", "indptr_dt", "indices_dt", "keep_low"),
    [
        (sparse.csr_matrix, 0, np.float32, np.int32, np.int32, False),
        (sparse.csr_array, 0, np.float64, np.int64, np.int32, True),
        (sparse.csc_matrix, 1, np.int32, np.int32, np.int64, False),
        (sparse.csc_array, 1, np.complex128, np.int64, np.int64, True),
    ],
)
def test_inplace_compact_reuses_and_preserves_dtypes(
    cls: type[CSMatrix | CSArray],
    axis: Literal[0, 1],
    dtype: type,
    indptr_dt: type[np.int32 | np.int64],
    indices_dt: type[np.int32 | np.int64],
    *,
    keep_low: bool,
) -> None:
    """Reuse matrices in place, shrink backing buffers, and preserve class/dtypes."""

    def _make(seed: int) -> CSMatrix | CSArray:
        m = cls(_csr(24, 20, seed=seed).astype(dtype))
        m.indptr = m.indptr.astype(indptr_dt)
        m.indices = m.indices.astype(indices_dt)
        return m

    adata = ad.AnnData(X=_make(2), layers={"l1": _make(3)})
    adata.raw = ad.AnnData(X=_make(4))
    assert adata._raw is not None
    orig_ids = (id(adata._layers[None]), id(adata._layers["l1"]), id(adata._raw._X))
    n = adata.shape[axis]
    if not keep_low and axis == 0:
        ptr0 = _as_cs(adata._layers[None]).data.ctypes.data
        adata._inplace_subset_obs(np.ones(n, dtype=bool))
        assert _as_cs(adata._layers[None]).data.ctypes.data == ptr0

    mask = (np.arange(n) % 4 == 0) if keep_low else (np.arange(n) % 4 != 0)
    expected_X = _as_cs(
        (adata[mask, :] if axis == 0 else adata[:, mask]).copy().X
    ).toarray()
    (adata._inplace_subset_obs if axis == 0 else adata._inplace_subset_var)(mask)
    assert adata._raw is not None
    assert (
        id(adata._layers[None]),
        id(adata._layers["l1"]),
        id(adata._raw._X),
    ) == orig_ids
    out = _as_cs(adata.X)
    assert type(out) is cls
    assert out.dtype == dtype
    assert out.indptr.dtype == indptr_dt
    assert out.indices.dtype == indices_dt
    assert_equal(expected_X, out.toarray(), exact=True)
    for m in (out, _as_cs(adata.layers["l1"]), _as_cs(adata._raw._X)):
        for arr in (m.data, m.indices):
            owner = arr if arr.flags.owndata else arr.base
            assert owner is not None
            assert owner.shape == (m.nnz,)


@pytest.mark.parametrize(
    "kind",
    [
        "held_matrix",
        "full_selection",
        "data_ref",
        "data_view",
        "layers_handle",
        "held_raw_obs",
        "held_raw_var",
        "shared_layer_raw",
        "dense_raw",
        "readonly_buf",
    ],
)
def test_inplace_compact_ownership_and_isolation(kind: str) -> None:
    """External handles, aliases, dense raw, and read-only buffers are never corrupted."""
    axis: Literal[0, 1] = 1 if kind == "held_raw_var" else 0
    adata = ad.AnnData(
        X=_csr(24, 16, seed=3).tocsc() if axis == 1 else _csr(24, 16, seed=3)
    )
    n = adata.shape[axis]
    mask = np.ones(n, bool) if kind == "full_selection" else (np.arange(n) % 5 != 0)
    held: object = None
    snap: object = None
    if kind in {"held_matrix", "full_selection", "data_ref", "data_view"}:
        held = {
            "held_matrix": lambda: adata.X,
            "full_selection": lambda: adata.X,
            "data_ref": lambda: _as_cs(adata.X).data,
            "data_view": lambda: _as_cs(adata.X).data[:5],
        }[kind]()
        snap = held.copy() if isinstance(held, np.ndarray) else _as_cs(held).copy()
    elif kind == "layers_handle":
        adata.layers["l1"] = _csr(24, 16, seed=9)
        held, snap = adata.layers, _as_cs(adata.layers["l1"]).copy()
    elif kind in {"held_raw_obs", "held_raw_var"}:
        adata.raw = adata.copy()
        assert (held := adata.raw) is not None
        snap = _as_cs(held.X).copy()
    elif kind == "shared_layer_raw":
        adata.layers["dup"], adata.raw = adata.X, adata
    elif kind == "dense_raw":
        adata.raw = ad.AnnData(X=_as_cs(adata.X).toarray())
    else:
        _as_cs(adata.X).data.flags.writeable = False

    _check_parity(adata, mask, axis=axis)
    if kind == "full_selection":
        _as_cs(adata.X).data[0] += 999.0
    elif kind == "held_raw_var":
        assert adata.raw is not None
        _as_cs(adata.raw.X).data[0] += 999.0
    if isinstance(held, ad._core.aligned_mapping.Layers):
        assert_equal(held["l1"], snap, exact=True)
    elif isinstance(held, ad._core.raw.Raw):
        assert held.shape == (24, 16)
        assert_equal(held.X, snap, exact=True)
    elif held is not None:
        assert_equal(held, snap, exact=True)


@pytest.mark.parametrize("case", ["failing_layer", "dup_obs"])
def test_inplace_compact_atomicity(case: str) -> None:
    """Exceptions during staging or duplicate validation leave `adata` untouched."""

    class _BoomLayer(np.ndarray):
        def __getitem__(self, idx: object) -> object:  # type: ignore[override]
            raise RuntimeError

    obs = (
        pd.DataFrame(index=["a", "a", "b", "c", "d", "e"])
        if case == "dup_obs"
        else None
    )
    with (
        nullcontext()
        if case == "failing_layer"
        else pytest.warns(UserWarning, match="not unique")
    ):
        adata = ad.AnnData(X=sparse.csr_matrix(np.eye(6, 4, dtype=np.float32)), obs=obs)
    if case == "failing_layer":
        adata.layers["bad"] = np.ones((6, 4), dtype=np.float32).view(_BoomLayer)
    orig_X = _as_cs(adata.X).copy()
    mask = np.array([True, True, True, True, True, False])
    with warnings.catch_warnings():
        if case == "dup_obs":
            warnings.simplefilter("error", UserWarning)
        with pytest.raises(RuntimeError if case == "failing_layer" else UserWarning):
            adata._inplace_subset_obs(mask)
    assert adata.shape == (6, 4)
    assert_equal(adata.X, orig_X, exact=True)


def test_inplace_compact_fallbacks_and_int8() -> None:
    """Cover narrow int8 indices, view, 2-D tuple, 2-D buffer owner, and resize refusal."""
    ad_i8 = ad.AnnData(X=sparse.eye(200, 4, format="csr", dtype=np.float32))
    orig_id = id(ad_i8._layers[None])
    exp_i8 = ad_i8[np.array([199]), :].copy()
    ad_i8._inplace_subset_obs(np.array([-1], dtype=np.int8))
    assert id(ad_i8._layers[None]) == orig_id
    assert_equal(exp_i8, ad_i8, exact=True)

    adata = ad.AnnData(X=_csr(20, 12, seed=4))
    mask = np.arange(20) % 5 != 0
    exp_2d = adata[mask, :6].copy()
    ad_2d = adata.copy()
    ad_2d._inplace_subset_obs((mask, slice(None, 6)))  # type: ignore[arg-type]
    assert_equal(exp_2d, ad_2d, exact=True)

    view = adata[:12]
    _check_parity(view, mask[:12])
    assert not view.is_view

    owner2d = np.zeros((3, 4), dtype=np.float32)
    m2d = sparse.csr_matrix(
        (owner2d.ravel(), np.zeros(12, np.int32), np.array([0, 6, 12], np.int32)),
        shape=(2, 4),
    )
    del owner2d
    assert not _is_sole_buffer_owner(m2d, "data")

    mat = _csr(20, 12, seed=5)
    extra_ref = mat.data if mat.data.flags.owndata else mat.data.base
    assert _shrink_buffer_inplace(mat, "data", 10).shape == (10,)
    assert extra_ref is not None


def test_inplace_compact_peak_memory_and_reclamation() -> None:
    """Verify >=50% tail reclamation and <50% smaller-buffer-first peak RAM bound."""
    rng, n_obs = np.random.default_rng(0), 20_000
    indptr = np.concatenate((
        [0],
        np.cumsum(rng.integers(80, 160, size=n_obs, dtype=np.int32)),
    ))
    nnz = int(indptr[-1])
    gc.collect()
    tracemalloc.start()
    try:
        mat = sparse.csr_matrix(
            (np.ones(nnz, np.float64), np.ones(nnz, np.int32), indptr),
            shape=(n_obs, 1_000),
        )
        adata = ad.AnnData(X=mat)
        del mat, indptr
        gc.collect()
        before_cur, _ = tracemalloc.get_traced_memory()
        adata._inplace_subset_obs(rng.random(n_obs) >= 0.2)
        gc.collect()
        after_cur, _ = tracemalloc.get_traced_memory()
        after_bytes = _as_cs(adata.X).data.nbytes + _as_cs(adata.X).indices.nbytes
        base2, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        adata._inplace_subset_obs(rng.random(adata.n_obs) < 0.45)
        gc.collect()
        _, peak2 = tracemalloc.get_traced_memory()
        final_bytes = _as_cs(adata.X).data.nbytes + _as_cs(adata.X).indices.nbytes
    finally:
        tracemalloc.stop()
    assert after_cur < 0.86 * before_cur
    assert peak2 - base2 < 0.25 * after_bytes
    assert final_bytes < 0.50 * after_bytes


@pytest.mark.skipif(sys.platform != "linux", reason="Uses Linux /proc/self/status")
def test_inplace_compact_rss_no_copy_spike() -> None:
    """Verify OS peak RSS stays ~1x on >=50% keep and VmRSS drops on both regimes."""
    script = """\
import gc
from pathlib import Path
import numpy as np
from scipy import sparse
import anndata as ad
def rss_hwm():
    vals = {l.split()[0]: int(l.split()[1]) * 1024 for l in Path("/proc/self/status").read_text().splitlines() if l.startswith(("VmRSS:", "VmHWM:"))}
    return vals["VmRSS:"], vals["VmHWM:"]
rng, n_obs = np.random.default_rng(0), 80_000
indptr = np.concatenate(([0], np.cumsum(rng.integers(150, 250, size=n_obs, dtype=np.int32))))
nnz = int(indptr[-1])
mat = sparse.csr_matrix((np.ones(nnz, np.float32), np.ones(nnz, np.int32), indptr), shape=(n_obs, 10_000))
adata = ad.AnnData(X=mat); del mat, indptr; gc.collect()
mat_bytes = adata.X.data.nbytes + adata.X.indices.nbytes
r0, h0 = rss_hwm()
adata._inplace_subset_obs(rng.random(n_obs) >= 0.2); gc.collect()
r1, h1 = rss_hwm()
assert h1 - h0 < 0.15 * mat_bytes and r0 - r1 > 0.10 * mat_bytes
adata._inplace_subset_obs(rng.random(adata.n_obs) < 0.3); gc.collect()
r2, _ = rss_hwm()
assert r1 - r2 > 0.40 * mat_bytes"""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COV_CORE", "COVERAGE_"))
    }
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_inplace_compact_singledispatch_extensibility() -> None:
    """External backends register once on `_get_major_compactor` (incl. held .raw)."""

    class CustomCSR(sparse.csr_matrix):
        pass

    called: list[tuple[Literal[0, 1], int, bool]] = []

    def _compact_custom(
        mat: object, mask: NDArray[np.bool_], *, axis: Literal[0, 1], sole_mat_ref: bool
    ) -> CustomCSR:
        assert isinstance(mat, CustomCSR)
        called.append((axis, int(np.count_nonzero(mask)), sole_mat_ref))
        return CustomCSR(mat[mask, :])

    @_get_major_compactor.register(CustomCSR)
    def _get_custom(mat: CustomCSR, *, axis: Literal[0, 1]) -> _MajorCompactor | None:
        return _compact_custom if axis == 0 else None

    adata = ad.AnnData(X=CustomCSR(np.eye(10, dtype=np.float32)))
    adata.raw = adata.copy()
    held_raw = adata.raw
    adata._inplace_subset_obs(slice(2, 7))
    assert called == [(0, 5, True), (0, 5, False)]
    assert isinstance(adata.X, CustomCSR)
    assert adata.shape == (5, 10)
    assert adata.raw is not None
    assert adata.raw.shape == (5, 10)
    assert held_raw is not None
    assert held_raw.shape == (10, 10)
