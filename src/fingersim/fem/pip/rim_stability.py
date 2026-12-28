"""支持層の両端変位を保ち、活動接触を含む二次変分を参照配置と比較する。"""

from __future__ import annotations

import numpy as np


def absmax(x):
    return float(np.max(np.abs(x.data), initial=0.0))


def symmetric(a):
    """丸めを超える非対称な接線はエネルギー判定に使わない。"""
    if (
        a.ndim != 2
        or not a.shape[0]
        or a.shape[0] != a.shape[1]
        or not np.isfinite(a.data).all()
        or absmax(a - a.T) > 1e-10 * max(absmax(a), 1e-15)
    ):
        raise ValueError("保存系の対称な接線が必要です")
    return (0.5 * (a + a.T)).tocsc()


def null_basis(g):
    """接触する節点だけで直交基底を作り、それ以外の自由度はそのまま残す。"""
    from scipy.linalg import null_space
    from scipy.sparse import coo_matrix, eye

    n, m = g.shape
    if not m or m <= n or not np.isfinite(g.data).all():
        raise ValueError("拘束の数または勾配が不正です")
    if n == 0:
        return eye(m, format="csc")
    c = g.copy().tocsr()
    c.eliminate_zeros()
    use = np.unique(c.indices)
    local = c[:, use].toarray()
    norm = np.linalg.norm(local, axis=1)
    if norm.min() <= 1e-13:
        raise ValueError("接触勾配が固定自由度にしかありません")
    q = null_space(local / norm[:, None], rcond=1e-10)
    if len(use) - q.shape[1] != n:
        raise ValueError("接触の一次独立性がありません")
    free = np.setdiff1d(np.arange(m), use)
    i, j = np.nonzero(q)
    values = np.r_[q[i, j], np.ones(len(free))]
    z = coo_matrix(
        (values, (np.r_[use[i], free], np.r_[j, q.shape[1] + np.arange(len(free))])), shape=(m, m - n)
    ).tocsc()
    if absmax(g @ z) > 1e-10 * absmax(g):
        raise ArithmeticError("線形化した接触条件が残っています")
    return z


def negative_count(a):
    """対称置換と 1×1 ピボットに限って LDLᵀ の負の対角数を数える。"""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    a = symmetric(a)
    lu = splu(a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True, Equil=False))
    diag = lu.U.diagonal()
    if (
        not np.array_equal(lu.perm_r, lu.perm_c)
        or not np.isfinite(diag).all()
        or np.min(np.abs(diag)) <= 1e-13 * absmax(a)
        or absmax(lu.U - diags(diag) @ lu.L.T) > 1e-8 * absmax(lu.U)
    ):
        raise ArithmeticError("対称分解の符号を検証できません")
    return int((diag < 0).sum())


def minimum(a, reference):
    """基準の弾性剛性で規格化した最小固有値。上下で慣性を再計算する。"""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh

    a, b = symmetric(a), symmetric(reference)
    if a.shape != b.shape or negative_count(b) != 0:
        raise ValueError("基準剛性が正定値でありません")
    # ゼロ近傍の負側モードを取り逃がさないよう、最小固有値より
    # 下から探索する。基準剛性の単位で幅を倍にしていく。
    shift = -1.0e-4
    while negative_count(a - shift * b):
        shift *= 2
        if shift < -1e6:
            raise ArithmeticError("最小固有値の探索区間が決まりません")
    if a.shape[0] <= 100:
        ev, q = eigh(a.toarray(), b.toarray(), subset_by_index=[0, 0])
    else:
        start = np.random.default_rng(2419).normal(size=a.shape[0])
        ev, q = eigsh(a, k=1, M=b, sigma=shift, which="LM", v0=start, tol=1e-10)
    val = float(ev[0])
    v = q[:, 0]
    av, bv = a @ v, b @ v
    err = np.linalg.norm(av - val * bv) / (max(abs(val), 1e-6) * np.linalg.norm(bv))
    if not np.isfinite(val) or not err < 1e-6:
        raise ArithmeticError("一般化固有値の残差が大きすぎます")
    delta = max(1, abs(val)) * 1e-6
    lo, hi = val - delta, val + delta
    below = negative_count(a - lo * b)
    above = negative_count(a - hi * b)
    if below != 0 or above < 1:
        raise ArithmeticError("最小固有値を正負の変化で挟めません")
    return v, dict(min_ratio=val, lower=lo, upper=hi, below=below, above=above, residual=err)


def mobile(model, state, base, scope):
    """骨との接触面が動かない範囲で中央索の自由度を広げる。

    支持内部だけ、加えて付着縁の前後各1区画の内部、または切断端と
    中節骨との活動面を除く全自由度。支持層底面はいずれも動かさない。
    """
    interior = model.mount[1:-1].ravel()
    if np.intersect1d(model.grid, interior).size or np.intersect1d(model.faces, interior).size:
        raise ValueError("支持層内の節点が中央索と重なっています")
    if not np.array_equal(base.free, state.free) or not np.isin(interior, state.free).all():
        raise ValueError("初期配置の自由度が異なるか、支持層に固定点があります")
    if scope == "support":
        return interior
    if scope not in ("rim", "tendon"):
        raise ValueError("自由にする腱の範囲が不正です")
    blocked = np.zeros(len(model.faces), bool)
    for u in (state, base):
        if u.pressure.shape != (len(model.faces), 5) or not np.isfinite(u.pressure).all():
            raise ValueError("中節骨との接触を確定できません")
        blocked |= np.any(u.pressure != 0, axis=1)
    candidates = model.grid
    if scope == "rim":
        candidates = candidates[:, :, abs(model.columns - model.columns[model.rim]) < 1.0]
    tendon = np.setdiff1d(np.intersect1d(candidates, state.free), model.faces[blocked])
    if not len(tendon):
        raise ValueError("動かせる腱の節点がありません")
    return np.r_[interior, tendon]


def matrices(model, state, hinge, mu, scope="support"):
    """中節骨との接触の非対称な接線を使わず、活動する壁と材料の剛性を取る。"""
    from . import fold

    base = model.evaluate(model.X)
    nodes = mobile(model, state, base, scope)
    index = np.full(len(state.x), -1, dtype=int)
    index[state.free] = np.arange(len(state.free))
    dofs = (3 * index[nodes, None] + np.arange(3)).ravel()
    k, g = fold.linear_system(state, hinge, mu, rows_to_use=np.flatnonzero(mu > 0))

    def extract(matrix):
        return symmetric(matrix.tocsr()[dofs][:, dofs])

    restricted = g[:, dofs].tocsr()
    z = null_basis(restricted)
    h, m = extract(k), extract(base.tangent)
    return nodes, h, m, restricted, z


def elastic_gram(gradient, weights, modulus, nu):
    """初期配置での弾性エネルギーの二次形式。第一軸は変位方向、第二軸は要素。

    線維の引張項は三次から、等容の追加項は四次から効く。
    圧縮側の指数関数の二次項は通常の体積項と一致する。
    """
    h, w = np.asarray(gradient, float), np.asarray(weights, float)
    if (
        h.ndim != 5
        or h.shape[-2:] != (3, 3)
        or not h.size
        or w.shape != h.shape[1:3]
        or not np.isfinite(h).all()
        or not np.isfinite(w).all()
        or (w <= 0).any()
        or not 0 < modulus < np.inf
        or not -1 < nu < 0.5
    ):
        raise ValueError("変形勾配の増分、弾性率、体積重みに誤りがあります")
    ez = 0.5 * (h + h.swapaxes(-1, -2))
    trace = np.trace(ez, axis1=-2, axis2=-1)
    mu = modulus / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    shear = np.einsum("meqij,neqij,eq->emn", ez, ez, w)
    bulk = np.einsum("meq,neq,eq->emn", trace, trace, w)
    return 2 * mu * shear + lam * bulk


def assurance(gram):
    """同じ参照配置の剛性内積で規格化した MAC。符号と固有ベクトルの倍率に不変。"""
    g = np.asarray(gram, float)
    if (
        g.ndim != 2
        or g.shape[0] != g.shape[1]
        or not g.size
        or not np.isfinite(g).all()
        or np.any(g.diagonal() <= 0)
        or not np.allclose(g, g.T, atol=1e-13, rtol=1e-12)
    ):
        raise ValueError("基準剛性の内積が不正です")
    n = np.sqrt(g.diagonal())
    q = g / n[:, None] / n[None, :]
    if np.min(np.linalg.eigvalsh(q)) < -1e-10:
        raise ValueError("基準剛性の内積が半正定値ではありません")
    return q * q


def incremental_space(nodes, ties):
    """平衡点を動かさず、変分だけを厚さ方向の線形補間に限る。"""
    from scipy.sparse import eye, kron

    if (
        nodes.ndim != 1
        or nodes.dtype.kind not in "iu"
        or not len(nodes)
        or len(np.unique(nodes)) != len(nodes)
        or not np.isin(nodes, ties.all_free).all()
        or not np.isin(ties.slaves, nodes).all()
    ):
        raise ValueError("可動点と変分に課す補間条件が一致しません")
    kept = nodes[~np.isin(nodes, ties.slaves)]
    moving = np.isin(ties.parents, nodes)
    if np.any(~moving & np.isin(ties.parents, ties.slaves)) or not len(kept):
        raise ValueError("追加節点が他の追加節点に依存します")
    matrix = ties.P[nodes][:, kept]
    if absmax(matrix[np.isin(nodes, ties.slaves)]) > 1.0:
        raise ValueError("変分が線形補間になりません")
    return kron(matrix, eye(3), format="csr")


def restricted_mode(k, m, g, space):
    """同じ釣り合い・全接触のまま、変位の部分空間ごとに最も柔らかい方向を取る。"""
    if (
        k.shape != m.shape
        or g.shape[1] != k.shape[0]
        or space.shape[0] != k.shape[0]
        or space.shape[1] > space.shape[0]
        or not space.shape[1]
        or not np.isfinite(space.data).all()
    ):
        raise ValueError("変分の写像または接線の形が異なります")
    basis = space @ null_basis((g @ space).tocsr())
    v, stats = minimum(basis.T @ k @ basis, basis.T @ m @ basis)
    q = basis @ v
    q /= np.linalg.norm(q.reshape(-1, 3), axis=1).max()
    tilt = np.max(np.abs(g @ q), initial=0)
    if not tilt < 1e-9:
        raise ValueError("全活動面の接触を保つ変位になりません")
    reference = float(q @ (m @ q))
    current = float(q @ (k @ q))
    if not (reference > 0 and np.isclose(current / reference, stats["min_ratio"], rtol=1e-7, atol=1e-10)):
        raise ValueError("可動域を戻した後で相対剛性が異なります")
    return q, dict(
        tangent=basis.shape[1],
        omitted=space.shape[0] - space.shape[1],
        linear_residual=tilt,
        curvature_N_mm=current,
        reference_N_mm=reference,
        **stats,
    )
