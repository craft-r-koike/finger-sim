"""中央索の付着縁。隣接面が自由側で折り重なることと、各 HEX8 内の向きを分けて調べる。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bond_stress import elements
from .constitutive import CORNERS
from .surfaces import signed, surface


@dataclass(frozen=True)
class Witness:
    sample: int
    layer: int
    row: int
    column: int
    xi: float
    eta: float
    zeta: float
    error_mm: float
    distance_mm: float


def inverse(cell, point):
    """三重線形写像の逆を Newton 法で求め、内部で位置を復元できた場合だけ証拠とする。"""
    relative = cell - point
    q = np.zeros(3)
    for _ in range(20):
        a = 1 + q * CORNERS
        residual = a.prod(1) @ relative / 8
        error = float(np.linalg.norm(residual))
        if error < 1e-13:
            if np.max(abs(q)) < 1 - 1e-7:
                return q, error
            break
        if np.max(abs(q)) > 3:
            break
        gradient = (CORNERS * a[:, [1, 2, 0]] * a[:, [2, 0, 1]]) / 8
        try:
            q -= np.linalg.solve(relative.T @ gradient, residual)
        except np.linalg.LinAlgError:
            break
    return None


def witnesses(source, target):
    """閉曲面で負になる標本点を親 HEX8 へ逆写像。未確認の負値も棄却に残す。"""
    _, _, points = surface(source)
    v, f, _ = surface(target)
    distance = signed(points, v, f, check_winding=True, corrections=[])
    marked = np.flatnonzero(distance < -1e-6)
    proof = []
    if marked.size:
        grid = np.arange(np.prod(target.shape[:3])).reshape(target.shape[:3])
        cells = target.reshape(-1, 3)[elements(grid)]
        blocks = cells.reshape(-1, 8, 3)
        lower, upper = blocks.min(1), blocks.max(1)
        for k in marked:
            point = points[k]
            for j in np.flatnonzero(((lower <= point) & (point <= upper)).all(1)):
                result = inverse(blocks[j], point)
                if result is not None:
                    q, error = result
                    indices = map(int, np.unravel_index(j, cells.shape[:3]))
                    proof.append(Witness(int(k), *indices, *q, error, float(distance[k])))
                    break
    return distance.min(), int(marked.size), sorted(proof, key=lambda w: w.distance_mm)


def skew(a):
    i, j, k = a
    return np.array(((0, -k, j), (k, 0, -i), (-j, i, 0)))


def triple_hessian(a, e, b):
    A, E, B = skew(a), skew(e), skew(b)
    zero = np.zeros_like(A)
    return np.block([[zero, -B, E], [B, zero, -A], [-E, A, zero]])


class Hinge:
    """共有辺の外側で、腱の下面と支持層の近位壁が開いている向きを保つ対照。

    辺の両端 T0, T1、腱の自由側の節点 A と近位壁の節点 B を使い、
    H = det(A-T0, T1-T0, B-T0) / S0 >= 0。S0 は基準配置の面積。
    変位を縛るばねは入れない。H=0 のときだけ乗数が非負の力を伝える。
    """

    split = 3

    def __init__(self, X, grid, mount, *, layers=1, mode="ends"):
        rim = grid.shape[2] - mount.shape[2]
        if (
            mode not in ("ends", "envelope")
            or grid.ndim != 3
            or mount.ndim != 3
            or rim < 1
            or not 1 <= layers < len(mount)
            or mount.shape[1] < 2
            or not np.array_equal(grid[0, :, rim:], mount[-1])
        ):
            raise ValueError("付着縁の格子または検査点が不正です")
        self.mode = mode
        ids = []
        coords = []
        for depth in range(1, layers + 1):
            for j in range(mount.shape[1] - 1):
                t0, t1 = mount[-1, j : j + 2, 0]
                for i, k in ((0, 0), (1, 1), (0, 1), (1, 0)):
                    if i != k and mode == "ends":
                        continue
                    ids.append((t0, t1, grid[0, j + i, rim - 1], mount[-1 - depth, j + k, 0]))
                    coords.append((depth, j, i, k))
        self.ids = np.array(ids, dtype=int)
        self.coords = np.array(coords, dtype=int)
        self.area = np.ones(len(ids))
        self.area = self.areas(X)
        if not np.isfinite(self.area).all() or np.any(self.area <= 0) or not (self.gaps(X) > 0).all():
            raise ValueError("初期配置で中央索と近位壁の向きが不正です")

    def vectors(self, x):
        p, q, a, b = x[self.ids].transpose(1, 0, 2)
        return a - p, q - p, b - p

    def areas(self, x):
        a, e, _ = self.vectors(x)
        return np.linalg.norm(np.cross(a, e), axis=1)

    def gaps(self, x):
        a, e, b = self.vectors(x)
        return (np.cross(a, e) * b).sum(1) / self.area

    def gradients(self, x):
        a, e, b = self.vectors(x)
        ga, ge, gb = np.cross(e, b), np.cross(b, a), np.cross(a, e)
        return np.stack((-ga - ge - gb, ge, ga, gb), axis=1) / self.area[:, None, None]

    def hessian(self, x, i):
        p, q, a, b = x[self.ids[i]]
        H = triple_hessian(a - p, q - p, b - p)
        # [A-T0,E,B-T0] を節点 [T0,T1,A,B] に引き戻す。
        L = np.kron([[-1, 0, 1, 0], [-1, 1, 0, 0], [-1, 0, 0, 1]], np.eye(3))
        return L.T @ H @ L / self.area[i]

    def projection(self, x, i):
        """候補 B の共面時の位置。面の延長上の拘束を真の面接触と混同しない。"""
        p, q, a, b = x[self.ids[i]]
        u, v = np.linalg.lstsq(np.column_stack((a - p, q - p)), b - p, rcond=None)[0]
        return float(u), float(v + self.coords[i, 2] * u)

    def resultants(self, x, multipliers):
        """内力側に加える項。共有辺の節点は腱側、近位壁節点は支持側に計上する。"""
        tendon, support = np.zeros_like(x), np.zeros_like(x)
        n = self.split
        if hasattr(self, "selected_gradients"):
            # 非適格となった反力も、次の反復で解放するまでは省略しない。
            ids = np.flatnonzero(multipliers)
            if not len(ids):
                return tendon, support
            loss = -self.selected_gradients(x, ids) * multipliers[ids, None, None]
            nodes = self.ids[ids]
        else:
            loss = -self.gradients(x) * multipliers[:, None, None]
            nodes = self.ids
        np.add.at(tendon, nodes[:, :n], loss[:, :n])
        np.add.at(support, nodes[:, n:], loss[:, n:])
        return tendon, support

    def eligible(self, x):
        return np.ones(len(self.ids), dtype=bool)


def linear_system(state, hinge, multipliers, *, rows_to_use=None):
    """接触の幾何剛性を含む K と、指定行の G。既定では全ての行を返す。"""
    from scipy.sparse import coo_matrix

    N = state.residual.size
    eq = np.full(len(state.x), -1, dtype=int)
    eq[state.free] = np.arange(len(state.free))
    width = 3 * hinge.ids.shape[1]
    ids = hinge.ids if rows_to_use is None else hinge.ids[rows_to_use]
    dofs = (eq[ids, None] * 3 + np.arange(3)).reshape(-1, width)
    use = dofs >= 0
    rows = np.broadcast_to(np.arange(len(dofs))[:, None], dofs.shape)
    if rows_to_use is None:
        g = hinge.gradients(state.x)
    elif hasattr(hinge, "selected_gradients"):
        g = hinge.selected_gradients(state.x, rows_to_use)
    else:
        g = hinge.gradients(state.x)[rows_to_use]
    g = g.reshape(-1, width)
    G = coo_matrix((g[use], (rows[use], dofs[use])), shape=(len(rows), N)).tocsr()
    affected = np.flatnonzero(multipliers)
    K = state.tangent.tocsr()
    if affected.size:
        # 反復前の荷重の Hessian は、現在の射影の有効性に関係なく含める。
        D = (eq[hinge.ids[affected], None] * 3 + np.arange(3)).reshape(-1, width)
        r, c = np.broadcast_arrays(D[:, :, None], D[:, None, :])
        ok = (r >= 0) & (c >= 0)
        h = np.stack([multipliers[i] * hinge.hessian(state.x, i) for i in affected])
        K -= coo_matrix((h[ok], (r[ok], c[ok])), shape=(N, N)).tocsr()
    return K, G


class PivotFailure(RuntimeError):
    """許された候補の追加・除荷が巡回し、線形相補性問題を解けない。"""


def linear_step(
    state, hinge, multipliers, *, nested, damping=0.0, reuse=True, track_active=False, retain=(), release=()
):
    """接線の線形相補性問題。釣り合いを解いた後の変位で離隔と圧縮を判別する。"""
    from scipy.sparse.linalg import splu

    if not np.isfinite(damping) or damping < 0:
        raise ValueError("予測用の対角係数を確認してください")
    # 毎回全候補を幾何から判定する。適格な行だけで線形問題を組み立て、
    # 圧縮側の反力を全候補の番号に戻す。活動集合を前回の部分集合には限定しない。
    valid = hinge.eligible(state.x)
    if len(retain):
        valid = valid.copy()
        valid[list(retain)] = True
    if len(release):
        valid = valid.copy()
        valid[list(release)] = False
    choice = np.flatnonzero(valid)
    K, G = linear_system(state, hinge, multipliers, rows_to_use=choice)
    if damping:
        from scipy.sparse import diags

        # 予測方向を変えるだけの項。各節点の 3×3 対角ブロックの平均固有値を
        # 用いて等方にし、剛体回転に対して不変にする。内力と接触則は変えない。
        scale = np.abs(K.diagonal().reshape(-1, 3).mean(axis=1))
        K = K + diags(damping * np.repeat(scale, 3))
    lu = splu(K.tocsc(), permc_spec="NATURAL" if nested else "MMD_AT_PLUS_A")
    initial = lu.solve(-state.residual)
    # g(x+δx) ≈ b + G K⁻¹ Gᵀ λ。全ての接触候補に対する密行列は作らず、
    # 新たに負になる組だけ既存の分解で解き、以前の活動点の除荷も許す。
    gaps = hinge.gaps(state.x)[choice]
    b = gaps + G @ initial
    norm = np.maximum(np.sqrt(np.asarray(G.multiply(G).sum(axis=1)).ravel()), 1e-12)
    # 薄い壁では接線が不定になり、開離状態から 1 点ずつ加えると同じ集合に
    # 戻る場合がある。そのときだけ直前の圧縮反力から同じ問題を解き直す。
    # 傾き、右辺、許容値は変えず、追加・除荷の双方を許す。
    columns = {}

    def column(j):
        if j not in columns:
            columns[j] = G @ lu.solve(G.getrow(j).toarray().ravel())
        return columns[j]

    def pivot(active):
        pressure = np.zeros_like(b)
        pressure[active] = multipliers[choice[active]]
        seen = set()
        for _ in range(120):
            if active:
                # 乗数を負にする候補はゼロで止め、残る組を解き直す。
                a = np.column_stack([column(j)[active] for j in active])
                try:
                    full = np.linalg.solve(a, -b[active])
                except np.linalg.LinAlgError as exc:
                    raise RuntimeError("一次独立でない接触条件があります") from exc
                prev = pressure[active]
                negatives = np.flatnonzero(full < 0)
                if negatives.size:
                    ratio = prev[negatives] / (prev[negatives] - full[negatives])
                    j = ratio.argmin()
                    pressure[active] = np.maximum(0, prev + ratio[j] * (full - prev))
                    pressure[active.pop(negatives[j])] = 0.0
                    continue
                pressure[active] = full
            gap = b.copy()
            for j in active:
                gap += columns[j] * pressure[j]
            scores = np.where(gap < -1e-12, gap / norm, 0.0)
            scores[active] = 0.0
            j = int(np.argmin(scores)) if len(scores) else 0
            if not len(scores) or not scores[j]:
                load = G.T @ pressure - state.residual
                dx = lu.solve(load)
                opening = gaps + G @ dx
                if (
                    not np.isfinite(dx).all()
                    or not np.isfinite(pressure).all()
                    or np.linalg.norm(K @ dx - load) > 1e-8 * max(1e-4, np.linalg.norm(load))
                    or np.min(opening, initial=0) < -1e-10
                    or np.max(abs(opening[active]), initial=0) > 1e-10
                ):
                    raise RuntimeError("付着縁の線形化した力と拘束条件が不一致です")
                extended = np.zeros_like(multipliers, dtype=float)
                extended[choice] = pressure
                return dx.reshape(-1, 3), extended
            key = tuple(active)
            if key in seen:
                break
            seen.add(key)
            active.append(j)

    # 不定な接線では相補性を満たす方向も複数あり得る。継続指定時は
    # 直前の活動集合を出発点とし、追加と解放を認めたまま解く。
    old = np.flatnonzero(multipliers[choice] > 0) if reuse else []
    starts = [[], list(old)] if len(old) else [[]]
    if track_active:
        starts.reverse()
    for active in starts:
        result = pivot(active)
        if result is not None:
            return result
    raise PivotFailure("付着縁の線形相補性問題が収束しません")


def errors(state, hinge, multipliers):
    """残差と相補条件を別の単位で照合する。"""
    t, s = hinge.resultants(state.x, multipliers)
    h = hinge.gaps(state.x)
    c = np.where(hinge.eligible(state.x), np.minimum(h, multipliers), multipliers)
    F = state.residual + (t + s)[state.free].ravel()
    return float(np.linalg.norm(F)), float(np.linalg.norm(c, np.inf))


def _correct(state, hinge, mu, nested, track_active, predictor):
    try:
        return linear_step(state, hinge, mu, nested=nested, track_active=track_active)
    except PivotFailure:
        if not predictor:
            raise
        # 接触候補の切替は後半にも生じる。元の接線で候補が巡回した
        # 反復にだけ対角項を入れ、直線探索と切替の残差には元の式を使う。
        direction, next_mu, _ = _predict(state, hinge, mu, nested, 0.003)
        return direction, next_mu


def _switch(model, hinge, x, direction, proposed, reference, steps, *, track_active=False, predictor=False, base=None):
    """接触する面が替わるとき、最大 4 回の全ステップをまとめて試す。

    開離する候補では途中の非零の乗数と正の隙間の組が残差を増やす。
    最後に同じ残差を減らせた場合に限り、途中の試行を含めて採用する。
    """
    log = []
    bridged = False
    for _ in range(min(4, steps)):
        alpha = 0.0
        while True:
            y = x.copy()
            y[model.movable] += direction
            try:
                state = model.evaluate(y)
                f, r = errors(state, hinge, proposed)
                break
            except FloatingPointError:
                if not predictor or base is None or alpha >= 0.3:
                    raise
                # 要素が反転するか射影を確定できない場合、この試行を捨てて
                # 直前の有効な状態から予測し直す。変位・反力の切り詰めは行わない。
                direction, proposed, alpha = _predict(
                    base[0], hinge, base[1], model.nested, 0.003 if not alpha else np.nextafter(alpha, np.inf)
                )
        x = y
        if np.hypot(f, r) <= reference * (1 - 1e-4) and (not bridged or hinge.eligible(x)[proposed > 0].all()):
            return x, proposed, log
        log.append((f, r, 1.0))
        if len(log) < min(4, steps):
            base = (state, proposed)
            if predictor and track_active and isinstance(hinge, RimEdges):
                retain = hinge.crossing_switch(x, proposed)
                if retain:
                    try:
                        direction, proposed = linear_step(
                            state, hinge, proposed, nested=model.nested, track_active=True, retain=retain
                        )
                    except PivotFailure:
                        pass
                    else:
                        bridged = True
                        continue
            direction, proposed = _correct(state, hinge, proposed, model.nested, track_active, predictor)
    raise RuntimeError("接触候補の切り替え後も残差が減りません")


def _predict(state, hinge, mu, nested, previous):
    """候補の巡回・切替時の反転に対して、予測方向に節点別の対角項を入れる。"""
    for alpha in (0.0, 0.003, 0.03, 0.3):
        if alpha < previous:
            continue
        try:
            dx, proposed = linear_step(state, hinge, mu, nested=nested, damping=alpha, reuse=False)
        except PivotFailure:
            if alpha == 0.3:
                raise
            continue
        return dx, proposed, alpha
    raise ValueError("予測係数の範囲が不正です")


def solve(
    model,
    hinge,
    initial,
    *,
    max_iter=32,
    verbose=False,
    predictor=False,
    track_active=False,
    early_edges=False,
    direct=False,
    free_stations=False,
):
    """全自由度を再平衡。全段階で反復数を合算し、最後に全条件を満たす解だけを返す。"""
    if type(free_stations) is not bool or (free_stations and not isinstance(hinge, RimEdges)):
        raise ValueError("壁辺の接線力検査には辺の接触が必要です")
    if type(early_edges) is not bool or (early_edges and not isinstance(hinge, RimEdges)):
        raise ValueError("辺に移行する予備計算は辺の接触を含む場合だけ指定できます")
    # 初期の重なりが大きいと共通垂線の組も入れ替わるので、面の解を
    # 初期値として使う。各段階で既存の全拘束を同じ順序で残す。
    stages = [hinge]
    if type(direct) is not bool or (direct and (early_edges or not isinstance(hinge, RimEdges))):
        raise ValueError("全拘束を最初から解く場合は辺を含め、予備段階を外してください")
    while not direct and isinstance(stages[-1], RimEdges):
        # 両面に稜があって早期移行と活動点の継続を併用する予測では、
        # 一方の稜だけの予備問題に解がない場合がある。点・面の予備解から
        # 直ちに両向きの辺を同時に加え、片側だけを平衡させる段階を省く。
        if early_edges and predictor and track_active:
            stages.append(stages[-1].limit)
        else:
            stages.append(stages[-1].previous())
    x = np.array(initial, dtype=float, copy=True)
    mu = np.zeros(0)
    history = []
    for stage in reversed(stages):
        base = np.zeros(len(stage.ids))
        base[: len(mu)] = mu
        state, mu, steps = _stage(
            model,
            stage,
            x,
            base,
            max_iter - len(history),
            verbose,
            predictor,
            track_active,
            provisional=early_edges and stage is not hinge and isinstance(stage, RimLimit),
            free_stations=free_stations and stage is hinge,
        )
        x = state.x
        history.extend(steps)
    return state, mu, history


def width_bridges(hinge, x, mu):
    """壁の同一の横辺を共有し、腱の同じ横辺と接触する候補を探す。

    法線錐を出た直前の荷重を予測方向にだけ用いる。共通垂線が有限な
    両線分の内部にあり表側のときに限る。返す番号は元の全候補での番号。
    """
    valid = hinge.eligible(x)
    gap = hinge.gaps(x)
    kind = hinge.coords[:, 4]
    old = np.flatnonzero((kind == -39) & (mu > 0) & ~valid)
    targets = np.flatnonzero(valid & ((mu > 0) | (gap < 0)) & (kind >= -39) & (kind <= -34))
    rows = []
    for k in old:
        group, i = hinge.locate(k) if isinstance(hinge, BothRims) else (hinge, k)
        j = i - group.width_start
        edge = group.crossings
        if not np.array_equal(group.ids[i], edge.ids[j]):
            raise ValueError("予測対象の壁辺と節点が異なります")
        nodes = group.ids[i]
        common = []
        for q in targets:
            if isinstance(hinge, BothRims) and hinge.locate(q)[0] is not group:
                continue
            other = hinge.ids[q]
            if not np.array_equal(nodes[1:3], other[1:3]):
                continue
            # 中央索 A–C が同じ。B–D は同じ壁要素の下辺または次の上辺。
            # 隣接する横辺同士では T–S と B–D のどちらを共有してもよい。
            same = (
                np.array_equal(nodes[5:7], other[5:7])
                or np.array_equal(nodes[5:7], other[[4, 7]])
                or kind[q] == -39
                and np.array_equal(nodes[[4, 7]], other[5:7])
            )
            if same:
                common.append(int(q))
        interior = bool(edge.use[j])
        rows.append(
            dict(
                index=int(k),
                load_N=float(mu[k]),
                gap_mm=float(gap[k]),
                fraction=edge.uv[j].tolist(),
                facing_interiors=interior,
                adjacent=common,
                retain=interior and bool(common),
            )
        )
    return rows


def vertex_bridges(hinge, x, mu):
    """端点と同じ辺の内部で、同じ壁に対する極小位置が交代するときの予測候補。"""
    face = hinge.free if isinstance(hinge, BothRims) else hinge
    if not hasattr(face, "vertices") or not hasattr(face, "tendon_edges"):
        return []
    valid = hinge.eligible(x)
    vertex = face.vertices
    v0 = face.vertex_start
    e0 = face.tendon_start
    surface = face.tendon_edges.surface
    vs = slice(v0, v0 + len(vertex.ids))
    edges = slice(e0, e0 + len(surface.ids))
    # 節点自体の双一次面上の正射影は必要。隣の辺に沿って隙間が
    # さらに小さくなるため、節点が極小でなくなった場合に限る。
    old = np.flatnonzero((mu[vs] > 0) & ~valid[vs] & (vertex.coords[:, 4] == -60))
    if not len(old):
        return []
    gap = hinge.gaps(x)
    new = np.flatnonzero(valid[edges] & ((mu[edges] > 0) | (gap[edges] < 0)))
    projected = vertex.surface.eligible(x)
    rows = []
    for i in old[projected[old]]:
        k = i + v0
        node = vertex.point[i]
        normal = vertex.surface.n[i]
        for j in new:
            q = j + e0
            y = hinge.ids[q]
            if node not in y[1:3] or not np.array_equal(y[4:], vertex.ids[i, 4:]):
                continue
            other = y[1] if y[2] == node else y[2]
            if other not in vertex.near[i] or surface.normal[j] @ normal <= 0:
                continue
            step = x[other] - x[node]
            slope = float(step @ normal)
            if slope >= -128 * np.finfo(float).eps * np.linalg.norm(step):
                continue
            rows.append(
                dict(
                    index=int(k),
                    neighbor=int(q),
                    node=int(node),
                    toward=int(other),
                    slope_mm=slope,
                    fraction=float(surface.t[j]),
                    gap_mm=float(gap[k]),
                    load_N=float(mu[k]),
                    retain=True,
                )
            )
            break
    return rows


def width_fans(hinge, x, loads):
    """同じ横辺に圧接する壁の二つの横辺と、それらの間にある三角面の稜。"""
    if not isinstance(hinge, RimEdges):
        return []
    kinds = hinge.coords[:, 4]
    active = loads > 0
    mids = np.flatnonzero(active & (kinds >= -38) & (kinds <= -35))
    if not len(mids) or np.count_nonzero(active & (kinds == -39)) < 2:
        return []
    ends = {}
    for i in np.flatnonzero(active & (kinds == -39)):
        group, j = hinge.locate(i) if isinstance(hinge, BothRims) else (hinge, i)
        edge = group.crossings
        edge.compute(x)
        at = j - group.width_start
        if edge.use[at]:
            ends[group, *hinge.ids[i, [1, 2, 5, 6]]] = (int(i), edge.n[at])
    fans = []
    for i in mids:
        group, j = hinge.locate(i) if isinstance(hinge, BothRims) else (hinge, i)
        a, b = hinge.ids[i, 1:3]
        u, v, w, t = hinge.ids[i, 4:]
        if (group, a, b, u, t) not in ends or (group, a, b, v, w) not in ends:
            continue
        ridges = group.tendon_edges.ridges
        ridges.compute(x)
        at = j - group.tendon_start - group.tendon_edges.start
        if not ridges.interior[at]:
            continue
        top, n = ends[group, a, b, u, t]
        bottom, m = ends[group, a, b, v, w]
        if n @ m > 0 and n @ ridges.n[at] < 0:
            fans.append(((int(i), top, bottom), n.copy()))
    return fans


def _planar_step(model, hinge, state, mu, fans, limit):
    """丸めが効く候補でも、自由節点だけで全接触の条件と外力の残差を取り直す。"""
    from .rim_plane import inside_cones, rounded_planes

    x = state.x
    invalid = set(np.flatnonzero((mu > 0) & ~hinge.eligible(x)))
    for indices, normal in fans:
        if not invalid or not invalid.issubset(indices):
            continue
        k = indices[0]
        nodes = hinge.ids[k, [7, 6, 5, 4, 2, 1]]
        if len(set(nodes)) != 6 or not np.isin(nodes, model.movable).all():
            continue
        corner = int(hinge.coords[k, 4] + 38)
        origin = x[nodes]
        for points in rounded_planes(origin):
            if not inside_cones(points, corner, normal):
                continue
            y = x.copy()
            y[nodes] = points
            valid = hinge.eligible(y)
            if not valid[mu > 0].all():
                continue
            trial = model.evaluate(y, tangent=False)
            if not np.array_equal(trial.x, y):
                continue
            force, other = errors(trial, hinge, mu)
            if np.hypot(force, other) > limit or not balanced_contact(force, valid, hinge.gaps(y), mu):
                continue
            record = dict(
                candidates=indices,
                corner=corner,
                normal=normal.tolist(),
                nodes=nodes.tolist(),
                before=origin.tolist(),
                after=points.tolist(),
                force_N=force,
                complementarity=other,
            )
            return y, record
    return None


def _ridge_step(model, hinge, state, mu, residuals, steps, *, width=False, report=None):
    """同じ二面の稜が交互に開閉するときだけ、両候補から次の平衡を予測する。

    共通垂線が稜の法線錐をまたぐ途中、片側の反力が反復ごとに消えることがある。
    方向の計算に限り、直前に荷重を負担した稜も探索に残す。引張になる組は
    通常どおり外す。両側で元の適格性が回復し、元の残差が減った場合だけ採用。
    """
    limit = np.hypot(*residuals) * (1 - 1e-4)
    history = []
    for _ in range(min(steps, 8)):
        retain = (
            [t["index"] for t in width_bridges(hinge, state.x, mu) + vertex_bridges(hinge, state.x, mu) if t["retain"]]
            if width
            else hinge.ridge_switch(state.x, mu)
        )
        if width:
            fans = width_fans(hinge, state.x, mu)
            if fans:
                if residuals[0] < 1.0e-9:
                    trial = _planar_step(model, hinge, state, mu, fans, limit)
                    if trial is not None:
                        y, record = trial
                        if report is not None:
                            report["planar_prediction"] = record
                        history.append((*residuals, 1.0))
                        return y, mu, history
                valid = hinge.eligible(state.x)
                retain = sorted(set(retain).union(i for ids, _ in fans for i in ids if not valid[i]))
        if not len(retain):
            break
        try:
            dx, proposed = linear_step(state, hinge, mu, nested=model.nested, track_active=True, retain=retain)
            y = state.x.copy()
            y[model.movable] += dx
            state = model.evaluate(y)
        except (FloatingPointError, PivotFailure):
            break
        # 試行点で垂線が一意にならないとき、この方向だけを棄却する。
        # 現在点と最終平衡では相補性・面内の射影を必ず再検査する。
        try:
            next_residuals = errors(state, hinge, proposed)
            eligible = hinge.eligible(y)[proposed > 0].all()
        except FloatingPointError as exc:
            if report is not None:
                report["rejected_ridge_trial"] = dict(step=len(history) + 1, reason=str(exc))
            break
        history.append((*residuals, 1.0))
        mu = proposed
        residuals = next_residuals
        if np.hypot(*residuals) <= limit and eligible:
            return y, mu, history
    return None


def _follow_edge(model, hinge, y, mu, start, track_active, predictor):
    """端点に乗り移るときだけの試行。元の拘束を除いたり反力を転記したりしない。"""
    try:
        mid = model.evaluate(y)
        direction, proposed = _correct(mid, hinge, mu, model.nested, track_active, predictor)
        z = y.copy()
        z[model.movable] += direction
        end = np.hypot(*errors(model.evaluate(z, tangent=False), hinge, proposed))
    except (FloatingPointError, PivotFailure):
        return None
    if end <= start * (1 - 1e-4) and hinge.eligible(z)[proposed > 0].all():
        return z, proposed
    return None


def balanced_contact(f, valid, gap, loads):
    """辺候補の予測法によらない共通の停止条件。"""
    active = loads > 0
    return (
        f < 1.0e-9
        and np.min(gap[valid], initial=np.inf) >= -1.0e-10
        and np.isfinite(loads).all()
        and loads.min() >= 0
        and np.all(valid[active])
        and np.max(np.abs(gap[active]), initial=0) < 1.0e-10
    )


def _energy_step(model, hinge, state, mu, f, r, ceiling):
    """力のノルムだけではごく短い一歩しか進まない場合の予測。

    U は体積の蓄積エネルギーと骨接触のペナルティ項。拘束乗数に
    仮のばねを付けない。U の停留を釣り合いの条件には使わない。
    """

    def stored(z):
        value = float(z.volume[:, 1].sum() + z.pressure[:, 3].sum())
        if hasattr(model, "predictor_potential"):
            value += model.predictor_potential(z.x)
        return value

    base = stored(state)
    start = np.hypot(f, r)
    # 接線の対角に対する無次元の移動量。硬い仮拘束によって対角成分が
    # 大きくなる予備問題では、元の接線により近い方向も順に試す。
    fine = (3e-5, 1e-4, 3e-4, 1e-3) if getattr(model, "fine_damping", False) else ()
    for alpha in (0.0, *fine, 0.003, 0.03, 0.3):
        try:
            d, p = linear_step(state, hinge, mu, nested=model.nested, damping=alpha, track_active=True)
        except PivotFailure:
            continue
        for size in (1.0, 0.5, 0.25):
            y = state.x.copy()
            y[model.movable] += size * d
            loads = (1 - size) * mu + size * p
            try:
                z = model.evaluate(y, tangent=False)
                nf, nr = errors(z, hinge, loads)
            except FloatingPointError:
                continue
            du = stored(z) - base
            end = np.hypot(nf, nr)
            if not np.isfinite((du, end)).all():
                continue
            # 残差が増す場合は、開始時の残差を越えず、相補性の悪化を
            # 制限し、かつ丸め幅を越えて U が下がる方向だけを試す。
            decreased = end <= start * (1 - 1e-4 * size)
            if decreased or (end < ceiling and nr <= max(2 * r, 1.0e-10) and du < -16 * np.spacing(abs(base))):
                return (
                    y,
                    loads,
                    dict(
                        scale=size,
                        damping=alpha,
                        change_N_mm=du,
                        decrease=bool(decreased),
                        force_N=nf,
                        complementarity=nr,
                    ),
                )
    return None


def cone_candidates(hinge, x, loads):
    """稜の有限な区間にあるが法線錐の外に移った、直前の圧縮候補だけ。"""
    selected = []
    updated = set()
    for k in np.flatnonzero(loads > 0):
        face, j = hinge.locate(k) if isinstance(hinge, BothRims) else (hinge, k)
        if face.start <= j < face.cross_start:
            edges = face.edges
            at = j - face.start
        elif face.tendon_start <= j < face.width_start:
            edges = face.tendon_edges.ridges
            at = j - face.tendon_start - face.tendon_edges.start
            if at < 0:
                continue
        else:
            continue
        # 共有辺の外や裏側と、法線錐には入っても分離軸等で
        # 不採用にした候補は追加しない。各辺の向きを同じ位置で再確認する。
        if edges not in updated:
            edges.eligible(x)
            updated.add(edges)
        if edges.ridges[at] and edges.interior[at] and not edges.use[at]:
            selected.append(int(k))
    return selected


def switching_step(model, hinge, state, mu, budget, *, verbose=False):
    """全ステップの二周期を調べ、稜の接触が同時に交代できる方向を予測。

    途中の候補を釣り合いとして使用しない。全反力が適格で、元の
    残差が減るか、全判定を満たすまで更新しない。予測の全段を数える。
    """
    if not isinstance(hinge, RimEdges) or not 1 <= budget <= 32:
        raise ValueError("稜の切替を調べるには辺の接触と残りの反復数が必要です")
    trace = []
    history = []
    bridge = False
    for it in range(min(budget, 16) + 1):
        x = state.x
        valid = hinge.eligible(x)
        gap = hinge.gaps(x)
        f, r = errors(state, hinge, mu)
        outside = tuple(np.flatnonzero((mu > 0) & ~valid).tolist())
        if not it:
            start = np.hypot(f, r)
        if verbose:
            print("switch", it, f, r, outside, flush=True)
        if not outside and (balanced_contact(f, valid, gap, mu) or (it and np.hypot(f, r) <= start * (1 - 1e-4))):
            return state, mu, trace
        if it >= min(budget, 16):
            break
        # 同じ不適格な集合に戻り、力と相補条件の両方で前の周期の
        # 5% 以上は改善しない場合だけ、法線錐をまたぐ予測を始める。
        if it >= 2 and outside:
            old, of, orr = history[-2]
            if old == outside != history[-1][0] and f >= 0.95 * of and r >= 0.95 * orr:
                bridge = True
        history.append((outside, f, r))
        retain = cone_candidates(hinge, x, mu) if bridge else []
        if retain and verbose:
            print("cone prediction", it, retain, flush=True)
        dx, nu = linear_step(state, hinge, mu, nested=model.nested, track_active=True, retain=retain)
        y = x.copy()
        y[model.movable] += dx
        state = model.evaluate(y)
        mu = nu
        trace.append((f, r, 1.0))
    raise RuntimeError("稜の接触を一緒に切り替えても全候補の適格性と残差を確認できません")


def _stage(
    model,
    hinge,
    x,
    multipliers,
    max_iter,
    verbose,
    predictor,
    track_active,
    *,
    provisional,
    free_stations=False,
    follow_edges=False,
    history=None,
    energy_predictor=None,
    width_predictor=False,
    switch_stalls=False,
):
    if switch_stalls and (not predictor or not track_active or provisional or not isinstance(hinge, RimEdges)):
        raise ValueError("反復中の稜の交代には全接触候補の追跡が必要です")
    if width_predictor and (not predictor or not track_active or provisional or not isinstance(hinge, RimEdges)):
        raise ValueError("横辺の予測には全接触候補の追跡が必要です")
    if energy_predictor is not None and (
        energy_predictor not in ("delayed", "initial")
        or provisional
        or not predictor
        or not track_active
        or not free_stations
        or not isinstance(hinge, RimEdges)
    ):
        raise ValueError("エネルギー予測には最終段階の壁辺の検査が必要です")
    small_steps = 0
    log = []
    it = 0
    alpha = 0.0
    predict = bool(predictor and isinstance(hinge, RimLimit))
    while it <= max_iter:
        state = model.evaluate(x)
        gap = hinge.gaps(x)
        valid = hinge.eligible(x)
        smallest = np.min(gap[valid], initial=np.inf)
        f, r = errors(state, hinge, multipliers)
        active = multipliers > 0
        if verbose:
            print(it, f, r, smallest, np.flatnonzero(active), multipliers[active], flush=True)
            if switch_stalls:
                defect = np.where(valid, np.minimum(gap, multipliers), multipliers)
                print(
                    "largest contact defect",
                    int(np.argmax(abs(defect))),
                    "outside",
                    np.flatnonzero(active & ~valid),
                    flush=True,
                )
        if history is not None:
            history.append(
                dict(
                    iteration=it,
                    force_N=f if np.isfinite(f) else None,
                    complementarity=r if np.isfinite(r) else None,
                    minimum_mm=float(smallest) if np.isfinite(smallest) else None,
                    valid=int(valid.sum()),
                    active=np.flatnonzero(active).tolist(),
                    outside=np.flatnonzero(active & ~valid).tolist(),
                )
            )
        balanced = balanced_contact(f, valid, gap, multipliers)
        if balanced and not (free_stations and hinge.locked(x, multipliers)):
            return state, multipliers, log
        if it == max_iter:
            break
        start = np.hypot(f, r)
        if it == 0:
            ceiling = start
            switch = 0.01 * start
            transition = 0.001 * start
            contact_switch = 0.01 * r
        elif provisional and start <= transition:
            # 辺を含まない予備段階でのみ使用。壁上の点が共有辺をまたぎ、
            # 射影可能域から出る場合には早めに辺の接触も含める。
            # この時点では収束扱いせず、全残差を次段で再評価する。
            return state, multipliers, log
        if width_predictor and not valid[active].all():
            rows = width_bridges(hinge, x, multipliers)
            if rows and history is not None:
                history[-1]["width_candidates"] = rows
            ends = vertex_bridges(hinge, x, multipliers)
            if ends and history is not None:
                history[-1]["vertex_candidates"] = ends
            if ends or any(row["retain"] for row in rows) or width_fans(hinge, x, multipliers):
                step = _ridge_step(
                    model,
                    hinge,
                    state,
                    multipliers,
                    (f, r),
                    max_iter - it,
                    width=True,
                    report=history[-1] if history is not None else None,
                )
                if step is not None:
                    x, multipliers, extra = step
                    if history is not None:
                        history[-1]["width_prediction"] = len(extra)
                    if verbose:
                        print("width prediction", it, len(extra), flush=True)
                    log.extend(extra)
                    it += len(extra)
                    continue
        if energy_predictor and not balanced and (energy_predictor == "initial" or small_steps >= 2):
            step = _energy_step(model, hinge, state, multipliers, f, r, ceiling)
            if step is not None:
                x, multipliers, record = step
                if history is not None:
                    history[-1]["energy_prediction"] = record
                if verbose:
                    print("energy", it, record, flush=True)
                log.append((f, r, record["scale"]))
                it += 1
                continue
        if predictor and track_active and isinstance(hinge, RimEdges) and not valid[active].all():
            step = _ridge_step(model, hinge, state, multipliers, (f, r), max_iter - it)
            if step is not None:
                x, multipliers, extra = step
                log.extend(extra)
                it += len(extra)
                continue
        # 交点に重なる人工的な標本の反力を予測の 1 回だけ解放する。
        # 新しい候補の採否も最終判定も元の全拘束を使う。早期予測では
        # 層の辺長の 1% 内に同じ二面の接点がある場合だけを調べる。
        # 新しい辺を導入した直後には、他の貫入で評価の前提が崩れる。
        # 接触条件の残差が開始時の 1% 以下になってから解放する。力の残差は
        # 接線方向の反力の切り替えにも依存するので、解放の時期に使わない。
        release = []
        if free_stations and (balanced or (it and r <= contact_switch)):
            release = hinge.locked(x, multipliers, predict=not balanced)
        if release:
            direction, proposed = linear_step(
                state, hinge, multipliers, nested=model.nested, track_active=True, release=release
            )
            y = x.copy()
            y[model.movable] += direction
            if verbose:
                print("station", release, flush=True)
            log.append((f, r, 1.0))
            it += 1
            x, multipliers = y, proposed
            continue
        # 残差が開始時の 1% を下回ったら元の接線へ戻す。予測中も
        # 同じ釣り合い式と離隔で直線探索・停止判定を行う。
        predict = predict and start > switch
        if predict:
            direction, next_mu, alpha = _predict(state, hinge, multipliers, model.nested, min(alpha, 0.03))
            if verbose:
                print("predictor", alpha, flush=True)
        else:
            direction, next_mu = _correct(state, hinge, multipliers, model.nested, track_active, predictor)
        for n in range(14):
            if n == 4 and switch_stalls and not balanced and it + 2 <= max_iter:
                # 1/8 までの縮小でも進まない点で、全ステップの接触候補が二周期に
                # なるか調べる。通常の力・相補条件と稜の適格性は再検査する。
                try:
                    attempt, loads, extra = switching_step(
                        model, hinge, state, multipliers, max_iter - it, verbose=verbose
                    )
                except (RuntimeError, FloatingPointError):
                    pass
                else:
                    if not 1 <= len(extra) <= max_iter - it:
                        raise RuntimeError("交代予測の反復数が不正です")
                    x, multipliers = attempt.x, loads
                    log.extend(extra)
                    it += len(extra)
                    del attempt
                    break
            if n == 1 and energy_predictor and it + 2 <= max_iter:
                # 候補の交代だけなら従来の全ステップ群でまず抜ける。
                # 採用時は途中を含む反復を数え、失敗なら同じ点から縮小する。
                try:
                    y, loads, extra = _switch(
                        model,
                        hinge,
                        x,
                        direction,
                        next_mu,
                        start,
                        max_iter - it,
                        track_active=track_active,
                        predictor=predictor,
                        base=(state, multipliers),
                    )
                except (RuntimeError, FloatingPointError):
                    pass
                else:
                    x, multipliers = y, loads
                    log.append((f, r, 1.0))
                    log.extend(extra)
                    it += 1 + len(extra)
                    break
            scale = 0.5**n
            y = x.copy()
            y[model.movable] += direction * scale
            trial_mu = (1 - scale) * multipliers + scale * next_mu
            try:
                next_f, next_r = errors(model.evaluate(y, tangent=False), hinge, trial_mu)
                end = np.hypot(next_f, next_r)
            except FloatingPointError:
                continue
            # 全ステップで力は減っても、稜の足が端点を越えると元の乗数が残る。
            # 縮小でその境界に張り付く前に、新しい位置から全候補をもう一度解く。
            # 2 回の反復を使い、適格性が戻って元の残差が減る場合に限り進める。
            if (
                follow_edges
                and n == 0
                and it + 2 <= max_iter
                and next_f < start <= end
                and not hinge.eligible(y)[trial_mu > 0].all()
            ):
                step = _follow_edge(model, hinge, y, trial_mu, start, track_active, predictor)
                if step is not None:
                    x, multipliers = step
                    if verbose:
                        print("edge", np.flatnonzero(trial_mu > 0), np.flatnonzero(multipliers > 0), flush=True)
                    log.extend(((f, r, 1.0), (next_f, next_r, 1.0)))
                    it += 2
                    break
            if end <= max(1e-12, start * (1 - 1e-4 * scale)):
                # 初期の接触切替は既存の方法で扱い、縮小が繰り返されたら
                # エネルギーも調べる。採否と反復上限には同じ判定を使う。
                if energy_predictor and scale <= 1 / 16:
                    small_steps += 1
                log.append((f, r, scale))
                it += 1
                x, multipliers = y, trial_mu
                break
        else:
            # 共有辺での微分条件と点・面の予備平衡でも、射影先が切り替わる。
            # 最終平衡と同一の残差減少条件・総反復上限で試す。
            if not isinstance(hinge, (RimLimit, RimEdges)):
                raise RuntimeError("付着縁の片側条件で Newton 方向の残差が減りません")
            x, multipliers, extra = _switch(
                model,
                hinge,
                x,
                direction,
                next_mu,
                start,
                max_iter - it,
                base=(state, multipliers),
                track_active=track_active,
                predictor=predictor,
            )
            it += 1 + len(extra)
            log.append((f, r, 1.0))
            log.extend(extra)
    raise RuntimeError("付着縁の片側条件が収束しません")


class Wall:
    """同じ節点を隣の中央索下面の双一次補間へ正射影する片側拘束。

    自由縁の法線を固定せず、釣り合いの反復ごとに両面を更新する。
    近位壁の節点が隣接する中央索の面の内部へ射影されるときに有効。
    節点間や投影範囲外は別に全閉曲面と逆写像で調べる。検査用の三角形に対する
    片側条件も独立に、または同じ相補性問題の中で同時に適用できる。
    """

    resultants = Hinge.resultants
    split = 4

    def __init__(self, X, grid, mount, *, layers=1, columns=2, mode="wall", density=1, edge_density=0, width_density=0):
        origin = grid.shape[2] - mount.shape[2]
        if (
            not 1 <= layers < len(mount)
            or not 1 <= columns <= origin
            or mode not in ("wall", "fan", "both")
            or density not in (1, 2, 4, 8, 16, 32)
            or type(edge_density) is not int
            or edge_density not in (0, 2, 4, 8, 16, 32, 64, 128, 256)
            or (edge_density and edge_density <= density)
            or type(width_density) is not int
            or width_density not in (0, 2, 4, 8, 16, 32, 64, 128, 256)
            or (width_density and width_density <= density)
            or not np.array_equal(mount[-1], grid[0, :, origin:])
        ):
            raise ValueError("近位壁の格子または範囲が不正です")
        self.mode = mode
        facets = {"wall": (-1,), "fan": range(4), "both": range(-1, 4)}[mode]
        ids, coords, weights = [], [], []
        samples = [
            (u / density, v / density, k) for u in range(1, density + 1) for v in range(density + 1) for k in facets
        ]
        # 幅両端の1面内で、厚みの標本は変えずに幅の中間へ追加。
        # s=0,1を重複させず、最初の深さでは開き角の標本にもなる。
        across = [
            (u / density, v / width_density, k)
            for v in range(1, width_density)
            if (v * density) % width_density
            for u in range(1, density + 1)
            for k in facets
        ]
        # 幅の両端で壁の厚さ辺が相手面をかすめると、面内の格子点間で
        # 離隔が負になる。端辺だけに材料点を追加し、元の候補を残す。
        extras = [
            [(u / edge_density, s, k) for u in range(1, edge_density) if (u * density) % edge_density for k in facets]
            for s in (0, 1)
        ]
        for depth in range(1, layers + 1):
            for j in range(mount.shape[1] - 1):
                marks = samples + across if j in (0, mount.shape[1] - 2) else samples
                if j == 0:
                    marks = marks + extras[0]
                if j == mount.shape[1] - 2:
                    marks = marks + extras[1]
                for col in range(columns):
                    k = origin - col
                    face = grid[0, (j, j, j + 1, j + 1), (k, k - 1, k - 1, k)]
                    top = -depth
                    side = mount[(top, top - 1, top - 1, top), (j, j, j + 1, j + 1), 0]
                    for r, s, facet in marks:
                        ids.append((*face, *side))
                        coords.append((depth - 1 + r, j, col, s, facet))
                        weights.append(((1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s))
        self.ids = np.array(ids, dtype=int)
        self.coords = np.array(coords)
        self.point_weights = np.array(weights)
        self._stencil(X)

    def _stencil(self, X):
        # 各三角形をアフィン写像で表して u+v<=1 側だけ使う。追加した
        # 中心点や平行四辺形の頂点の力は、元の4節点に仮想仕事で配る。
        shape = [np.eye(4)]
        for i, a in enumerate(np.eye(4)):
            b = np.eye(4)[(i + 1) % 4]
            c = np.full(4, 0.25)
            shape.append(np.stack((a, b, b + c - a, c)))
        self.weights = np.array(shape)[self.coords[:, 4].astype(int) + 1]
        self.cache = None
        if not np.isfinite(X[self.ids]).all():
            raise ValueError("近位壁の節点座標が非有限です")

    def compute(self, x):
        y = x[self.ids]
        if self.cache is not None and np.array_equal(y, self.cache):
            return
        P, A, C, Q = (self.weights @ y[:, :4]).transpose(1, 0, 2)
        B = np.einsum("ij,ijk->ik", self.point_weights, y[:, 4:])
        a, e, b, d = A - P, Q - P, B - P, C - A - Q + P
        v = self.coords[:, 3].astype(float)
        u = np.zeros_like(v)

        def dot(left, right):
            return (left * right).sum(1)

        for draw in range(12):
            du = a + v[:, None] * d
            dv = e + u[:, None] * d
            r = b - u[:, None] * du - v[:, None] * e
            g, h = dot(du, r), dot(dv, r)
            aa, ae, ee = dot(du, du), dot(du, dv) - dot(d, r), dot(dv, dv)
            det = aa * ee - ae * ae
            if draw == 11:
                break
            inv = np.divide(1.0, det, where=det > 1e-30, out=np.zeros_like(det))
            z = (ee * g - ae * h) * inv
            w = (aa * h - ae * g) * inv
            if max(np.max(abs(z)), np.max(abs(w))) < 1e-13:
                break
            u = np.clip(u + z, -2.0, 3.0)
            v = np.clip(v + w, -2.0, 3.0)
        normal = np.cross(du, dv)
        area = np.linalg.norm(normal, axis=1)
        good = (np.minimum(u, v) >= -1e-10) & (np.maximum(u, v) <= 1 + 1e-10)
        good &= (self.coords[:, 4] < 0) | (u + v <= 1 + 1e-10)
        bad = good & ((det <= 1e-30) | (area < 1e-15) | (abs(g) > 1e-11) | (abs(h) > 1e-11))
        self._validate(x, y, B, good, bad, u, v)
        normal /= np.maximum(area[:, None], 1e-30)
        self.n = normal
        self.J = np.stack((du, dv), axis=2)
        self.second = d
        self.H = dot(normal, r)
        self.coord = np.column_stack((u, v))
        self.use = good
        self.signs = np.column_stack((-(1 - u) * (1 - v), -u * (1 - v), -u * v, -(1 - u) * v, self.point_weights))
        self.signs[:, :4] = np.einsum("ni,nij->nj", self.signs[:, :4], self.weights)
        self.cache = y

    def _validate(self, x, y, point, good, bad, u, v):
        if np.any(bad):
            raise FloatingPointError("双一次面の正射影が一意に定まりません")

    def gaps(self, x):
        self.compute(x)
        return self.H

    def eligible(self, x):
        self.compute(x)
        return self.use

    def gradients(self, x):
        self.compute(x)
        return self.signs[:, :, None] * self.n[:, None, :]

    def projection(self, x, i):
        self.compute(x)
        w = -self.signs[i, :4]
        return float(w[1] + w[2]), float(w[2] + w[3])

    def hessian(self, x, i):
        """射影座標の変化と面法線の変化を含む符号付き距離の二階微分。"""
        self.compute(x)
        u, v = self.coord[i]
        h, n, P = self.H[i], self.n[i], self.J[i]
        C = np.array([[0, n @ self.second[i]], [n @ self.second[i], 0]])
        shape = np.zeros((2, 8))
        shape[:, :4] = [[v - 1, 1 - v, v, -v], [u - 1, -u, u, 1 - u]]
        shape[:, :4] = shape[:, :4] @ self.weights[i]
        D = np.kron(self.signs[i], np.eye(3))
        F = np.kron(shape, n)
        metric = P.T @ P
        uv = np.linalg.solve(metric - h * C, P.T @ D + h * F)
        dn = -P @ np.linalg.solve(metric, F + C @ uv)
        return D.T @ dn - F.T @ uv


def same_side(a, e, b):
    """共有辺に垂直な断面で自由面の半直線が同じ側を向くか。

    三重積は 0° の閉鎖でも 180° の滑らかな連続でもゼロになる。
    辺方向を除いた二接線の内積で、閉鎖側だけを接触候補にする。
    """
    return (np.cross(a, e) * np.cross(b, e)).sum(1) > 0


class RimLimit:
    """共有辺で両面の片側微分を比較し、辺から離れた面接触も同時に解く。

    壁の深さ r で離隔が r に比例すると、離隔をそのまま課すときの乗数は
    1/r に比例し得る。r→0 での離隔の符号を、両面の接線と共有辺の
    スカラー三重積で判別する。微分条件は面ごとに純偶力を伝える。
    これは角を持つ離散形状の対照であり、辺の面圧を与えない。
    """

    split = 4
    resultants = Hinge.resultants

    def __init__(
        self, X, grid, mount, *, layers=1, columns=2, density=1, edge_density=0, width_density=0, closing_only=False
    ):
        if type(closing_only) is not bool:
            raise ValueError("共有辺の角度範囲を確認してください")
        self.closing_only = closing_only
        self.wall = Wall(
            X,
            grid,
            mount,
            layers=layers,
            columns=columns,
            density=density,
            mode="both",
            edge_density=edge_density,
            width_density=width_density,
        )
        self.start = len(self.wall.ids)
        self.mode = "limit"
        # 共有辺を含む最初の面だけ。双一次面では接線は幅に対して一次、
        # 中心点から四分した三角形では辺の両端で同じ。壁は常に双一次。
        mask = (self.wall.coords[:, 2] == 0) & (self.wall.coords[:, 4] == -1)
        mask &= self.wall.coords[:, 0] == 1 / density
        ids = np.repeat(self.wall.ids[mask], 2, axis=0)
        coords = np.repeat(self.wall.coords[mask], 2, axis=0)
        coords[:, 0] = 0
        coords[::2, 4], coords[1::2, 4] = -2, -3
        self.ids = np.vstack((self.wall.ids, ids))
        self.coords = np.vstack((self.wall.coords, coords))
        s = coords[:, 3]
        t = np.where(coords[:, 4] == -2, s, 0.5)
        L = self.L = np.zeros((len(ids), 3, 8))
        L[:, 0, :4] = np.column_stack((t - 1, 1 - t, t, -t))
        L[:, 1, 0] = -1
        L[:, 1, 3] = 1
        L[:, 2, 4:] = np.column_stack((s - 1, 1 - s, s, -s))
        a, e, b = self.vectors(X)
        self.area = np.linalg.norm(np.cross(a, e), axis=1)
        if not np.isfinite(self.area).all() or not (np.cross(a, e) * b).sum(1).min() > 0:
            raise ValueError("初期配置で共有辺の開きが不正です")

    def vectors(self, x):
        return (self.L @ x[self.ids[self.start :]]).transpose(1, 0, 2)

    def gaps(self, x):
        a, e, b = self.vectors(x)
        return np.r_[self.wall.gaps(x), (np.cross(a, e) * b).sum(1) / self.area]

    def eligible(self, x):
        valid = same_side(*self.vectors(x)) if self.closing_only else np.ones(len(self.L), dtype=bool)
        return np.r_[self.wall.eligible(x), valid]

    def gradients(self, x):
        a, e, b = self.vectors(x)
        g = np.stack((np.cross(e, b), np.cross(b, a), np.cross(a, e)), axis=1)
        d = self.L.transpose(0, 2, 1) @ g / self.area[:, None, None]
        return np.vstack((self.wall.gradients(x), d))

    def selected_gradients(self, x, rows):
        self.wall.compute(x)
        a = rows < self.start
        out = np.empty((len(rows), self.ids.shape[1], 3))
        i = rows[a]
        out[a] = self.wall.signs[i, :, None] * self.wall.n[i, None, :]
        j = rows[~a] - self.start
        if len(j):
            L = self.L[j]
            v, e, b = (L @ x[self.ids[rows[~a]]]).transpose(1, 0, 2)
            g = np.stack((np.cross(e, b), np.cross(b, v), np.cross(v, e)), axis=1)
            out[~a] = L.transpose(0, 2, 1) @ g / self.area[j, None, None]
        return out

    def hessian(self, x, i):
        if i < self.start:
            return self.wall.hessian(x, i)
        k = i - self.start
        L = np.kron(self.L[k], np.eye(3))
        H = triple_hessian(*(self.L[k] @ x[self.ids[i]]))
        return L.T @ H @ L / self.area[k]

    def projection(self, x, i):
        if i < self.start:
            return self.wall.projection(x, i)
        return 0.0, float(self.coords[i, 3])


def rim_moments(tool, x, mount, multipliers):
    """支持層に作用する各力の共有辺まわりのモーメント。腕の長さを含めて比較する。"""
    if isinstance(tool, BothRims):
        return np.r_[
            rim_moments(tool.free, x, mount, multipliers[: tool.offset]),
            -rim_moments(tool.bonded, x, mount[:, ::-1], multipliers[tool.offset :]),
        ]
    use = np.flatnonzero(multipliers)
    reactions = tool.gradients(x)[use, tool.split :] * multipliers[use, None, None]
    row = tool.coords[use, 1].astype(int)
    p, q = x[mount[-1, row, 0]], x[mount[-1, row + 1, 0]]
    axis = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
    arms = x[tool.ids[use, tool.split :]] - p[:, None, :]
    torque = np.cross(arms, reactions).sum(1)
    return np.einsum("ij,ij->i", torque, axis)


class EdgePairs:
    """壁の厚み辺と腱下面の横辺・四分割の稜の線分間距離。

    直線の共通垂線の足が両線分の内部にあるときだけ調べる。
    端点では Wall の点と面の条件、共有辺では RimLimit が働く。
    """

    split = 4
    resultants = Hinge.resultants

    neighbors = None

    def __init__(self, wall, *, shared_edge=False, side_edges=False, fan_ridges=False, width_only=False):
        if type(shared_edge) is not bool or type(side_edges) is not bool or type(fan_ridges) is not bool:
            raise ValueError("共有辺の接触条件を確認してください")
        # 参照節点順は腱 [P,A,C,Q] と支持 [T,B,D,S]。
        # 直線の両端を形状関数で表すと、中心点まわりの力も元の4節点へ戻せる。
        v = np.eye(4)
        center = v.mean(0)
        lines = [(v[1], v[2])] + [(w, center) for w in v]
        use = (wall.coords[:, 4] == -1) & (wall.coords[:, 3] == 0) & (wall.coords[:, 0] % 1 == 0)
        rows = []
        coords = []
        weights = []
        last = int(wall.coords[:, 1].max())
        for ids, (depth, j, col, *_) in zip(wall.ids[use], wall.coords[use], strict=True):
            # 面の外縁 A-C はすべて拾う。最初の面に限り P-Q が
            # 他の面の A-C に含まれない。P-Q に直結した壁要素は外す。
            pieces = lines + [(v[0], v[3])] if shared_edge and col == 0 and depth > 1 else lines
            if width_only:
                pieces = []
            for i, (start, end) in enumerate(pieces):
                for s in (0, 1):
                    rows.append(ids)
                    coords.append((depth - 1, j, col, s, -4 - i))
                    b, d = (v[0], v[1]) if not s else (v[3], v[2])
                    weights.append(
                        np.stack((np.r_[-start, b], np.r_[end - start, np.zeros(4)], np.r_[np.zeros(4), b - d]))
                    )
            # 壁の横辺 B-D と、中央索下面の長手方向の自由辺 P-A または
            # Q-C。幅内部での最近点を追う。共有辺 T-S は直結するので
            # 最上層では含めず、各層の下辺を一度ずつ用いる。
            if side_edges:
                for end_id, at, start, end in ((0, 0, v[0], v[1]), (1, last, v[3], v[2])):
                    if j != at:
                        continue
                    rows.append(ids)
                    coords.append((depth, j, col, end_id, -10 - end_id))
                    weights.append(
                        np.stack(
                            (np.r_[-start, v[1]], np.r_[end - start, np.zeros(4)], np.r_[np.zeros(4), v[1] - v[2]])
                        )
                    )
            if fan_ridges or width_only:
                # 三角面の稜に当たると、点が隣の面へ移るところで
                # 面までの距離は微分不可能になる。横辺と稜、稜同士を別に調べる。
                # 共通端点のある線分はその端点で交わるだけなので外す。
                wall_edges = [*lines[1:], (v[1], v[2])]
                for i, (start, end) in enumerate(lines[1:]):
                    for jface, (b, d) in enumerate(wall_edges):
                        if width_only and jface != 4:
                            continue
                        if jface == i and i in (0, 3) and depth == 1 and col == 0:
                            continue
                        rows.append(ids)
                        coords.append((depth - 1, j, col, 0, -12 - 5 * i - jface))
                        weights.append(
                            np.stack((np.r_[-start, b], np.r_[end - start, np.zeros(4)], np.r_[np.zeros(4), b - d]))
                        )
        self.ids = np.array(rows)
        self.coords = np.array(coords)
        self.L = np.array(weights)
        self.across = np.isin(self.coords[:, 4], (-10, -11))
        self.ridges = self.coords[:, 4] <= -12
        self.cache = None
        self.near_cache = None

    def bonded_fan(self, reverse):
        """接着側で幅番号を反転した壁。厚さ辺の隣の幅区画の頂点も参照する。"""
        last = reverse.shape[1] - 1
        layer, j, _, side, tag = self.coords.astype(int).T
        width = j + side
        ids = np.flatnonzero((tag >= -8) & (tag <= -5) & (width > 0) & (width < last))
        if not len(ids):
            raise ValueError("支持層の内側に厚さ辺がありません")
        u = width[ids]
        v = u + (2 * side[ids] - 1)
        depth = -1 - layer[ids]
        ends = np.column_stack([reverse[depth, u, 0], reverse[depth - 1, u, 0]])
        e = self.ids[ids]
        if not np.array_equal(ends, np.where(side[ids, None] == 0, e[:, [4, 5]], e[:, [7, 6]])):
            raise ValueError("厚さ辺と壁の向きが不一致です")
        self.neighbors = (ids, np.column_stack([reverse[depth, v, 0], reverse[depth - 1, v, 0]]))
        self.cache = None

    def supported_fan(self, y, near, interior, alignment, t, n):
        """反転した壁を元の外向きに戻す場合も、両側の内向き微分と向きを検査する。"""
        indices, _ = self.neighbors
        # 既存の候補は残す。追加するのは壁の共通辺と三角面の稜の内点同士だけ。
        qualifying = interior[indices] & (alignment[indices] > 0)
        k = indices[qualifying]
        if not len(k):
            return k
        side = self.coords[k, 3:4]
        a = (-5 - self.coords[k, 4]).astype(int)
        here = y[k]
        row = np.arange(len(k))
        p = here[row, a]
        adj = here[row[:, None], (a[:, None] + np.array([-1, 1])) % 4]
        end = np.where(side[:, :, None] == 0, here[:, [4, 5]], here[:, [7, 6]])
        own = np.where(side[:, :, None] == 0, here[:, [7, 6]], here[:, [4, 5]])
        other = near[qualifying]
        e = other - end
        f = t[k, 1:2]
        tangent = (2 * side - 1) * ((1 - f) * e[:, 0] + f * e[:, 1])
        outward = np.cross(tangent, end[:, 1] - end[:, 0])
        axis = n[k]

        def positive(d):
            return (np.einsum("ijk,ik->ij", d, axis) > 128 * np.finfo(float).eps * np.linalg.norm(d, axis=2)).all(1)

        inside = positive(p[:, None] - adj) & positive(own - end) & positive(e)
        return k[inside & (np.einsum("ij,ij->i", axis, outward) > 0)]

    def compute(self, x):
        y = x[self.ids]
        near = x[self.neighbors[1]] if self.neighbors is not None else None
        if (
            self.cache is not None
            and np.array_equal(y, self.cache)
            and (near is None or np.array_equal(near, self.near_cache))
        ):
            return
        r, a, b = (self.L @ y).transpose(1, 0, 2)
        P, A, C, Q = y[:, :4].transpose(1, 0, 2)
        orient = np.cross((A - P) + (C - Q), (Q - P) + (C - A))
        n = np.cross(a, b)
        det = (n * n).sum(1)
        sign = (n * orient).sum(1)
        ok = (det > 1e-24) & (abs(sign) > 1e-20)
        n *= np.where(sign >= 0, 1.0, -1.0)[:, None] / np.sqrt(np.maximum(det, 1e-24))[:, None]
        J = np.stack((a, b), axis=2)
        gram = J.transpose(0, 2, 1) @ J
        t = np.zeros((len(y), 2))
        rhs = np.einsum("nji,nj->ni", J, r)
        t[ok] = np.linalg.solve(gram[ok], rhs[ok, :, None])[:, :, 0]
        # ほぼ直交する壁の背面に伸ばした共通垂線を、接触の向きに数えない。
        # 支持層側は足の位置での局所外向き法線を使う。角点、面内および
        # ここで候補外の部分も、別の区画全体の検査に残す。
        T, B, D, S = y[:, 4:].transpose(1, 0, 2)
        self.coeff = self.L[:, 0] - np.einsum("ni,nij->nj", t, self.L[:, 1:])
        s, depth = self.coords[:, 3:4], t[:, 1:2]
        if self.across.any():
            s = np.where(self.across[:, None], depth, s)
            depth = np.where(self.across[:, None], 1.0, depth)
        if self.ridges.any():
            # 中心点の力は四隅へ等配分する。幅座標は D+S、深さは B+D の重み。
            weights = self.coeff[:, 4:]
            s = np.where(self.ridges[:, None], weights[:, 2:4].sum(1, keepdims=True), s)
            depth = np.where(self.ridges[:, None], weights[:, 1:3].sum(1, keepdims=True), depth)
        tangent = (1 - depth) * (S - T) + depth * (D - B)
        rise = (1 - s) * (B - T) + s * (D - S)
        outward = np.cross(tangent, rise)
        alignment = np.einsum("ij,ij->i", outward, n)
        interior = ok & (t.min(1) > 1e-9) & (t.max(1) < 1 - 1e-9)
        self.use = interior & (alignment < 0)
        if near is not None:
            self.added = self.supported_fan(y, near, interior, alignment, t, n)
            self.use[self.added] = True
            self.near_cache = near
        self.interior = self.use.copy()
        if self.ridges.any():
            # 稜は三角形の二面に挟まれる。共通垂線が両側の法線錐に
            # 入らないとき、片方の面に沿ってさらに近づける。離れた面の
            # 裏側に力を生じさせない。横辺では同じ壁面の側だけを検査。
            m = np.flatnonzero(self.ridges & self.use)
            i, j = np.divmod(-12 - self.coords[m, 4].astype(int), 5)
            apex = y[m, :4]
            foot = y[m, 4:]
            idx = np.arange(len(m))
            other = np.array([-1, 1])
            v = apex[idx[:, None], (i[:, None] + other) % 4] - apex[idx, i, None]
            w = foot[idx[:, None], (j[:, None] + other) % 4] - foot[idx, j % 4, None]
            w[j == 4] = (foot[j == 4] - foot[j == 4, 1, None]).mean(1, keepdims=True)
            eps = 128 * np.finfo(float).eps
            self.use[m] &= (np.einsum("ijk,ik->ij", v, n[m]) <= eps * np.linalg.norm(v, axis=2)).all(1)
            self.use[m] &= (np.einsum("ijk,ik->ij", w, n[m]) >= -eps * np.linalg.norm(w, axis=2)).all(1)
        self.H = (n * r).sum(1)
        self.n = n
        self.P = J
        self.uv = t
        self.cache = y

    def gaps(self, x):
        self.compute(x)
        return self.H

    def eligible(self, x):
        self.compute(x)
        return self.use

    def gradients(self, x):
        self.compute(x)
        return self.coeff[:, :, None] * self.n[:, None, :]

    def projection(self, x, i):
        self.compute(x)
        v = -self.coeff[i, :4]
        return float(v[1] + v[2]), float(v[2] + v[3])

    def hessian(self, x, i):
        self.compute(x)
        D = np.kron(self.coeff[i], np.eye(3))
        P = self.P[i]
        F = np.kron(self.L[i, 1:], self.n[i])
        A = np.linalg.solve(P.T @ P, P.T @ D + self.H[i] * F)
        dn = -P @ np.linalg.solve(P.T @ P, F)
        return D.T @ dn - F.T @ A


def face_separation(y):
    """中央索の接平面内で両四辺形の頂点を射影し、分離量の下限を返す。"""
    if y.ndim != 3 or y.shape[1:] != (8, 3) or not np.isfinite(y).all():
        raise ValueError("腱と壁の四隅の位置が必要です")
    # 双一次面も中心で分けた三角形も四隅の凸包内。証明できないものは残す。
    p, a, c, q = y[:, :4].transpose(1, 0, 2)
    u, v = (a - p) + (c - q), (q - p) + (c - a)
    n = np.cross(u, v)
    # 同一面内の長手・幅方向の辺に対する接線。物体を回転すると軸も一緒に回る。
    axes = np.cross(n[:, None, :], np.stack([a - p, c - q, q - p, c - a], axis=1))
    axes /= np.maximum(1.0e-24, np.linalg.norm(axes, axis=2))[:, :, None]
    z = (y - y[:, :1]) @ axes.transpose(0, 2, 1)
    left, right = z[:, :4], z[:, 4:]
    clearance = np.maximum(right.min(1) - left.max(1), left.min(1) - right.max(1))
    margin = 256 * np.finfo(float).eps * np.maximum(1.0, np.max(abs(y), axis=(1, 2)))
    i = np.arange(len(y))
    j = clearance.argmax(1)
    return clearance[i, j] - margin, axes[i, j]


def certifies_separation(vertices, direction, lower):
    """丸め後の倍精度入力を有理数として、全16対の距離の下限を検算する。"""
    from fractions import Fraction

    v = np.asarray(vertices, float)
    d = np.asarray(direction, float)
    if (
        v.shape != (8, 3)
        or d.shape != (3,)
        or not np.isfinite(v).all()
        or not np.isfinite(d).all()
        or not np.isfinite(lower)
        or lower <= 0
    ):
        raise ValueError("分離の下限、軸または頂点の座標が不正です")
    axis = [Fraction.from_float(float(c)) for c in d]
    # 内積の共通軸上で最も接近した組を取る。軸の正規化も浮動小数に依存しない。
    t = [sum(Fraction.from_float(float(c)) * a for c, a in zip(p, axis, strict=True)) for p in v]
    gap = max(min(t[:4]) - max(t[4:]), min(t[4:]) - max(t[:4]))
    return gap > 0 and gap**2 >= Fraction.from_float(float(lower)) ** 2 * sum(a**2 for a in axis)


def separated_contacts(hinge, x, valid, report):
    """予測時のみ、辺の符号が負でも両方の四辺形が分離している組を除く。"""
    indices = np.flatnonzero(valid & (hinge.coords[:, 4] <= -4))
    if not len(indices):
        return valid
    gap = hinge.gaps(x)
    eligible = indices[gap[indices] < 0]
    if not len(eligible):
        return valid
    pts = x[hinge.ids[eligible]]
    span, axis = face_separation(pts)
    mask = span > 1.0e-10
    if not mask.any():
        return valid
    for ix in np.flatnonzero(mask):
        if not certifies_separation(pts[ix], axis[ix], span[ix]):
            raise ArithmeticError("二面の投影に丸め前後の不一致があります")
    idx = eligible[mask]
    valid = valid.copy()
    valid[idx] = False
    report["evaluations"] += 1
    report["max_count"] = max(report["max_count"], len(idx))
    j = int(np.where(mask, gap[eligible], np.inf).argmin())
    k = eligible[j]
    if report["worst"] is None or gap[k] < report["worst"]["raw"]:
        report["worst"] = dict(
            index=int(k),
            raw=float(gap[k]),
            coordinates=hinge.coords[k].tolist(),
            clearance_mm=float(span[j]),
            axis=axis[j].tolist(),
            ids=hinge.ids[k].tolist(),
            points_mm=pts[j].tolist(),
        )
    return valid


def verify_separation(hinge, record):
    """再読時は候補番号から頂点の順番と種別を照合し、最大の見かけの貫入の分離を検算する。"""
    worst = record["worst"]
    if not (type(record["evaluations"]) is int and type(record["max_count"]) is int):
        raise ValueError("分離検査の回数が不正です")
    if worst is None:
        if record["evaluations"] or record["max_count"]:
            raise ValueError("分離検査の座標がありません")
        return
    k = worst["index"]
    if (
        type(k) is not int
        or not 0 <= k < len(hinge.ids)
        or hinge.coords[k, 4] > -4
        or not np.array_equal(hinge.coords[k], worst["coordinates"])
        or not np.array_equal(hinge.ids[k], worst["ids"])
        or not (np.isfinite(worst["raw"]) and worst["raw"] < 0)
        or not (record["evaluations"] > 0 and 0 < record["max_count"] <= len(hinge.ids))
        or not worst["clearance_mm"] > 1.0e-10
        or not certifies_separation(worst["points_mm"], worst["axis"], worst["clearance_mm"])
    ):
        raise ValueError("分離候補と全頂点の射影に不一致があります")


def _fractions(points):
    from fractions import Fraction

    return np.array([[Fraction.from_float(float(x)) for x in p] for p in points], dtype=object)


def _cross(a, b):
    """3成分の有理数ベクトル。np.cross の出力型の推論には依存しない。"""
    return np.roll(a, -1) * np.roll(b, 1) - np.roll(a, 1) * np.roll(b, -1)


def transverse_certificate(points, tag):
    """横辺の内点と双一次面の極小。面の外への延長を二つの射影で検出する。

    Transverse は非平面成分に沿う有符号距離を使う。極小を与える
    有理数の t,u,v で法線と横辺に直交する方向を求め、有限面二枚の
    分離を検算する。別の接線方向でも離れていることは呼出側で確かめる。
    """
    y = np.asarray(points, float)
    if y.shape != (8, 3) or not np.isfinite(y).all() or tag not in (-32, -34):
        raise ValueError("横辺と双一次面の接触が必要です")
    if tag == -34:
        y = y[::-1]
    p, a, c, q, _, b, d, _ = _fractions(y)
    r, s, m = a - p, q - p, p - a + c - q
    adj = np.array([_cross(s, m), _cross(m, r), _cross(r, s)])
    det = r @ adj[0]
    if not det:
        return None
    u, v, h = (adj @ (b - p)) / det
    i, j, k = (adj @ (d - b)) / det
    rate = 2 * i * j
    if det * rate >= 0:
        return None
    t = (k - v * i - u * j) / rate
    u, v, h = u + t * i, v + t * j, h + t * k
    if not (0 < t < 1 and 0 < u < 1 and 0 < v < 1 and det * (h - u * v) < 0):
        return None
    normal = _cross(r + v * m, s + u * m)
    edge = d - b
    if normal @ edge:
        raise ArithmeticError("横辺と双一次面の内部極小の検算が一致しません")
    vector = _cross(normal, edge)
    size = max(abs(vector))
    if size == 0:
        return None
    # 軸を保存できる倍精度に戻した後、全16個の距離を有理数で検証する。
    axis = np.asarray(vector / size, dtype=float)
    axis /= np.linalg.norm(axis)
    proj = (y - y[0]) @ axis
    gap = max(proj[:4].min() - proj[4:].max(), proj[4:].min() - proj[:4].max())
    safe = gap - 256 * np.finfo(float).eps * max(1.0, abs(y).max())
    if not safe > 1.0e-10 or not certifies_separation(y, axis, safe):
        return None
    return dict(uv=[float(u), float(v)], t=float(t), clearance_mm=float(safe), axis=axis.tolist())


def outside_ridge(points, vertex, side):
    """腱の中心から隅へ走る稜と壁の厚さ辺。共通垂線が稜の法線錐の外にあるか。

    壁に向く側の稜なら、隣り合う二つの三角形はともに垂線の非正側にある。
    通常の辺対と同じ向きを使い、保存された倍精度座標で符号を厳密に照合する。
    """
    p = np.asarray(points, float)
    if p.shape != (8, 3) or not np.isfinite(p).all() or vertex not in range(4) or side not in (0, 1):
        raise ValueError("中央索の稜と支持層の辺が必要です")
    t = _fractions(p)
    P, A, C, Q, T, B, D, S = t
    start = t[vertex]
    a = P + A + C + Q - 4 * start
    b = T - B if side == 0 else S - D

    n = _cross(a, b)
    sign = n @ _cross(A - P + C - Q, Q - P + C - A)
    if not sign:
        return False
    if sign < 0:
        n = -n
    dots = [n @ (t[(vertex + i) % 4] - start) for i in (-1, 1)]
    return any(v > 0 for v in dots)


def unsupported_edge(points, tag, side):
    """有限な二辺の内部で共通垂線が面を支えられない場合だけ、その側を返す。

    タグ -4 は A–C、-9 は P–Q、-5…-8 は底面の中心に向かう稜。
    横辺・壁辺について双一次面の足での片側微分と扇形三角面の向きを両方調べる。
    両四辺形の離隔の確認は呼出側で別途必須。
    """
    p = np.asarray(points, float)
    if p.shape != (8, 3) or not np.isfinite(p).all() or tag not in range(-9, -3) or side not in (0, 1):
        raise ValueError("腱の稜または横辺と自由壁の厚さ辺が必要です")
    y = _fractions(p)
    P, A, C, Q, T, B, D, S = y
    start, end, far = (T, B, (S, D)) if side == 0 else (S, D, (T, B))
    if tag in (-4, -9):
        a, c, other = (A, C, (P, Q)) if tag == -4 else (P, Q, (A, C))
    else:
        a, c, other = y[int(-5 - tag)], (P + A + C + Q) / 4, None

    u, v, r = c - a, start - end, start - a
    n = _cross(u, v)
    determinant = n @ n
    direction = n @ _cross(A - P + C - Q, Q - P + C - A)
    if not direction or not determinant:
        return ()
    if direction < 0:
        n = -n
    if n @ r >= 0:
        return ()
    # 共通垂線の足を与える Gram 系の厳密解。端点は元の判定のまま。
    s = ((u @ r) * (v @ v) - (v @ r) * (u @ v)) / determinant
    t = ((v @ r) * (u @ u) - (u @ r) * (u @ v)) / determinant
    if not (0 < s < 1 and 0 < t < 1):
        return ()

    def faces(normal, pair, x, h):
        d = normal @ (pair[0] - x)
        e = normal @ (pair[1] - x)
        return d + e > 0 and (1 - h) * d + h * e > 0

    return tuple(
        label
        for label, ok in (
            ("tendon", other is not None and faces(n, other, a, s)),
            ("wall", faces(-n, far, start, t)),
        )
        if ok
    )


def lateral_neighbors(nodes):
    """横辺 A–C を共有する次の長手要素。探している向きは節点番号で一意に決める。"""
    g = np.asarray(nodes)
    if g.ndim != 2 or min(g.shape) < 2 or g.dtype.kind not in "iu" or np.unique(g).size != g.size or g.min() < 0:
        raise ValueError("中央索の下面に一意な節点番号が必要です")
    result = {}
    # 遠位側では幅と長手の両方を反転する。どちらも腱下面の向きは同じ。
    for layer in (g, g[::-1, ::-1]):
        for i in range(len(layer) - 1):
            for j in range(layer.shape[1] - 1, 1, -1):
                p, a, b = layer[i, j - 2 : j + 1][::-1]
                q, c, d = layer[i + 1, j - 2 : j + 1][::-1]
                result[(p, a, c, q)] = (int(b), int(d))
    return result


def shared_normal(points, corner, next_edge):
    """壁の稜の法線が、横辺 A–C で隣り合う両面を支えるか調べる。

    交換した側の EdgePairs と同じ向き。元の面が全て正、新しい面が
    全て負の側に延びる場合に限る。従って稜に直交する平面内で両方の
    双一次面の内向き微分と両方の三角形についても同じ符号が成り立つ。
    この検査だけで候補を変えず、両方の四辺形全体の分離も別に調べる。
    """
    y = np.asarray(points, float)
    v = np.asarray(next_edge, float)
    if (
        y.shape != (8, 3)
        or v.shape != (2, 3)
        or not np.isfinite(y).all()
        or not np.isfinite(v).all()
        or corner not in range(4)
    ):
        raise ValueError("腱下面と壁の稜、共有辺の先の節点を確認してください")
    exact = _fractions(np.vstack((y, v)))
    P, A, C, Q, T, B, D, S, E, F = exact

    origin = exact[4 + corner]
    u = (T + B + D + S) / 4 - origin
    # 交換した後の4節点は S,D,B,T と Q,C,A,P。中央索の辺は C→A。
    w = C - A
    r = C - origin
    n = _cross(u, w)
    det = n @ n
    sign = n @ _cross(D - S + B - T, T - S + B - D)
    if not sign or not det:
        return None
    if sign < 0:
        n = -n
    if n @ r >= 0:
        return None
    h = ((u @ r) * (w @ w) - (w @ r) * (u @ w)) / det
    t = ((w @ r) * (u @ u) - (u @ r) * (u @ w)) / det
    if not (0 < h < 1 and 0 < t < 1):
        return None
    here = (n @ (P - A), n @ (Q - C))
    there = (n @ (E - A), n @ (F - C))
    if min(here) <= 0 or max(there) >= 0:
        return None
    norm = float(det) ** 0.5
    return dict(
        ridge_coordinate=float(h),
        edge_coordinate=float(t),
        here_mm=[float(s) / norm for s in here],
        there_mm=[float(s) / norm for s in there],
    )


def shared_record(hinge, x, k, axis, span):
    """同じ軸で、元の面と隣の面を合わせた全6頂点から4頂点までの距離を確認する。"""
    ids = hinge.ids[k]
    adjacent = hinge.shared_normals.get(tuple(ids[:4]))
    if adjacent is None:
        return None
    tag = int(hinge.coords[k, 4])
    y = x[ids]
    other = x[list(adjacent)]
    info = shared_normal(y, -35 - tag, other)
    if info is None:
        return None
    pair = np.vstack((y[1], other, y[2], y[4:]))
    if not certifies_separation(pair, axis, span):
        return None
    return dict(**info, ids=list(adjacent), points_mm=other.tolist())


def contact_failures(h, x, mu):
    """棄却時点の候補を反復中の最悪値と区別する。負の距離をそのまま残す。"""
    valid = h.eligible(x)
    gap = h.gaps(x)
    ids = np.flatnonzero((valid & (gap < -1.0e-10)) | ((mu > 0) & (~valid | (np.abs(gap) >= 1.0e-10))) | (mu < 0))
    rows = []
    for i in ids[np.argsort(gap[ids])[:32]]:
        record = dict(
            index=int(i),
            valid=bool(valid[i]),
            gap=float(gap[i]),
            load=float(mu[i]),
            ids=h.ids[i].tolist(),
            coordinates=h.coords[i].tolist(),
            points_mm=x[h.ids[i]].tolist(),
        )
        if h.coords[i, 4] <= -4 and h.ids.shape[1] == 8:
            lower, axis = face_separation(x[h.ids[i : i + 1]])
            if lower[0] > 1.0e-10 and certifies_separation(record["points_mm"], axis[0], lower[0]):
                record.update(clearance_mm=float(lower[0]), axis=axis[0].tolist())
        rows.append(record)
    return dict(count=len(ids), rows=rows)


def ridge_certificates(hinge, x, original):
    """負の距離で法線錐の外または接線方向でも離れ、かつ四辺形全体が分離した候補のみ。"""
    tags = hinge.coords[:, 4]
    lower, upper = (-9, -4) if hinge.finite_edges else (-8, -5)
    eligible = (tags >= lower) & (tags <= upper)
    if hinge.transverse_support:
        eligible |= (tags == -32) | (tags == -34)
    if hinge.shared_normals is not None:
        eligible |= (tags >= -38) & (tags <= -35)
    test = np.flatnonzero(original & eligible)
    if not len(test):
        return []
    gaps = hinge.gaps(x)
    test = test[gaps[test] < 0]
    if not len(test):
        return []
    span, axis = face_separation(x[hinge.ids[test]])
    records = []
    for j in np.flatnonzero(span > 1e-10):
        k = test[j]
        y = x[hinge.ids[k]]
        mark = hinge.coords[k]
        edge = ()
        ridge = -8 <= mark[4] <= -5 and outside_ridge(y, int(-5 - mark[4]), int(mark[3]))
        adjacent = None
        transverse = None
        if mark[4] in (-32, -34):
            transverse = transverse_certificate(y, int(mark[4]))
        elif -38 <= mark[4] <= -35:
            adjacent = shared_record(hinge, x, k, axis[j], span[j])
        elif not ridge and hinge.finite_edges:
            edge = unsupported_edge(y, int(mark[4]), int(mark[3]))
        if not ridge and not edge and adjacent is None and transverse is None:
            continue
        if not certifies_separation(y, axis[j], span[j]):
            raise ArithmeticError("有限な四辺形の離隔を検算できません")
        records.append(
            dict(
                index=int(k),
                ids=hinge.ids[k].tolist(),
                coordinates=mark.tolist(),
                axis=axis[j].tolist(),
                clearance_mm=float(span[j]),
                raw=float(gaps[k]),
                points_mm=y.tolist(),
                **(dict(unsupported=list(edge)) if edge else {}),
                **(dict(adjacent=adjacent) if adjacent else {}),
                **(dict(transverse=transverse) if transverse else {}),
            )
        )
    return records


def audit_ridges(hinge, x, mu):
    """元の候補を全件復元する。候補を変更した各箇所に証拠とゼロ反力が必要。"""
    if not hinge.finite_ridges or hinge.screen_log is not None:
        raise ValueError("有限面での再検査には予測を使えません")
    active = np.concatenate([g.eligible(x) for g in hinge.groups])
    gaps = hinge.gaps(x)
    before = float(np.min(gaps[active], initial=0))
    records = ridge_certificates(hinge, x, active)
    for r in records:
        j = r["index"]
        if mu[j] != 0:
            raise ValueError("分離を確認した稜に反力があります")
        active[j] = False
    if not np.array_equal(active, hinge.eligible(x)):
        raise ValueError("全候補の再構成に不一致があります")
    return dict(
        total=len(gaps), old_minimum=before, minimum=float(np.min(gaps[active], initial=0)), certificates=records
    )


def separation_predictor(hinge):
    """元の適格性を保持したまま反復用の候補だけを変える。"""
    from copy import copy

    if not isinstance(hinge, RimEdges) or hinge.screen_log is not None:
        raise ValueError("元の壁辺候補を指定してください")
    other = copy(hinge)
    other.screen_log = dict(evaluations=0, max_count=0, worst=None)
    return other


def check_prediction(hinge, state, loads):
    """予測を使う前の全候補で _stage と同じ判定をやり直す。"""
    x = state.x
    gap = hinge.gaps(x)
    valid = hinge.eligible(x)
    f, r = errors(state, hinge, loads)
    minimum = float(np.min(gap[valid], initial=0.0))
    if not balanced_contact(f, valid, gap, loads) or hinge.locked(x, loads):
        raise RuntimeError(f"分離判定を外した全候補で未収束です (力 {f}, 相補性 {r}, 最小 {minimum})")
    return dict(force_N=f, complementarity=r, minimum=minimum, candidates=len(loads))


def transverse_span(y, normal):
    """横辺と双一次面の位置を、法線と辺に直交する軸上で比べる。

    非平面項の方向は面の接線とほぼ平行になることがある。その方向に
    延長して得た代数的な極小が、実際の辺と面の接触を表すとは限らない。
    正の離隔は頂点の全組で確認。投影が重なるか、軸が退化すれば残す。
    """
    if y.shape != (len(y), 8, 3) or normal.shape != (len(y), 3):
        raise ValueError("面・辺の節点と法線の数が異なります")
    edge = y[:, 6] - y[:, 5]
    axis = np.cross(normal, edge)
    axis /= np.maximum(1.0e-24, np.linalg.norm(axis, axis=1))[:, None]
    values = np.einsum("nij,nj->ni", y - y[:, 5:6], axis)
    face, line = values[:, :4], values[:, 5:7]
    margin = 256 * np.finfo(float).eps * np.maximum(1.0, np.max(abs(y), axis=(1, 2)))
    return np.maximum(line.min(1) - face.max(1), face.min(1) - line.max(1)) - margin


class Transverse:
    """壁の横辺 B–D と腱下面の双一次面の内部接触。平面のときは端点・辺で検査する。

    面を P + u a + v e + uv d と書く。横辺の点 B + t(D−B) を
    同じ基底 [a e d] に展開した座標 (u,v,z) は t の一次式。
    det[a e d] (z−uv) は二次式で、勾配が面の外向き面積ベクトルに
    一致する。この量を基準面積で割り、内部極小に片側条件を課す。
    実際の侵入長は別途、曲面同士の区間境界で調べる。
    """

    split = 4
    resultants = Hinge.resultants

    # 節点は腱 [P,A,C,Q]、支持 [T,B,D,S]。基底ベクトルと壁の両端。
    da, de, dd = np.array([[-1, 1, 0, 0], [-1, 0, 0, 1], [1, -1, 1, -1]], dtype=float)
    shape = np.pad(np.array([da, de, dd]), ((0, 0), (0, 4)))
    offset = np.array([-1.0, 0, 0, 0, 0, 1, 0, 0])
    delta = np.array([0.0, 0, 0, 0, 0, -1, 1, 0])

    def __init__(self, X, wall):
        c = wall.coords
        keep = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        self.ids = wall.ids[keep].copy()
        self.coords = c[keep].copy()
        self.coords[:, 4] = -32
        a, e, _ = (self.shape @ X[self.ids]).transpose(1, 0, 2)
        self.screen = False
        self.scale = np.linalg.norm(np.cross(a, e), axis=1)
        if not np.all(self.scale > 0):
            raise ValueError("横辺に対向する基準面が退化しています")
        self.cache = None

    def points(self, x):
        return x[self.ids]

    def compute(self, x):
        y = self.points(x)
        if self.cache is not None and np.array_equal(self.cache, y):
            return
        # 非平面の条件。平面に近い退化や極小が区間外にある場合は、
        # 端点、他の面との辺、独立な全区画検査を残す。
        L = (self.shape @ y).transpose(0, 2, 1)
        a, e, d = L.transpose(2, 0, 1)
        B = y[:, 5] - y[:, 0]
        w = y[:, 6] - y[:, 5]
        det = np.linalg.det(L)
        limit = np.linalg.norm(np.cross(a, e), axis=1) * np.linalg.norm(d, axis=1)
        valid = (limit > 1e-22) & (abs(det) > 1e-9 * limit)
        inv = np.zeros_like(L)
        inv[valid] = np.linalg.inv(L[valid])
        pos = np.einsum("ijk,ik->ij", inv, B)
        rate = np.einsum("ijk,ik->ij", inv, w)
        h, k, f = rate.T
        weight = det / self.scale
        slope = weight * (f - h * pos[:, 1] - k * pos[:, 0])
        curve = -2 * weight * h * k
        inside = (curve > 1e-16) & (slope < 0) & (slope + curve > 0)
        t = np.divide(-slope, curve, where=inside, out=np.zeros(len(y)))
        z = pos + t[:, None] * rate
        u, v, r = z.T
        g = np.stack((-v, -u, np.ones_like(v)), axis=1)
        n = np.einsum("ij,ijk->ik", g, inv) * weight[:, None]
        rise = (1 - t[:, None]) * (y[:, 5] - y[:, 4]) + t[:, None] * (y[:, 6] - y[:, 7])
        facing = np.einsum("ij,ij->i", n, np.cross(w, rise)) < 0
        self.use = valid & inside & facing & (np.minimum(u, v) > 1e-9) & (np.maximum(u, v) < 1 - 1e-9)
        if self.screen:
            self.clearance = np.zeros(len(y))
            if self.use.any():
                self.clearance[self.use] = transverse_span(y[self.use], n[self.use])
                self.use &= self.clearance <= 1e-10
        self.inv = inv
        self.z = z
        self.t = t
        self.rate = rate
        self.weight = weight
        self.curve = curve
        self.H = weight * (r - u * v)
        self.normal = n
        self.coeff = self.offset + t[:, None] * self.delta - z @ self.shape
        self.cache = y

    def gaps(self, x):
        self.compute(x)
        return self.H

    def eligible(self, x):
        self.compute(x)
        return self.use

    def projection(self, x, i):
        self.compute(x)
        return tuple(self.z[i, :2])

    def gradients(self, x):
        self.compute(x)
        # ∂t の項は内部極小で消える。det の変分も、反復途中では省かない。
        tr = np.einsum("ia,nij->naj", self.shape, self.inv)
        return self.coeff[:, :, None] * self.normal[:, None, :] + self.H[:, None, None] * tr

    def hessian(self, x, i):
        self.compute(x)
        # t を独立に含めた二階微分を組み立て、停留条件を使い消去する。
        inv, z, t = self.inv[i], self.z[i], self.t[i]
        dL = np.kron(self.shape, np.eye(3)).reshape(3, 3, -1).transpose(2, 1, 0)
        M = inv @ dL
        tr = np.trace(M, axis1=1, axis2=2)
        dz = inv @ np.kron(self.coeff[i], np.eye(3))
        g = np.array([-z[1], -z[0], 1])
        ds = g @ dz
        cross = (g @ M) @ dz + np.outer(dz[0], dz[1]) - np.outer(ds, tr)
        H = self.H[i] * (np.outer(tr, tr) - np.einsum("ijk,lkj->il", M, M))
        H -= self.weight[i] * (cross + cross.T)
        rate = self.rate[i]
        dr = inv @ np.kron(self.delta, np.eye(3)) - np.einsum("ijk,k->ji", M, rate)
        dh = self.weight[i] * (g @ dr - rate[0] * dz[1] - rate[1] * dz[0] + (g @ rate) * tr)
        if self.curve[i] > 1e-16 and 0 < t < 1:
            H -= np.outer(dh, dh) / self.curve[i]
        return H


class FanOnWall(Transverse):
    """中央索の各隅から面中心へ延びる稜と、支持層の双一次面の内部接触。

    三角形同士の稜の交差とも、中央索の周辺四辺との接触とも異なる。
    壁を逆順に並べて外向き法線を取り、各稜を形状関数で表現する。
    """

    def __init__(self, X, wall):
        from types import SimpleNamespace

        c = wall.coords
        take = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        ids = np.repeat(wall.ids[take], 4, axis=0)
        marks = np.repeat(c[take], 4, axis=0)
        super().__init__(X, SimpleNamespace(ids=ids[:, ::-1], coords=marks))
        self.ids = ids
        self.screen = True
        self.corner = np.arange(len(ids)) % 4
        self.coords[:, 0] -= 1
        self.coords[:, 4] = -50 - self.corner

        # 行列の下4行は仮想的な四角形。中央の2行だけが接触する線分で、
        # 他の2行は局所の面の向きにのみ用いる。反力・接線も同じ写像で戻す。
        E = np.eye(8)
        t = E[:4]
        center = t.mean(0)
        faces = []
        for i, a in enumerate(t):
            b = t[(i + 1) % 4]
            faces.append(np.vstack([E[7:3:-1], b, a, center, center + b - a]))
        self.mapping = np.stack(faces)

    def points(self, x):
        return self.mapping[self.corner] @ x[self.ids]

    def compute(self, x):
        cached = self.cache
        super().compute(x)
        if self.cache is cached:
            return
        # 圧縮を受けるのは稜の両隣の三角形に対し法線錐に入る場合だけ。
        # 一方の面に沿ってさらに近づければ、稜からの力は与えない。
        ids = np.flatnonzero(self.use)
        k = self.corner[ids]
        a = x[self.ids[ids, k]]
        b = x[self.ids[ids[:, None], (k[:, None] + np.array([-1, 1])) % 4]]
        n = self.normal[ids]
        tol = 128 * np.finfo(float).eps * np.linalg.norm(n, axis=1)[:, None]
        w = b - a[:, None]
        self.use[ids] &= (np.einsum("ijk,ik->ij", w, n) >= -tol * np.linalg.norm(w, axis=2)).all(1)

    def gradients(self, x):
        return self.mapping[self.corner].transpose(0, 2, 1) @ super().gradients(x)

    def hessian(self, x, i):
        L = np.kron(self.mapping[self.corner[i]], np.eye(3))
        return L.T @ super().hessian(x, i) @ L

    def wall_coordinates(self, x, i):
        r, s = super().projection(x, i)
        return float(r), float(1 - s)

    def projection(self, x, i):
        self.compute(x)
        u = self.t[i] / 2
        k = self.corner[i]
        return float(1 - u if k in (1, 2) else u), float(1 - u if k in (2, 3) else u)


class WidthPairs(EdgePairs):
    """中央索の横辺 A–C と壁の横辺 B–D を同時に動かす。

    ほぼ平行な辺の共通垂線は遠くの面を裏側から拾いやすい。幅方向の
    位置で両側の横断面を調べ、接線が共に外側に逃げる稜だけに作用させる。
    """

    def __init__(self, wall, grid, mount):
        c = wall.coords
        keep = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        self.ids = wall.ids[keep].copy()
        self.coords = c[keep].copy()
        self.coords[:, 4] = -39
        depth, row, col = self.coords[:, :3].astype(int).T
        j = row[:, None] + np.arange(2)
        origin = grid.shape[2] - mount.shape[2]
        k = origin - col - 2
        self.next_tendon = grid[0, j, np.where(k >= 0, k, k + 1)[:, None]]
        self.next_wall = mount[np.maximum(-1 - depth - 1, -len(mount))[:, None], j, 0]
        v = np.eye(8)
        L = np.stack((v[5] - v[1], v[2] - v[1], v[5] - v[6]))
        self.L = np.broadcast_to(L, (len(self.ids), 3, 8))
        self.across = np.ones(len(self.ids), bool)
        self.ridges = np.zeros(len(self.ids), bool)
        self.cache = None

    def eligible(self, x):
        self.compute(x)
        valid = self.use.copy()
        take = np.flatnonzero(valid)
        if not len(take):
            return valid
        y = x[self.ids[take]]
        n = self.n[take]
        u, v = self.uv[take].T
        # 腱の両側から稜へ向かうベクトルと、壁の稜から両側へ向かう
        # ベクトルはすべて共通垂線の非負側にある。
        for d, t in (
            (y[:, 1:3] - y[:, (0, 3)], u),
            (y[:, 1:3] - x[self.next_tendon[take]], u),
            (y[:, (4, 7)] - y[:, 5:7], v),
            (x[self.next_wall[take]] - y[:, 5:7], v),
        ):
            a = d[:, 0] + t[:, None] * (d[:, 1] - d[:, 0])
            valid[take] &= np.einsum("ij,ij->i", a, n) >= -128 * np.finfo(float).eps * np.linalg.norm(a, axis=1)
        return valid


class TendonEdges:
    """中央索の幅方向の辺・両側の自由辺と、壁の双一次面・三角面の稜。

    既存の横辺と面の役を交換して解く。両面の幅方向の節点列も逆にして、
    腱から壁へ向かう法線と、壁から腱へ向かう法線を逆向きにする。
    反力の配分時は元の節点順序（腱４、壁４）に戻す。
    """

    split = 4
    resultants = Hinge.resultants

    def __init__(self, X, wall):
        from types import SimpleNamespace

        c = wall.coords
        keep = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        ids, marks = wall.ids[keep], c[keep]
        left = marks[:, 1] == 0
        right = marks[:, 1] == marks[:, 1].max()
        # 自由辺も壁に向ける。左側は A→P、右側は Q→C とたどる。
        swapped = SimpleNamespace(
            ids=np.vstack(
                [ids[:, ::-1], ids[left][:, [7, 6, 5, 4, 2, 1, 0, 3]], ids[right][:, [7, 6, 5, 4, 0, 3, 2, 1]]]
            ),
            coords=np.vstack([marks, marks[left], marks[right]]),
        )
        types = np.repeat([0, 1, 2], [len(ids), left.sum(), right.sum()])
        self.kind = np.r_[types, np.repeat(types, 4)]
        self.surface = Transverse(X, swapped)
        self.ridges = EdgePairs(swapped, width_only=True)
        self.start = len(self.surface.ids)
        self.groups = (self.surface, self.ridges)
        self.ids = np.vstack([g.ids[:, ::-1] for g in self.groups])
        self.coords = np.vstack([g.coords for g in self.groups])
        self.coords[: self.start, 0] -= 1
        self.coords[: self.start, 4] = -34
        # 交換後の角番号は元の壁の 3,2,1,0 に対応する。
        self.coords[self.start :, 4] = -38 + (-16 - self.ridges.coords[:, 4]) / 5
        self.coords[:, 4] -= np.choose(self.kind, [0, 6, 11])

    def gaps(self, x):
        return np.concatenate([g.gaps(x) for g in self.groups])

    def eligible(self, x):
        return np.concatenate([g.eligible(x) for g in self.groups])

    def gradients(self, x):
        return np.concatenate([g.gradients(x)[:, ::-1] for g in self.groups])

    def hessian(self, x, i):
        group, j = (self.surface, i) if i < self.start else (self.ridges, i - self.start)
        return group.hessian(x, j).reshape(8, 3, 8, 3)[::-1, :, ::-1, :].reshape(24, 24)

    def wall_coordinates(self, x, i):
        g, j = (self.surface, i) if i < self.start else (self.ridges, i - self.start)
        r, s = g.projection(x, j)
        return float(r), float(1 - s)

    def projection(self, x, i):
        if i < self.start:
            self.surface.compute(x)
            t = self.surface.t[i]
        else:
            self.ridges.compute(x)
            t = self.ridges.uv[i - self.start, 1]
        if self.kind[i] == 1:
            return float(1 - t), 0.0
        if self.kind[i] == 2:
            return float(t), 1.0
        return 1.0, float(1 - t)


class RimStation:
    """共有辺の途中にある開きの極小。端点は RimLimit と同じ節点を使う。

    向きの三重積 h(s) = (a(s) × e) · b(s) は幅座標 s に対して二次。
    h' = 0, h'' > 0 のとき、その点が両端より先に閉じ得る。
    二階微分には極小位置の移動を含める。角度の値は別に調べる。
    """

    split = 4
    resultants = Hinge.resultants

    def __init__(self, X, limit):
        self.closing_only = limit.closing_only
        c = limit.coords[limit.start :]
        a = (c[:, 4] == -2) & (c[:, 3] == 0)
        b = (c[:, 4] == -2) & (c[:, 3] == 1)
        ids = limit.ids[limit.start :]
        if not a.any() or not np.array_equal(ids[a], ids[b]):
            raise ValueError("開きの端点に同じ対向面が必要です")
        self.base = limit.L[a]
        self.slope = limit.L[b] - self.base
        self.ids = ids[a]
        self.coords = c[a].copy()
        self.coords[:, 4] = -33
        u, e, _ = ((self.base + 0.5 * self.slope) @ X[self.ids]).transpose(1, 0, 2)
        self.area = np.linalg.norm(np.cross(u, e), axis=1)
        if not np.all(self.area > 0):
            raise ValueError("共有辺の中央の基準面積が不正です")
        self.cache = None
        self.compute(X)
        if np.any(self.value[self.use] <= 0):
            raise ValueError("基準形状の共有辺の途中で閉じています")

    def compute(self, x):
        y = x[self.ids]
        if self.cache is not None and np.array_equal(y, self.cache):
            return
        u, e, v = (self.base @ y).transpose(1, 0, 2)
        p, _, q = (self.slope @ y).transpose(1, 0, 2)
        slope = (np.cross(p, e) * v + np.cross(u, e) * q).sum(1)
        curve = 2 * (np.cross(p, e) * q).sum(1)
        self.use = (slope < 0) & (slope + curve > 0)
        t = np.divide(-slope, curve, where=self.use, out=np.zeros(len(slope)))
        self.s = t
        self.curve = curve
        self.L = self.base + t[:, None, None] * self.slope
        a, e, b = (self.L @ y).transpose(1, 0, 2)
        if self.closing_only:
            self.use &= same_side(a, e, b)
        self.g = np.stack((np.cross(e, b), np.cross(b, a), np.cross(a, e)), axis=1)
        self.value = (self.g[:, 2] * b).sum(1) / self.area
        self.cache = y

    def gaps(self, x):
        self.compute(x)
        return self.value

    def eligible(self, x):
        self.compute(x)
        return self.use

    def gradients(self, x):
        self.compute(x)
        return self.L.transpose(0, 2, 1) @ self.g / self.area[:, None, None]

    def projection(self, x, i):
        self.compute(x)
        return 0.0, float(self.s[i])

    def hessian(self, x, i):
        self.compute(x)
        L = np.kron(self.L[i], np.eye(3))
        H = triple_hessian(*(self.L[i] @ x[self.ids[i]]))
        K = L.T @ H @ L
        if self.use[i]:
            dL = np.kron(self.slope[i], np.eye(3))
            hxs = dL.T @ self.g[i].ravel() + L.T @ H @ dL @ x[self.ids[i]].ravel()
            K -= np.outer(hxs, hxs) / self.curve[i]
        return K / self.area[i]


class _VertexSurface(Wall):
    """壁から外を向く双一次面と三角面。近傍節点が動いた場合も再検査する。"""

    def __init__(self, X, ids, local, weights, near):
        self.ids = ids
        self.coords = local
        self.point_weights = weights
        self._stencil(X)
        self.bilinear = np.flatnonzero(local[:, 4] == -1)
        self.near = near[self.bilinear]
        self.adjacent = None

    def compute(self, x):
        near = x[self.near]
        if self.adjacent is None or not np.array_equal(near, self.adjacent):
            self.cache = None
        super().compute(x)
        self.adjacent = near

    def _validate(self, x, y, point, good, bad, u, v):
        from .vertex_projection import verify

        if np.any(bad & (self.coords[:, 4] >= 0)):
            raise FloatingPointError("壁の三角面に対する正射影を確定できません")
        good[bad] = False
        i = self.bilinear
        verify(y[i, :4], point[i], x[self.near], good[i], coordinates=np.column_stack((u[i], v[i])))


class TendonVertices:
    """中央索下面の節点を支持層の近位壁へ投影する。自由側の端部と幅内部を含む。

    既存の辺接触のうち、共通垂線の足が線分の端で止まる場合を補う。
    元の壁の節点から腱面を探す条件は残す。壁の四隅 [T,B,D,S] は反転し、
    [S,D,B,T] として壁の外向きに取る。厚さ位置は同じ、幅位置は逆になる。
    """

    split = 4
    resultants = Hinge.resultants

    def __init__(self, X, grid, wall):
        c = wall.coords
        keep = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        if grid.shape[0] < 2 or not keep.any():
            raise ValueError("壁面に対する中央索の厚みと横辺が必要です")
        self.ids = wall.ids[keep].repeat(10, axis=0)
        self.coords = wall.coords[keep].repeat(10, axis=0)
        self.coords[:, 0] -= 1
        self.coords[:, 3] = np.tile(np.repeat([0, 1], 5), keep.sum())
        # 双一次は-60、中心点から張る三角面は-61〜-64。
        self.coords[:, 4] = -60 - np.tile(np.arange(5), 2 * keep.sum())
        local = self.coords.copy()
        local[:, 3] = 1 - local[:, 3]
        local[:, 4] = -61 - local[:, 4]
        v = self.coords[:, 3].astype(int)
        weights = np.eye(4)[2 - v]
        # 長手方向・幅・厚さの内向き微分。自由辺に存在しない方向は零。
        indices = np.full((len(X), 2), -1, dtype=int)
        indices[grid[0].ravel()] = np.indices(grid.shape[1:]).reshape(2, -1).T
        self.point = self.ids[np.arange(len(v)), 1 + v]
        j, k = indices[self.point].T
        if np.any(j < 0) or np.any(k < 0) or np.any(k + 1 >= grid.shape[2]):
            raise ValueError("中央索の節点と横辺が対応しません")
        self.near = np.column_stack(
            [
                grid[0, j, k + 1],
                grid[0, j, np.maximum(0, k - 1)],
                grid[0, np.maximum(0, j - 1), k],
                grid[0, np.minimum(grid.shape[1] - 1, j + 1), k],
                grid[1, j, k],
            ]
        )
        self.surface = _VertexSurface(X, self.ids[:, ::-1], local, weights, self.near)

    def gaps(self, x):
        return self.surface.gaps(x)

    def eligible(self, x):
        valid = self.surface.eligible(x).copy()
        ids = np.flatnonzero(valid)
        # 端点からさらに接近する方向がある場合はその面・辺の接触を調べる。
        e = x[self.near[ids]] - x[self.point[ids], None]
        v = np.einsum("ijk,ik->ij", e, self.surface.n[ids])
        valid[ids] &= (v >= -128 * np.finfo(float).eps * np.linalg.norm(e, axis=2)).all(1)
        return valid

    def gradients(self, x):
        return self.surface.gradients(x)[:, ::-1]

    def hessian(self, x, i):
        H = self.surface.hessian(x, i)
        return H.reshape(8, 3, 8, 3)[::-1, :, ::-1, :].reshape(24, 24)

    def projection(self, x, i):
        return 1.0, float(self.coords[i, 3])

    def wall_coordinates(self, x, i):
        u, v = self.surface.projection(x, i)
        return u, 1 - v


class LateralPairs(EdgePairs):
    """幅の両端で、中央索の長手方向の辺と支持層の厚さ方向の辺を調べる。

    共通垂線の足がそれぞれ辺の内点にあり、両方の立体の外側に向くとき、
    同じ位置の双一次面と中心点まわりの三角面を一つの反力で受ける。
    """

    def __init__(self, X, grid, mount, wall):
        if grid.shape[0] < 2 or mount.shape[2] < 2:
            raise ValueError("両方の側面で内向きの接線を求める必要があります")
        c = wall.coords
        use = (c[:, 4] == -1) & (c[:, 3] == 0) & (c[:, 0] % 1 == 0)
        # 幅1区画でも左右両端を別に扱う。両辺が同じ節点から出る組は除く。
        rows = []
        for side, j in enumerate((0, grid.shape[1] - 2)):
            k = 3 * side
            ix = np.flatnonzero(use & (c[:, 1] == j) & (wall.ids[:, k] != wall.ids[:, k + 4]))
            rows.append(ix)
        ids = np.concatenate(rows)
        side = np.repeat((0, 1), list(map(len, rows)))
        self.ids = wall.ids[ids]
        self.coords = c[ids].copy()
        self.coords[:, 0] -= 1
        self.coords[:, 3] = side
        self.coords[:, 4] = -65
        # [P,A,C,Q] と [T,B,D,S]。反力の補間と接線は共通垂線で微分する。
        a = np.eye(4)[3 * side]
        d = np.eye(4)[1 + side] - a
        zeros = np.zeros_like(d)
        self.L = np.stack((np.c_[-a, a], np.c_[d, zeros], np.c_[zeros, -d]), axis=1)
        self.ridges = self.across = np.zeros(len(ids), dtype=bool)
        self.cache = self.near_cache = None
        self.ends = np.stack((3 * side, 1 + side), axis=1)
        near = np.full(len(X), -1, dtype=int)
        near[grid[0]] = grid[1]
        self.inside_t = near[np.take_along_axis(self.ids, self.ends, axis=1)]
        near.fill(-1)
        near[mount[:, :, 0]] = mount[:, :, 1]
        self.inside_w = near[np.take_along_axis(self.ids, self.ends + 4, axis=1)]
        if np.any(self.inside_t < 0) or np.any(self.inside_w < 0):
            raise ValueError("壁の節点と側面が一致しません")

    def eligible(self, x):
        self.compute(x)
        valid = self.use.copy()
        k = np.flatnonzero(valid)
        if not len(k):
            return valid

        # 側面も含め、各辺につながる二面への微分で法線錐を検査する。
        # 双一次面の片側微分は足の位置で、三角面は辺から中心点へ向けて取る。
        def inside(offset, other, sign, t):
            rows = np.arange(len(k))[:, None]
            y = self.cache[k, offset : offset + 4]
            face = y[rows, self.ends[k]]
            side = y[rows, 3 - self.ends[k]]
            n = sign * self.n[k]

            def outward(z):
                return np.einsum("ij,ij->i", z, n) <= 128 * np.finfo(float).eps * np.linalg.norm(z, axis=1)

            def allows(neighbors):
                delta = neighbors - face
                return outward((1 - t) * delta[:, 0] + t * delta[:, 1]), outward(delta.mean(axis=1))

            a, b = allows(side)
            c, d = allows(x[other[k]])
            return (a & c) | (b & d)

        valid[k] &= inside(0, self.inside_t, 1, self.uv[k, :1]) & inside(4, self.inside_w, -1, self.uv[k, 1:])
        return valid


class RimEdges:
    """片側微分、点と面、線分同士の条件を同じ相補性問題で解く。"""

    screen_log = None
    finite_ridges = False
    finite_edges = False
    shared_normals = None
    transverse_support = False
    bonded_fan = False

    split = 4
    resultants = Hinge.resultants

    def __init__(
        self,
        X,
        grid,
        mount,
        *,
        layers=1,
        columns=2,
        density=1,
        edge_density=0,
        shared_edge=False,
        width_density=0,
        side_edges=False,
        fan_ridges=False,
        transverse=False,
        continuous_rim=False,
        closing_only=False,
        tendon_edges=False,
        ridge_wall=False,
        tendon_vertices=False,
        lateral_edges=False,
    ):
        if type(lateral_edges) is not bool or (lateral_edges and not tendon_vertices):
            raise ValueError("幅端の辺同士を調べるには中央索の節点探索が必要です")
        if type(tendon_vertices) is not bool or (tendon_vertices and not tendon_edges):
            raise ValueError("中央索の節点からの探索には横辺の探索が必要です")
        if type(ridge_wall) is not bool or (ridge_wall and not (tendon_edges and fan_ridges)):
            raise ValueError("稜・壁面の探索には三角面の稜同士と腱辺の探索を併用してください")
        if type(tendon_edges) is not bool:
            raise ValueError("腱の横辺と壁面の組合せを確認してください")
        if type(continuous_rim) is not bool:
            raise ValueError("共有辺の連続条件を確認してください")
        if type(transverse) is not bool:
            raise ValueError("横辺・面接触の指定を確認してください")
        self.limit = RimLimit(
            X,
            grid,
            mount,
            layers=layers,
            columns=columns,
            density=density,
            edge_density=edge_density,
            width_density=width_density,
            closing_only=closing_only,
        )
        self.edges = EdgePairs(self.limit.wall, shared_edge=shared_edge, side_edges=side_edges, fan_ridges=fan_ridges)
        self.start = len(self.limit.ids)
        self.cross_start = self.start + len(self.edges.ids)
        self.groups = (self.limit, self.edges)
        if transverse:
            self.across = Transverse(X, self.limit.wall)
            self.groups += (self.across,)
        self.rim_start = sum(len(g.ids) for g in self.groups)
        if continuous_rim:
            self.station = RimStation(X, self.limit)
            self.groups += (self.station,)
        self.initial_groups = len(self.groups)
        self.tendon_start = sum(len(g.ids) for g in self.groups)
        if tendon_edges:
            self.tendon_edges = TendonEdges(X, self.limit.wall)
            self.crossings = WidthPairs(self.limit.wall, grid, mount)
            self.groups += (self.tendon_edges, self.crossings)
        self.width_start = self.tendon_start + (len(self.tendon_edges.ids) if tendon_edges else 0)
        self.ridge_start = sum(len(g.ids) for g in self.groups)
        if ridge_wall:
            self.ridge_wall = FanOnWall(X, self.limit.wall)
            self.groups += (self.ridge_wall,)
        self.vertex_start = sum(len(g.ids) for g in self.groups)
        if tendon_vertices:
            self.vertices = TendonVertices(X, grid, self.limit.wall)
            self.groups += (self.vertices,)
        self.lateral_start = sum(len(g.ids) for g in self.groups)
        if lateral_edges:
            self.lateral = LateralPairs(X, grid, mount, self.limit.wall)
            self.groups += (self.lateral,)
        self.ids = np.vstack([g.ids for g in self.groups])
        self.coords = np.vstack([g.coords for g in self.groups])
        self.mode = "edges"

    def station_loads(self, x, mu, *, predict=False):
        """同一の滑らかな壁辺上で、動く稜と固定標本が重なったときの接線力。

        四角形を中心で四分した腱の稜と、支持層の直線辺の内点同士に限る。
        実際の節点、稜の端点、隣接面の別の辺、辺から離れた標本は含まない。
        """
        if mu.shape != (len(self.ids),) or np.any(mu < 0) or not np.isfinite(mu).all():
            raise ValueError("反力の候補数または圧縮の向きが不正です")
        wall = self.limit.wall
        samples = np.flatnonzero(mu[: len(wall.ids)] > 0)
        edge = np.flatnonzero(mu[self.start : self.cross_start] > 0)
        if not len(samples) or not len(edge):
            return []
        self.edges.compute(x)
        wall.compute(x)
        rows = []
        for i in edge:
            k = i + self.start
            d, _, _, s, tag = self.coords[k]
            if not -8 <= tag <= -5 or not self.edges.use[i]:
                continue
            vertex = int(-5 - tag)
            a, b = (4, 5) if s == 0 else (7, 6)
            start, end = x[self.ids[k, [a, b]]]
            tangent = end - start
            length = np.linalg.norm(tangent)
            t = self.edges.uv[i, 1]
            foot = start + t * tangent
            normal = self.edges.n[i]
            fixed = []
            force = mu[k] * normal
            for j in samples:
                r, _, _, w, facet = wall.coords[j]
                if (
                    s != w
                    or not d < r < d + 1
                    or facet not in (vertex, (vertex - 1) % 4)
                    or not np.array_equal(self.ids[k], wall.ids[j])
                    or not wall.use[j]
                ):
                    continue
                if np.linalg.norm(foot - start - (r - d) * tangent) > (max(1e-10, 0.01 * length) if predict else 1e-10):
                    continue
                fixed.append(int(j))
                force = force + mu[j] * wall.n[j]
            if fixed:
                rows.append(
                    dict(
                        edge=int(k),
                        samples=fixed,
                        edge_parameter=float(t),
                        tangent_N=float(force @ tangent / length),
                        normal_N=float(force @ normal),
                        length_mm=float(length),
                        mismatch_mm=float(max(abs(t - (wall.coords[j, 0] - d)) for j in fixed) * length),
                    )
                )
        return rows

    def locked(self, x, mu, *, predict=False):
        """許容外の接線力を生む標本だけを次の予測で離す。"""
        return [
            j
            for row in self.station_loads(x, mu, predict=predict)
            if abs(row["tangent_N"]) > 1e-9
            for j in row["samples"]
        ]

    def ridge_switch(self, x, mu):
        """同じ二面の内部で、反対向きの稜か同一三角面の別の辺へ接点が移る場合。"""
        # 交換後は節点の並びが異なるため、深さやスカラー距離だけでなく
        # 両面を作る節点を合致させる。隣の面・裏面・線分延長には移さない。
        sides = [self.edges]
        offsets = [self.start]
        if self.width_start != self.tendon_start:
            sides.append(self.tendon_edges.ridges)
            offsets.append(self.tendon_start + self.tendon_edges.start)
        pending = []
        contacts = []
        for group, start in zip(sides, offsets, strict=True):
            valid, gap = group.eligible(x), group.gaps(x)
            loaded = mu[start : start + len(group.ids)] > 0
            indices = group.interior & group.ridges
            pending.append(start + np.flatnonzero(indices & ~valid & loaded))
            active = start + np.flatnonzero(indices & valid & ((gap < 0) | loaded))
            contacts.append({tuple(k) for k in np.sort(self.ids[active], axis=1)})
            if group is self.edges:
                other = self._same_triangle(pending[-1], active)
            else:
                other.update(self._wall_ridge_ends(pending[0], active))
        return [
            k
            for side, row in enumerate(pending)
            for k in row
            if k in other or (len(sides) == 2 and tuple(np.sort(self.ids[k])) in contacts[1 - side])
        ]

    def crossing_switch(self, x, mu):
        """横辺が壁の面から境界の横辺へ、またはその逆に乗り移る場合の接線候補。"""
        if self.tendon_start == self.width_start:
            return []
        use = self.eligible(x)
        if not np.any((mu > 0) & ~use):
            return []
        p = self.gaps(x)
        kind = self.coords[:, 4]
        # 腱の同じ A-C が壁の B-D をまたぐ場合だけを選ぶ。面の内点と
        # この共有辺の少なくとも一方は適格で、他方に直前の反力が必要。
        contacts = (mu > 0) | (use & (p < 0))
        pairs = {}
        across = self.tendon_edges.surface
        for k in np.flatnonzero(contacts & (kind == -39)):
            i = k - self.width_start
            if not self.crossings.use[i]:
                continue
            nodes = self.ids[k]
            pairs[tuple(nodes[[1, 2, 5, 6]])] = k
        keys = set()
        retain = set()
        for k in np.flatnonzero(contacts & (kind == -34)):
            j = k - self.tendon_start
            nodes = self.ids[k]
            r, s = across.z[j, :2]
            if not (0 < across.t[j] < 1 and 0 < s < 1):
                continue
            # 延長点は接線の予測のみ。幅方向の端、あるいは向きが
            # 反転した面に別の横辺の反力を与えない。
            for top in (True, False):
                if not use[k] and not ((top and r <= 0) or (not top and r >= 1)):
                    continue
                key = tuple(nodes[[1, 2, 4, 7] if top else [1, 2, 5, 6]])
                edge = pairs.get(key)
                if edge is not None and use[k] != use[edge]:
                    keys.add(key)
                    retain.add(edge if use[k] else k)
        # 同じ壁辺の両側にある三角面の稜も同時に解放・再接触できる。
        # 共通垂線が両線分の内点にある場合に限る。
        if keys:
            pending = (mu > 0) & ~use & (kind >= -38) & (kind <= -35)
            for k in np.flatnonzero(pending):
                j = k - self.tendon_start - self.tendon_edges.start
                if not self.tendon_edges.ridges.interior[j]:
                    continue
                corner = -35 - int(kind[k])
                key = tuple(self.ids[k, [1, 2, 4, 7] if corner in (0, 3) else [1, 2, 5, 6]])
                if key in keys:
                    retain.add(k)
        return sorted(retain)

    def _wall_ridge_ends(self, fan, transverse):
        """壁の同一稜が、索の三角面の稜と、隣の四辺形で列挙した横辺に当たる場合。"""
        if not len(fan) or not len(transverse):
            return set()
        # 索の横辺は前の四辺形の A–C として列挙される。一つ後の P–Q と
        # 同じ端点なら同じ三角面を作れる。壁の四隅と壁の稜の角番号も一致させる。
        hits = set()
        for k in transverse:
            wall_corner = -35 - int(self.coords[k, 4])
            hits.add((tuple(self.ids[k, 4:]), wall_corner, tuple(self.ids[k, 1:3])))
        result = set()
        for k in fan:
            corner, wall_corner = divmod(-12 - int(self.coords[k, 4]), 5)
            if wall_corner == 4 or corner not in (0, 3):
                continue
            if (tuple(self.ids[k, 4:]), wall_corner, tuple(self.ids[k, [0, 3]])) in hits:
                result.add(k)
        return result

    def _same_triangle(self, pending, active):
        # 同じ腱の稜が支持面の一つの三角形に沿うとき、両端で圧縮を受ける。
        # j=0..3 は各角から中心へ延びる稜、4 は支持面下辺（角 1 と 2）。
        # 荷重を受けた範囲の両端が同時に法線錐内へ戻れるかを試すため、
        # 辺の延長、別の腱稜、隣の支持面、同一面の裏側は候補にしない。
        if not len(pending) or not len(active):
            return set()

        def key(k):
            i, j = divmod(-12 - int(self.coords[k, 4]), 5)
            return (tuple(self.ids[k]), i), j

        hits = set(map(key, active))
        retain = set()
        for k in pending:
            feature, j = key(k)
            neighbors = {1, 2} if j == 4 else {(j - 1) % 4, (j + 1) % 4}
            if j in (1, 2):
                neighbors.add(4)
            if any((feature, a) in hits for a in neighbors):
                retain.add(k)
        return retain

    def previous(self):
        """横辺の追加前に、同一の点・面および稜で予備平衡する。"""
        if self.tendon_start == len(self.ids):
            return self.limit
        from copy import copy

        out = copy(self)
        out.groups = self.groups[: self.initial_groups]
        out.lateral_start = out.vertex_start = out.ridge_start = self.tendon_start
        out.ids = self.ids[: self.tendon_start]
        out.coords = self.coords[: self.tendon_start]
        out.width_start = self.tendon_start
        return out

    def gaps(self, x):
        return np.concatenate([g.gaps(x) for g in self.groups])

    def eligible(self, x):
        valid = np.concatenate([g.eligible(x) for g in self.groups])
        if self.finite_ridges:
            for record in ridge_certificates(self, x, valid):
                valid[record["index"]] = False
        if self.screen_log is not None:
            return separated_contacts(self, x, valid, self.screen_log)
        return valid

    def gradients(self, x):
        return np.concatenate([g.gradients(x) for g in self.groups])

    def selected_gradients(self, x, rows):
        """全候補中の指定行だけを、元の勾配と同じ節点順で返す。"""
        out = np.empty((len(rows), self.ids.shape[1], 3))
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows >= len(self.ids)) or np.any(rows < 0):
            raise ValueError("反力の候補番号が不正です")
        start = 0
        for g in self.groups:
            stop = start + len(g.ids)
            selected = (rows >= start) & (rows < stop)
            if selected.any():
                local = rows[selected] - start
                if hasattr(g, "selected_gradients"):
                    out[selected] = g.selected_gradients(x, local)
                else:
                    out[selected] = g.gradients(x)[local]
            start = stop
        return out

    def hessian(self, x, i):
        if i < self.start:
            return self.limit.hessian(x, i)
        if i >= self.lateral_start:
            return self.lateral.hessian(x, i - self.lateral_start)
        if i >= self.vertex_start:
            return self.vertices.hessian(x, i - self.vertex_start)
        if i >= self.ridge_start:
            return self.ridge_wall.hessian(x, i - self.ridge_start)
        if i >= self.width_start:
            return self.crossings.hessian(x, i - self.width_start)
        if i >= self.tendon_start:
            return self.tendon_edges.hessian(x, i - self.tendon_start)
        if i >= self.rim_start:
            return self.station.hessian(x, i - self.rim_start)
        if i >= self.cross_start:
            return self.across.hessian(x, i - self.cross_start)
        return self.edges.hessian(x, i - self.start)

    def projection(self, x, i):
        if i < self.start:
            return self.limit.projection(x, i)
        if i >= self.lateral_start:
            return self.lateral.projection(x, i - self.lateral_start)
        if i >= self.vertex_start:
            return self.vertices.projection(x, i - self.vertex_start)
        if i >= self.ridge_start:
            return self.ridge_wall.projection(x, i - self.ridge_start)
        if i >= self.width_start:
            return self.crossings.projection(x, i - self.width_start)
        if i >= self.tendon_start:
            return self.tendon_edges.projection(x, i - self.tendon_start)
        if i >= self.rim_start:
            return self.station.projection(x, i - self.rim_start)
        if i >= self.cross_start:
            return self.across.projection(x, i - self.cross_start)
        return self.edges.projection(x, i - self.start)


def bonded_side(grid, mount, columns):
    """同じ支持層の自由壁から見て、付着開始線の遠位側を調べる格子。

    長手と幅を同時に逆順にして、下面の外向き法線を保つ。右端に置く
    接着済みの節点は元の共有辺を識別するためのもので、重複自由度はない。
    """
    rim = grid.shape[2] - mount.shape[2]
    if (
        type(columns) is not int
        or not 1 <= columns < mount.shape[2]
        or rim < 1
        or not np.array_equal(grid[0, :, rim:], mount[-1])
    ):
        raise ValueError("接着面側の列数または共有辺の番号が不正です")
    return np.concatenate((grid[:, ::-1, rim + columns : rim : -1], grid[:, ::-1, rim:]), axis=2), mount[:, ::-1]


class BothRims(RimEdges):
    """付着線の両側を同じ変位、同じ相補性問題で解く。"""

    def __init__(self, X, grid, mount, *, bonded_columns, tangent_screen=False, **options):
        other, reverse = bonded_side(grid, mount, bonded_columns)
        self.free = RimEdges(X, grid, mount, **options)
        # 共有辺 P–Q は元の探索に既に含められる。同じ辺の重複登録を避ける。
        # 節点から近位壁を探す追加条件は自由側。接着側では壁の向きが逆になる。
        self.bonded = RimEdges(
            X,
            other,
            reverse,
            **(options | dict(columns=bonded_columns, shared_edge=False, tendon_vertices=False, lateral_edges=False)),
        )
        if tangent_screen:
            if type(tangent_screen) is not bool or not (
                hasattr(self.bonded, "across") and hasattr(self.bonded, "tendon_edges")
            ):
                raise ValueError("付着側の双方向の横辺接触が必要です")
            self.bonded.across.screen = True
            self.bonded.tendon_edges.surface.screen = True
        self.groups = (self.free, self.bonded)
        self.offset = len(self.free.ids)
        self.width = mount.shape[1] - 1
        self.ids = np.vstack([g.ids for g in self.groups])
        self.coords = np.vstack([g.coords for g in self.groups])
        self.mode = "edges"

    def locate(self, k):
        if not 0 <= k < len(self.ids):
            raise IndexError(k)
        return (self.free, k) if k < self.offset else (self.bonded, k - self.offset)

    def hessian(self, x, i):
        group, j = self.locate(i)
        return group.hessian(x, j)

    def projection(self, x, i):
        group, j = self.locate(i)
        return group.projection(x, j)

    def previous(self):
        return self.free

    def crossing_switch(self, x, mu):
        a = self.free.crossing_switch(x, mu[: self.offset])
        b = self.bonded.crossing_switch(x, mu[self.offset :])
        return [*a, *(self.offset + j for j in b)]

    def ridge_switch(self, x, mu):
        a = self.free.ridge_switch(x, mu[: self.offset])
        b = self.bonded.ridge_switch(x, mu[self.offset :])
        return [*a, *(self.offset + j for j in b)]

    def station_loads(self, x, mu, *, predict=False):
        a = self.free.station_loads(x, mu[: self.offset], predict=predict)
        b = self.bonded.station_loads(x, mu[self.offset :], predict=predict)
        return [
            *a,
            *(r | dict(edge=self.offset + r["edge"], samples=[self.offset + j for j in r["samples"]]) for r in b),
        ]


def wall_indices(before, after):
    """自由側、付着側の順を維持し、それぞれの末尾に稜の候補を足したときの旧番号。"""
    if not isinstance(before, BothRims) or not isinstance(after, BothRims):
        raise ValueError("付着線の両側の対応が必要です")
    for a, b in zip(before.groups, after.groups, strict=True):
        if (
            a.ridge_start != b.ridge_start
            or len(a.ids) > len(b.ids)
            or len(a.ids) not in (a.ridge_start, b.vertex_start, b.lateral_start, len(b.ids))
        ):
            raise ValueError("同じ壁の候補に稜だけを追加してください")
    ids = np.r_[0 : before.offset, after.offset : after.offset + len(before.bonded.ids)]
    if not np.array_equal(before.ids, after.ids[ids]) or not np.array_equal(before.coords, after.coords[ids]):
        raise ValueError("候補の節点または種類が一致しません")
    return ids


def wall_contacts(
    X,
    grid,
    mount,
    *,
    bonded_columns=0,
    tangent_screen=False,
    finite_ridges=False,
    finite_edges=False,
    shared_normals=False,
    transverse_support=False,
    bonded_fan=False,
    **options,
):
    if type(bonded_fan) is not bool or bonded_fan and not (bonded_columns and options.get("fan_ridges")):
        raise ValueError("内側の厚さ辺には接着側と三角面の稜の探索が必要です")
    if type(transverse_support) is not bool or (transverse_support and not finite_ridges):
        raise ValueError("双一次面の接線方向の検査には有限面の検査が必要です")
    if type(shared_normals) is not bool or (shared_normals and not (finite_edges and options.get("tendon_edges"))):
        raise ValueError("共有横辺の両側には腱辺と有限面の検査が必要です")
    if type(finite_edges) is not bool or (finite_edges and not finite_ridges):
        raise ValueError("横辺の向きを調べるには有限な稜の検査が必要です")
    if type(finite_ridges) is not bool or (finite_ridges and not bonded_columns):
        raise ValueError("有限な稜の検査には両側の探索が必要です")
    if type(tangent_screen) is not bool or (tangent_screen and not bonded_columns):
        raise ValueError("横辺の投影検査には付着側の探索が必要です")
    if type(bonded_columns) is not int:
        raise ValueError("接着面の探索列数が不正です")
    if bonded_columns:
        h = BothRims(X, grid, mount, bonded_columns=bonded_columns, tangent_screen=tangent_screen, **options)
        h.finite_ridges = finite_ridges
        h.finite_edges = finite_edges
        h.transverse_support = transverse_support
        if bonded_fan:
            h.bonded_fan = True
            h.bonded.edges.bonded_fan(mount[:, ::-1])
        if shared_normals:
            h.shared_normals = lateral_neighbors(grid[0])
        return h
    return RimEdges(X, grid, mount, **options)
