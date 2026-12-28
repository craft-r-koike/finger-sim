"""A3 と FDP の両側を同時に解き、FDS 両枝の変位履歴で駆動する局所立体。

A3 の付着端、FDP の遠位端、FDS の両接触面は同じ全体解の運動を与える。
FDP の近位端には変位または軸荷重を与え、A3 から FDP に返る力の影響を調べる。
all では FDS 両枝も遠位端の運動と近位端の荷重だけを与え、中節骨との接触も解く。
"""

from __future__ import annotations

import argparse
import csv
import runpy
import time
from pathlib import Path

import numpy as np
from scipy.sparse import bsr_matrix, diags

from fingersim.fem import jobs, worker
from fingersim.fem.pip import constitutive, edge_spacing, normal, volume
from fingersim.fem.pip.subspace import SectionTies, WidthTies
from fingersim.fem.pip.surfaces import penetration, swept
from fingersim.fem.solid import end_weights

pulley = runpy.run_path(str(Path(__file__).with_name("check-pip-pulley.py")))
strip = pulley["strip"]
quads = pulley["quads"]
refine = strip["refine"]
primary = ("a3", "fds_radial", "fds_ulnar")
contact_keys = ("fdp_a3", "fds_radial_fdp", "fds_ulnar_fdp")
one = (1, 1, 1)
SECTIONS = ("none", "fdp", "a3", "both", "fdp-length", "a3-length", "both-length")


def material_axis(reference, factors, axis):
    """各子要素の線維方向はその親のもの。細分で材料軸を回転しない。"""
    edges = np.diff(reference, axis=axis)
    a = edges[:-1, : reference.shape[1] - 1, : reference.shape[2] - 1]
    for i, n in enumerate(factors):
        a = np.repeat(a, n, axis=i)
    v = a.reshape(-1, 3)
    return np.ascontiguousarray(v / np.linalg.norm(v, axis=1, keepdims=True))


def inherit_surface(parent, grid_shape, factors):
    """一つの親面で同じ法線剛性を使う。厚み方向の細分では倍率を変えない。"""
    n, m = np.subtract(grid_shape, 1)
    a = np.asarray(parent, float).reshape(n, m)
    return a.repeat(factors[1], 0).repeat(factors[2], 1).ravel()


def inherited_stiffness(src, factors, scale, *, upper, automatic):
    """FDS では親の HEX8 の面積と体積を組にして計算し、その後で面を分割する。"""
    if src.ndim != 4 or src.shape[0] != 2 or src.shape[-1] != 3 or not 0 < scale < np.inf:
        raise ValueError("接触元の浅指屈筋腱の格子が不正です")
    q = quads(np.arange(src[0].size // 3).reshape(src.shape[1:3]))
    if automatic:
        xyz = np.concatenate([p.reshape(-1, 3)[q] for p in src], axis=1)
        vol = constitutive.gradients(xyz)[1].sum(1)
        face = xyz[:, 4:] if upper else xyz[:, :4][:, ::-1]
        kn = pulley["quad"]["stiffness"](face, 4, 6 * scale, vol, True)
    else:
        kn = np.full(len(q), scale)
    return inherit_surface(kn, src.shape[1:3], factors)


def rigid_contact(lib, a, b, x, index, order, radius, kn, tangent=None):
    """FDS が中節骨から受ける摩擦なしの法線力と、骨に作用する反力。"""
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or b.ndim != 2
        or b.shape[1] != 3
        or min(a.min(), b.min()) < 0
        or max(a.max(), b.max()) >= len(x)
        or order not in (2, 4, 8)
        or not 0 < radius < np.inf
        or index.size != 16 * len(a)
        or kn.shape != (len(a),)
        or not (kn.min() > 0 and np.isfinite(kn).all())
        or x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x).all()
    ):
        raise ValueError("骨面との接触条件が不正です")
    if tangent is not None and (
        tangent.shape[1:] != (3, 3)
        or index.max() >= len(tangent)
        or not tangent.flags.c_contiguous
        or tangent.dtype != float
        or not tangent.flags.writeable
    ):
        raise ValueError("接触接線のブロックが不正です")
    f = np.zeros_like(x)
    t = np.zeros((len(a), 5))
    lib.patch_rigid(
        len(a),
        a,
        x,
        index,
        len(b),
        x[b],
        order,
        radius,
        kn,
        f,
        tangent.ctypes.data if tangent is not None else None,
        t,
        b,
    )
    return f, np.pad(t, ((0, 0), (0, 2)))


def as_blocks(keys, values, n):
    """接触候補の更新で変化するブロックを動的に追加する。"""
    if not len(keys):
        return bsr_matrix((3 * n, 3 * n), blocksize=(3, 3))
    if keys.min() < 0 or keys.max() >= n or not np.isfinite(values).all():
        raise FloatingPointError("接触接線の成分または自由度の番号が異常です")
    row, col = keys.T
    order = np.lexsort((col, row))
    ptr = np.cumsum(np.r_[0, np.bincount(row, minlength=n)]).astype(np.int32)
    return bsr_matrix((values[order], col[order], ptr), shape=(3 * n, 3 * n))


def surface_term(
    a, b, x, prev, order, radius, stiffness, mu, reg, ids, *, tangent=True, capacity=None, slip=None, secondary=None
):
    """同じ積分点で両側の内力・反力・非対称接線を作る。面積と荷重は主面に記録。"""
    if not 0 < reg < np.inf or order not in (2, 4, 8) or not 0 < radius < np.inf or not 0 <= mu < np.inf:
        raise ValueError("接触材料または積分条件の不正")
    if (
        x.shape != prev.shape
        or x.shape != (len(ids), 3)
        or stiffness.shape != (len(a),)
        or not (
            np.isfinite(stiffness).all() and stiffness.min() > 0 and np.isfinite(x).all() and np.isfinite(prev).all()
        )
    ):
        raise ValueError("接触面の変位・剛性に不正な値があります")
    if any(q.ndim != 2 or q.shape[1] != 4 or not len(q) or q.min() < 0 or q.max() >= len(ids) for q in (a, b)):
        raise ValueError("接触面を節点に対応できません")
    size = max(1, capacity if capacity is not None else len(a) * 16) if tangent else 0
    if secondary is not None:
        if (
            len(secondary) != 2
            or secondary[0].shape != (len(b), 7)
            or secondary[1].shape != (len(b), 2)
            or any(z.dtype != np.float64 for z in secondary)
            or np.ptp(stiffness)
        ):
            raise ValueError("両側とも同じ面剛性と相手面ごとの出力領域が必要です")
        reverse_kn = np.full(len(b), stiffness[0])
    for _ in range(2):
        force = np.zeros_like(x)
        table = np.zeros((len(a), 7))
        paths = np.zeros((len(a), 2))
        blocks = np.empty((size, 3, 3))
        keys = np.empty((size, 2), np.int32)
        other = () if secondary is None else (reverse_kn, np.zeros((len(b), 7)), np.zeros((len(b), 2)))
        count = pulley["kernel"](coupled=True, paired=secondary is not None)(
            len(a),
            a,
            len(b),
            b,
            x,
            prev,
            order,
            radius,
            stiffness,
            mu,
            reg,
            ids,
            force,
            table,
            size,
            keys,
            blocks.ctypes.data if tangent else None,
            paths,
            *other,
        )
        if count <= size:
            if count < 0 or not np.isfinite(force).all() or not np.isfinite(table).all():
                raise FloatingPointError("力または面積が異常です")
            if secondary is not None:
                _, tab, rev = other
                summed = [0, 1, 3, 4, 5, 6]
                if not (
                    np.isfinite(tab).all()
                    and np.isfinite(rev).all()
                    and np.allclose(table[:, summed].sum(0), tab[:, summed].sum(0), atol=1e-12, rtol=1e-11)
                    and tab[:, 2].max() == table[:, 2].max()
                    and np.allclose(paths.sum(0), rev.sum(0) * [1, -1], atol=1e-12, rtol=1e-11)
                    and (abs(rev[:, 1]) <= rev[:, 0] + 1e-12).all()
                ):
                    raise FloatingPointError("両面の面積・法線荷重・最大貫入・摩擦・滑走に不一致があります")
                secondary[0][:] = tab
                secondary[1][:] = rev
            if slip is not None:
                if (
                    slip.shape != paths.shape
                    or not np.isfinite(paths).all()
                    or (abs(paths[:, 1]) > paths[:, 0] + 1e-12).any()
                ):
                    raise FloatingPointError("滑走増分の長さまたは向きが不正です")
                slip[:] = paths
            return force, table, as_blocks(keys[:count], blocks[:count], int(ids.max()) + 1) if tangent else None
        size = count
    raise RuntimeError("同じ配置で接線の成分数が変化しました")


class DrivenState(strip["State"]):
    """近位端の x は荷重、y,z は変位。未知成分の残差だけを反復で使う。"""

    ties = None

    def increment(self, solution):
        return super().increment(solution if self.ties is None else self.ties.P @ solution)

    @property
    def residual(self):
        raw = self.uncondensed
        return raw if self.ties is None else self.ties.P.T @ raw

    @property
    def uncondensed(self):
        f = (self.internal + self.contact)[self.free]
        if self.pull is not None:
            n = len(self.pull)
            f[-n:, 0] -= self.pull
            f[-n:, 1:] = 0.0
        return f.ravel()


def driven_tangent(K, n):
    """P K P + I−P。既知の y,z 成分の増分はゼロに拘束する。"""
    if not 1 <= n <= K.shape[0] // 3 or K.shape[1] != K.shape[0]:
        raise ValueError("荷重端の自由度が不正です")
    mask = np.ones(K.shape[0])
    mask.reshape(-1, 3)[-n:, 1:] = 0.0
    P = diags(mask, format="csr")
    return P @ K.tocsr() @ P + diags(1.0 - mask, format="csr")


class Coupled(strip["Patch"]):
    """同一配置の両側を未知とする。上面までの自由度を固定する対照にも対応。"""

    nested = True
    ordering = "MMD_AT_PLUS_A"

    def __init__(
        self,
        d,
        eps,
        af=one,
        ff=one,
        *,
        sf=one,
        anchor="ends",
        order=None,
        fdp_axis="parent",
        layer_axis="parent",
        release=None,
        fds_spacing="uniform",
        curved="none",
        tie_sections="none",
    ):
        self.d = d
        c = d.case
        if anchor not in ("ends", "upper", "surface", "traction", "all"):
            raise ValueError("FDP の支持条件が不正です")
        if (
            not c.dynamic
            or c.reverse
            or c.paired_contact
            and not (anchor == "all" and c.nominal_penalty and c.contact_tangent == "full" and c.position_correction)
            or not c.section_order
            or not c.layers
            or not c.volar
            or c.sheath_scale != 1
        ):
            raise ValueError("掌側の立体の区間積分と、両面の場合は4組織全ての連成が必要です")
        if anchor == "surface" and ff != one:
            raise ValueError("全拘束した FDP の細分には対応しません")
        self.whole = anchor == "all"
        if sf != one and not self.whole:
            raise ValueError("FDS の自由度の細分には all が必要です")
        if fdp_axis not in ("parent", "grid") or (fdp_axis == "grid" and ff[1] == 1 and ff[0] == 1):
            raise ValueError("FDP 線維方向の再設定は幅または厚さを細分した対照に限ります")
        if (
            fds_spacing not in ("uniform", "edge3", "dyadic", "registered")
            or fds_spacing != "uniform"
            and (not self.whole or sf[0] != 1 or sf[2] != 1 or sf[1] not in (2, 4, 8, 16) or af != one or ff != one)
        ):
            raise ValueError("外縁細分では FDS の幅だけを 2 倍以上にしてください")
        if (
            layer_axis not in ("parent", "grid")
            or layer_axis == "grid"
            and not (
                c.paired_contact
                and fdp_axis == "parent"
                and max(a[0] for a in (af, ff, sf)) > 1
                and all(a[1:] == (1, 1) for a in (af, ff, sf))
            )
        ):
            raise ValueError("厚み方向に沿う材料軸の再設定には、厚みだけを細分した両面の試験が必要です")
        self.curved = curved
        self.tie_sections = tie_sections
        self.section_ops = {}
        self.section_axis = 1
        if curved != "none" or tie_sections != "none":
            if curved not in SECTIONS or tie_sections not in SECTIONS:
                raise ValueError("断面を補間する方向と組織が不正です")
            axes = {2 if v.endswith("-length") else 1 for v in (curved, tie_sections) if v != "none"}
            if len(axes) != 1:
                raise ValueError("断面の形状と運動は同じ方向で補間してください")
            self.section_axis = axes.pop()
            if (
                not self.whole
                or not c.paired_contact
                or sf != one
                or fdp_axis != "parent"
                or layer_axis != "parent"
                or release is not None
                or fds_spacing != "uniform"
                or any(r[0] != 1 or r[3 - self.section_axis] != 1 for r in (ff, af))
            ):
                raise ValueError("断面形状の試験は親の材料軸を保つ両面連成で一方向だけ細分してください")
            for name, factors in (("fdp", ff), ("a3", af)):
                if curved.removesuffix("-length") in (name, "both"):
                    ref = d.sheets[name].reference
                    n = factors[self.section_axis]
                    # 最外面の長手座標は全断面に共通。幅方向は FDP では生成時の
                    # 断面角、A3 では非等間隔の周方向座標を使う。
                    if self.section_axis == 2:
                        knots = ref[-1, 0, :, 0]
                        if not np.allclose(ref[-1, :, :, 0], knots, atol=1e-10, rtol=0):
                            raise ValueError("長手座標が断面ごとに異なります")
                    else:
                        knots = np.arange(ref.shape[1]) if name == "fdp" else ref[-1, :, 0, 1]
                    self.section_ops[name] = edge_spacing.section_operator(knots, n)
        self.layer_axis = layer_axis
        self.fds_spacing = fds_spacing
        self.fdp_axis = fdp_axis
        self.anchor = anchor
        self.order = order or c.section_order
        self.factors = dict(a3=af, fdp=ff)
        if self.whole:
            self.factors.update({name: sf for name in primary[1:]})
        self.backend = strip["backend"]()
        self.grid = {}
        self.slots = {}
        X = []
        start = 0
        for name in ("a3", "fdp", *primary[1:]):
            sheet = d.sheets[name]
            if self.registered(name):
                y = edge_spacing.registered(sheet.reference, sf[1], name)
            else:
                y = self.mesh(name, sheet.reference) if name in self.factors else sheet.reference[0]
            X.append(y.reshape(-1, 3))
            stop = start + len(X[-1])
            self.slots[name] = slice(start, stop)
            self.grid[name] = np.arange(start, stop, dtype=np.int32).reshape(y.shape[:-1])
            start = stop
        if self.whole:
            if len(d.bone_ids) != 1:
                raise ValueError("中節骨のみが剛体である条件を指定してください")
            name, ids = next(iter(d.bone_ids.items()))
            self.bone = np.arange(start, start + len(ids), dtype=np.int32)
            self.bone_source = ids - 1
            X.append(d.pieces[name][0])
        self.X = np.vstack(X)
        g = self.grid
        free = g["a3"][:, 1:-1, :].ravel()
        if anchor != "surface":
            free = np.r_[free, g["fdp"][: (-1 if anchor == "upper" else None), :, 1:-1].ravel()]
        self.loaded = g["fdp"][:, :, 0].ravel()
        self.pull = None
        if self.whole:
            free = np.concatenate([free, *(g[k][:, :, 1:-1].ravel() for k in primary[1:])])
        self.traction = anchor in ("traction", "all")
        if self.traction:
            if c.traction != "parametric" or c.layer_spacing != "uniform" or self.whole and c.fds_edges != "base":
                raise ValueError("荷重境界にはパラメータ一定、等間隔の親が必要です")
            weights, loaded = [], []
            for name in list(self.factors)[1:]:
                sheet = d.sheets[name]
                share = 1 if name == "fdp" else c.fds_load / c.load
                source = [w for ids, bottom, w in d.grips if not bottom and np.array_equal(ids, sheet.nodes[:, :, 0])]
                if len(source) != 1 or not np.array_equal(
                    source[0], end_weights(c.layers, sheet.nodes.shape[1] - 1) * share
                ):
                    raise ValueError(f"{name} の端面荷重の分配が不一致です")
                if self.graded(name) or self.outer(name) is not None:
                    w = edge_spacing.weights(c.layers, sheet.nodes.shape[1] - 1, sf[1], self.outer(name))
                else:
                    w = end_weights(g[name].shape[0] - 1, g[name].shape[1] - 1)
                weights.append(w.ravel() * share)
                loaded.append(g[name][:, :, 0].ravel())
            self.weights = np.concatenate(weights)
            self.loaded = np.concatenate(loaded)
            free = np.r_[free, self.loaded]
        self.movable = free
        self.free_id = np.full(len(self.X), -1, dtype=np.int32)
        self.free_id[free] = np.arange(len(free))
        self.ties = None
        if release is not None:
            if not self.whole or c.layers != 2 or ff != (1, 2, 1) or af != one or sf != one or fdp_axis != "parent":
                raise ValueError("解放対照は2層・全連成、FDP の幅だけ2倍、線維方向は親に固定します")
            # 遠位の変位境界を除く。近位では各中点もその両隣も x だけを動かせる。
            self.ties = WidthTies(self.free_id[g["fdp"][:, :, :-1]], len(free), release)
        if tie_sections != "none":
            sections = []
            for name, factors in (("fdp", ff), ("a3", af)):
                if tie_sections.removesuffix("-length") not in (name, "both"):
                    continue
                n = factors[self.section_axis]
                if n <= 1:
                    raise ValueError("拘束する断面の追加点がありません")
                if self.section_axis == 2:
                    # A3 の規定された幅端では追加点も同じ規定運動。FDP は近位端を
                    # 荷重境界、遠位端を変位境界とし、間の追加点を両端とも結ぶ。
                    ids = (g[name][:, 1:-1, :] if name == "a3" else g[name]).swapaxes(1, 2)
                else:
                    ids = g[name] if name == "a3" else g[name][:, :, :-1]
                op = self.section_ops.get(name)
                if op is None:
                    basis = np.eye(d.sheets[name].reference.shape[self.section_axis])
                    j, r = np.divmod(np.arange(ids.shape[1] - 1), n)
                    t = r[:, None] / n
                    op = np.vstack(((1 - t) * basis[j] + t * basis[j + 1], basis[-1]))
                sections.append((ids, n, op))
            self.ties = SectionTies(sections, free, len(self.X), driven=self.loaded if self.section_axis == 2 else None)
        self.fixed = np.flatnonzero(self.free_id < 0)
        self.boundary = self.free_id < 0
        if self.traction:
            self.boundary[self.loaded] = True
        self.bodies = {}
        cells = []
        self.domains = {}
        self.surfaces = {}
        self.groups = {}
        self.limit = {}
        for name in self.factors:
            axis, E, ksi = (1, 12.0, 160.0) if name == "a3" else (2, 6.0, 144.0)
            sheet = d.sheets[name]
            if constitutive.domain_material(d, name) != (0, 3 if axis == 1 else 1, (E, 0.3, ksi)):
                raise ValueError("材料軸の不一致")
            conn = strip["connectivity"](g[name])[0]
            cells.append(conn)
            self.domains[name] = slice(sum(map(len, cells[:-1])), sum(map(len, cells)))
            grad, dv = map(np.ascontiguousarray, constitutive.gradients(self.X[conn]))
            # 主試験では親の材料軸を保持。FEBio で子要素ごとに軸を設定する対照では
            # 同じ節点と係数で、長手の第1辺に合わせて FDP の線維だけを再設定する。
            fiber = (
                material_axis(self.X[g[name]], one, axis)
                if layer_axis == "grid" or (name == "fdp" and fdp_axis == "grid") or self.registered(name)
                else material_axis(sheet.reference, self.repeats(name), axis)
            )
            self.bodies[name] = (conn, grad, dv, fiber, E / 2.6, E * 0.3 / (1.3 * 0.4), ksi)
        self.cells = np.vstack(cells)
        self.base = volume.determinants(self.X[self.cells])[0]
        self.bone_faces = np.empty((0, 4), dtype=np.int32)
        if self.whole:
            # 付着端の最後の親区画は元のモデルと同じく接触から外す。
            self.bone_faces = np.vstack([quads(g[k][-1, :, : -sf[2]]) for k in primary[1:]])
        self.index, self.bone_entries, self.col, self.row = strip["sparsity"](
            self.cells, self.bone_faces, self.free_id, free
        )
        dv = np.vstack([v[2] for v in self.bodies.values()])
        self.M, local = pulley["mass"](self.cells, dv, len(self.X))
        mask = self.index >= 0
        self.mass_entries = np.bincount(self.index[mask], weights=local.ravel()[mask], minlength=len(self.col))
        params = {q[1]: (q[-2], q[-1]) for q in normal.contact_groups(d, None)}
        for key, name in zip(contact_keys, primary, strict=True):
            j = list(d.contacts).index(key)
            spec = d.contact[j]
            self.groups[key] = 2 * j + 1
            other = name == "a3"
            sheet = d.sheets[name]
            if not np.array_equal(d.contacts[key][0][0], sheet.surface(not other)) or not np.array_equal(
                d.contacts[key][1][0], d.sheets["fdp"].surface(other)
            ):
                raise ValueError("接触面の表裏が異なります")
            b = quads(g["fdp"][0 if other else -1], other)
            if other:
                a = quads(g["a3"][-1])
                kn = np.repeat(
                    np.repeat(eps.reshape(np.subtract(sheet.nodes.shape[1:], 1)), af[1], 0), af[2], 1
                ).ravel()
            else:
                a = quads(g[name][0] if self.whole else g[name], True)
                scale = float(spec.findtext("penalty"))
                kn = inherited_stiffness(
                    self.X[g[name]][:2] if self.registered(name) else sheet.reference[:2],
                    one if self.registered(name) else self.repeats(name),
                    scale,
                    upper=False,
                    automatic=spec.findtext("auto_penalty") != "0",
                )
            if kn.shape != (len(a),):
                raise ValueError("主面に対応する法線係数の数が異なります")
            if c.paired_contact and (
                spec.findtext("two_pass") != "1"
                or spec.findtext("auto_penalty") != "0"
                or spec.findtext("fs_variation") != "3"
                or not np.all(kn == float(spec.findtext("penalty")))
            ):
                raise ValueError("両側の積分重み・法線係数・接線の設定に不一致があります")
            if (
                c.mu != float(spec.findtext("fric_coeff"))
                or c.contact_points != 4
                or not (c.tensor_penalty or c.paired_contact)
            ):
                raise ValueError("摩擦または法線係数の不一致")
            radius, self.limit[key] = params[key]
            self.surfaces[key] = (a, b, radius, np.ascontiguousarray(kn, dtype=float))

        if self.whole:
            key = "fds_p2"
            j = list(d.contacts).index(key)
            spec = d.contact[j]
            self.groups[key] = 2 * j + 1
            (aa, flip), (bb, reverse) = d.contacts[key]
            if flip or reverse or float(spec.findtext("fric_coeff")) != 0 or bb.shape[-1] != 3:
                raise ValueError("中節骨との摩擦・面の種類が異なります")
            if not np.array_equal(
                aa.reshape(-1, 4), np.vstack([d.sheets[k].surface()[:, :-1].reshape(-1, 4) for k in primary[1:]])
            ):
                raise ValueError("FDS の接触面の順が不一致です")
            b = np.ascontiguousarray(self.bone[np.searchsorted(self.bone_source, bb.reshape(-1, 3) - 1)], np.int32)
            if not np.array_equal(self.bone_source[b - self.bone[0]], bb.reshape(-1, 3) - 1):
                raise ValueError("中節骨の接触面の番号が不一致です")
            values = []
            scale = float(spec.findtext("penalty"))
            for k in primary[1:]:
                sh = d.sheets[k]
                src = (self.X[g[k]] if self.registered(k) else sh.reference)[-2:, :, :-1]
                values.append(
                    inherited_stiffness(
                        src,
                        one if self.registered(k) else self.repeats(k),
                        scale,
                        upper=True,
                        automatic=spec.findtext("auto_penalty") != "0",
                    )
                )
            radius, self.limit[key] = params[key]
            self.surfaces[key] = (self.bone_faces, b, radius, np.concatenate(values))

    def registered(self, name):
        return self.fds_spacing == "registered" and name in primary[1:]

    def anchor_at(self, reference, index):
        """付着端の時刻補間。規定の節点ごとの変位を丸めてから補間する。"""
        from fingersim.fem.pip.model import mounting_path

        if index is None or not 0 <= index < len(self.d.times):
            raise ValueError("登録済み FDS の境界時刻がありません")
        times, angles = self.d.case.mount_knots
        t = self.d.times[index]
        j = np.searchsorted(times, t)
        j = min(max(j, 1), len(times) - 1)
        w = (t - times[j - 1]) / (times[j] - times[j - 1])
        if not -1e-10 <= w <= 1 + 1e-10:
            raise ValueError("停止位置の補間範囲が不正です")

        def at(angle):
            return np.round(mounting_path(reference, angle, 1.0) - reference, 11)

        return reference + (1 - w) * at(angles[j - 1]) + w * at(angles[j])

    def outer(self, name):
        if self.fds_spacing in ("dyadic", "registered"):
            return {"fds_radial": -1, "fds_ulnar": 0}.get(name)
        return None

    def repeats(self, name):
        factors = self.factors.get(name, one)
        outer = self.outer(name)
        if outer is None:
            return factors
        rows = self.d.sheets[name].reference.shape[1] - 1
        return (1, edge_spacing.counts(rows, factors[1], outer), 1)

    def section_nodes(self, name):
        outer = self.outer(name)
        if outer is None:
            return slice(None)
        rows = self.d.sheets[name].reference.shape[1] - 1
        return edge_spacing.uniform_nodes(rows, self.factors[name][1], outer)

    def graded(self, name):
        return self.fds_spacing == "edge3" and name in primary[1:]

    def mesh(self, name, field):
        if name in self.section_ops:
            op = self.section_ops[name]
            if self.section_axis == 2:
                return np.ascontiguousarray(edge_spacing.curved_section(field.swapaxes(1, 2), op).swapaxes(1, 2))
            return edge_spacing.curved_section(field, op)
        outer = self.outer(name)
        if outer is not None:
            return edge_spacing.refine_outer(field, self.factors[name][1], outer)
        if self.graded(name):
            return edge_spacing.prolong(field, 1, self.factors[name][1])
        return refine(field, self.factors[name])

    def prescribed(self, trial, i):
        u = trial.fields["displacement", 0][i]
        low = trial.fields["fs position correction", 0][i] if self.d.case.position_correction else None
        return self.seed(u, i, correction=low)

    def seed(self, u, index=None, *, correction=None):
        if (correction is not None) != self.d.case.position_correction or (
            correction is not None and (correction.shape != u.shape or not np.isfinite(correction).all())
        ):
            raise ValueError("親の位置の丸め残差に欠落または不一致があります")
        x = np.empty_like(self.X)
        for name, ids in self.grid.items():
            sheet = self.d.sheets[name]
            if name in self.factors:
                positions = sheet.reference + u[sheet.nodes - 1]
                if correction is not None:
                    positions += correction[sheet.nodes - 1]
                x[ids] = self.mesh(name, positions)
                if self.registered(name):
                    attached = ids[:, :, -1]
                    x[attached] = self.anchor_at(self.X[attached], index)
            else:
                x[ids] = sheet.reference[0] + u[sheet.nodes[0] - 1]
        if self.whole:
            x[self.bone] = self.X[self.bone] + u[self.bone_source]
            if correction is not None:
                x[self.bone] += correction[self.bone_source]
        return x

    def drive(self, x, v, dt, index=None):
        if self.traction:
            if index is None or not 0 <= index < len(self.d.times):
                raise ValueError("FDP の境界荷重の時刻がありません")
            self.pull = -self.d.forces[index] * self.weights
        self.prev = np.ascontiguousarray(x)
        self.predict = pulley["predictor"](x, v, dt)
        self.step = dt

    def evaluate(self, x, multiplier=1.0, *, tangent=True):
        x = np.ascontiguousarray(x, dtype=float)
        if x.shape != self.X.shape or not np.isfinite(x).all() or not 0 < multiplier < np.inf:
            raise ValueError("局所座標または倍率の不正")
        entries = np.zeros((len(self.col), 3, 3)) if tangent else None
        solid = np.zeros_like(x)
        stats = np.zeros((len(self.cells), 3))
        ix = self.index.reshape(len(self.cells), 64)
        for name, (cells, grad, dv, axis, mu, lam, ksi) in self.bodies.items():
            sl = self.domains[name]
            err = self.backend.patch_solid(
                len(cells),
                cells,
                x,
                ix[sl],
                grad,
                dv,
                axis,
                mu,
                lam,
                ksi,
                solid,
                entries.ctypes.data if tangent else None,
                stats[sl],
            )
            if err:
                raise FloatingPointError("非正の体積比または過大な線維ひずみ")
        inertia = (self.M @ (x - self.predict)) * (2 / self.step**2)
        K = None
        if tangent:
            diag = np.arange(3)
            entries[:, diag, diag] += self.mass_entries[:, None] * (2 / self.step**2)
            size = 3 * len(self.movable)
            K = bsr_matrix((entries, self.col, self.row), shape=(size, size))
            # 以下の和で K が新しい行列に替わった後まで元の全ブロックを保持しない。
            del entries
        total = np.zeros_like(x)
        tables = {}
        forces = {}
        travel = {}
        secondary = {}
        c = self.d.case
        for key, (a, b, radius, kn) in self.surfaces.items():
            if key == "fds_p2":
                bone_tangent = np.zeros((len(self.col), 3, 3)) if tangent else None
                f, t = rigid_contact(
                    self.backend, a, b, x, self.bone_entries, self.order, radius, kn * multiplier, bone_tangent
                )
                tables[key], forces[key] = t, f
                total += f
                if tangent:
                    # bsr_matrix may no longer share storage after adding the sliding blocks.
                    K = K + bsr_matrix((bone_tangent, self.col, self.row), shape=K.shape)
                    del bone_tangent
                continue
            travel[key] = np.empty((len(a), 2))
            if c.paired_contact:
                secondary[key] = (np.empty((len(b), 7)), np.empty((len(b), 2)))
            f, t, k = surface_term(
                a,
                b,
                x,
                self.prev,
                self.order,
                radius,
                kn * multiplier,
                c.mu,
                c.regularization * self.step,
                self.free_id,
                tangent=tangent,
                slip=travel[key],
                secondary=secondary.get(key),
            )
            tables[key] = t
            forces[key] = f
            total += f
            if tangent:
                K = K + k
                del k
        if self.traction and self.pull is None:
            raise ValueError("近位端の荷重が指定されていません")
        if tangent and self.pull is not None:
            K = driven_tangent(K, len(self.loaded))
        if tangent and self.ties is not None:
            P = self.ties.P
            K = P.T @ (K @ P)
        state = DrivenState(x, solid + inertia, total, self.movable, stats, tables, K)
        state.ties = self.ties
        state.pull = self.pull
        state.inertia = inertia
        state.pairs = forces
        state.secondary = secondary
        state.travel = travel
        return state


def supported_forces(z, state):
    """規定点に伝わった補間力も含める。元の要素内力と接触力は書き換えない。"""
    result = state.internal + state.contact
    if isinstance(getattr(z, "ties", None), SectionTies):
        result -= z.ties.force(state.uncondensed)
    return result


def tied_positions(z, state):
    return state.x if isinstance(z.ties, SectionTies) else state.x[z.movable]


def state_summary(z, trial, i, seed, state, v, nit):
    from fingersim.fem.pip.mechanics import arc

    d = z.d
    x = state.x
    if not np.array_equal(x[z.fixed], seed[z.fixed]):
        raise ValueError("規定の端面または FDS の運動が変化しています")
    if state.pull is not None:
        if not np.array_equal(x[z.loaded, 1:], seed[z.loaded, 1:]) or not np.array_equal(
            state.pull, -d.forces[i] * z.weights
        ):
            raise ValueError("FDP の近位端拘束または作用荷重の誤り")
    det, vol = volume.determinants(x[z.cells])
    minimum = volume.bound(z.base, det)
    dv = np.vstack([a[2] for a in z.bodies.values()])
    if not np.allclose((vol / dv).min(1), state.volume[:, 0], rtol=1e-10, atol=1e-12):
        raise ValueError("積分点の体積比が不一致です")
    a3 = z.grid["a3"]
    mid = a3[len(a3) // 2]
    L = arc(np.stack([z.X[mid], x[mid]]))
    supports = supported_forces(z, state)
    if state.pull is not None:
        supports[z.loaded, 0] = state.pull
    reactions = supports[z.boundary]
    moment = np.cross(x[z.boundary], reactions).sum(0)
    action = state.contact + state.inertia
    row = dict(
        index=i,
        time_s=d.times[i],
        phase=pulley["classify"](d, i),
        angle_deg=d.angles[i],
        prescribed=i in d.base_indices,
        iterations=nit,
        solver_residual_N=state.error,
        min_lower_J=minimum.lower,
        max_shift_mm=abs(x - seed).max(),
        a3_strain=L[1] / L[0] - 1,
        a3_extension_mm=L[1] - L[0],
        elastic_N_mm=state.volume[:, 1].sum(),
        kinetic_N_mm=0.5 * np.sum(v * (z.M @ v)),
        loss_N_mm=sum(t[:, 6].sum() for t in state.pressure.values()),
        penalty_N_mm=sum(t[:, 3].sum() for t in state.pressure.values()),
        force_residual_N=np.linalg.norm(reactions.sum(0) - action.sum(0)),
        moment_residual_N_mm=np.linalg.norm(moment - np.cross(x, action).sum(0)),
        pair_residual_N=max(np.linalg.norm(u.sum(0)) for u in state.pairs.values()),
        pair_moment_N_mm=max(np.linalg.norm(np.cross(x, u).sum(0)) for u in state.pairs.values()),
    )
    if z.ties is not None:
        row.update(z.ties.checks(tied_positions(z, state), state.uncondensed, None, None))
    # 作用反作用を照合し、A3 だけと FDP だけの残差も相殺前に測る。
    for name in z.bodies:
        ids = z.grid[name]
        fixed = ids[z.boundary[ids]]
        net = supports[fixed].sum(0) - action[ids.ravel()].sum(0)
        mom = np.cross(x[fixed], supports[fixed]).sum(0) - np.cross(x[ids.ravel()], action[ids.ravel()]).sum(0)
        row[name + "_residual_N"] = np.linalg.norm(net)
        row[name + "_residual_N_mm"] = np.linalg.norm(mom)
        row[name + "_shift_mm"] = np.linalg.norm(x[ids] - seed[ids], axis=-1).max()
        row[name + "_energy_N_mm"] = state.volume[z.domains[name], 1].sum()
        for j, edge in enumerate(("start", "end")):
            end = (ids[:, -j, :] if name == "a3" else ids[:, :, -j]).ravel()
            reaction = supports[end]
            force = reaction.sum(0)
            moment = np.cross(x[end], reaction).sum(0)
            prefix = name + "_" + edge + "_"
            row.update({prefix + "F" + k + "_N": val for k, val in zip("xyz", force, strict=True)})
            row.update({prefix + "M" + k + "_N_mm": val for k, val in zip("xyz", moment, strict=True)})
    if z.whole:
        force = supports[z.bone]
        for kind, values in (("force_N", force), ("moment_N_mm", np.cross(x[z.bone], force))):
            row["p2_" + kind] = np.linalg.norm(values.sum(0))
        row["p2_balance_N_mm"] = np.linalg.norm(np.cross(x, state.pairs["fds_p2"]).sum(0))
    pairs = []
    for key, (a, b, radius, _) in z.surfaces.items():
        limit = z.limit[key]
        gp = normal.bound_gap(x[a], x[b], limit, radius)
        if key in state.secondary:
            other = normal.bound_gap(x[b], x[a], limit, radius)
            gp["upper_mm"] = max(gp["upper_mm"], other["upper_mm"])
            if other["state"] == "exceeded" or gp["state"] == "within":
                gp["state"] = other["state"]
        area, load, peak, potential, square, shear, loss = state.pressure[key].T
        A, F = (trial.fields["fs " + k, z.groups[key]][i, :, 0].astype(float) for k in ("contact area", "normal load"))
        calc = pulley["pressure"](area, load)
        original = pulley["pressure"](A, F)
        if len(A) == len(area):
            common, force = area, load
        else:
            k = {"fdp_a3": "a3", "fds_p2": "fds_radial"}.get(key, key.removesuffix("_fdp"))
            m, n = z.factors[k][1:]
            rows, cols = np.subtract(d.sheets[k].nodes.shape[1:], 1)
            shape = (rows * 2, cols - 1) if key == "fds_p2" else (rows, cols)

            if z.outer(k) is not None:
                m = z.repeats(k)[1]
                if key == "fds_p2":
                    m = np.r_[m, z.repeats("fds_ulnar")[1]]

            def grouped(u, shape=shape, m=m, n=n):
                if np.ndim(m):
                    x = u.reshape(m.sum(), shape[1], n).sum(axis=2)
                    return np.add.reduceat(x, np.r_[0, m.cumsum()[:-1]], axis=0).ravel()
                return u.reshape(shape[0], m, shape[1], n).sum(axis=(1, 3)).ravel()

            common, force = grouped(area), grouped(load)
        if not np.allclose([common.sum(), force.sum()], [area.sum(), load.sum()], rtol=1e-12, atol=1e-12):
            raise ValueError("荷重の分配が一致しません")
        q = pulley["pressure"](common, force)
        pairs.append(
            dict(
                index=i,
                phase=row["phase"],
                angle_deg=row["angle_deg"],
                contact=key,
                **calc,
                **{"whole_" + k: v for k, v in original.items()},
                **{"grouped_" + k: v for k, v in q.items()},
                normal_limit_mm=limit,
                normal_upper_mm=gp["upper_mm"],
                normal_status=gp["state"],
                max_gap_mm=peak.max(),
                max_area_change_mm2=abs(common - A).max(),
                max_load_change_N=abs(force - F).max(),
                loss_N_mm=loss.sum(),
                shear_N=shear.sum(),
                effective_mm2=load.sum() ** 2 / square.sum() if load.sum() else 0,
            )
        )
    return row, pairs


def work_record(z, old, state):
    if old is None:
        return dict(
            support_step_N_mm=0.0,
            contact_step_N_mm=0.0,
            inertia_step_N_mm=0.0,
            fds_drive_step_N_mm=0.0,
            **({"bone_step_N_mm": 0.0} if z.whole else {}),
            a3_step_N_mm=0.0,
            fdp_anchor_step_N_mm=0.0,
        )
    extra = {}
    if z.ties is not None:
        extra = z.ties.checks(tied_positions(z, state), state.uncondensed, tied_positions(z, old), old.uncondensed)
    ws, wc, wi = pulley["reaction_work"](state, old, z.fixed)
    shift = state.x - old.x
    mean = 0.5 * (state.internal + state.contact + old.internal + old.contact)
    if isinstance(z.ties, SectionTies):
        tie_force = 0.5 * (z.ties.force(state.uncondensed) + z.ties.force(old.uncondensed))
        mean -= tie_force
        ws -= np.sum(tie_force[z.fixed] * shift[z.fixed])

    if state.pull is not None:
        mean[z.loaded, 0] = 0.5 * (state.pull + old.pull)
        ws += np.sum(mean[z.loaded] * shift[z.loaded])

    def term(name):
        ids = z.grid[name].ravel()
        ids = ids[z.boundary[ids]]
        return np.sum(mean[ids] * shift[ids])

    return dict(
        **extra,
        support_step_N_mm=ws,
        contact_step_N_mm=wc,
        inertia_step_N_mm=wi,
        fds_drive_step_N_mm=term(primary[1]) + term(primary[2]),
        **({"bone_step_N_mm": np.sum(mean[z.bone] * shift[z.bone])} if z.whole else {}),
        a3_step_N_mm=term("a3"),
        fdp_anchor_step_N_mm=term("fdp"),
    )


def check(cycle, trial, z, rows, pairs, xyz, *, verify_fds=False):
    """検査値を控除しない。FDS 側の仕事は支持反力に含む。"""
    failures = []
    w = None
    if cycle:
        # 連成した二つの物体の接触は内力。FDS の外部仕事は既に支持側に含む。
        for r in rows:
            if (
                abs(
                    r["support_step_N_mm"]
                    - r["fds_drive_step_N_mm"]
                    - r["a3_step_N_mm"]
                    - r["fdp_anchor_step_N_mm"]
                    - r.get("bone_step_N_mm", 0)
                )
                > 1e-10
            ):
                raise ValueError("境界仕事の分解に誤りがあります")
        w = pulley["work"](rows, external_drive=False)
        if not w["ok"]:
            failures.append("work")
    d = trial.deck
    # FDS は親の全厚、A3 と FDP は局所立体の全厚を使用。
    bodies = {k: xyz[:, z.slots[k]].reshape(len(rows), *z.grid[k].shape, 3) for k in z.bodies}
    from types import SimpleNamespace

    idx = np.array([r["index"] for r in rows])
    loc = SimpleNamespace(
        case=d.case, sheets=d.sheets, deformable=d.deformable, times=d.times[idx], angles=d.angles[idx]
    )
    for k in primary[1:]:
        if k in z.bodies:
            continue
        s = d.sheets[k]
        bodies[k] = s.reference + trial.fields["displacement", 0][np.ix_(idx, (s.nodes - 1).ravel())].reshape(
            len(rows), *s.reference.shape
        )
        if not np.array_equal(bodies[k][:, 0], xyz[:, z.grid[k]]):
            raise ValueError("FDS の境界面が全体解と異なります")
    if type(verify_fds) is not bool:
        raise ValueError("FDS の外表面の検査指定が不正です")
    winding = {name: [] for name in primary[1:]} if verify_fds else None
    outer = penetration(loc, bodies, winding=winding)[0]
    between = swept(loc, bodies, winding=winding) if cycle else None
    for test, passed in (
        ("J", min(r["min_lower_J"] for r in rows) > 0),
        ("surface", outer["ok"]),
        ("swept", not cycle or between["ok"]),
        ("equilibrium", max(r["solver_residual_N"] for r in rows) < 1e-9),
        ("reaction", max(r["pair_residual_N"] for r in rows) <= 1e-9),
        ("coincident", max(r.get("p2_balance_N_mm", 0) for r in rows) <= 1e-9),
        (
            "force",
            max(r[k] for r in rows for k in ["force_residual_N", *(name + "_residual_N" for name in z.bodies)])
            <= 0.01 * d.case.load,
        ),
        (
            "moment",
            max(r[k] for r in rows for k in ["moment_residual_N_mm", *(name + "_residual_N_mm" for name in z.bodies)])
            <= 0.04 * d.case.load,
        ),
        (
            "normal",
            all(
                r["normal_status"] == "within" and max(r["max_gap_mm"], r["normal_upper_mm"]) <= r["normal_limit_mm"]
                for r in pairs
            ),
        ),
    ):
        if not passed:
            failures.append(test)
    if z.ties is not None:
        for name, tol in (
            ("tie_gap_mm", 1e-11),
            ("tie_force_N", 1e-11),
            ("tie_moment_N_mm", 1e-10),
            ("full_balance_N", 1e-9),
        ):
            if not max(r[name] for r in rows) < tol:
                failures.append(name)
        if not sum(r["tie_work_N_mm"] for r in rows) < 1e-10:
            failures.append("tie_work")
    result = dict(checks_ok=not failures, violations=failures, work=w, surface=outer, swept=between, cycle=cycle)
    if verify_fds:
        result["winding"] = winding
    return result


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


CONTACT_PAIRS = (*contact_keys, "fds_p2")


def selected_stiffness(z, keys, cycle, scale):
    """1→2 倍の全組合せ。部分的な変更は専用の検査でのみ使う。"""
    if keys is None:
        return
    if (
        not isinstance(keys, (tuple, list))
        or not 0 < len(keys) < len(CONTACT_PAIRS)
        or any(key not in CONTACT_PAIRS for key in keys)
        or len(keys) != len(set(keys))
        or tuple(z.surfaces) != CONTACT_PAIRS
        or not z.d.case.paired_contact
        or not z.whole
        or not cycle
        or z.ties is not None
        or scale != 1.0
    ):
        raise ValueError("両側積分の連成で、全往復の接触対を一部だけ指定してください")
    for key in keys:
        a, b, radius, kn = z.surfaces[key]
        z.surfaces[key] = (a, b, radius, 2.0 * kn)


def carry_shift(z, current, previous, solution):
    """親との差だけを次の反復の初期値へ運ぶ。慣性・摩擦の履歴には確定解を使う。"""
    if (
        not z.whole
        or not z.traction
        or z.ties is not None
        and not isinstance(z.ties, SectionTies)
        or any(q.shape != z.X.shape or not np.isfinite(q).all() for q in (current, previous, solution))
        or not np.array_equal(previous[z.fixed], solution[z.fixed])
        or not np.array_equal(previous[z.loaded, 1:], solution[z.loaded, 1:])
    ):
        raise ValueError("4 組織の連成で同じ拘束に従う前の位置が必要です")
    guess = current.copy()
    increment = solution[z.movable] - previous[z.movable]
    if isinstance(z.ties, SectionTies):
        if any(np.linalg.norm(z.ties.C @ y, axis=1).max() >= 1e-11 for y in (current, previous, solution)):
            raise ValueError("断面の予測値が補間と不一致です")
        increment = (z.ties.P @ increment[z.ties.root].ravel()).reshape(-1, 3)
    guess[z.movable] += increment
    guess[z.loaded, 1:] = current[z.loaded, 1:]
    return guess


def predictor_start(start, z, cycle, count):
    if start is not None and (
        type(start) is not int
        or not 1 <= start < count
        or not cycle
        or not z.whole
        or not z.traction
        or z.ties is not None
        and not isinstance(z.ties, SectionTies)
    ):
        raise ValueError("前の位置で予測する場合は全往復の連成と有効な開始番号が必要です")


def run(args):
    trial, eps, _, _ = pulley["reference"](args.parent, coupled=True)
    d = trial.deck
    af = tuple(args.a3)
    ff = tuple(args.fdp)
    z = Coupled(
        d,
        eps,
        af,
        ff,
        sf=tuple(args.fds),
        anchor=args.anchor,
        order=args.order,
        fdp_axis=args.fdp_axis,
        layer_axis=args.layer_axis,
        fds_spacing=args.fds_spacing,
        release=args.release,
        curved=getattr(args, "curved", "none"),
        tie_sections=getattr(args, "tie_sections", "none"),
    )
    cycle = not args.poses
    start = getattr(args, "carry_shift", None)
    predictor_start(start, z, cycle, len(d.times))
    doubled = getattr(args, "double_contact", None)
    selected_stiffness(z, doubled, cycle, args.scale)
    steps = list(range(len(d.times))) if cycle else list(map(int, d.base_indices[strip["locate"](d.case, args.poses)]))
    if not steps or steps != sorted(set(steps)):
        raise ValueError("調べる姿勢は時刻順に一度ずつ指定してください")
    args.out.mkdir(parents=True, exist_ok=False)
    spec = dict(
        parent=d.case.key,
        xplt=trial.row["xplt_sha256"],
        input=trial.row["input_sha256"],
        anchor=z.anchor,
        **({"curved": z.curved} if z.curved != "none" else {}),
        **({"release": z.ties.release} if isinstance(z.ties, WidthTies) else {}),
        **(
            {"tie_sections": z.tie_sections, "independent_nodes": len(z.ties.root)}
            if isinstance(z.ties, SectionTies)
            else {}
        ),
        **({"fdp_axis": z.fdp_axis} if z.fdp_axis != "parent" else {}),
        **({"layer_axis": z.layer_axis} if z.layer_axis != "parent" else {}),
        af=af,
        ff=ff,
        **({"sf": tuple(args.fds)} if z.whole else {}),
        **({"fds_spacing": z.fds_spacing, "verify_fds": True} if z.fds_spacing != "uniform" else {}),
        order=z.order,
        steps=steps,
        scale=args.scale,
        **({"double_contact": [k for k in CONTACT_PAIRS if k in doubled]} if doubled else {}),
        **({"carry_shift": start} if start is not None else {}),
        cycle=cycle,
        free=len(z.movable),
        fixed=len(z.fixed),
    )
    jobs.save(args.out / "input.json", spec)
    positions = np.lib.format.open_memmap(
        args.out / "motion.npy", mode="w+", dtype=float, shape=(len(steps), *z.X.shape)
    )
    packs = {k: np.empty((len(steps), len(s[0]), 7)) for k, s in z.surfaces.items()}
    rows = []
    pairs = []
    x = z.X
    v = acc = np.zeros_like(x)
    previous = None
    prior_boundary = None
    for i in range(steps[-1] + 1):
        t = time.monotonic()
        dt = d.times[i] - d.times[i - 1] if i else d.times[1] - d.times[0]
        seed = z.prescribed(trial, i)
        y = seed
        if i in steps:
            z.drive(x, v, dt, i)
            if i:
                guess = seed if start is None or i < start else carry_shift(z, seed, prior_boundary, x)
                state, trace = z.solve(guess, args.scale)
            else:
                state = z.evaluate(seed, args.scale, tangent=False)
                trace = []
                if not np.array_equal(seed, z.X) or state.error > 1e-9:
                    raise ValueError("無荷重の初期姿勢が不正です")
            j = len(rows)
            positions[j] = state.x
            for k, pack in packs.items():
                pack[j] = state.pressure[k]
            vel, _ = pulley["update"](state.x, x, v, acc, dt)
            r, links = state_summary(z, trial, i, seed, state, vel, len(trace))
            if cycle:
                r.update(work_record(z, previous, state))
                state.tangent = None
                previous = state
                y = state.x
            rows.append(r)
            pairs += links
            print(
                i,
                len(trace),
                round(time.monotonic() - t, 2),
                r["max_shift_mm"],
                links[0]["p95_MPa"],
                links[0]["whole_p95_MPa"],
                flush=True,
            )
        prior_boundary = seed
        v, acc = pulley["update"](y, x, v, acc, dt)
        x = y
    positions.flush()
    np.savez(args.out / "contact.npz", **packs)
    analysis = check(cycle, trial, z, rows, pairs, positions, verify_fds=spec.get("verify_fds", False))
    table(args.out / "history.csv", rows)
    table(args.out / "pairs.csv", pairs)
    analysis.update(
        hashes={
            k: worker.digest(args.out / k)
            for k in ("motion.npy", "contact.npz", "history.csv", "pairs.csv", "input.json")
        }
    )
    jobs.save(args.out / "audit.json", analysis)
    print(len(rows), "states", analysis["violations"], analysis["work"])
    if not analysis["checks_ok"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    for name in ("a3", "fdp", "fds"):
        p.add_argument(
            "--" + name, nargs=3, type=int, metavar=("T", "W", "L"), choices=(1, 2, 4, 8, 16, 32, 64), default=one
        )
    p.add_argument(
        "--fdp-axis",
        choices=("parent", "grid"),
        default="parent",
        help="FDP の線維方向を親要素で保存／子要素の辺で再設定",
    )
    p.add_argument(
        "--curved",
        choices=SECTIONS,
        default="none",
        help="元の節点位置を保ち初期形状を区分三次補間する組織。-length は長手方向、ほかは幅・周方向",
    )
    p.add_argument(
        "--tie-sections",
        choices=SECTIONS,
        default="none",
        help="追加節点を初期形状と同じ補間で動かす組織。-length は長手方向。対照用",
    )
    p.add_argument(
        "--fds-spacing",
        choices=("uniform", "edge3", "dyadic", "registered"),
        default="uniform",
        help="FDS 幅方向の両縁を三次分割 (edge3)、または各枝の外縁に二倍刻みで節点を追加 (dyadic)。registered は CT へ再登録し、子要素の軸・係数も再計算",
    )
    p.add_argument(
        "--layer-axis",
        choices=("parent", "grid"),
        default="parent",
        help="両面積分の試験で、厚み分割後も全組織の親の材料軸を保持／子要素で再設定",
    )
    p.add_argument(
        "--double-contact",
        nargs="+",
        choices=CONTACT_PAIRS,
        help="両側積分で一部の接触対だけを2倍にする独立試験。--scale は1に固定",
    )
    p.add_argument(
        "--scale",
        type=float,
        choices=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
        default=1.0,
        help="全接触で親の法線係数に掛ける倍率。2倍超は強いペナルティへの感度を調べる診断専用",
    )
    p.add_argument(
        "--carry-shift",
        type=int,
        help="指定した状態番号から、親と直前の解の位置差を初期値に加える。4組織の連成・全履歴用",
    )
    p.add_argument("--order", type=int, choices=(2, 4, 8))
    p.add_argument("--anchor", choices=("ends", "upper", "surface", "traction", "all"), default="ends")
    p.add_argument(
        "--release", type=int, choices=range(8), help="幅細分の奇数行を自由にする面の和。A3側1、内部2、FDS側4"
    )
    p.add_argument("--poses", nargs="+", help="指定姿勢だけを直前の親の運動から解き直す")
    run(p.parse_args())


if __name__ == "__main__":
    main()
