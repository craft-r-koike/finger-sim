"""切断面、CT に合わせた底面と材料軸を保ち、付着縁の HEX8 だけを細分して再平衡。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
import time
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import bond_stress, interphase, junction, transfer, transition, volume
from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.geometry import bones, rotate
from fingersim.fem.pip.mechanics import work_steps
from fingersim.fem.pip.normal import bound_gap, witness
from fingersim.fem.pip.pressure import pressure_interval
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.support import RECESSES, lip_fraction, move_wall, support_base, wall_fraction
from fingersim.fem.pip.surfaces import signed, surface

here = Path(__file__).parent
local = runpy.run_path(str(here / "check-pip-junction.py"))
strip = local["strip"]
refine = strip["refine"]


def geometry(tissue, support, angle, *, between=False):
    """P2 座標で未登録交差と中央面を調べる。接着域での貫入の許容は 10⁻⁶ mm。"""
    if not np.array_equal(tissue[0, :, -support.shape[2] :], support[-1]):
        raise ValueError("中央索と支持層の共有面が不連続です")
    a, b = bones()
    A = rotate(a.vertices, -angle)
    v, f, x = surface(tissue)
    t, h, y = surface(support)
    if between:
        x, y = [q[len(q) // 2].reshape(-1, 3) if len(q) > 2 else q.mean(0).reshape(-1, 3) for q in (tissue, support)]
    # 薄い壁だけでなく、中央索側の鋭い稜の疑似法線も誤符号を返し得る。
    # 両方向とも外接箱内の非共有点は巻き数を検査し、符号が異なる場合は
    # 3方向の交差数でも同じ内外に分類できた場合だけ採用する。
    clear = min(
        signed(y, v, f, check_winding=True, corrections=[]).min(),
        signed(x, t, h, check_winding=True, corrections=[]).min(),
    )
    gap = min(signed(y, A, a.faces).min(), signed(y, b.vertices, b.faces).min())
    if between:
        return dict(medial_mm=min(clear, gap, signed(x, A, a.faces).min(), signed(x, b.vertices, b.faces).min()))
    # 共有面に対して、体積の外表面標本とは独立に主面の全体を検査する。
    q = support[-1]
    faces = np.stack((q[1:, :-1], q[1:, 1:], q[:-1, 1:], q[:-1, :-1]), axis=2).reshape(-1, 4, 3)
    test = bound_gap(faces, b.vertices[b.faces], 1e-6, accuracy=2e-7)
    return dict(
        mutual_mm=clear,
        support_bone_mm=min(gap, signed(b.vertices, t, h, check_winding=True).min(), signed(A, t, h).min()),
        covered_upper_mm=test["upper_mm"],
        covered_status=test["state"],
    )


def inspect_geometry(x, grid, mount, angle, previous=None, last_angle=None):
    a, b = x[grid], x[mount]
    result = geometry(a, b, angle)
    if previous is None:
        return result | dict(intermediate_samples=0, medial_mm=None)
    split = max(2, int(np.ceil(np.max(np.linalg.norm(x - previous, axis=-1)) / 0.62)))
    if split > 12:
        raise ValueError("局所試験の増分が大きすぎて検査できません")
    medial = []
    for u in np.arange(1, split) / split:
        frame = (1 - u) * previous + u * x
        t = (1 - u) * last_angle + u * angle
        medial.append(geometry(frame[grid], frame[mount], t, between=True)["medial_mm"])
    return result | dict(intermediate_samples=len(medial), medial_mm=min(medial))


def geometry_violations(rows):
    bad = [k for k in ("mutual_mm", "support_bone_mm") if any(not r[k] >= -1e-6 for r in rows)]
    if any(r["covered_status"] != "within" or not r["covered_upper_mm"] <= 1e-6 for r in rows):
        bad.append("covered_gap")
    if any(r["intermediate_samples"] and not r["medial_mm"] >= -1e-5 for r in rows):
        bad.append("medial_gap")
    return bad


def read(folder):
    meta = json.loads((folder / "source.json").read_text())
    c = interphase.Bond(**meta["case"])
    parent = meta["parent"]
    models = {v.key: v for v in (plan("support") | plan("fitting")).values()}
    case = models[parent["parent"]]
    if (
        c.modulus != 6
        or c.stride != 4
        or c.cells != 96
        or meta["profile"] != "uniform"
        or parent["parent_status"] != "completed"
        or not parent["matched"]
        or parent["contact_load_N"]
        or parent["stride"] != c.stride
        or case.support_layers != parent["parent_support"]
        or case.layers != 2
        or parent.get("support_resolution", 8) != case.support_resolution
        or meta["violations"]
        or meta["hashes"] != {k: worker.digest(folder / k) for k in ("junction.csv", "fields.npz")}
    ):
        raise ValueError("検算済みの一様付着層と長さ 96 列の全往復試験が必要です")
    with np.load(folder / "fields.npz", allow_pickle=False) as f:
        X, x, grid, mount = (f[n] for n in ("reference", "positions", "grid", "mount"))
    with (folder / "junction.csv").open() as f:
        data = list(csv.DictReader(f))
    if (
        x.shape != (len(case.times), *X.shape)
        or not np.isfinite(x).all()
        or len(data) != len(x)
        or grid.shape != (c.layers + 1, 13, 33)
        or mount.shape != (c.support + 1, 13, 9)
        or not np.array_equal(mount[-1], grid[0, :, -9:])
        or not np.allclose(x[0], X, rtol=0, atol=1.0e-10)
        or not np.allclose(x[:, mount[0]], X[mount[0]], rtol=0, atol=1.0e-10)
        or not np.allclose(
            support_base(X[mount[-1]], meta.get("support_resolution", 8)), X[mount[0]], rtol=0, atol=1.0e-10
        )
        or any(
            int(r["step"]) != i
            or float(r["angle_deg"]) != case.angles[i]
            or float(r["time"]) != case.times[i]
            or not 0 <= float(r["residual_N"]) < 1e-9
            for i, r in enumerate(data)
        )
    ):
        raise ValueError("親の局所立体の配置または履歴が不正です")
    return case, c, meta, data, X, x, grid, mount


def rim_columns(length, tip, contact_split=0, *, bond_split=1):
    """中央索 32 区画。接着が始まる 24 番目の節点列の左右の最小区間を毎回二等分。"""
    if type(tip) is not int or tip not in range(11) or length not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("付着縁の細分段階が不正です")
    add = 2.0 ** (-np.arange(1, tip + 1)) / length
    values = np.sort(np.r_[np.arange(32 * length + 1) / length, 24.0 - add, 24.0 + add])
    if (
        type(contact_split) is not int
        or contact_split not in (0, 2, 4, 8, 16, 32, 64)
        or (contact_split and length != 2)
    ):
        raise ValueError("中節骨の接触域だけを細分する場合は長手2倍の親を指定してください")
    if contact_split:
        # 接触荷重を拾った 23 番列の前後 0.5 区画だけを等分。
        # 付着縁のごく近傍 [23.5,24] も骨との接合面 [24,32] も変えない。
        off = 0.5 * np.arange(1, contact_split) / contact_split
        values = np.sort(np.r_[values, 22.5 + off, 23.0 + off])
    if type(bond_split) is not int or bond_split not in (1, 2, 4, 8) or (bond_split > 1 and not tip):
        raise ValueError("付着開始線の接着側の一列だけを等分してください")
    if bond_split > 1:
        # 自由側の列と中節骨への接触域はそのまま。最初の接着済み区画だけを分ける。
        extra = 24.0 + np.arange(1, bond_split) * add[-1] / bond_split
        values = np.sort(np.r_[values, extra])
    if not (np.diff(values) > 0).all():
        raise ValueError("節点列が重複しました")
    return values


def face_depths(layers, count, internal=0):
    """上下外面に接する層を順次二等分する。接着の反対面も同じ比で細分。"""
    if type(count) is not int or count not in range(11) or layers < 1 or (count and layers < 2):
        raise ValueError("厚さ方向の表層の細分段階が不正です")
    add = 2.0 ** (-np.arange(1, count + 1))
    if type(internal) is not int or internal not in range(11) or internal and layers < 2:
        raise ValueError("支持層の内部の細分段階が不正です")
    # 自由壁を折れ線で与えたときの各頂点を両側から調べる。中点は両側で共有する。
    knots = np.arange(1, layers)[:, None]
    side = 2.0 ** (-np.arange(1, internal + 1))
    return np.unique(np.r_[np.arange(layers + 1), add, layers - add, (knots - side).ravel(), (knots + side).ravel()])


def fill_depths(grid, depths):
    return np.ascontiguousarray(np.moveaxis(fill_columns(np.moveaxis(grid, 0, 2), depths), 2, 0))


def fill_columns(grid, columns):
    """長手方向に線形内挿し、親の三線形写像を制限する。"""
    if columns.ndim != 1 or grid.shape[2] != 1 + columns[-1] or columns[0] != 0 or not (np.diff(columns) > 0).all():
        raise ValueError("補間する節点列の範囲が一致しません")
    idx = columns.astype(int).clip(max=grid.shape[2] - 2)
    t = (columns - idx)[None, None, :, None]
    return np.ascontiguousarray((1 - t) * grid[:, :, idx] + t * grid[:, :, idx + 1])


class Refined(local["Local"]):
    """親の組織の全節点を残し、新しい節点の変位は、切断面と骨側を除き全て解く。"""

    def __init__(
        self,
        source,
        width,
        length,
        profile,
        order,
        *,
        p2_order=0,
        penalty=1.0,
        rule="gauss2",
        tendon_rule="gauss2",
        interior=0,
        grade="constant",
        recess=0.0,
        compression=0.0,
        distortion=0.0,
        matrix_depth=0.0,
        fiber_depth=0.0,
        wall_layers=0,
        tip=0,
        tip_depth=0,
        tendon_depth=0,
        wall_depth=0,
        resample_wall=0,
        shape_depth=0,
        contact_split=0,
        support_split=None,
        bond_split=1,
    ):
        case, self.c, meta, _, X, _, grid, mount = source
        self.ref = None, case.angles, case.times, meta["parent"]
        self.profile = profile
        self.dll = strip["backend"]()
        self.original = (grid, mount)
        if width not in (1, 2, 4, 8, 16, 32, 64, 128) or interior not in (0, 1, 2, 4) or interior > width:
            raise ValueError("幅方向の分割が不正です")
        if length not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("長手方向の分割が不正です")
        if grid.shape[1:] != (13, 33) or mount.shape[1:] != (13, 9):
            raise ValueError("親の材料格子が不正です")
        # 横辺の各 1/12 だけを細分する対照。元の節点をすべて残し、段差を作らない。
        rows = (width,) + (interior or width,) * 10 + (width,)
        self.subdivisions = (1, rows if interior else width, length)
        self.old_rows = np.cumsum((0, *rows))
        self.row_coordinates = np.interp(np.arange(sum(rows) + 1), self.old_rows, np.arange(13) / 12)
        self.tip = tip
        self.tip_depth = tip_depth
        self.wall_depth = wall_depth
        if type(tendon_depth) is not int or not 0 <= tendon_depth <= 10:
            raise ValueError("中央索の表層分割数を確認してください")
        self.tendon_depth = tendon_depth or tip_depth
        self.z_tendon = face_depths(self.c.layers, self.tendon_depth)
        self.z_mount = face_depths(self.c.support, tip_depth, wall_depth)
        if support_split is not None:
            from fingersim.fem.pip import rim_depth

            # 深さを固定した対照と、同じ格子で追加節点だけを元の曲線へ置く対照。
            if not tip_depth or shape_depth not in (0, tip_depth) or resample_wall not in (3, 4):
                raise ValueError("局所細分時は壁を親と同じ深さで固定するか、新しい節点で再標本化してください")
            self.z_mount = rim_depth.split(self.z_mount, *support_split)
        self.old_zt = np.searchsorted(self.z_tendon, np.arange(self.c.layers + 1))
        self.old_zm = np.searchsorted(self.z_mount, np.arange(self.c.support + 1))
        if contact_split and not p2_order:
            raise ValueError("接触域の細分には中節骨の接触が必要です")
        self.contact_split = contact_split
        self.bond_split = bond_split
        self.columns = rim_columns(length, tip, contact_split, bond_split=bond_split)
        self.old_columns = np.searchsorted(self.columns, np.arange(33))
        self.rim = int(self.old_columns[24])
        self.rim_width = self.rim - int(self.old_columns[23])
        self.near_start = int(self.old_columns[20])
        self.old_bond = self.old_columns[24:] - self.rim
        self.recess = recess
        self.fraction = wall_fraction(X[mount], recess)
        if type(wall_layers) is not int or (wall_layers and not recess):
            raise ValueError("自由壁形状の固定には後退量が必要です")
        self.wall_layers = wall_layers
        if (
            type(resample_wall) is not int
            or resample_wall not in (0, 1, 2, 3, 4)
            or (resample_wall and (not recess or wall_layers or len(self.z_mount) == len(mount)))
        ):
            raise ValueError("自由壁の曲線の再標本化には後退量と厚さの細分を指定し、旧形状の固定を外してください")
        if type(shape_depth) is not int or not 0 <= shape_depth <= tip_depth or shape_depth and not resample_wall:
            raise ValueError("壁形状の固定には再標本化と、表層の細分段階以下の分割数が必要です")
        self.shape_depth = shape_depth
        self.sample_split = support_split is not None and not shape_depth
        if shape_depth or self.sample_split:
            # 同じ位置での表面形状を固定し、内部節点の追加だけを独立に試す。
            # 厚さ方向の座標は二進数なので親の節点位置は完全に一致する。
            coarse = face_depths(self.c.support, shape_depth or tip_depth, wall_depth)
            self.shape_index = np.searchsorted(self.z_mount, coarse)
            if not np.array_equal(self.z_mount[self.shape_index], coarse):
                raise ValueError("壁の基準形状の節点が細分後の格子に含まれていません")
            self.shape_z = np.interp(self.z_mount, coarse, np.arange(len(coarse)))
        self.resample_wall = resample_wall
        if resample_wall:
            # 親の節点をすべて残す。追加した深さに限り、指定曲線の上に
            # 壁を置く。面内の内挿はこの操作の後に実施する。
            if resample_wall >= 2 and (self.c.support not in (2, 4) or self.z_mount[-2] <= 0.75 * self.z_mount[-1]):
                raise ValueError("接線を指定するには、支持層を2または4層とし、腱に近い1/4の内部を細分してください")
            self.curve_fraction = wall_fraction(
                fill_depths(X[mount], self.z_mount),
                recess,
                depths=self.z_mount / self.z_mount[-1],
                tangent=resample_wall == 2,
            )
            if resample_wall in (3, 4):
                self.lip = lip_fraction(
                    self.z_mount / self.z_mount[-1], X[mount], X[grid[0, :, 23]], recess, distal=resample_wall == 4
                )
                if np.any(self.lip[self.old_zm]):
                    raise ValueError("付着縁の曲線が親の支持層を移動させました")
            if not np.array_equal(self.curve_fraction[self.old_zm], self.fraction):
                raise ValueError("旧節点の後退量に不一致があります")
        self.X = self.interpolate(X)
        if recess:
            X = X.copy()
            X[mount] = move_wall(X[mount], self.fraction, self.wall_layers)

        def new_grid(z, start=0):
            shape = (len(z), sum(rows) + 1, len(self.columns) - (self.rim if start else 0))
            size = int(np.prod(shape))
            return np.arange(start, start + size, dtype=np.int32).reshape(shape)

        self.grid = new_grid(self.z_tendon)
        self.mount = new_grid(self.z_mount, self.grid.size)
        self.mount[-1] = self.grid[0, :, self.rim :]
        if len(self.X) != self.grid.size + self.mount[:-1].size or self.mount.max() >= len(self.X):
            raise ValueError("細分節点と共有面番号の不一致です")
        self.blocks = []
        self.laws = [(6.0, 0.3, 144.0), (float(self.c.modulus), 0.3, 0.0)]
        for ids, old, origin in ((self.grid, grid, self.rim), (self.mount, mount, 0)):
            cells = bond_stress.elements(ids).reshape(-1, 8)
            g = junction.Geometry(
                self.X,
                cells,
                ids,
                origin=origin,
                rule=tendon_rule if origin else rule,
                grade="constant" if origin else grade,
                compression=0.0 if origin else compression,
                distortion=0.0 if origin else distortion,
            )
            parent = bond_stress.elements(old)
            axis = X[parent[..., 1]] - X[parent[..., 0]]
            axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
            # 方向を再定義すると親と材料が変わる。各親要素の線維をそのまま継承する。
            cols = self.old_columns if origin else self.old_bond
            z = self.old_zt if origin else self.old_zm
            g.axis = np.ascontiguousarray(
                axis.repeat(np.diff(z), axis=0).repeat(rows, axis=1).repeat(np.diff(cols), axis=2).reshape(-1, 3)
            )
            if (origin and self.tendon_depth) or (not origin and (tip_depth or wall_depth)):
                depth = self.z_tendon if origin else self.z_mount
                g.grade_depth(depth / depth[-1])
            if tip or contact_split:
                g.grade_length((self.columns[(0 if origin else self.rim) :] - 24) / 8)
            if not np.array_equal(self.X[ids[z][:, self.old_rows][:, :, cols]], X[old]):
                raise ValueError("細分後の旧節点の基準位置が変化しました")
            self.blocks.append(g)
        if matrix_depth or fiber_depth:
            if self.c.modulus != 6 or self.laws[0] != (6.0, 0.3, 144.0):
                raise ValueError("遷移域の基質弾性率と中央索の物性を確認してください")
            bond = self.blocks[1]
            fiber = self.blocks[0].axis.reshape(*self.blocks[0].shape, 3)[0, :, self.rim :].reshape(-1, 3)
            bond.transition = transition.Transition(bond, profile, fiber, matrix_depth, fiber_depth)
        self.factors = [np.ones_like(self.blocks[0].volume), self.blocks[1].profile(profile)]
        padded = np.full((len(self.mount) - 1, *self.grid.shape[1:]), -1, dtype=np.int32)
        padded[:, :, self.rim :] = self.mount[:-1]
        permutation = strip["separator_order"](np.concatenate([padded, self.grid]))
        self.p2_order = p2_order
        if p2_order not in (0, 2, 4, 8) or penalty not in (0.5, 1, 2) or (not p2_order and penalty != 1):
            raise ValueError("中節骨の接触係数と積分次数を確認してください")
        faces = None
        if p2_order:
            # 全体と同じ中央索の下面。親の材料軸と同様、法線係数にも面内細分の前の値を使う。
            cells, primary = strip["connectivity"](grid[:2])
            original_volumes = gradients(X[cells])[1].sum(1)
            stiffness = strip["quad"]["stiffness"](
                X[primary], 4, penalty * 21 * 6 / self.c.layers, original_volumes, True
            )
            self.stiffness = np.ascontiguousarray(
                stiffness.reshape(12, 32).repeat(rows, 0).repeat(np.diff(self.old_columns), 1).reshape(-1)
            )
            faces = strip["connectivity"](self.grid[:2])[1]
            self.radius = 1.2
            p2 = bones()[1]
            self.triangles = np.ascontiguousarray(p2.vertices[p2.faces], float)
        self.assemble(order=permutation[permutation >= 0] if len(self.X) > 4000 else None, faces=faces)
        self.det = [volume.determinants(g.reference)[0] for g in self.blocks]
        for D in self.det:
            volume.bound(D, D)
        fiber = self.blocks[0].axis.reshape(*self.blocks[0].shape, 3)[0, :, self.rim :].reshape(-1, 3)
        self.contact = bond_stress.Interface(
            self.X, self.grid, self.mount, profile, self.c.modulus, order, fiber=fiber, support=self.blocks[1]
        )

    def surface_terms(self, x, contact, matrix, pressure):
        self.dll.patch_surface(
            len(self.faces),
            self.faces,
            x,
            self.k_face,
            len(self.triangles),
            self.triangles,
            self.p2_order,
            self.radius,
            self.stiffness,
            contact,
            matrix,
            pressure,
        )

    def check_contact(self, state):
        area, load, peak, energy, _ = state.pressure.T
        n = self.grid.shape[2] - 1
        if np.any(load.reshape(-1, n)[:, 0]):
            raise ValueError("切断端に接触しています")
        detail = pressure_interval(area, load)
        normal = bound_gap(state.x[self.faces], self.triangles, 0.031, self.radius)
        if not np.isfinite(state.pressure).all() or (load < 0).any() or (area < 0).any():
            raise ValueError("中節骨の接触圧または面積が不正です")
        if peak.max() > normal["upper_mm"] + 1e-9:
            raise ValueError("接触点の最大貫入が独立照合の上限を超えました")
        hit = normal["face_id"]
        detail_gap = witness(normal, state.x[self.faces[hit - 1]] if hit else None, self.triangles)
        return dict(
            p2_load_N=load.sum(),
            p2_area_mm2=area.sum(),
            p2_p95_MPa=detail and detail["p95_MPa"],
            p2_face=detail and detail["face_id"],
            p2_under_support_N=load.reshape(-1, n)[:, self.rim :].sum(),
            p2_penalty_N_mm=energy.sum(),
            p2_peak_mm=peak.max(),
            p2_normal_lower_mm=normal["lower_mm"],
            p2_normal_upper_mm=normal["upper_mm"],
            p2_normal_status=normal["state"],
            p2_inside=detail_gap["inside_verified"],
            p2_gap_face=hit,
            p2_target=normal["target_id"],
            p2_gap_u=normal["u"],
            p2_gap_v=normal["v"],
            p2_resultant_N=np.linalg.norm(state.contact.sum(0)),
        )

    def interpolate(self, x, *, parabolic=False):
        if parabolic and self.resample_wall not in (3, 4):
            raise ValueError("放物線の初期値は先端を曲げた壁で指定してください")
        g, m = self.original
        factors = self.subdivisions
        base = (*factors[:2], 1) if self.tip or self.contact_split else factors
        a = refine(x[g], base)
        if self.resample_wall:
            shape = move_wall(fill_depths(x[m], self.z_mount), self.curve_fraction)
            if self.resample_wall in (3, 4) and not parabolic:
                shape[:, :, 0] += self.lip * (x[g[0, :, 23]] - x[g[0, :, 24]])
            if self.shape_depth or self.sample_split:
                fixed = fill_depths(shape[self.shape_index], self.shape_z)
                if self.sample_split:
                    # 曲線の再評価は近位壁だけ。他の列は補間の演算順も共通にする。
                    fixed[:, :, 0] = shape[:, :, 0]
                shape = fixed
            b = refine(shape, base)
        else:
            b = refine(move_wall(x[m], self.fraction, self.wall_layers) if self.recess else x[m], base)
        if self.tip or self.contact_split:
            a = fill_columns(a, self.columns)
            b = fill_columns(b, self.columns[self.rim :] - 24)
        if self.tendon_depth or self.wall_depth:
            a = fill_depths(a, self.z_tendon)
            if not self.resample_wall:
                b = fill_depths(b, self.z_mount)
        if not np.array_equal(a[0, :, self.rim :], b[-1]):
            raise ValueError("接合面で変位が不連続です")
        return np.vstack((a.reshape(-1, 3), b[:-1].reshape(-1, 3)))

    def lift_tip(self, coarser, x):
        """長手方向だけに節点を加える。粗い格子の解を反復の初期値にだけ使う。"""
        if not self.tip > coarser.tip:
            raise ValueError("付着縁の旧格子と新格子は入れ子になっていません")
        return self._lift_columns(coarser, x)

    def lift_bond(self, coarser, x):
        """付着開始線の遠位側だけに追加した自由度へ変形を延長する。"""
        if (
            self.tip != coarser.tip
            or self.rim != coarser.rim
            or self.bond_split <= coarser.bond_split
            or len(self.columns) - len(coarser.columns) != self.bond_split - coarser.bond_split
            or not np.array_equal(self.columns[: self.rim + 1], coarser.columns[: coarser.rim + 1])
            or not np.array_equal(
                self.columns[self.rim + self.bond_split :], coarser.columns[coarser.rim + coarser.bond_split :]
            )
        ):
            raise ValueError("付着側の最初の一列以外の分割は変更できません")
        return self._lift_columns(coarser, x)

    def _lift_columns(self, coarser, x):
        if (
            not np.isin(coarser.columns, self.columns).all()
            or not np.array_equal(self.z_mount, coarser.z_mount)
            or not np.array_equal(self.z_tendon, coarser.z_tendon)
            or not np.array_equal(self.row_coordinates, coarser.row_coordinates)
            or x.shape != coarser.X.shape
            or not np.isfinite(x).all()
        ):
            raise ValueError("付着縁の旧格子と新格子は入れ子になっていません")
        index = np.interp(self.columns, coarser.columns, np.arange(len(coarser.columns)))

        def project(y):
            a = fill_columns(y[coarser.grid], index)
            b = fill_columns(y[coarser.mount], index[self.rim :] - coarser.rim)
            if not np.array_equal(a[0, :, self.rim :], b[-1]):
                raise ValueError("初期値の接合面にずれがあります")
            return np.vstack((a.reshape(-1, 3), b[:-1].reshape(-1, 3)))

        if not np.allclose(project(coarser.X), self.X, rtol=0, atol=5e-13):
            raise ValueError("異なる基準形状から初期値を内挿できません")
        return project(x)

    def wall_start(self, x):
        """初期反復だけ先端の移動を外す。基準配置と固定端を保ち、両初期値で体積比を調べる。"""
        original = self.interpolate(x)
        guess = self.interpolate(x, parabolic=True)
        if not all(
            np.array_equal(original[r], guess[r]) for r in (self.grid, self.mount[self.old_zm], self.bottom, self.cut)
        ):
            raise ValueError("初期値で親の節点、固定端か接合面が変わりました")
        block = self.blocks[1]
        entry = {"start_shift_mm": float(np.max(np.linalg.norm(guess - original, axis=1)))}
        for name, y in (("mapped", original), ("parabolic", guess)):
            cells = y[block.cells]
            D, _ = volume.determinants(cells)
            bound = volume.bound(self.det[1], D)
            j = np.linalg.det(np.einsum("eki,epkj->epij", cells, block.grad))
            entry[name + "_start_lower_J"] = bound.lower
            entry[name + "_start_gauss_min_J"] = float(j.min())
            entry[name + "_start_inverted_gauss"] = int((j <= 0).sum())
        if not entry["parabolic_start_lower_J"] > 0:
            raise FloatingPointError("反復用の支持層の体積比を正にできません")
        return guess, entry

    def step(self, source, i, *, saved=None, initial=None, parabolic_seed=False):
        _, _, _, data, _, x, grid, mount = source
        seed = self.interpolate(x[i])
        start = {}
        if parabolic_seed:
            if initial is not None:
                raise ValueError("壁の初期値と長手方向の段階的細分は個別に指定してください")
            initial, start = self.wall_start(x[i])
        t = time.monotonic()
        if saved is None:
            state, it = self.solve(seed if initial is None else initial, 1)
        else:
            state, it = self.evaluate(saved, tangent=False), []
        elapsed = time.monotonic() - t
        row, field, new, force = self.measure_step(source, i, seed, state, len(it), elapsed)
        row.update(start)
        return row, field, new, force

    def measure_step(self, source, i, seed, state, iterations, elapsed):
        _, _, _, data, X, x, grid, mount = source
        new = state.x
        _, w, n = self.subdivisions
        u = state.internal[self.cut]
        v = state.internal[self.bottom]
        reaction = state.tendon[self.mount[-1]]
        force = reaction.sum((0, 1))
        row, fields = self.measure(state, i)
        if self.p2_order:
            row.update(self.check_contact(state))
            fields["p2_contact"] = state.contact[self.grid[0]]
            fields["p2_pressure"] = state.pressure
        diff = new[self.mount[self.old_zm][:, self.old_rows][:, :, self.old_bond]] - x[i, mount]
        if self.recess:
            # 比較するのは元の親からの変位差。基準形状の差自体は分けて記録する。
            shift = self.X[self.mount[self.old_zm][:, self.old_rows][:, :, self.old_bond]] - X[mount]
            diff -= shift
            row.update(
                wall_xy_shift_mm=np.linalg.norm(shift[..., :2], axis=-1).max(),
                reference_volume_mm3=self.blocks[1].volume.sum(),
            )
        row.update(
            phase=data[i]["phase"],
            iterations=iterations,
            solve_s=elapsed,
            force_error_N=np.linalg.norm(u.sum((0, 1)) + v.sum((0, 1)) - state.contact.sum(0)),
            moment_error_N_mm=np.linalg.norm(
                np.cross(new[self.cut] - self.origin, u).sum((0, 1))
                + np.cross(new[self.bottom] - self.origin, v).sum((0, 1))
                - np.cross(new - self.origin, state.contact).sum(0)
            ),
            coincident_motion_mm=max(
                np.linalg.norm(
                    new[self.grid[self.old_zt][:, self.old_rows][:, :, self.old_columns]] - x[i, grid], axis=-1
                ).max(),
                np.linalg.norm(diff, axis=-1).max(),
            ),
            fixed_error_mm=np.max(abs(new[self.cut] - seed[self.cut])),
            bone_fixed_error_mm=np.max(abs(new[self.bottom] - self.X[self.bottom])),
        )
        if (
            max(row["force_error_N"], row["junction_force_error_N"]) > 0.01
            or max(row["moment_error_N_mm"], row["junction_moment_error_N_mm"]) > 0.04
            or max(row["fixed_error_mm"], row["bone_fixed_error_mm"]) > 1e-10
        ):
            raise ValueError(f"切断端、支持底面または静的釣り合いが不正です {row}")
        if (
            (w, n) == (1, 1)
            and not self.tip
            and not self.tendon_depth
            and not self.wall_depth
            and self.profile == "uniform"
            and not self.p2_order
            and self.blocks[1].rule == "gauss2"
            and self.blocks[1].grade == "constant"
            and not self.recess
            and not self.blocks[1].compression
            and not self.blocks[1].distortion
            and self.blocks[1].transition is None
        ):
            keys = (
                "site_force_x_N",
                "site_force_z_N",
                "rim_min_J",
                "rim_max_shear_MPa",
                "support_min_J",
                "support_energy_N_mm",
            )
            if row["coincident_motion_mm"] > 1e-9 or any(abs(row[k] - float(data[i][k])) > 1e-9 for k in keys):
                raise ValueError("親の反力、変位または応力が元の分割で再現できません")
        for name, g, det in zip(("central", "bond"), self.blocks, self.det, strict=True):
            D, gauss = volume.determinants(new[g.cells])
            value = volume.bound(det, D)
            position = g.indices[value.index] + value.location[::-1]
            row.update(
                {
                    name + "_" + k: q
                    for k, q in dict(
                        min_lower_J=value.lower,
                        min_upper_J=value.upper,
                        depth=g.depth_position(position[0]),
                        across=np.interp(position[1], np.arange(g.shape[1] + 1), self.row_coordinates),
                        from_rim=g.position(position[2]),
                    ).items()
                }
            )
            if gauss.min() <= 0:
                raise ValueError("体積積分点のヤコビアンが正ではありません")
        if min(row["central_min_lower_J"], row["bond_min_lower_J"]) <= 0:
            # 積分点が正でも、隅で反転した解の面応力は使えない。負の値・位置と配置は
            # 診断用に残し、下で試験全体を棄却する。欠損を応力差ゼロで埋めない。
            fields.update(jump_sq=np.full(self.contact.shape, np.nan))
            return row, fields, new, u
        da, norm, a, b = self.contact.vectors(new)
        check = bond_stress.compare(da, norm, a, b, force)
        row.update({"trace_" + k: val for k, val in check.items()})
        jump = (da * ((a - b) ** 2).sum(-1)).sum(axis=1).reshape(self.contact.shape)
        rim = jump[:, : self.rim_width].sum()
        row["rim_jump_sq"] = rim
        row["rim_jump_fraction"] = rim / check["jump_sq"] if check["jump_sq"] > 1e-18 else None
        row["proximal_rms_MPa"] = np.sqrt(rim / da[self.contact.columns < self.rim_width].sum())
        fields.update(jump_sq=jump)
        return row, fields, new, u


def check_geometry(row, model, x, old, case, i):
    row.update(
        inspect_geometry(
            x,
            model.grid,
            model.mount,
            case.angles[i],
            old,
            case.angles[i - 1] if old is not None else None,
        )
    )
    if old is not None:
        middle = (x[model.grid] + old[model.grid]) / 2
        p1, p2 = local["layer"]["bone_distances"](middle, (case.angles[i] + case.angles[i - 1]) / 2)
        row["p1_clearance_mm"] = min(row["p1_clearance_mm"], p1)
        row["p2_clearance_mm"] = min(row["p2_clearance_mm"], p2)


def check_history(rows, model, forces, fields, pos, full_cycle):
    if full_cycle:
        work, residual, ratio = transfer.energy_work(
            np.array(forces), pos[:, model.cut], np.array([r["energy_N_mm"] for r in rows])
        )
        if model.p2_order:
            f = -np.stack([q["p2_contact"] for q in fields]).reshape(len(rows), -1, 3)
            q = pos[:, model.grid[0]].reshape(len(rows), -1, 3)
            bone_work = np.r_[0.0, work_steps(f, q).cumsum()]
            net = residual + bone_work
            denom = np.abs(np.diff(work)).sum() + np.abs(np.diff(bone_work)).sum()
            net_ratio = abs(net).max() / denom
            if not 0 <= net_ratio <= 0.02:
                raise ValueError(f"接触力を含む仕事の収支が不一致です {net_ratio}")
            for r, w, e in zip(rows, bone_work, net, strict=True):
                r.update(p2_work_N_mm=w, net_work_error_N_mm=e, net_work_fraction=net_ratio)
        if not 0 <= ratio <= 0.02:
            raise ValueError(f"切断面の仕事とエネルギーの収支が不一致です {ratio}")
        for j, r in enumerate(rows):
            r.update(cut_work_N_mm=work[j], work_error_N_mm=residual[j], peak_work_fraction=ratio)
    keys = ("p1_clearance_mm",) if model.p2_order else ("p1_clearance_mm", "p2_clearance_mm")
    violations = [k for k in keys if not min(r[k] for r in rows) > 0]
    violations.extend(geometry_violations(rows))
    for k in ("central_min_lower_J", "bond_min_lower_J"):
        if not min(r[k] for r in rows) > 0:
            violations.append(k)
    if model.p2_order:
        if any(r["p2_normal_status"] != "within" or max(-r["p2_clearance_mm"], r["p2_peak_mm"]) > 0.031 for r in rows):
            violations.append("normal_gap")
        if any(r["p2_under_support_N"] > 0 for r in rows):
            violations.append("p2_under_support")
    for r in rows:
        r.update(
            violations=" ".join(violations),
            no_contact=min(r[k] for k in ("p1_clearance_mm", "p2_clearance_mm")) > 0 and not r.get("p2_load_N", 0),
        )
    return violations


def run(a):
    source = read(a.parent)
    case, c, meta = source[:3]
    indices = strip["locate"](case, a.poses)
    path = getattr(a, "tip_path", None) or []
    parabolic = getattr(a, "parabolic_seed", False)
    if parabolic and a.resample_wall not in (3, 4):
        raise ValueError("壁の初期値は先端を曲げた壁で指定してください")
    if path and (len(indices) != 1 or not a.poses or sorted(set(path)) != path or min(path) < 0 or max(path) >= a.tip):
        raise ValueError("初期値用の細分段階は本計算より粗い昇順の単一姿勢に限ります")
    options = dict(
        width=a.width,
        length=a.length,
        profile=a.profile,
        order=a.order,
        p2_order=a.p2_order,
        penalty=a.penalty,
        rule=a.rule,
        interior=a.interior,
        grade=a.grade,
        recess=a.recess,
        compression=a.compression,
        distortion=a.distortion,
        wall_layers=a.wall_layers,
        tip_depth=getattr(a, "tip_depth", 0),
        tendon_depth=getattr(a, "tendon_depth", 0),
        wall_depth=getattr(a, "wall_depth", 0),
        resample_wall=getattr(a, "resample_wall", 0),
        shape_depth=getattr(a, "shape_depth", 0),
        matrix_depth=getattr(a, "matrix_depth", 0.0),
        fiber_depth=getattr(a, "fiber_depth", 0.0),
        contact_split=getattr(a, "contact_split", 0),
    )
    previous = initial = None
    first_seed = {}
    for tip in [*path, getattr(a, "tip", 0)]:
        model = Refined(source, tip=tip, **options)
        if previous is not None:
            initial = model.lift_tip(previous, initial)
            previous = None
        if tip in path:
            if initial is None and parabolic:
                initial, first_seed = model.wall_start(source[5][indices[0]])
            state, its = model.solve(model.interpolate(source[5][indices[0]]) if initial is None else initial, 1)
            print("initial", tip, len(its), state.error, flush=True)
            initial = state.x
            previous = model
            del state
    info = dict(
        parent=case.key,
        parent_xplt=meta["parent"]["xplt_sha256"],
        parent_fields=meta["hashes"]["fields.npz"],
        resolution=meta.get("support_resolution", 8),
        layers=c.layers,
        support=c.support,
        profile=a.profile,
        grade=a.grade,
        recess=a.recess,
        compression=a.compression,
        distortion=a.distortion,
        width=a.width,
        interior=a.interior,
        length=a.length,
        order=a.order,
        rule=a.rule,
        full_cycle=not a.poses,
        p2_order=a.p2_order,
        penalty=a.penalty,
        nodes=len(model.X),
        elements=model.n,
    )
    if parabolic and not path:
        info["parabolic_seed"] = True
    if first_seed:
        info["path_parabolic_seed"] = True
        info.update({"path_" + k: v for k, v in first_seed.items()})
    if path:
        info["tip_path"] = ",".join(str(n) for n in path)
    for key in ("matrix_depth", "fiber_depth"):
        if options[key]:
            info[key] = options[key]
    if model.contact_split:
        info["contact_split"] = model.contact_split
    if model.tip:
        info["tip"] = model.tip
    if options["tendon_depth"]:
        info["tendon_depth"] = model.tendon_depth
    if model.tip_depth:
        info["tip_depth"] = model.tip_depth
    if model.wall_depth:
        info["wall_depth"] = model.wall_depth
    if model.resample_wall:
        info["resample_wall"] = model.resample_wall
    if model.shape_depth:
        info["shape_depth"] = model.shape_depth
    if a.wall_layers:
        info["wall_layers"] = a.wall_layers
    a.out.mkdir(exist_ok=False, parents=True)
    rows = []
    fields = []
    forces = []
    pos = np.lib.format.open_memmap(
        a.out / "positions.npy", mode="w+", dtype=np.float64, shape=(len(indices), *model.X.shape)
    )
    for j, i in enumerate(indices):
        row, f, x, u = model.step(source, i, initial=initial, parabolic_seed=parabolic and not path)
        check_geometry(row, model, x, pos[j - 1] if j and not a.poses else None, case, i)
        pos[j] = x
        forces.append(u)
        fields.append(f)
        rows.append(info | row)
        print(
            i,
            round(row["solve_s"], 3),
            row["iterations"],
            row.get("trace_rms_MPa"),
            row["bond_min_lower_J"],
            flush=True,
        )
    pos.flush()
    violations = check_history(rows, model, forces, fields, pos, not a.poses)
    with (a.out / "responses.csv").open("x", newline="") as f:
        table = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    np.savez_compressed(
        a.out / "fields.npz",
        reference=model.X,
        grid=model.grid,
        mount=model.mount,
        cut_force=np.array(forces),
        **{k: np.stack([frame[k] for frame in fields]) for k in fields[0]},
    )
    hashes = {k: worker.digest(a.out / k) for k in ("positions.npy", "fields.npz", "responses.csv")}
    (a.out / "source.json").write_text(
        json.dumps(
            dict(**info, indices=indices, hashes=hashes, violations=violations),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    if violations:
        raise SystemExit(f"局所域の検査に反したため棄却。診断専用 {violations}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=junction.PROFILES, default="uniform")
    p.add_argument(
        "--matrix-depth",
        type=float,
        choices=transition.DEPTHS,
        default=0.0,
        help="腱側から基質を連続化する深さ。支持層全厚に対する割合",
    )
    p.add_argument(
        "--fiber-depth",
        type=float,
        choices=transition.DEPTHS,
        default=0.0,
        help="腱側から中央索の引張線維を移行させる深さ。支持層全厚に対する割合",
    )
    p.add_argument("--grade", choices=junction.GRADES, default="constant", help="支持層の厚さ方向に弾性率を上げる側")
    p.add_argument(
        "--recess", type=float, choices=RECESSES, default=0.0, help="自由壁の後退量を近位の層厚に対する比で指定"
    )
    p.add_argument(
        "--compression",
        type=float,
        default=0.0,
        choices=junction.COMPRESSION,
        help="支持層の大圧縮時の体積項の指数。0 は標準",
    )
    p.add_argument(
        "--distortion",
        type=float,
        choices=junction.DISTORTION,
        default=0.0,
        help="支持層の等容変形への追加抵抗。0 は標準",
    )
    p.add_argument(
        "--wall-layers",
        type=int,
        default=0,
        choices=(0, 2, 4),
        help="自由壁の基準形状のみを粗い層数で固定し、内部は親の全層を解く",
    )
    p.add_argument(
        "--contact-split",
        type=int,
        default=0,
        choices=(0, 2, 4, 8, 16, 32, 64),
        help="長手2倍で中節骨接触域の2区間 [22.5,23.5] を各々何分割するか",
    )
    p.add_argument("--width", type=int, choices=(1, 2, 4, 8, 16, 32, 64, 128), default=1)
    p.add_argument(
        "--interior", type=int, choices=(0, 1, 2, 4), default=0, help="両側1列を除く幅方向の倍率。0で全幅同率。"
    )
    p.add_argument(
        "--tendon-depth",
        type=int,
        choices=range(1, 11),
        default=0,
        help="中央索だけ表層の二等分回数を個別指定。省略時は --tip-depth と同じ",
    )
    p.add_argument(
        "--tip-depth", type=int, choices=range(11), default=0, help="中央索・支持層の両端の層を二等分する回数"
    )
    p.add_argument(
        "--wall-depth", type=int, choices=range(11), default=0, help="支持層の元の各層境界の両側を二等分する回数"
    )
    p.add_argument(
        "--tip-path", type=int, nargs="+", choices=range(11), help="単一姿勢の反復初期値を作る粗い付着縁の分割系列"
    )
    p.add_argument(
        "--shape-depth",
        type=int,
        choices=range(1, 11),
        default=0,
        help="指定段階で壁形状を固定し、より細かい節点を区分線形に補間",
    )
    wall = p.add_mutually_exclusive_group()
    p.add_argument(
        "--parabolic-seed", action="store_true", help="先端を曲げた壁で反復初期値だけを放物線から作る。基準形状は維持"
    )
    wall.add_argument(
        "--resample-wall",
        action="store_const",
        const=1,
        default=0,
        help="支持層の厚さ方向の新しい節点を元の放物線上に置く",
    )
    wall.add_argument(
        "--tangent-wall",
        dest="resample_wall",
        action="store_const",
        const=2,
        default=0,
        help="腱に接する曲線の上に自由壁の節点を置く。厚さ2または4層の親に限る",
    )
    for opt, name, value in (("proximal", "近位", 3), ("distal", "遠位", 4)):
        wall.add_argument(
            "--" + opt + "-lip",
            dest="resample_wall",
            action="store_const",
            const=value,
            help="付着直前の腱下面に平行に、壁の先端を" + name + "へ移す",
        )
    p.add_argument("--tip", type=int, choices=range(11), default=0, help="接着縁の両側で隣接区間だけを二等分する回数")
    p.add_argument("--length", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=1)
    p.add_argument("--order", type=int, choices=(4, 8, 16), default=8)
    p.add_argument(
        "--rule", choices=junction.RULES, default="gauss2", help="支持層の体積積分。中央索は標準の8点を保つ。"
    )
    p.add_argument(
        "--p2-order",
        choices=(0, 2, 4, 8),
        type=int,
        default=0,
        help="中節骨との接触を加えて解き直す。0 は従来の無接触。",
    )
    p.add_argument("--penalty", type=float, choices=(0.5, 1, 2), default=1.0)
    p.add_argument("--poses", nargs="+", help="抜き出した姿勢のみの診断（例 f90）")
    run(p.parse_args())


if __name__ == "__main__":
    main()
