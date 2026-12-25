"""実変位、表裏の反力、接触積分、仕事の独立照合。N, mm, s, t, MPa。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clearance import overlap_z
from .contact import pull_curve, pull_phase
from .solid import Layer, Solid, end_weights, extrude, solid_history


@dataclass
class Shell(Layer):
    rt: np.ndarray
    rb: np.ndarray

    @property
    def reactions(self):
        return self.rt + self.rb

    @property
    def layers(self):
        return [self]


def shell_history(d, a):
    """[増分、幅節点、長手節点、xyz]。曲面の下面は初期にも平行移動ではない。"""
    out = {}
    for name, (xyz, ids, _) in d.pieces.items():
        if ids.shape[0] != 1:
            continue
        ii = ids[0] - 1
        top = xyz[ii - ii.min()] + a["displacement", 0][:, ii]
        back = top - a["nodal shell director", 0][:, ii]
        ub = a["shell displacement", 0][:, ii]
        if not np.allclose(back - back[0], ub, rtol=0, atol=1e-6):
            raise ValueError(f"{name}: 下面変位とディレクタが一致しません")
        out[name] = Shell(
            top, back, a["reaction forces", 0][:, ii].astype(float), a["fs shell reactions", 0][:, ii].astype(float)
        )
    return out


def body_history(d, arrays):
    parts = shell_history(d, arrays)
    if d.case.solid_layers or d.case.sheath_layers:
        parts.update(solid_history(d, arrays))
    return {name: parts[name] for name in d.pieces if name in parts}


def _volume_rule(shell):
    """各要素を単位立方体で媒介し、厚さ方向を含む 2×2×2 点で積分する。"""
    points = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    for t in points:
        mid = (1 - t) * shell.back + t * shell.top
        x, y = np.diff(mid, axis=2), np.diff(mid, axis=1)
        director = shell.top - shell.back
        for r in points:
            dy = (1 - r) * y[:, :, :-1] + r * y[:, :, 1:]
            dz = (1 - r) * director[:, :, :-1] + r * director[:, :, 1:]
            for s in points:
                dx = (1 - s) * x[:, :-1] + s * x[:, 1:]
                normal = np.cross(dx, dy)
                vol = np.einsum("...i,...i->...", normal, (1 - s) * dz[:, :-1] + s * dz[:, 1:])
                if np.any(vol[0] <= 0) or not np.isfinite(vol).all():
                    raise ValueError("初期の要素反転または体積の非有限値")
                yield t, r, s, vol / 8


def jacobian_minimum(shell):
    """全要素・積分点の中で最小の変形前に対する体積比。"""
    result = np.full(len(shell.top), np.inf)
    for _, _, _, vol in _volume_rule(shell):
        result = np.minimum(result, (vol / vol[0]).min(axis=(1, 2)))
    return result


def reference_volume_weights(shell):
    """上下面の形状関数を基準体積で積分。これに一様密度を掛けると質量になる。"""
    ref = Layer(shell.top[:1], shell.back[:1])
    weights = np.zeros((2, *shell.top.shape[1:3]))
    for t, r, s, vol in _volume_rule(ref):
        for j, y in enumerate((1 - s, s)):
            for i, x in enumerate((1 - r, r)):
                w = vol[0] * x * y
                weights[0, j : j + w.shape[0], i : i + w.shape[1]] += w * t
                weights[1, j : j + w.shape[0], i : i + w.shape[1]] += w * (1 - t)
    return weights


def inertial_forces(mass_displacement, dt, damping):
    """ρ∞=0 の一般化 α 法。保存した変位の質量積分から各時刻の慣性・減衰力を復元する。"""
    accel = np.zeros_like(mass_displacement)
    momentum = np.zeros_like(mass_displacement)
    for n, inc in enumerate(np.diff(mass_displacement, axis=0), 1):
        accel[n] = (inc / dt - momentum[n - 1]) / dt + 0.5 * accel[n - 1]
        momentum[n] = momentum[n - 1] + dt * (1.5 * accel[n] - 0.5 * accel[n - 1])
    weighted = 2 * accel
    weighted[1:] -= accel[:-1]
    return weighted, damping * momentum


def _component(stress, direction):
    """現在配置の単位ベクトル方向に Cauchy 応力を射影。"""
    x, y, z = np.moveaxis(direction / np.linalg.norm(direction, axis=-1, keepdims=True), -1, 0)
    xx, yy, zz, xy, yz, xz = np.moveaxis(stress.reshape(*x.shape, 6), -1, 0)
    return xx * x * x + yy * y * y + zz * z * z + 2 * (xy * x * y + yz * y * z + xz * x * z)


def axial_fields(shell, part, stress):
    """要素中心の材料線の伸び率と、その現在方向への平均 Cauchy 応力の射影。"""
    if isinstance(shell, Solid):
        slabs = shell.layers
        by_layer = np.split(stress, len(slabs), axis=1)
        pairs = [axial_fields(slab, part, s) for slab, s in zip(slabs, by_layer, strict=True)]
        return tuple(np.stack(values, axis=1) for values in zip(*pairs, strict=True))
    # 双一次の中央面の中心で、向かい合う二辺の中点を結ぶ。
    if part == "sheath":
        edge = np.diff(shell.mid, axis=1)
        line = 0.5 * (edge[:, :, 1:] + edge[:, :, :-1])
    else:
        edge = np.diff(shell.mid, axis=2)
        line = 0.5 * (edge[:, 1:] + edge[:, :-1])
    length = np.linalg.norm(line, axis=-1)
    if np.any(length <= 0) or not np.isfinite(length).all():
        raise ValueError(f"{part}: 要素内の材料線が縮退しています")
    return _component(stress, line), length / length[0] - 1


def _central(grid):
    """中央の材料点を双一次補間。幅方向が奇数要素の場合にも同じ位置を使う。"""
    iy, ix = grid.shape[1:3]
    return grid[:, (iy - 1) // 2 : iy // 2 + 1, (ix - 1) // 2 : ix // 2 + 1].mean(axis=(1, 2))


def _arc(grid):
    line = grid[:, :, grid.shape[2] // 2]
    return np.linalg.norm(np.diff(line, axis=1), axis=2).sum(axis=1)


def simultaneous_mask(front, back, *, skip_ends):
    """同一節点の上面を -z、下面を +z に押す荷重がともに 1 µN を超えた時刻。"""
    shared = (front[..., 2] < -1e-6) & (back[..., 2] > 1e-6)
    if skip_ends:
        shared[:, :, [0, -1]] = False
    return shared


def _cumulative_work(force, position):
    increments = 0.5 * (force[1:] + force[:-1]) * np.diff(position)
    return np.r_[0.0, np.cumsum(increments)], np.abs(increments).sum()


def sliding_distance(loss, shear):
    """接触積分点の滑走距離を各増分の摩擦力の大きさで加重平均し、累積する。

    ΔW = Σ |τ| |Δs| dA と Σ |τ| dA は別々に出力済み。力が打ち消し合っても
    滑走は残る。全期間に摩擦がなければ距離はこの方法では測れない。
    """
    weights = shear.sum(axis=1)
    if not np.any(weights > 0):
        return np.full(len(weights), None)
    return np.cumsum(np.divide(loss.sum(axis=1), weights, out=np.zeros(len(weights)), where=weights > 0))


def _moment(position, force):
    """初期の模型中央を基準に現在位置でのモーメントを計算する。"""
    return np.cross(position - [10.0, 0.0, 0.0], force).reshape(len(position), -1, 3).sum(axis=1)


def load_centroid(position, force):
    """同じ膜上での鉛直力の作用位置。接触圧のピーク位置と区別する。"""
    fz = force[..., 2].reshape(len(position), -1)
    total = fz.sum(axis=1)
    moment = np.einsum("tn,tni->ti", fz, position.reshape(len(position), -1, 3)[..., :2])
    active = np.abs(total) > 1e-6
    xy = np.full((len(total), 2), None)
    xy[active] = moment[active] / total[active, None] - [10.0, 0.0]
    return xy


class ContactChecks:
    def __init__(self, d, arrays):
        self.d = d
        self.a = arrays
        self.c = d.case
        self.t = d.case.times
        self.phase = self.t / self.t[-1]
        self.metrics = {}
        self.checks = {}
        self.series = {}
        self.bodies = body_history(d, arrays)

    def close(self, key, actual, target, tolerance):
        err = float(np.max(np.abs(np.asarray(actual) - target)))
        if not np.isfinite(err):
            raise ValueError(key + " が非有限値です")
        self.checks[key] = dict(max_abs_error=err, tolerance=float(tolerance), ok=bool(err <= tolerance))

    def require(self, key, ok):
        self.checks[key] = dict(ok=bool(ok))

    def field(self, name, domain, rows, columns=1):
        x = self.a[name, domain]
        if x.shape != (len(self.t), rows, columns) or not np.isfinite(x).all():
            raise ValueError(f"データ形状が不正です {name}, domain {domain}")
        return x.astype(float)

    def pair(self, k, mu, h):
        name = self.d.surface_pairs[k]
        i = 2 * k + 1
        n = len(self.d.mesh.findall("Surface")[i - 1])
        f = self.field("contact force", i, 1, 3)[:, 0]
        opposite = self.field("contact force", i + 1, 1, 3)[:, 0]
        normal = self.field("fs normal load", i, n)[:, :, 0]
        shear = self.field("fs shear vector", i, n, 3)
        # 生の力は主面に作用する。出力の符号は主従選択によらず腱鞘が受ける向きに統一する。
        reverse = name == "pulley" and self.c.pulley_primary == "tendon"
        if reverse:
            f, opposite = opposite, f
            shear = -shear
        magnitude = self.field("fs shear load", i, n)[:, :, 0]
        loss = self.field("fs friction loss", i, n)[:, :, 0]
        gap = self.field("fs peak overlap", i, n)[:, :, 0]
        area = self.field("fs contact area", i, n)[:, :, 0]
        pressure = self.field("contact pressure", i, n)[:, :, 0]
        tol = max(1e-7, normal.sum(1).max() * 0.01)
        self.close(name + "_action_reaction_N", f + opposite, 0, tol)
        self.close(name + "_overlap_mm", np.maximum(gap, 0), 0, min(0.05, 0.05 * h))
        self.close(name + "_negative_pressure_MPa", np.minimum(0, pressure), 0, 1e-6)
        self.close(name + "_friction_limit_N", np.maximum(0, magnitude - mu * normal), 0, 1e-7)
        self.close(name + "_resultant_bound_N", np.maximum(0, np.linalg.norm(shear, axis=2) - magnitude), 0, 1e-7)
        self.close(
            name + "_normal_bound_N", np.maximum(0, np.linalg.norm(f - shear.sum(1), axis=1) - normal.sum(1)), 0, 1e-6
        )
        self.require(name + "_nonnegative", np.min(normal) >= 0 and np.min(area) >= 0 and np.min(magnitude) >= 0)
        self.require(name + "_no_friction_source", np.min(loss) >= -1e-9)
        self.require(name + "_loss_has_traction", not np.any((magnitude == 0) & (np.abs(loss) > 1e-12)))
        self.require(name + "_area_load", not np.any((area <= 0) & (normal > 1e-7)))
        if mu == 0:
            self.close(name + "_zero_loss", loss.sum(), 0.0, 1e-8)
        s = self.series
        s[name + "_normal_N"] = normal.sum(1)
        s[name + "_shear_N"] = magnitude.sum(1)
        s[name + "_friction_N_mm"] = np.cumsum(loss.sum(1))
        distance = sliding_distance(loss, magnitude)
        s[name + "_weighted_sliding_mm"] = distance
        if distance[-1] is not None:
            self.metrics[name + "_weighted_sliding_mm"] = distance[-1]
        if self.c.contact_fields >= 2:
            # 力と同じ側の相対滑り。法線荷重の積分を重みにするため、μ=0 でも測れる。
            slip = self.field("fs normal slip", i, n)[:, :, 0]
            signed = self.field("fs normal slip x", i, n)[:, :, 0]
            if reverse:
                signed = -signed
            peak_pressure = self.field("fs peak pressure", i, n)[:, :, 0]
            self.require(name + "_slip_positive", np.min(slip) >= 0)
            self.close(name + "_slip_projection_N_mm", np.maximum(0, abs(signed) - slip), 0.0, 1e-9)
            self.close(name + "_slip_work_N_mm", np.maximum(0, loss - mu * slip), 0.0, 1e-9)
            self.close(name + "_gp_pressure_bound_N", np.maximum(0, normal - area * peak_pressure), 0.0, 1e-7)
            self.require(name + "_gp_pressure_positive", np.min(peak_pressure) >= 0)
            self.require(name + "_slip_active", not np.any((normal == 0) & (slip > 0)))
            s[name + "_gp_peak_MPa"] = peak_pressure.max(1)
            weights = normal.sum(axis=1)
            for key, y in (("path", slip), ("signed_x", signed)):
                ds = np.divide(y.sum(axis=1), weights, out=np.zeros_like(weights), where=weights > 0)
                s[f"{name}_slip_{key}_mm"] = np.cumsum(ds)
                self.metrics[f"{name}_slip_{key}_mm"] = s[f"{name}_slip_{key}_mm"][-1]
        s[name + "_area_mm2"] = area.sum(1)
        # 各面の有効接触域における荷重 / 面積。節点最大値と区別する。
        # 非接触の時刻は CSV で空欄、ビューアでは null とする。
        active_pressure = np.divide(normal, area, out=np.zeros_like(normal), where=area > 0)
        p95 = []
        for loads, weights in zip(active_pressure, area, strict=True):
            if weights.sum() == 0:
                p95.append(None)
            else:
                order = loads.argsort()
                p95.append(float(loads[order[np.searchsorted(np.cumsum(weights[order]), 0.95 * weights.sum())]]))
        s[name + "_active_p95_MPa"] = np.array(p95, dtype=object)
        s[name + "_max_face_pressure_MPa"] = pressure.max(1)
        s[name + "_peak_overlap_mm"] = gap.max(1)
        for j, key in enumerate("xyz"):
            s[f"{name}_F{key}_N"] = f[:, j]
            s[f"{name}_T{key}_N"] = shear[:, :, j].sum(1)
        self.metrics.update(
            {
                name + "_peak_normal_N": s[name + "_normal_N"].max(),
                name + "_peak_shear_N": s[name + "_shear_N"].max(),
                name + "_friction_N_mm": loss.sum(),
                name + "_max_overlap_mm": gap.max(),
                name + "_peak_area_mm2": s[name + "_area_mm2"].max(),
            }
        )
        return f

    def run(self):
        for name, body in self.bodies.items():
            if self.c.test == "F09":
                height = 0.35 if name == "sheath" else 0.4
                reference = extrude(body.top[0], height, len(body.layers))
                self.close(name + "_reference_back_mm", body.back[0], reference[0], 1e-7)
                if isinstance(body, Solid):
                    self.close(name + "_reference_volume_grid_mm", body.positions[0], reference, 1e-7)
            ratios = np.minimum.reduce([jacobian_minimum(layer) for layer in body.layers])
            self.require(name + "_positive_jacobian", ratios.min() > 0)
            self.series[name + "_min_J"] = ratios
            self.metrics[name + "_min_J"] = ratios.min()
        # 反力出力には自由節点の内力も含まれる。接触そのものは接触残差の組立時に
        # 取り出した独立の節点力で照合する。表と裏を同一の節点 ID で追跡する。
        self.front = self.field("fs front contact", 0, self.d.n, 3)
        # HEX8 は表裏に別々の通常節点を使い、下側も並進自由度に組み立てる。
        self.back = self.front if self.c.solid_layers else self.field("fs back contact", 0, self.d.n, 3)
        if self.c.test == "F09":
            self.tendon_pair()
        else:
            self.double_contact()
        return self.metrics, self.checks, self.series

    def check_moment(self, name, position, force, opposite_position, opposite_force):
        """二面の合力が合っていても、荷重を異なる場所に組み立てた誤りを検出する。"""
        offset = load_centroid(position, force)
        self.series[name + "_load_center_dx_mm"] = offset[:, 0]
        self.series[name + "_load_center_y_mm"] = offset[:, 1]
        moment = _moment(position, force) + _moment(opposite_position, opposite_force)
        residual = np.linalg.norm(moment, axis=1)
        self.series[name + "_moment_residual_N_mm"] = residual
        # 作用点間の距離は最終反復の許容隙間以下。法線分の偶力はゼロ。
        # XPLT の節点荷重・変位は単精度なので、丸めの許容幅を別に足す。
        interface = self.d.contact[self.d.surface_pairs.index(name)]
        bound = float(interface.findtext("gaptol")) * self.series[name + "_shear_N"]
        rounding = 32 * np.finfo("float32").eps * 12 * self.metrics[name + "_peak_normal_N"]
        self.close(name + "_moment_N_mm", np.maximum(0, residual - bound), 0, max(1e-7, rounding))

    def check_dynamics(self, name, net_force, damping, *, z_only=False):
        ids = self.d.pieces[name][1] - 1
        body = self.bodies[name]
        if isinstance(body, Solid):
            mass = np.zeros(ids.shape)
            for k, slab in enumerate(body.layers):
                mass[k : k + 2] += reference_volume_weights(slab)[::-1] * self.c.density
            movement = np.einsum("lij,tlijc->tc", mass, self.a["displacement", 0][:, ids])
        else:
            mass = reference_volume_weights(body) * self.c.density
            movement = sum(
                np.einsum("ij,tijk->tk", w, self.a[key, 0][:, ids[0]])
                for w, key in zip(mass, ("displacement", "shell displacement"), strict=True)
            )
        self.metrics[name + "_mass_mg"] = mass.sum() * 1e9
        inertia, drag = inertial_forces(movement, self.c.dt, damping)
        delta = net_force - inertia - drag
        error = np.abs(delta[:, 2]) if z_only else np.linalg.norm(delta, axis=1)
        self.series[name + "_inertia_z_N"] = inertia[:, 2]
        self.series[name + "_damping_z_N"] = drag[:, 2]
        self.series[name + "_dynamic_error_N"] = error
        self.metrics[name + "_dynamic_error_N"] = error.max()
        self.close(name + "_motion_N", error, 0, 1e-5)

    def double_contact(self):
        slide = self.c.test == "F08"
        mu = 0.1 if self.c.variant == "opposed" else 0.0
        top = self.pair(0, mu, 0.5)
        bottom = self.pair(1, mu, 0.5)
        q = self.bodies["strip"]
        strip_ids = self.d.pieces["strip"][1][0] - 1
        ft, fb = self.front[:, strip_ids], self.back[:, strip_ids]
        self.close("front_nodal_force_N", ft.sum((1, 2)), top, 1e-5)
        self.close("back_nodal_force_N", fb.sum((1, 2)), bottom, 1e-5)
        self.check_dynamics("strip", top + bottom, 0, z_only=True)
        self.close("strip_mass_mg", self.metrics["strip_mass_mg"], 40, 0.04)
        s = self.series
        s["thickness_mm"] = (q.top - q.back)[..., 2].mean(axis=(1, 2))
        s["mid_shift_mm"] = q.mid[..., 2].mean(axis=(1, 2))
        # 法線圧を z の拘束で作らない。手前/奥の板を実際に読み戻して面間隔を検査する。
        for name, sign, side in (("upper", 1, q.top), ("lower", -1, q.back)):
            xyz, ids, _ = self.d.pieces[name]
            all_ids = ids.reshape(-1) - 1
            plate = xyz + self.a["displacement", 0][:, all_ids]
            self.check_moment(name, side, ft if sign > 0 else fb, plate, self.front[:, all_ids])
            index = ids[0 if sign > 0 else -1, 0, 0] - 1
            x = xyz[index - (ids.min() - 1)] + self.a["displacement", 0][:, index].astype(float)
            s[name + "_plate_x_mm"] = x[:, 0] - x[0, 0]
            s[name + "_plate_z_mm"] = x[:, 2] - x[0, 2]
            gap = sign * (side[..., 2] - x[:, None, None, 2])
            self.close(name + "_geometry_mm", np.maximum(0, gap), 0, 0.025)
            self.close(name + "_start_end_N", s[name + "_normal_N"][[0, -1]], 0.0, 1e-5)
        steady = (self.phase >= 0.25) & (self.phase <= 0.75)
        expected = 1.0 if slide else 80 * 0.5 * (1 / 0.9 - 0.9)
        self.close("upper_normal_N", top[steady, 2], -expected, 0.01 * expected)
        self.close("lower_normal_N", bottom[steady, 2], expected, 0.01 * expected)
        if not mu and self.c.contact_fields >= 2:
            # 摩擦なしの平行平板では圧力の一様解を利用できる。曲面の F09 とは別に検査する。
            for name in ("upper", "lower"):
                self.close(name + "_uniform_area_mm2", s[name + "_area_mm2"][steady], 80.0, 0.8)
                for var in ("active_p95_MPa", "gp_peak_MPa"):
                    measured = np.asarray(s[name + "_" + var][steady], dtype=float)
                    self.close(name + "_uniform_" + var, measured, expected / 80, 0.01 * expected / 80)
        self.close("simultaneous_balance_N", (top + bottom)[steady, 2], 0, 0.01 * expected)
        self.require("both_loaded", np.all((top[steady, 2] < 0) & (bottom[steady, 2] > 0)))
        s["simultaneous_nodes"] = simultaneous_mask(ft, fb, skip_ends=False).sum((1, 2))
        self.require("same_material_nodes", np.all(s["simultaneous_nodes"][steady] == strip_ids.size))
        self.metrics["simultaneous_nodes"] = int(s["simultaneous_nodes"].max())
        self.metrics["thickness_min_mm"] = s["thickness_mm"].min()
        self.metrics["mid_shift_max_mm"] = s["mid_shift_mm"].max()
        # 駆動板は系の外側。膜への接触力と対向板の移動量から与えた仕事を求める。
        work = sum(
            _cumulative_work(s[f"{name}_F{axis}_N"], s[f"{name}_plate_{axis}_mm"])[0]
            for name in ("upper", "lower")
            for axis in "xz"
        )
        self.energy(work, np.abs(np.diff(work)).sum(), 0.0)
        if not slide:
            self.close("thickness_mm", s["thickness_mm"][steady], 0.45, 0.0005)
            self.close(
                "upper_lower_mid_mm", s["mid_shift_mm"].max(), 0.01 if self.c.variant == "offset" else 0.0, 0.0001
            )
            self.close("released_mm", s["thickness_mm"][-1], 0.5, 0.001)
            return
        for name, sign, face in (("upper", 1, q.top), ("lower", -1, q.back)):
            drift = (face[..., 0] - face[:1, ..., 0]).mean(axis=(1, 2))
            motion = s[name + "_plate_x_mm"] - drift
            shear = s[name + "_Tx_N"]
            s[name + "_relative_mm"] = motion
            for direction, start, end in ((1, 0.25, 0.42), (-1, 0.58, 0.75)):
                mask = (self.phase >= start) & (self.phase <= end)
                self.close(f"{name}_direction_{direction}", np.sign(np.diff(motion[mask])), sign * direction, 0)
                self.close(f"{name}_shear_{direction}_N", shear[mask], sign * direction * mu, 0.005 if mu else 0.001)
            # 異なる観測経路を使う。板から受ける接線力の仕事と接触積分の散逸を比較する。
            work, _ = _cumulative_work(shear, motion)
            self.close(name + "_loss_check_N_mm", s[name + "_friction_N_mm"][-1], work[-1], 0.006 if mu else 1e-7)
            self.close(name + "_loss_N_mm", s[name + "_friction_N_mm"][-1], mu * 1.2, 0.006 if mu else 1e-7)
            if self.c.contact_fields >= 2:
                self.close(name + "_normal_weighted_slip_mm", s[name + "_slip_path_mm"][-1], 1.2, 0.012)
                self.close(name + "_sign_of_slip_mm", s[name + "_slip_signed_x_mm"], -motion, 0.012)
            if mu:
                # 一様な逆向き滑走では、接触積分と板・膜の変位から求めた行程が一致する。
                length = s[name + "_weighted_sliding_mm"][-1]
                self.require(
                    name + "_sliding_path",
                    length is not None and abs(length - np.abs(np.diff(motion)).sum()) <= 0.012,
                )
        self.close("opposite_traction_N", s["upper_Tx_N"] + s["lower_Tx_N"], 0, 0.001)

    def tendon_pair(self):
        c = self.c
        s = self.series
        deep = self.bodies["deep"]
        other = self.bodies["superficial"]
        band = self.bodies["sheath"]
        p = pull_phase(c)
        held = (p >= 0.41) & (p <= 0.5)
        mu1, mu2 = (0.0, 0.0) if c.variant == "frictionless" else (c.tendon_mu, c.sheath_mu)
        f1 = self.pair(0, mu1, 0.4)  # 深側に作用する力
        f2 = self.pair(1, mu2, 0.35)  # 腱鞘に作用する力
        # ガウス点とは別に、実変形形状の両面から調べる。
        for name, low, high, limit in (("tendons", deep, other, 0.020), ("pulley", other, band, 0.0175)):
            overlap = overlap_z(low.top, high.back)
            s[name + "_sampled_gap_mm"] = -overlap
            self.metrics[name + "_sampled_overlap_mm"] = max(0.0, overlap.max())
            self.close(name + "_geometry_mm", np.maximum(0, overlap), 0.0, limit)
            self.require(name + "_initial_clearance", overlap[0] < 0)
            self.close(name + "_released_N", s[name + "_normal_N"][c.steps :: c.steps], 0.0, 1e-5)
            self.require(name + "_separated_at_end", np.all(overlap[c.steps :: c.steps] < 0))
            # 同じ材料標点間の相対移動。接触積分点での瞬間滑り量とは区別する。
            dx = _central(low.top)[..., 0] - _central(high.back)[..., 0]
            s[name + "_marker_dx_mm"] = dx - dx[0]
            self.metrics[name + "_max_marker_dx_mm"] = np.max(np.abs(dx - dx[0]))

        # 弧長は中央、表、裏をそれぞれ測る。持ち上がりや剛体移動とは独立。
        middle = band.mid
        arcs = {k: _arc(x) for k, x in (("mid", middle), ("top", band.top), ("bottom", band.back))}
        for name, length in arcs.items():
            s["sheath_" + name + "_strain"] = length / length[0] - 1
        extension = arcs["mid"] - arcs["mid"][0]
        strain = s["sheath_mid_strain"]
        z = _central(middle)[:, 2]
        s["sheath_extension_mm"] = extension
        s["sheath_lift_mm"] = z - z[0]
        s["deep_lift_mm"] = (_central(deep.mid) - _central(deep.mid)[0])[:, 2]
        s["superficial_lift_mm"] = (_central(other.mid) - _central(other.mid)[0])[:, 2]
        for i, (part, body) in enumerate(self.bodies.items(), 1):
            _, ny, nx, _ = body.top.shape
            count = (ny - 1) * (nx - 1) * len(body.layers)
            stress = self.field("stress", i, count, 6)
            self.field("Lagrange strain", i, count, 6)
            if isinstance(body, Shell):
                for face in ("top", "bottom"):
                    for field in ("strain", "stress"):
                        self.field(f"shell {face} {field}", i, count, 6)
            axial, _ = axial_fields(body, part, stress)
            s[part + "_axial_MPa"] = axial.reshape(len(self.t), -1).mean(axis=1)
            self.metrics[part + "_peak_axial_MPa"] = s[part + "_axial_MPa"].max()

        self.metrics.update(
            sheath_reference_arc_mm=arcs["mid"][0],
            sheath_extension_mm=extension.max(),
            sheath_peak_strain=strain.max(),
            sheath_hold_strain=strain[held].mean(),
            sheath_lift_mm=s["sheath_lift_mm"].max(),
        )
        # 作用する接触力と保持反力。拘束された自由度のみを集計する。
        # 自由な近位端の x は内部節点力なので、外荷重を一度だけ別に足す。
        tension = pull_curve(c) * (0.0 if c.variant == "unloaded" else c.pull_n)
        s["applied_N"] = tension
        if c.solid_layers:
            end = deep.positions[:, :, :, 0, 0]
            travel = -np.einsum("tij,ij->t", end, end_weights(c.solid_layers, c.shape[1]))
        else:
            end = deep.mid[:, :, 0, 0]
            travel = -0.5 * (end[:, 1:] + end[:, :-1]).mean(1)
        travel -= travel[0]
        s["travel_mm"] = travel
        self.metrics["peak_travel_mm"] = travel.max()
        self.close("fixed_sheath_edges_mm", middle[:, [0, -1]] - middle[0, [0, -1]], 0.0, 1e-6)
        self.close("fixed_superficial_ends_mm", other.mid[:, :, [0, -1]] - other.mid[0][:, [0, -1]], 0.0, 1e-6)
        self.close("fixed_deep_end_mm", deep.mid[:, :, -1] - deep.mid[0, :, -1], 0.0, 1e-6)

        grip = deep.reactions[:, :, [0, -1]].sum((1, 2))
        grip[:, 0] = deep.reactions[:, :, -1, 0].sum(1) + tension
        tips = other.reactions[:, :, [0, -1]].sum((1, 2))
        edges = band.reactions[:, [0, -1]].sum((1, 2))
        s["sheath_support_z_N"] = -edges[:, 2]
        s["deep_distal_x_N"] = -grip[:, 0] + tension
        for name, error in (("deep", grip - f1), ("superficial", tips + f1 + f2), ("sheath", edges - f2)):
            s[name + "_imbalance_N"] = np.linalg.norm(error, axis=1)
            self.close(name + "_held_equilibrium_N", s[name + "_imbalance_N"][held], 0.0, max(0.01 * c.pull_n, 1.0e-5))
            self.check_dynamics(name, -error, c.damping_s)
        self.close("released_lift_mm", z[c.steps :: c.steps] - z[0], 0.0, 0.01)
        self.close("released_strain", strain[c.steps :: c.steps], 0.0, 0.0001)

        # シェルは同じ節点 ID、立体参照解は同じ厚さ方向の節点列で照合。端部は除く。
        ix = self.d.pieces["superficial"][1] - 1
        ft, fb = self.front[:, ix[-1]], self.back[:, ix[0]]
        self.close("superficial_front_N", ft.sum((1, 2)), -f2, 1e-6)
        self.close("superficial_back_N", fb.sum((1, 2)), -f1, 1e-6)
        deep_front = self.front[:, self.d.pieces["deep"][1][-1] - 1]
        band_forces = self.front if isinstance(band, Solid) else self.back
        band_back = band_forces[:, self.d.pieces["sheath"][1][0] - 1]
        self.close("deep_front_N", deep_front.sum((1, 2)), f1, 1e-6)
        self.close("sheath_back_N", band_back.sum((1, 2)), f2, 1e-6)
        self.check_moment("tendons", other.back, fb, deep.top, deep_front)
        self.check_moment("pulley", other.top, ft, band.back, band_back)
        simultaneous = simultaneous_mask(ft, fb, skip_ends=True)
        shared = "simultaneous_columns" if c.solid_layers else "simultaneous_nodes"
        s[shared] = simultaneous.sum((1, 2))
        self.metrics[shared] = int(s[shared].max())
        loaded = c.variant not in {"unloaded", "no-pair"}
        coupled = loaded and c.variant != "no-sheath"
        if loaded:
            self.require("tendon_contact", np.all(f1[held, 2] < -1e-5))
        else:
            self.close("isolated_tendons_N", s["tendons_normal_N"], 0.0, 1e-6)
        if coupled:
            self.require("load_path", np.all(f2[held, 2] > 1e-5) and np.all(s[shared][held] > 0))
            self.require("indirect_stretch", np.all(strain[held] > 1e-5))
            if c.cycles > 1:
                for key in ("sheath_mid_strain", "tendons_normal_N", "pulley_normal_N"):
                    peaks = s[key][1:].reshape(c.cycles, c.steps).max(axis=1)
                    self.metrics["cycle_peaks_" + key] = peaks.tolist()
                    self.close("repeat_" + key, peaks, peaks[0], 0.05 * peaks[0])
            for name, mu in (("tendons", mu1), ("pulley", mu2)):
                if self.c.contact_fields >= 2:
                    path = s[name + "_slip_path_mm"]
                    self.require(name + "_contact_travel", np.all(np.diff(path[:: c.steps]) > 0.0))
                if mu > 0:
                    self.require(name + "_sliding", np.all(np.diff(s[name + "_friction_N_mm"][:: c.steps]) > 0.0))
        else:
            self.require("no_false_double_contact", not simultaneous.any())
            self.close("isolated_sheath_N", s["pulley_normal_N"], 0.0, 1e-6)
            self.close("isolated_sheath_strain", strain, 0.0, 1e-7)
            self.close("isolated_lift_mm", s["sheath_lift_mm"], 0.0, 1e-6)
        self.energy(*_cumulative_work(tension, travel), c.damping_s)

    def energy(self, work, scale, damping_rate):
        s = self.series

        def total(name, only=None):
            return sum(
                self.field(name, i + 1, len(e))[:, :, 0].sum(1)
                for i, e in enumerate(self.d.mesh.findall("Elements"))
                if (self.c.test == "F09" or e.get("type") == "q4eas") and (only is None or e.get("type") == only)
            )

        kinetic = total("element kinetic energy")
        standard = total("element strain energy")
        shell_energy = total("fs eas energy", "q4eas")
        enhanced = shell_energy + total("element strain energy", "hex8")
        damping = np.cumsum(np.r_[0.0, damping_rate * (kinetic[:-1] + kinetic[1:]) * np.diff(self.t)])
        friction = sum(s[name + "_friction_N_mm"] for name in self.d.surface_pairs)
        residual = work - friction - damping - (kinetic - kinetic[0]) - (enhanced - enhanced[0])
        conventional = residual + enhanced - enhanced[0] - standard + standard[0]
        s.update(
            external_work_N_mm=work,
            kinetic_N_mm=kinetic,
            elastic_energy_N_mm=enhanced,
            standard_energy_N_mm=standard,
            damping_loss_N_mm=damping,
            friction_loss_N_mm=friction,
            energy_residual_N_mm=residual,
        )
        if not self.c.solid_layers:
            s["eas_energy_N_mm"] = shell_energy
        self.close("work_balance_N_mm", residual, 0.0, max(0.02 * scale, 1e-7))
        self.metrics.update(
            work_variation_N_mm=scale,
            peak_work_error_N_mm=np.max(abs(residual)),
            standard_work_error_N_mm=np.max(abs(conventional)),
            final_work_error_N_mm=abs(residual[-1]),
            friction_loss_N_mm=friction[-1],
        )
