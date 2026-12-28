"""同じ切断面の運動に対して付着部の支持条件だけを交換し、局所立体を解き直す。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.sparse import bsr_matrix

from fingersim.fem.pip import constitutive, interphase, junction, transfer
from fingersim.fem.pip.geometry import footprints

HERE = Path(__file__).parent
strip = runpy.run_path(str(HERE / "check-pip-strip.py"))
layer = runpy.run_path(str(HERE / "check-pip-layer.py"))


class Local:
    """切断面と P2 固定部以外は全自由度を解く。接触面がないことは別に検査する。"""

    solve = strip["Patch"].solve

    def __init__(self, ref, c, profile, *, support_resolution=None):
        if profile not in junction.PROFILES or (not c.support and profile != "uniform"):
            raise ValueError("支持のない場合に弾性率分布を指定できません")
        d, mount, u = interphase.build(ref, c, exchange=True, support_resolution=support_resolution)
        self.profile = profile
        self.c = c
        self.ref = ref
        self.dll = strip["backend"]()
        self.X = np.concatenate([p[0] for p in d.pieces.values()])
        self.grid = d.sheets["central"].nodes - 1
        self.mount = mount - 1
        self.rim = c.cells // c.stride
        self.rim_width = 4 // c.stride
        self.motion = u.round(11)
        self.blocks = []
        self.laws = []
        self.factors = []
        for name, grid, start in [("central", self.grid, self.rim), ("interface", self.mount, 0)]:
            if len(grid) == 1:
                continue
            block = d.mesh.find(f"Elements[@name='{name}']")
            cells = np.array([e.text.split(",") for e in block], dtype=np.int32) - 1
            g = junction.Geometry(self.X, cells, grid, origin=start)
            a, b, law = constitutive.material(d.mat.find(f"material[@name='{name}']"))
            if (a, b) != (0, 1) or law[1] != 0.30:
                raise ValueError("材料軸かポアソン比が異なります")
            self.laws.append(law)
            self.blocks.append(g)
            self.factors.append(g.profile(profile) if name == "interface" else np.ones_like(g.volume))
        self.assemble()

    def assemble(self, *, order=None, faces=None):
        self.origin = footprints()["central"].grid()[3, 0]
        self.cut = self.grid[:, :, 0]
        self.bottom = self.mount[0]
        fixed = np.r_[self.cut.ravel(), self.bottom.ravel()]
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("切断面と骨側の節点が重なっています")
        ids = np.arange(len(self.X))
        self.nested = len(ids) > 10000
        if order is not None:
            if not np.array_equal(np.sort(order), ids):
                raise ValueError("節点順序が不正です")
            self.nested = True
            ids = order
        elif self.nested:
            ids = np.r_[
                strip["separator_order"](self.grid),
                strip["separator_order"](self.mount[:-1]) if self.c.support else np.empty(0, int),
            ]
        self.movable = ids[~np.isin(ids, fixed)]
        self.weights = []
        self.mixture_weights = []
        for g, factor, law in zip(self.blocks, self.factors, self.laws, strict=True):
            blend = g.transition
            if blend is not None:
                if law != (6.0, 0.3, 0.0):
                    raise ValueError("遷移域は 6 MPa の支持層だけを対象にします")
                factor = blend.support_scale(factor, blend.fraction)
                self.mixture_weights.append(np.ascontiguousarray((g.volume * blend.fraction)[blend.first :]))
            else:
                self.mixture_weights.append(None)
            self.weights.append(np.ascontiguousarray(g.volume * factor))
        self.n = sum(len(g.cells) for g in self.blocks)
        self.faces = np.empty((0, 4), np.int32) if faces is None else np.ascontiguousarray(faces, np.int32)
        self.indices, self.k_face, self.col, self.row = strip["sparsity"](
            np.concatenate([g.cells for g in self.blocks]),
            self.faces,
            np.arange(len(self.X)),
            self.movable,
        )

    def evaluate(self, x, multiplier=1, *, tangent=True):
        x = np.ascontiguousarray(x, float)
        if multiplier != 1 or x.shape != self.X.shape or not np.isfinite(x).all():
            raise ValueError("節点位置または荷重倍率が不正です")
        internal = np.zeros_like(x)
        tendon = np.zeros_like(x)
        volume = np.zeros((self.n, 3))
        entries = np.zeros((len(self.col), 3, 3)) if tangent else None
        matrix = entries.ctypes.data if tangent else None
        start = 0
        for g, (E, nu, ksi), weight, extra in zip(
            self.blocks, self.laws, self.weights, self.mixture_weights, strict=True
        ):
            end = start + len(g.cells)
            # 支持の neo-Hookean の両 Lamé 定数と W は E に比例。全ての積分点で
            # 重みを E/E0 倍する。物理体積と材料応力の評価には元の体積を使う。
            if g.grad.shape != (*weight.shape, 8, 3) or len(weight) != len(g.cells):
                raise ValueError("体積積分点と形状関数の対応が不正です")
            err = self.dll.patch_matrix_rule(
                len(g.cells),
                weight.shape[1],
                g.cells,
                x,
                self.indices[64 * start : 64 * end],
                g.grad,
                weight,
                g.axis,
                E / (2 * (1 + nu)),
                E * nu / ((1 + nu) * (1 - 2 * nu)),
                ksi,
                g.compression,
                g.distortion,
                internal,
                matrix,
                volume[start:end],
            )
            if err:
                raise FloatingPointError("負の体積比または過大な伸び")
            if extra is not None:
                # 同じ要素・積分点の内力、接線、エネルギーに腱成分を加える。
                # 体積比は変形だけで決まる。重みを変えても二重計上しない。
                mix = g.transition
                i = mix.first
                modulus = mix.matrix_modulus
                err = self.dll.patch_matrix_rule(
                    len(g.cells) - i,
                    extra.shape[1],
                    g.cells[i:],
                    x,
                    self.indices[64 * (start + i) : 64 * end],
                    g.grad[i:],
                    extra,
                    mix.axis[i:],
                    modulus / (2 * (1 + nu)),
                    modulus * nu / ((1 + nu) * (1 - 2 * nu)),
                    mix.ksi,
                    0.0,
                    0.0,
                    internal,
                    matrix,
                    volume[start + i : end],
                )
                if err:
                    raise FloatingPointError("遷移域で負の体積比または過大な伸び")
            if start == 0:
                tendon[:] = internal
            start = end
        contact = np.zeros_like(x)
        pressure = np.zeros((len(self.faces), 5))
        if len(self.faces):
            self.surface_terms(x, contact, matrix, pressure)
        n = len(self.movable) * 3
        K = bsr_matrix((entries, self.col, self.row), shape=(n, n)) if tangent else None
        state = strip["State"](x, internal, contact, self.movable, volume, pressure, K)
        # 共有節点では中央索の内力から骨接触の外力を引いた分を支持層が受け持つ。
        state.tendon = tendon + contact if len(self.faces) else tendon
        return state

    def measure(self, state, i):
        if state.error >= 1e-9:
            raise ValueError("自由節点で釣り合っていません")
        x = state.x
        angle = self.ref[1][i]
        p1, p2 = layer["bone_distances"](x[self.grid], angle)
        primary = dict(
            step=i,
            time=self.ref[2][i],
            angle_deg=angle,
            residual_N=state.error,
            p1_clearance_mm=p1,
            p2_clearance_mm=p2,
            energy_N_mm=state.volume[:, 1].sum(),
        )
        fields = {}
        for label, ids, source in (
            ("cut", self.cut, state.internal),
            ("bone", self.bottom, state.internal),
            ("site", self.mount[-1], state.tendon),
        ):
            q = source[ids]
            force = q.sum((0, 1))
            moment = np.cross(x[ids] - self.origin, q).sum((0, 1))
            for n, k in enumerate("xyz"):
                primary[f"{label}_force_{k}_N"] = force[n]
                primary[f"{label}_moment_{k}_N_mm"] = moment[n]
            if label == "bone":
                bone_force = force
                bone_moment = moment
            if label == "site":
                primary["junction_force_error_N"] = np.linalg.norm(force - bone_force)
                primary["junction_moment_error_N_mm"] = np.linalg.norm(moment - bone_moment)
                fields["site_force"] = q.sum(0)
                primary["site_rim_z_N"] = q[:, 0, 2].sum()
                taper = transfer.virtual_masks(q.shape[1] - 1, coordinates=getattr(self.blocks[1], "abscissa", None))
                for tag, mask in taper.items():
                    primary[f"site_{tag}_z_N"] = q[..., 2].sum(0) @ mask
        idx = 0
        for j, (g, (E, _, ksi), factor) in enumerate(zip(self.blocks, self.laws, self.factors, strict=True)):
            mask = np.ones(len(g.cells), bool)
            if j == 0:
                k = self.rim_width
                mask = (g.indices[:, 2] >= self.rim - k) & (g.indices[:, 2] < self.rim)
            props, (J, axial, shear, W) = g.profile_rows(x, E, ksi, factor, mask)
            base = "rim" if j == 0 else "support"
            segment = state.volume[idx : idx + len(g.cells)]
            if not (
                np.allclose(J.min(1), segment[:, 0], atol=2e-11, rtol=2e-11)
                and np.allclose((W * g.volume).sum(1), segment[:, 1], atol=2e-12, rtol=2e-10)
            ):
                raise ValueError("材料積分と未知変位を求めたときのエネルギーが不一致です")
            idx += len(g.cells)
            primary.update({base + "_" + n: v for n, v in props.items()})
            for key, a in (("min_J", J.min(1)), ("max_shear_MPa", shear.max(1)), ("energy_N_mm", segment[:, 1])):
                array = a.reshape(g.shape)
                op = {"min_J": np.min, "max_shear_MPa": np.max, "energy_N_mm": np.sum}[key]
                fields[("central" if j == 0 else base) + "_" + key] = op(array, axis=0)
            if j == 0:
                near = (g.indices[:, 2] >= getattr(self, "near_start", self.rim - 4 * k)) & (g.indices[:, 2] < self.rim)
                primary["near_mean_axial_MPa"] = np.average(axial[near], weights=g.volume[near])
                primary["tendon_min_J"] = J.min()
            else:
                primary["support_min_E_MPa"] = E * factor.min()
                primary["support_max_E_MPa"] = E * factor.max()
                primary["support_mean_E_MPa"] = E * np.average(factor, weights=g.volume)
                primary["support_first_eighth_W_fraction"] = (
                    segment[g.indices[:, 2] < k, 1].sum() / segment[:, 1].sum() if segment[:, 1].sum() > 1e-14 else None
                )
        return primary, fields


def solve(ref, c, profile, out, *, support_resolution=None):
    n = ref[-1].get("support_resolution", 8)
    if support_resolution is None:
        support_resolution = n if c.support else 8
    model = Local(ref, c, profile, support_resolution=support_resolution)
    parent, angles, times, meta = ref
    peak = int(angles.argmax())
    rows, fields, positions, forces = [], [], [], []
    x = model.X.copy()
    matched = (
        c.support == meta["parent_support"] and profile == "uniform" and c.modulus in (0, 6) and support_resolution == n
    )

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    for i, angle in enumerate(angles):
        x = x.copy()
        x[model.cut] = model.X[model.cut] + model.motion[i]
        state, it = model.solve(x, 1)
        x = state.x
        row, field = model.measure(state, i)
        if i:
            a, b = layer["bone_distances"]((x[model.grid] + positions[-1][model.grid]) / 2, (angles[i - 1] + angle) / 2)
            for k, gap in [("p1_clearance_mm", a), ("p2_clearance_mm", b)]:
                row[k] = min(row[k], gap)
        row["phase"] = "preload" if i < interphase.MOUNT.preload else "flexion" if i <= peak else "extension"
        row["iterations"] = len(it)
        row["max_mount_motion_mm"] = norm(x[model.mount[-1]] - model.X[model.mount[-1]]).max()
        row["force_error_N"] = norm(state.internal[model.cut].sum((0, 1)) + state.internal[model.bottom].sum((0, 1)))
        net = sum(np.cross(x[q] - model.origin, state.internal[q]).sum((0, 1)) for q in (model.cut, model.bottom))
        row["moment_error_N_mm"] = norm(net)
        if matched:
            reference = parent["central"][i, :, :, -model.grid.shape[2] :]
            row["parent_motion_error_mm"] = norm(x[model.grid[:: c.layers // 2]] - reference).max()
            if c.support:
                row["parent_motion_error_mm"] = max(
                    row["parent_motion_error_mm"], norm(x[model.mount] - parent["interface"][i]).max()
                )
            here = x[model.bottom]
            load = state.internal[model.bottom]
            row["parent_force_error_N"] = norm(load.sum((0, 1)) - parent["force"][i])
            row["parent_moment_error_N_mm"] = norm(
                np.cross(here - model.origin, load).sum((0, 1)) - parent["moment"][i]
            )
        fields.append(field)
        positions.append(x)
        forces.append(state.internal[model.cut])
        rows.append(row)
    pos = np.array(positions)
    work, residual, ratio = transfer.energy_work(
        np.array(forces), pos[:, model.cut], np.array([r["energy_N_mm"] for r in rows])
    )
    for i, r in enumerate(rows):
        r["cut_work_N_mm"] = work[i]
        r["work_error_N_mm"] = residual[i]
    errors = {
        k: max(r[k] for r in rows)
        for k in [
            "residual_N",
            "force_error_N",
            "moment_error_N_mm",
            "junction_force_error_N",
            "junction_moment_error_N_mm",
        ]
    }
    errors.update(
        peak_work_fraction=ratio,
        minimum_J=min(min(r["tendon_min_J"], r.get("support_min_J", 1)) for r in rows),
        p1_clearance_mm=min(r["p1_clearance_mm"] for r in rows),
        p2_clearance_mm=min(r["p2_clearance_mm"] for r in rows),
    )
    limits = dict(
        force_error_N=0.01,
        moment_error_N_mm=0.04,
        junction_force_error_N=0.01,
        junction_moment_error_N_mm=0.04,
        peak_work_fraction=0.02,
    )
    if matched and c.layers == 2:
        for k, limit in [
            ("parent_motion_error_mm", 1e-6),
            ("parent_force_error_N", 0.001),
            ("parent_moment_error_N_mm", 0.01),
        ]:
            limits[k] = limit
            errors[k] = max(r[k] for r in rows)
    invalid = [k for k, v in limits.items() if not np.isfinite(errors[k]) or errors[k] > v]
    for k in ("p1_clearance_mm", "p2_clearance_mm", "minimum_J"):
        if not errors[k] > 0:
            invalid.append(k)
    # 更に切断端での力・モーメント・仕事を全体と同じ境界条件の FEBio 解に照合する。
    out.mkdir(parents=True, exist_ok=False)
    with (out / "junction.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        out / "fields.npz",
        positions=pos,
        reference=model.X,
        grid=model.grid,
        mount=model.mount,
        cut_force=np.array(forces),
        **{k: np.stack([v[k] for v in fields]) for k in fields[0]},
    )
    from dataclasses import asdict

    from fingersim.fem import worker

    source = dict(
        parent=meta,
        case=asdict(c),
        profile=profile,
        matched=matched,
        errors=errors,
        violations=invalid,
        hashes={k: worker.digest(out / k) for k in ("junction.csv", "fields.npz")},
    )
    if support_resolution != 8:
        source["support_resolution"] = support_resolution
    (out / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(out.name, "rejected " + str(invalid) if invalid else "checked", errors, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cells", nargs="+", type=int, choices=(32, 64, 96), default=[32])
    p.add_argument("--tendon", nargs="+", type=int, choices=(2, 4, 8), default=[2])
    p.add_argument("--support", nargs="+", type=int, choices=(0, 1, 2, 4, 8), default=[0, 2])
    p.add_argument("--profiles", nargs="+", choices=junction.PROFILES, default=["uniform"])
    p.add_argument("--modulus", type=int, choices=(3, 6, 12), default=6)
    p.add_argument("--resolution", type=int, choices=(8, 128, 2048), help="支持面の CT 投影の分割数。省略時は親と同じ")
    a = p.parse_args()
    if 0 in a.support and a.resolution not in (None, 8):
        p.error("支持面の分割を指定した試験には --support を 1 以上に指定してください")
    ref, _ = interphase.matched_reference(a.parent, a.cells)
    for cells in a.cells:
        for layers in a.tendon:
            for h in a.support:
                c = interphase.Bond(layers, h, a.modulus if h else 0, cells, ref[-1]["stride"])
                for profile in a.profiles if h else ["uniform"]:
                    solve(ref, c, profile, a.out / (c.name + "-" + profile), support_resolution=a.resolution)


if __name__ == "__main__":
    main()
