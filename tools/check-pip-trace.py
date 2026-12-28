"""中央索と基節骨の局所立体で、圧縮応力を含む片側接触と貫入だけによる接触を照合。"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import runpy
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import volume
from fingersim.fem.pip.bone_control import check_intersections, control
from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.mechanics import work_steps

here = Path(__file__).parent
strip = runpy.run_path(str(here / "check-pip-strip.py"))
window = strip["window"]


@cache
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "trace.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(here / "pip-trace-contact.cpp"),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
    val, num, ptr = ctypes.c_double, ctypes.c_int, ctypes.c_void_p
    vec = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    idx = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    lib.patch_trace.argtypes = [
        num,
        idx,
        vec,
        vec,
        idx,
        num,
        vec,
        num,
        val,
        vec,
        vec,
        val,
        val,
        val,
        val,
        num,
        num,
        vec,
        ptr,
        vec,
    ]
    lib.patch_trace.restype = num
    return lib


class Trace(strip["Patch"]):
    """圧縮を正とする。p = max(0, -n・σ n + k g)。g は主面法線に沿う貫入量。"""

    def __init__(self, *args, segments=4, scale=1.0, prune=True, **kwargs):
        super().__init__(*args, **kwargs)
        if segments not in (2, 4, 8, 16, 32) or not 0 <= scale <= 1 or type(prune) is not bool:
            raise ValueError("接触境界の探索条件が不正です")
        self.segments, self.scale, self.prune = segments, scale, prune
        ix = [3, 2, 1, 0, 7, 6, 5, 4]
        self.skins = np.ascontiguousarray(self.cells[: len(self.faces), ix])
        if not np.array_equal(self.skins[:, :4], self.faces):
            raise ValueError("主面と表層の対応が不正です")
        k = self.k_solid.reshape(-1, 8, 8)[: len(self.faces)]
        self.entries = np.ascontiguousarray(k[:, ix][:, :, ix])
        self.dets = volume.determinants(self.X[self.cells])[0]
        volume.bound(self.dets, self.dets)

    def evaluate(self, x, multiplier=1.0, *, tangent=True, solid_only=False):
        s = super().evaluate(x, multiplier, tangent=tangent, solid_only=True)
        if solid_only:
            return s
        metrics = np.zeros((len(self.faces), 12))
        if tangent and not (
            s.tangent.data.flags.c_contiguous
            and s.tangent.data.shape == (len(self.col), 3, 3)
            and np.array_equal(s.tangent.indices, self.col)
            and np.array_equal(s.tangent.indptr, self.row)
        ):
            raise ValueError("接線行列のブロック順序の不一致です")
        ptr = s.tangent.data.ctypes.data if tangent else None
        err = kernel().patch_trace(
            len(self.faces),
            self.skins,
            self.X,
            s.x,
            self.entries,
            len(self.triangles),
            self.triangles,
            self.order,
            self.radius,
            self.stiffness * multiplier,
            self.axis,
            self.mu,
            self.lam,
            self.ksi,
            self.scale,
            self.segments,
            int(self.prune),
            s.contact,
            ptr,
            metrics,
        )
        if err or not np.isfinite(metrics).all() or not np.isfinite(s.contact).all():
            raise FloatingPointError("表面の要素反転または接触積分の失敗")
        s.pressure[:] = metrics[:, :5]
        # ∫ p g da はポテンシャルではない。履歴における接触仕事は別に計算する。
        s.pressure[:, 3] = 0
        s.trace = metrics
        return s


def make(ref, options):
    c = ref.case
    first, end = window["span_indices"](ref, "middle")
    d, _ = window["build"](ref, "middle", c.layers, "uniform")
    if (
        material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or c.layer_spacing != "uniform"
        or c.mu
        or c.reverse
        or not c.tensor_penalty
        or c.contact_points != 4
        or float(d.contact[0].findtext("penalty")) != 21 / c.layers
    ):
        raise ValueError("親の材料・接触の条件が一致しません")
    meshes = None
    if options["parts"] > 1:
        p = control(options["parts"], options["pn"])
        check_intersections(p.bone)
        meshes = p.bone, bones()[1]
    elif options["pn"]:
        raise ValueError("骨形状対照の分割を確認してください")
    bone = (meshes or bones())[0]
    coarse = ref.grid[:, :, first : end + 1]
    factors = tuple(options[k] for k in ("depth", "width", "length"))
    patch = Trace(
        coarse,
        bone.vertices[bone.faces],
        factors,
        order=options["order"],
        segments=options["segments"],
        radius=float(d.contact[0].findtext("search_radius")),
        prune=options["prune"],
        scale=options["scale"],
    )
    return patch, coarse, first, end, d, meshes


def describe(patch, state, ref, i, first, seed):
    row, forces = strip["measure"](patch, state, ref, i, first, seed)
    row.pop("penalty_N_mm")
    j = volume.bound(patch.dets, volume.determinants(state.x[patch.cells])[0])
    q = state.trace
    sums = q.sum(0)
    if (
        state.error >= 1e-9
        or row["solver_peak_mm"] > row["normal_upper_mm"] + 1e-9
        or (q[:, [0, 1, 2, 4, 5, 6, 7, 9, 10, 11]] < 0).any()
    ):
        raise ValueError("主面、法線貫入または平衡の検算が不一致です")
    row.update(
        lower_J=j.lower,
        upper_J=j.upper,
        load_squared=sums[4],
        weighted_gap_N_mm=sums[3],
        weighted_abs_gap_N_mm=sums[5],
        weighted_abs_gap_mm=sums[5] / sums[1] if sums[1] > 0 else None,
        open_load_N=sums[6],
        max_active_open_mm=q[:, 7].max(),
        integrated_trace_N=sums[8],
        active_residual_sq=sums[9],
        max_pressure_MPa=q[:, 10].max(),
        unloaded_overlap_area_mm2=sums[11],
        min_coefficient_MPa_mm=patch.stiffness.min(),
        max_coefficient_MPa_mm=patch.stiffness.max(),
    )
    return row, forces


def history(d, meshes, states, forces, contacts, rows):
    audit = strip["history"](d, meshes, states, forces, rows)
    x = states[:, 0].reshape(len(rows), -1, 3)
    increments = work_steps(-contacts.reshape(len(rows), -1, 3), x)
    contact_work = np.r_[0.0, increments.cumsum()]
    net = contact_work + np.array([r["work_residual_N_mm"] for r in rows])
    ratio = abs(net).max() / (abs(increments).sum() + rows[0]["work_variation_N_mm"])
    bad = audit["checks"]["violations"].split()
    if not 0 <= ratio <= 0.02:
        bad.append("net_work")
    if min(r["lower_J"] for r in rows) <= 0:
        bad.append("volume")
    check = dict(accepted=not bad, violations=" ".join(bad), peak_net_work_fraction=ratio)
    audit["checks"].update(check)
    for r, w, e in zip(rows, contact_work, net, strict=True):
        r.update(contact_work_N_mm=w, net_work_residual_N_mm=e, **check)
    return audit


def solve(patch, seed, multiplier):
    """親での平衡を初期値にする。停滞時だけ同じ係数のペナルティから段階的に移行。"""
    try:
        s, its = patch.solve(seed, multiplier)
        return s, len(its), 0
    except (RuntimeError, FloatingPointError):
        if not patch.scale:
            raise
    target = patch.scale
    try:
        x, iterations = seed, 0
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            patch.scale = target * alpha
            s, its = patch.solve(x, multiplier)
            x = s.x
            iterations += len(its)
    finally:
        patch.scale = target
    return s, iterations, 4


def run(a):
    ref = window["read_reference"](a.parent)
    c = ref.case
    options = {
        k: getattr(a, k) for k in ("depth", "width", "length", "order", "segments", "parts", "pn", "scale", "prune")
    }
    patch, coarse, first, end, d, meshes = make(ref, options)
    steps = strip["locate"](c, a.poses)
    a.out.mkdir(parents=True)
    shape = (len(steps), *patch.shape)
    states = np.lib.format.open_memmap(a.out / "positions.npy", mode="w+", dtype=float, shape=shape)
    trace = np.lib.format.open_memmap(
        a.out / "faces.npy", mode="w+", dtype=float, shape=(len(steps), len(patch.faces), 12)
    )
    rows, forces, contacts = [], [], []
    options["penalty"] = a.penalty
    for j, i in enumerate(steps):
        seed = strip["refine"](coarse + ref.displacement[i, :, :, first : end + 1], patch.factors)
        try:
            s, it, retry = solve(patch, seed, a.penalty)
            row, force = describe(patch, s, ref, i, first, seed)
        except (ValueError, RuntimeError, FloatingPointError) as e:
            print("failed", i, str(e), flush=True)
            states[j] = np.nan
            trace[j] = np.nan
            rows.append(dict(step=i, angle_deg=c.angles[i], solved=False, failure=str(e)))
            continue
        rows.append(dict(**row, solved=True, iterations=it, continuation=retry))
        forces.append(force)
        contacts.append(s.contact[patch.grid[0]])
        states[j] = s.x.reshape(patch.shape)
        trace[j] = s.trace
        print(i, c.angles[i], it, retry, row["p95_MPa"], row["normal_upper_mm"], row["weighted_abs_gap_mm"], flush=True)
    states.flush()
    trace.flush()
    audit = {}
    if not a.poses and len(rows) == len(forces):
        audit = history(d, meshes, states, np.array(forces), np.array(contacts), rows)
        print(audit["checks"])
    with (a.out / "trace.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hashes = {n: worker.digest(a.out / n) for n in ("trace.csv", "positions.npy", "faces.npy")}
    with (a.out / "source.json").open("x") as f:
        json.dump(
            dict(
                parent=ref.source,
                steps=steps,
                grid=patch.shape,
                model=options,
                full=not a.poses,
                audit=audit,
                hashes=hashes,
            ),
            f,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item(),
        )
    if len(forces) != len(steps) or (audit and not audit["checks"]["accepted"]):
        raise SystemExit("未収束または棄却例があります。診断専用です")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    for k in ("depth", "width", "length", "parts"):
        p.add_argument("--" + k, type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--pn", type=float, choices=(0, 0.5, 1), default=0)
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--segments", type=int, choices=(2, 4, 8, 16, 32), default=4)
    p.add_argument("--no-prune", dest="prune", action="store_false")
    p.add_argument("--scale", type=float, choices=(0.0, 1.0), default=1.0)
    p.add_argument("--penalty", type=float, choices=(0.5, 1, 2, 4, 8), default=1)
    p.add_argument("--poses", nargs="+")
    run(p.parse_args())


if __name__ == "__main__":
    main()
