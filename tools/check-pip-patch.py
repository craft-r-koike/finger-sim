"""主面の一部だけを押す既知の変位を与え、接触の積分と座標系依存を検査する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip.comparison import curve, trend
from fingersim.fem.pip.model import CONTACT_POINTS, PipDeck, face, rotate
from fingersim.fem.pip.pressure import verify_rules

SLOPE = 0.02
OFFSET = 0.01
MODULUS = 6.0
HEIGHT = 0.2
# 傾斜平面は x = cut で主面と交差する。滑らかに主面全体が接触する負値も検査。
CUTS = (-0.1, 0.37, 0.95)
ANGLES = (0, 45, 80)
# 傾斜面を二つの要素にまたがらせ、往復、停止、離隔、再接触を指定する。
SLIDE_CUTS = (-0.1, 0.37, 0.95, 0.95, 0.37, 1.1, 0.05)
TRAVEL = (0.0, 0.0, 0.06, 0.18, -0.06, -0.06, 0.12, 0.0)
MU = 0.04
CX, CY = 0.36, 0.63
AMPLITUDE = 0.01
SADDLE_CUTS = (0.21, 0.12, 0.03, 0.001, 0.0, -0.007, -0.13, -0.45)


def quadrant(a, b, p, q, threshold):
    """[0,a] × [0,b] のうち uv > threshold の部分で u^p v^q を積分。"""
    if threshold >= a * b:
        return 0.0
    if threshold <= 0:
        return a ** (p + 1) * b ** (q + 1) / ((p + 1) * (q + 1))
    low = threshold / b
    width = (a ** (p + 1) - low ** (p + 1)) / (p + 1)
    k = p - q
    power = (a**k - low**k) / k if k else math.log(a / low)
    return (b ** (q + 1) * width - threshold ** (q + 1) * power) / (q + 1)


def saddle(cut, stiffness):
    """平面に対する双一次鞍形面の接触面積と四隅の等価節点力の解析解。"""
    area = 0.0
    nodal = np.zeros(4)
    for sx, a in ((-1, CX), (1, 1 - CX)):
        for sy, b in ((-1, CY), (1, 1 - CY)):
            sign = sx * sy
            # x=CX+sx u, y=CY+sy v。符号が負の象限は双曲線の内側。
            moments = np.empty((3, 3))
            for p, q in np.ndindex(moments.shape):
                value = quadrant(a, b, p, q, sign * cut)
                moments[p, q] = value if sign > 0 else quadrant(a, b, p, q, 0) - value
            area += moments[0, 0]
            # 4 節点形状関数の x, y 因子をこの象限の u, v の一次式に展開。
            x = np.array([[1 - CX, -sx], [CX, sx]])
            y = np.array([[1 - CY, -sy], [CY, sy]])
            load = sign * moments[1:, 1:] - cut * moments[:2, :2]
            nodal += (y @ load.T @ x.T).ravel() * (stiffness * AMPLITUDE)
    return area, nodal


def cases(section=False, sliding=False, warped=False):
    for angle in ANGLES:
        if warped:
            for order in (2, 4, 8):
                yield f"saddle-{angle}-{order}", (angle, True, 4, order, False, True)
            continue
        if sliding:
            for n in (2, 4, 8):
                yield f"slide-{angle}-{n}", (angle, True, 4, n, True)
            continue
        for tensor in (False, True):
            if section:
                for n in (2, 4, 8):
                    yield f"plane-section-{angle}-{int(tensor)}-{n}", (angle, tensor, 4, n)
            else:
                for n in CONTACT_POINTS:
                    yield f"plane-{angle}-{int(tensor)}-{n}", (angle, tensor, n)


def build(angle, tensor, n, order=0, sliding=False, warped=False):
    cuts = SADDLE_CUTS if warped else SLIDE_CUTS if sliding else CUTS
    times = np.arange(len(cuts) + 1, dtype=float)
    shift = np.array(TRAVEL) if sliding else np.zeros_like(times)
    case = SimpleNamespace(
        contact=True,
        dynamic=False,
        forces=times,
        angles=np.zeros_like(times),
        times=times,
        layers=2,
        volar_grid="native",
        layer_spacing="uniform",
        volar=True,
        reverse=False,
        slip_x=sliding,
        nominal_penalty=False,
        paired_contact=False,
        closed_bone=False,
        contact_tangent="standard",
        penalty=1.0,
        max_augmentations=40,
        requires_patch=True,
        regularization=0.12,
        contact_points=n,
        section_order=order,
        tensor_penalty=tensor,
    )
    d = PipDeck(case)
    u, v = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    primary = d.sheet("flat", rotate(np.stack((u, v, np.full_like(u, HEIGHT)), -1), angle), HEIGHT)
    if sliding:
        u, v = np.meshgrid([0.0, 0.5, 1.0], [0.0, 1.0])
    plane = np.stack((u * 2 - 0.5, v * 2 - 0.5, np.full_like(u, -OFFSET)), -1)
    secondary = d.sheet("tilt", rotate(plane, angle), HEIGHT)
    # 接触面の変位だけを既知とし、残りの体積の節点は自由。
    for axis in "xyz":
        d.move(primary.nodes[0].ravel(), axis, 0)
    for node, (x, y, _) in zip(secondary.nodes[-1].ravel(), plane.reshape(-1, 3), strict=True):
        z = (
            np.r_[0, OFFSET + SLOPE * (x + shift[1:] - np.array(cuts))]
            if sliding
            else np.r_[0, OFFSET + SLOPE * (x - np.array(cuts))]
        )
        if warped:
            z = np.r_[0, OFFSET + AMPLITUDE * ((x - CX) * (y - CY) - np.array(cuts))]
        motion = rotate(np.stack((shift if sliding else 0 * z, 0 * z, z), -1), angle)
        for i, axis in enumerate("xyz"):
            d.move([node], axis, 1, lc=d.curve(times, motion[:, i]))
    d.pair("plane", face(primary, True), face(secondary), mu=MU if sliding else 0.0)
    return d


def plan(root, section=False, sliding=False, warped=False):
    root.mkdir(exist_ok=False, parents=True)
    for name, args in cases(section, sliding, warped):
        d = build(*args)
        job = root / name
        (job / "input").mkdir(parents=True)
        path = job / "input/model.feb"
        path.write_bytes(d.xml())
        jobs.save(
            job / "case.json",
            dict(format=1, case=dict(test="plane", args=list(args)), input_sha256=worker.digest(path)),
        )
    jobs.save(root / "batch.json", dict(format=1, jobs=[name for name, _ in cases(section, sliding, warped)]))


def measure(job, angle, tensor, n, order=0, sliding=False, warped=False):
    d = build(angle, tensor, n, order, sliding, warped)
    info = json.loads((job / "worker.json").read_text())
    raw = job / "raw"
    if info["returncode"] or info["linear_solver"] != "pardiso" or (job / "input/model.feb").read_bytes() != d.xml():
        raise ValueError(f"{job.name} 未完了または入力の不一致")
    for path in ("solve.log", "solve.xplt", "console.txt"):
        if worker.digest(raw / path) != info["files"][path]:
            raise ValueError(f"{job.name} の一次出力が一致しません")
    log = (raw / "solve.log").read_text(errors="replace")
    verify_rules(d, log)
    t, ix = xplt.state_times(raw / "solve.xplt", d.times)
    f = xplt.read(raw / "solve.xplt", t, deck=d)
    if not jobs.equilibrium_residual(log, t)["ok"]:
        raise ValueError(f"{job.name} は平衡検査に失敗しました")
    penalty = float(d.contact[0].findtext("penalty"))
    coefficient = MODULUS * penalty * d.case.layers / HEIGHT
    if sliding and len(t) != len(d.times):
        raise ValueError("滑走試験では時刻刻みを固定します")
    cuts = SADDLE_CUTS if warped else SLIDE_CUTS if sliding else CUTS
    for cut, step in zip(cuts, ix[1:], strict=True):
        area, load, pressure, gap = [
            float(f["fs " + s, 1][step, 0, 0]) for s in ("contact area", "normal load", "peak pressure", "peak overlap")
        ]
        a = max(0, 1 - max(0, cut))
        force = coefficient * SLOPE * (max(0, 1 - cut) ** 2 - min(0, cut) ** 2) / 2
        extras = {}
        if order:
            # 軸の回転を元に戻して、残差に使った各節点力と一次モーメントを独立に集計。
            ids = d.sheets["flat"].nodes[0].ravel() - 1
            other = d.sheets["tilt"].nodes[-1].ravel() - 1
            nodal = rotate(f["fs front contact", 0][step], -angle)
            z = min(1, max(cut, 0))
            expected = coefficient * SLOPE * ((1 - z**3) / 3 - cut * (1 - z**2) / 2)
            if warped:
                a, exact = saddle(cut, coefficient)
                expected = exact[1::2].sum()
                force = exact.sum()
            extras = dict(
                section_order=order,
                nodal_load_N=nodal[ids, 2].sum(),
                moment_N_mm=nodal[ids[1::2], 2].sum(),
                exact_moment_N_mm=expected,
                net_N=np.linalg.norm(nodal[ids].sum(0) + nodal[other].sum(0)),
            )
            if not np.allclose([extras["nodal_load_N"], extras["net_N"]], [load, 0], atol=1e-6, rtol=2e-6):
                raise ValueError("接触の作用反作用と節点の合力が一致しません")
            if warped:
                extras.update(
                    nodal_error_N=np.abs(nodal[ids] - exact[:, None] * [0, 0, 1]).max(),
                    moment_y_N_mm=nodal[ids[2:], 2].sum(),
                    exact_moment_y_N_mm=exact[2:].sum(),
                )
                if area <= 0 or load <= 0 or gap > 0.05 * HEIGHT:
                    raise ValueError("鞍形面の接触が消失または貫入が過大です")
            elif tensor and not np.allclose(
                [area, load, extras["moment_N_mm"]], [a, force, expected], atol=1e-8, rtol=2e-6
            ):
                raise ValueError("区間積分の面積、力、一次モーメントが解析解と一致しません")
        if sliding:
            dx = TRAVEL[step] - TRAVEL[step - 1]
            # 主面は静止、相手面は x へ平行移動。主面の外向き法線は -z。
            ratio = MU * dx / np.hypot(dx, d.case.regularization * (t[step] - t[step - 1]))
            shear = force * ratio
            # XPLT は全体座標の節点力を単精度で保存する。理論値を同じ座標で比較し、
            # 丸め後に逆回転すると法線力が接線へ混ざる量も切り分ける。
            zforce = 0.5 * np.array([force - expected, expected] * 2)
            exact_xyz = rotate(zforce[:, None] * [ratio, 0, 1], angle)
            stored = f["fs front contact", 0][step, ids].astype(float)
            rounded = rotate(exact_xyz.astype("f4").astype(float), -angle).sum(0)
            if not np.allclose(stored, exact_xyz, rtol=2e-6, atol=1e-8):
                raise ValueError(f"{job.name} の節点力が理論値と一致しません")
            reaction = nodal[ids].sum(0)
            values = [
                float(f["fs " + k, 1][step, 0, 0])
                for k in ("shear load", "normal slip", "normal slip x", "friction loss")
            ]
            expected = [abs(shear), force * abs(dx), -force * dx * np.cos(np.deg2rad(angle)), shear * dx]
            extras.update(
                step=int(step),
                travel_mm=TRAVEL[step],
                dx_mm=dx,
                nodal_component_error_N=float(abs(stored - exact_xyz).max()),
                shear_rounding_N=rounded[0] - shear,
                nodal_shear_N=reaction[0],
                exact_nodal_shear_N=shear,
                normal_slip_N_mm=values[1],
                exact_normal_slip_N_mm=expected[1],
                normal_slip_x_N_mm=values[2],
                exact_normal_slip_x_N_mm=expected[2],
                friction_loss_N_mm=values[3],
                exact_friction_loss_N_mm=expected[3],
            )
            if not np.allclose([*reaction, *values], [*rounded, *expected], rtol=2e-6, atol=1e-8):
                raise ValueError(f"接線力・滑走・散逸の不一致 {job.name} {step} {reaction} {values} {expected}")
        yield dict(
            angle_deg=angle,
            tensor_penalty=tensor,
            points=None if order else n,
            **extras,
            **({"threshold_mm2": cut} if warped else {"cut_mm": cut}),
            area_mm2=area,
            exact_area_mm2=a,
            normal_N=load,
            exact_normal_N=force,
            inferred_MPa_per_mm=pressure / gap if gap else None,
            exact_MPa_per_mm=coefficient,
            mean_MPa=load / area if area else None,
            exact_mean_MPa=force / a if a else None,
        )


def saddle_check(rows):
    """摩擦なしの鞍形面。P95 は 1 主面の平均値、解析解も同じ面積重みを使う。"""
    for angle in ANGLES:
        group = [r for r in rows if r["angle_deg"] == angle]
        metrics = ("normal_N", "mean_MPa", "moment_N_mm", "moment_y_N_mm")
        pts = [(False, j) for j in range(len(SADDLE_CUTS))]
        tests = []
        for first, second in ((2, 4), (4, 8), (8, None)):
            curves = {}
            for quantity in metrics:
                values = [r[quantity] for r in group if r["section_order"] == first]
                ref = [
                    r[quantity if second else "exact_" + quantity] for r in group if r["section_order"] == (second or 8)
                ]
                tol = 0.01 if "moment" in quantity else 0.001
                curves[quantity] = curve(
                    values, ref, 0.05, tol, "pressure" if quantity == "mean_MPa" else "transfer", pts
                )
            tests.append(dict(curves=curves, inputs_accepted=True))
        if not trend(*tests[:2])["ok"] or not all(q["ok"] for q in tests[2]["curves"].values()):
            raise ValueError(f"{angle}° 鞍形面の区間積分が収束しません")


def collect(root, path, section=False, sliding=False, warped=False):
    rows = [row for name, args in cases(section, sliding, warped) for row in measure(root / name, *args)]
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if warped:
        saddle_check(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--collect", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sliding", action="store_true", help="区間積分で摩擦・往復滑走・再接触を検査")
    mode.add_argument("--section", action="store_true", help="接触区間ごとに 2・4・8 点積分")
    mode.add_argument("--saddle", action="store_true", help="鞍形面の二つに分かれる接触域を解析解に照合")
    args = parser.parse_args()
    if args.collect:
        collect(args.root, args.collect, args.section, args.sliding, args.saddle)
    else:
        plan(args.root, args.section, args.sliding, args.saddle)
