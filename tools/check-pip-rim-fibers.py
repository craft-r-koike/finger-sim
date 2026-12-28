"""線維を加えたとき、角の応力の変化を体積・等容変形・引張成分・位置に分ける。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure_split, rim_envelope, rim_field, rim_subcells

common = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-materials.py")))
names = common["names"]
norm = np.linalg.norm


def components(F, axis, fiber, *, support, matrix, ksi, distortion):
    """等方圧は接線方向に寄与しない。Cauchy 応力テンソルを作り直さず成分を検算。"""
    J = float(np.linalg.det(F))
    if not 0 < J < np.inf or not (np.isclose(norm(axis), 1) and np.isclose(norm(fiber), 1)):
        raise ValueError("体積比が正で材料軸が単位ベクトルの点が必要です")
    n = F @ axis
    n /= norm(n)
    w = F @ fiber
    B = F @ F.T / J ** (2 / 3)
    delta = np.trace(B) - 3
    shape = B @ n
    shape -= n.dot(shape) * n
    base = shape * ((support + matrix) * J ** (-1 / 3))
    extra = shape * (support * distortion * delta / J)
    q = max(0, float(w @ w - 1))
    tensile = 2 * ksi * q**2 * np.exp(q**3) / J if ksi and q else 0.0
    tangent = tensile * w.dot(n) * (w - n.dot(w) * n)
    return dict(
        J=J,
        fiber_stretch=norm(w),
        axial_stretch=norm(F @ axis),
        isochoric_excess=delta,
        shape_shear=norm(shape),
        base_MPa=norm(base),
        distortion_MPa=norm(extra),
        fiber_MPa=norm(tangent),
        shear_MPa=norm(base + extra + tangent),
    )


def factors(model, station):
    g = model.blocks[1]
    point = np.asarray(station["local"], dtype=float)
    e = station["element"] - 1
    mix = g.transition
    if mix is None or mix.ksi <= 0 or not 0 <= e < len(g.cells) or not ((point >= 0) & (point <= 1)).all():
        raise ValueError("引張線維の移行と支持要素内の評価位置が必要です")
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    depth = g.depth_position(g.indices[e, 0] + point[2])
    value = rim_envelope._material(g, np.array([e]), point[None, None], model.profile, height)
    fraction = float(mix.at(depth))
    mu = 6 / 2.6
    return dict(
        axis=g.axis[e],
        fiber=mix.axis[e],
        support=mu * float(mix.support_scale(value[0, 0], fraction)),
        matrix=mu * fraction if mix.matrix_depth else 0,
        ksi=mix.ksi * fraction,
        distortion=g.distortion,
    )


def split(model, fields, points, i, j, reference):
    """同じ隅を参照するときも、応力を評価する要素の側を保持する。"""
    g = model.blocks[1]
    cube = np.empty((2, 2, 2, 2))
    rows = []
    for h, k in enumerate((i, j)):
        station = points[k]
        e = station["element"] - 1
        params = factors(model, station)
        fs = np.stack(
            [
                rim_field.evaluate_cells(
                    g.reference[e : e + 1], fields[r][g.cells[e : e + 1]], np.array([station["local"]])
                )[2][0]
                for r in (i, j)
            ]
        )
        scale = np.cbrt(np.linalg.det(fs))
        if not (scale > 0).all():
            raise ValueError("体積比が正でない評価位置です")
        for volume, shape, law in np.ndindex((2, 2, 2)):
            F = fs[shape] * (scale[volume] / scale[shape])
            c = components(F, **(params if law else params | {"ksi": 0}))
            cube[volume, shape, law, h] = c["shear_MPa"]
            if volume == shape:
                field = (i, j)[shape]
                material = (i, j)[law]
                old = reference[names[field], names[material], names[k]]
                for key, col in (("J", "J"), ("axial_stretch", "stretch"), ("shear_MPa", "shear_MPa")):
                    if not np.isclose(c[key], float(old[col]), rtol=1e-9, atol=1e-9):
                        raise ValueError("応力・体積・伸びの再計算が元の解と一致しません")
                rows.append(
                    dict(
                        motion=names[field],
                        material=names[material],
                        station=names[k],
                        element=e + 1,
                        fiber_fraction=params["ksi"] / 144,
                        **c,
                    )
                )
    result = pressure_split.path_terms(cube, ("volume", "isochoric", "fiber", "station"))
    change = cube[1, 1, 1, 1] - cube[0, 0, 0, 0]
    if not np.isclose(
        sum(result[k + "_MPa"] for k in ("volume", "isochoric", "fiber", "station")), change, rtol=1e-11, atol=1e-10
    ):
        raise ValueError("応力差の総和が合いません")
    return rows, dict(first=names[i], second=names[j], change_MPa=change, **result)


def tension(g, x, plan, rule, peak, budget=16384):
    """現在の全積分点で、線維方向の変形と線維エネルギーを調べる。"""
    mix = g.transition
    if mix is None or mix.ksi <= 0:
        raise ValueError("線維を含むモデルが必要です")
    first = int(np.searchsorted(plan.element, mix.first))
    if not np.all(plan.element[first:] >= mix.first) or not np.all(plan.element[:first] < mix.first):
        raise ValueError("積分区画と移行域が対応しません")
    energy = np.zeros(len(g.cells))
    volume = np.zeros_like(energy)
    active = np.zeros_like(energy)
    stretch = np.zeros_like(energy)
    length = max(1, budget // int(rule[-1]) ** 3)
    for start in range(first, len(plan.element), length):
        sel = slice(start, start + length)
        ids = plan.element[sel]
        grad, dv, xi, _ = rim_subcells.interpolate(g, plan, rule, sel)
        u = x[g.cells[ids]] - g.reference[ids]
        F = np.eye(3) + (u - u[:, :1]).transpose(0, 2, 1)[:, None] @ grad
        fraction = mix.at(g.depth_position(g.indices[ids, 0, None] + (1 + xi[..., 2]) / 2))
        w = (F @ mix.axis[ids, None, :, None])[..., 0]
        q = (w * w).sum(-1)
        W = fraction * (mix.ksi / 3) * np.expm1(np.maximum(0, q - 1) ** 3)
        np.add.at(energy, ids, (W * dv).sum(1))
        np.add.at(volume, ids, dv.sum(1))
        np.add.at(active, ids, (dv * (q > 1)).sum(1))
        np.maximum.at(stretch, ids, np.sqrt(q.max(1)))
    if not np.isfinite(energy).all() or not np.allclose(
        volume[mix.first :], g.volume[mix.first :].sum(1), rtol=1e-9, atol=1e-18
    ):
        raise ValueError("線維のエネルギーまたは区画の体積が不正です")
    k = int(energy.argmax())
    return dict(
        volume_mm3=volume.sum(),
        tensile_fraction=active.sum() / volume.sum(),
        energy_N_mm=energy.sum(),
        max_stretch=stretch.max(),
        most_energy_element=k + 1,
        most_energy_N_mm=energy[k],
        peak_element=peak + 1,
        peak_energy_N_mm=energy[peak],
        peak_max_stretch=stretch[peak],
    )


def inputs(a):
    root = a.study
    source = root / "diagnostic.json"
    head = json.loads(source.read_text())
    solver = common["solver"]
    io = common["contact"]
    details = head["partition"]
    if (
        head.get("diagnostic_only") is not True
        or set(head["files"]) != {"witnesses.csv", "effects.csv", "bounds.csv"}
        or any(worker.digest(root / f) != sha for f, sha in head["files"].items())
    ):
        raise ValueError("共通区画の診断と出力が一致しません")
    parent = solver["api"]["read"](a.parent)
    (plan, members), depth, ordered = common["shared_rule"](parent, a.case, details["ratio"])
    if details != plan.signature() or members != head["members"] or depth != head["depth"]:
        raise ValueError("積分区画か元の解の組合せが違います")
    signature = dict(details, members=members)
    points = head["witnesses"]
    reference = {(q["motion"], q["material"], q["station"]): q for q in io["read"](root / "witnesses.csv")}
    ranges = io["read"](root / "bounds.csv")
    if len(reference) != 64 or len(ranges) != 4 or len(points) != 4:
        raise ValueError("材料の交差試験が不足しています")
    return SimpleNamespace(
        root=root,
        head=head,
        source=source,
        plan=plan,
        signature=signature,
        parent=parent,
        points=points,
        reference=reference,
        ranges=ranges,
        ordered=ordered,
    )


def motion(study, i):
    root, head, parent = study.root, study.head, study.parent
    points, ranges, signature = study.points, study.ranges, study.signature
    solver = common["solver"]
    base, wall, check = study.ordered[i]
    code = names[i]
    m, x, mu, params, info = common["basis"]["load"](parent, wall, base, check)
    row = ranges[i]
    if (
        row["material"] != code
        or row["source"] != worker.digest(root / code / "diagnostic.json")
        or params != head["configuration"][i]
        or int(row["element"]) != points[i]["element"]
        or not np.isclose(float(row["envelope_lower_MPa"]), points[i]["shear_MPa"], rtol=1e-9, atol=1e-9)
    ):
        raise ValueError("共通区画の解か最大位置が一致しません")
    report, y, nu = solver["replay_data"](root / code, info, params, head["rules"], x, mu, signature)
    if report["violations"] or not 0 <= report["steps"] <= 32:
        raise ValueError("元の解の検査が不合格です")
    return m, y, nu, params


def local_shape(F, axis):
    """微小球を写す線形写像。主伸長比は大きい順で、体積、角度、材料軸でも照合する。"""
    F = np.asarray(F, float)
    axis = np.asarray(axis, float)
    if (
        F.shape != (3, 3)
        or axis.shape != (3,)
        or not np.isfinite(F).all()
        or not np.isclose(norm(axis), 1, rtol=0, atol=1e-9)
    ):
        raise ValueError("3方向の変形勾配と単位材料軸が必要です")
    J = float(np.linalg.det(F))
    if not 0 < J < np.inf:
        raise ValueError("要素内の体積比が正でない変形です")
    u, L, v = np.linalg.svd(F)
    if not (
        np.isclose(J, L.prod(), rtol=1e-10, atol=1e-12)
        and np.allclose((u * L) @ v, F, rtol=1e-10, atol=1e-12)
        and np.allclose(F.T @ F, v.T @ (L[:, None] ** 2 * v), rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("主伸長比から元の変形を復元できません")
    return dict(
        J=J,
        F=F.tolist(),
        axis=axis.tolist(),
        stretches=L.tolist(),
        stretch=float(norm(F @ axis)),
        min_direction=v[2].tolist(),
        min_after=u[:, 2].tolist(),
        excess=float(np.sum(L**2) * J ** (-2 / 3) - 3),
    )


def profiles(m, y, points, source, code):
    g = m.blocks[1]
    result = {}
    for station, p in zip(names, points, strict=True):
        i = p["element"] - 1
        X, x, F, _ = rim_field.evaluate_cells(g.reference[i : i + 1], y[g.cells[i : i + 1]], np.array([p["local"]]))
        data = local_shape(F[0], g.axis[i])
        r = source[code, code, station]
        if (
            int(r["element"]) != i + 1
            or not np.allclose(X[0], p["reference_mm"], atol=1e-11, rtol=0)
            or any(not np.isclose(data[k], float(r[k]), rtol=1e-10, atol=1e-11) for k in ("stretch", "J"))
            or (code == station and not np.allclose(x[0], p["current_mm"], atol=1e-11, rtol=0))
        ):
            raise ValueError("せん断の検算位置と変形勾配が対応していません")
        result[station] = dict(**data, element=i + 1, reference_mm=X[0].tolist(), current_mm=x[0].tolist())
    return result


def run(a):
    study = inputs(a)
    io = common["contact"]
    head, plan, points, reference = study.head, study.plan, study.points, study.reference
    fields, stations, effects, active = [], [], [], []
    geometry = {}
    for i, code in enumerate(names):
        m, y, _, _ = motion(study, i)
        fields.append(y)
        geometry[code] = profiles(m, y, points, reference, code)
        if i >= 2:
            values, result = split(m, fields, points, i - 2, i, reference)
            stations.extend(values)
            effects.append(result)
            for j in (i - 2, i):
                stats = tension(m.blocks[1], fields[j], plan, head["rules"][1], points[j]["element"] - 1)
                active.append(dict(material=code, motion=names[j], **stats))
            print(
                code,
                result["change_MPa"],
                result["volume_MPa"],
                result["isochoric_MPa"],
                result["fiber_MPa"],
                result["station_MPa"],
                flush=True,
            )
        del m
    a.out.mkdir(parents=True)
    jobs.save(a.out / "geometry.json", geometry)
    files = {"geometry.json": worker.digest(a.out / "geometry.json")}
    for f, rows in [("stations", stations), ("effects", effects), ("tension", active)]:
        dst = a.out / (f + ".csv")
        io["write"](dst, rows)
        files[dst.name] = worker.digest(dst)
    jobs.save(
        a.out / "diagnostic.json",
        dict(diagnostic_only=True, source=worker.digest(study.source), partition=plan.signature(), files=files),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(a.case) != 4 or a.out.exists():
        p.error("4組の元の格子・解・検査記録と新しい出力先を指定してください")
    run(a)


if __name__ == "__main__":
    main()
