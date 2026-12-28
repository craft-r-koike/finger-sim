"""端面運動と初期形状を固定した局所立体。支持圧と材料の圧縮応力を同じ面で照合。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.bone_control import control
from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.pressure import pressure_interval
from fingersim.fem.pip.traction import Skin, accumulate, reduce_fields

strip = runpy.run_path(str(Path(__file__).with_name("check-pip-strip.py")))
window = strip["window"]


def trace(patch, x, stiffness, order, whole_order, first, columns):
    pts = strip["quad"]["sections"](x[patch.faces], patch.triangles, order, patch.radius, mapping=True)
    if not len(pts):
        return dict(samples=0, faces=0, p95_MPa=None, face=None)
    primary = pts[:, 4].astype(int)
    ids, idx = np.unique(primary, return_inverse=True)
    if not np.array_equal(primary, pts[:, 4]) or primary.min() < 0 or primary.max() >= len(patch.faces):
        raise ValueError("接触した面を特定できません")
    # 厚み方向の最初の層の下面。線維軸は親材料のまま、面の向きを外向きにする。
    cells = patch.cells[ids, ::-1]
    if not np.array_equal(cells[:, 4:], patch.faces[ids]):
        raise ValueError("接触面と隣接要素が一致しません")
    skin = Skin(patch.X[cells], x[cells], patch.axis[ids], np.tile([6.0, 0.3, 144.0], (len(ids), 1)))
    result = accumulate(skin, idx, *pts[:, :2].T, pts[:, 2], stiffness[primary] * pts[:, 3], order=whole_order)
    rank = pressure_interval(result["active_mm2"], result["load_N"])
    picked = rank["face_id"] - 1
    a, b = np.unravel_index(ids[picked], np.subtract(patch.grid.shape[1:], 1))
    row = dict(samples=len(pts), faces=len(ids), p95_MPa=rank["p95_MPa"], face=a * columns + first + b + 1)
    for prefix, selector in (("all", slice(None)), ("rank", picked)):
        row.update({prefix + "_" + k: v for k, v in reduce_fields(result, selector).items()})
    return row


def require_replay(row, data):
    if bool(row["face_id"]) != bool(data["samples"]):
        raise ValueError("接触の有無が不一致です")
    if data["samples"] and (
        int(row["face_id"]) != data["face"]
        or any(
            not np.isclose(float(row[key]), data[name], rtol=1e-9, atol=1e-10)
            for key, name in (
                ("area_mm2", "all_active_mm2"),
                ("load_N", "all_load_N"),
                ("face_area_mm2", "rank_active_mm2"),
                ("face_load_N", "rank_load_N"),
                ("p95_MPa", "p95_MPa"),
            )
        )
    ):
        raise ValueError("再積分が解の面圧と一致しません")


def rows(ref, folder, whole_order, orders):
    meta = json.loads((folder / "source.json").read_text())
    cfg = meta["conditions"]
    c = ref.case
    if (
        meta["parent"] != ref.source
        or meta["steps"] != list(range(len(c.times)))
        or c.mu != 0
        or c.layer_spacing != "uniform"
        or cfg["parent"] != c.key
        or cfg["parent_xplt_sha256"] != ref.source["xplt_sha256"]
        or cfg["order"] not in orders
        or cfg["material"] != "inherited"
    ):
        raise ValueError("同じ親の登録済み条件と全指定姿勢を使ってください")
    first, end = window["span_indices"](ref, cfg["span"])
    coarse = ref.grid[:, :, first : end + 1]
    d, _ = window["build"](ref, cfg["span"], c.layers, "uniform")
    if (
        material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or not c.tensor_penalty
        or c.contact_points != 4
        or float(d.contact[0].findtext("penalty")) != 21 / c.layers
    ):
        raise ValueError("材料または剛性の定義が不正です")
    parts, pn = cfg["bone_parts"], cfg["pn"]
    if parts == 1 and pn:
        raise ValueError("平面分割と曲面補間が不整合です")
    bone = bones()[0] if parts == 1 else control(parts, pn).bone
    factors = tuple(cfg[k] for k in ("depth", "width", "length"))
    patch = strip["Patch"](
        coarse,
        bone.vertices[bone.faces],
        factors,
        order=cfg["order"],
        radius=float(d.contact[0].findtext("search_radius")),
    )
    if list(patch.shape) != meta["grid"]:
        raise ValueError("支持面と材料の分割数が一致しません")
    with (folder / "strip.csv").open() as f:
        table = list(csv.DictReader(f))
    audit = json.loads((folder / "audit.json").read_text())
    factors = patch.factors
    n = factors[2]
    cols = ref.load.shape[2] * n
    boundaries = np.stack(
        [
            strip["refine"]((coarse + u[:, :, first : end + 1])[:, :, [0, -1]], (factors[0], factors[1], 1))
            for u in ref.displacement
        ]
    )
    if len(table) != len(c.times) * len(meta["penalties"]) or set(audit) != {str(float(k)) for k in meta["penalties"]}:
        raise ValueError("局所試験の姿勢または倍率に過不足があります")
    for k in sorted(meta["penalties"]):
        path = folder / f"positions-{k:g}.npy"
        saved = np.load(path, mmap_mode="r", allow_pickle=False)
        digest = worker.digest(path)
        if saved.shape != (len(c.times), *patch.shape) or not np.allclose(
            saved[:, :, :, [0, -1]], boundaries, atol=1e-11, rtol=0
        ):
            raise ValueError("両端の位置が親の材料点と一致しません")
        accepted = audit[str(float(k))]["checks"]["accepted"]
        previous = [r for r in table if float(r["penalty"]) == k]
        if len(previous) != len(c.times):
            raise ValueError("指定時刻または倍率が一致しません")
        for i, row in enumerate(previous):
            if (
                int(row["step"]) != i
                or float(row["time"]) != c.times[i]
                or float(row["angle_deg"]) != c.angles[i]
                or row["accepted"] != str(accepted)
                or any(str(value) != row[key] for key, value in cfg.items())
            ):
                raise ValueError("親、材料、倍率または姿勢が不一致です")
            if i < c.preload:
                continue
            x = saved[i].reshape(-1, 3)
            if not np.isfinite(x).all():
                raise ValueError("節点位置が非有限です")
            # 保存した変形を支配式に戻し、切断端以外の節点での力の不釣り合いを再検査する。
            state = patch.evaluate(x, k, tangent=False)
            if not 0 <= state.error < 1e-9:
                raise ValueError("保存した変形が力の釣り合いを満たしません")
            for order in orders:
                result = trace(patch, x, patch.stiffness * k, order, whole_order, first * n, cols)
                if order == cfg["order"]:
                    require_replay(row, result)
                yield dict(
                    id=folder.name,
                    xplt_sha256=cfg["parent_xplt_sha256"],
                    positions_sha256=digest,
                    depth=factors[0],
                    width=factors[1],
                    length=factors[2],
                    penalty=k,
                    bone_parts=parts,
                    pn=pn,
                    accepted=accepted,
                    residual_N=state.error,
                    step=("f" if i <= c.angles.argmax() else "e") + f"{c.angles[i]:g}",
                    angle_deg=c.angles[i],
                    contact="p1_dorsal",
                    order=order,
                    whole_order=whole_order,
                    solver_p95_MPa=row["p95_MPa"],
                    solver_face=row["face_id"],
                    solver_load_N=row["load_N"],
                    solver_area_mm2=row["area_mm2"],
                    **result,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--orders", nargs="+", choices=(2, 4, 8), type=int, default=[4, 8])
    p.add_argument("--whole-order", choices=(4, 8, 16), type=int, default=8)
    a = p.parse_args()
    if len(set(a.orders)) != len(a.orders) or len({f.name for f in a.folders}) != len(a.folders):
        p.error("重複した次数または試行です")
    ref = window["read_reference"](a.parent)
    a.out.mkdir(parents=True, exist_ok=False)
    for folder in a.folders:
        data = list(rows(ref, folder, a.whole_order, a.orders))
        keys = list(dict.fromkeys(k for r in data for k in r))
        with (a.out / (folder.name + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, keys, lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        print(folder.name, len(data), max(r["residual_N"] for r in data), flush=True)


if __name__ == "__main__":
    main()
