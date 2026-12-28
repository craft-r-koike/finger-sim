"""共通区画での支持層全域最大、同じ材料点の微小球、釣り合いの影響を比較する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker

here = Path(__file__).resolve().parent
shape = runpy.run_path(str(here / "check-pip-rim-shape.py"))
common = shape["common"]
names = common["names"]


def check(value, expected):
    if not np.allclose(np.asarray(value, float), np.asarray(expected, float), rtol=1e-9, atol=1e-10):
        raise ValueError("元の釣り合い、材料、変形または評価点と一致しません")


def take(root, required):
    f = root / "diagnostic.json"
    h = json.loads(f.read_text())
    if (
        h.get("diagnostic_only") is not True
        or h.get("violations")
        or set(h["files"]) != set(required.split())
        or any(worker.digest(root / q) != code for q, code in h["files"].items())
    ):
        raise ValueError(f"独立検査またはファイルの照合が不一致です {root}")
    return h, worker.digest(f)


def rows(root, part, n):
    def convert(s):
        if s in names or s.startswith("gauss") or (len(s) == 64 and s.isalnum()):
            return s
        return float(s)

    with (root / (part + ".csv")).open(newline="") as f:
        result = [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if len(result) != n:
        raise ValueError(f"{part} の組数が異なります")
    return result


def unique(rows, keys):
    r = {tuple(row[k] for k in keys.split()): row for row in rows}
    if len(r) != len(rows):
        raise ValueError("同じ条件の重複です")
    return r


def geometry_audit(raw, ref, witness):
    """勾配・軸・主方向と体積を同じ材料点で再検算する。固有ベクトルの符号に依存しない。"""
    s = shape["fibers"]["local_shape"](raw["F"], raw["axis"])
    for k in ("stretches", "stretch", "J", "excess"):
        check(raw[k], s[k])
    for k in ("stretch", "J", "element"):
        check(raw[k], ref[k])
    for k in ("element", "reference_mm"):
        check(raw[k], witness[k])
    v, u = map(np.asarray, (raw["min_direction"], raw["min_after"]))
    F = np.asarray(raw["F"])
    check(np.linalg.norm(v), 1)
    check(np.linalg.norm(u), 1)
    check(F @ v, u * s["stretches"][-1])
    check(F.T @ u, v * s["stretches"][-1])


def study(folder, fiber):
    h, key = take(folder, "bounds.csv witnesses.csv effects.csv")
    f, hash_f = take(fiber, "geometry.json stations.csv effects.csv tension.csv")
    if f["source"] != key or f["partition"] != h["partition"]:
        raise ValueError("引張線維または材料の照合に使った入力が異なります")
    first = h["configuration"][0]["settings"]
    if (
        first["resample_wall"] not in (3, 4)
        or first["step"] != 60
        or first["distortion"] != 0.25
        or len(h["configuration"]) != 4
    ):
        raise ValueError("姿勢、材料条件または初期係数を確認してください")
    limits = rows(folder, "bounds", 4)
    witnesses = rows(folder, "witnesses", 64)
    values = rows(folder, "effects", 5)
    agents = rows(fiber, "effects", 2)
    tensions = rows(fiber, "tension", 4)
    portions = rows(fiber, "stations", 16)
    points = h["witnesses"]
    motions = json.loads((fiber / "geometry.json").read_text())
    links = unique(witnesses, "motion material station")
    signals = unique(portions, "motion material station")
    unique(tensions, "material motion")
    unique(agents, "first second")
    tau = np.empty((4, 4, 4))
    for i, j, k in np.ndindex(tau.shape):
        a, b, c = names[i], names[j], names[k]
        p = links[a, b, c]
        tau[i, j, k] = p["shear_MPa"]
        q = motions[a][c]
        if i == j:
            geometry_audit(q, p, points[k])
        if i == j == k:
            row = limits[i]
            if (
                row["material"] != a
                or row["source"] != worker.digest(folder / a / "diagnostic.json")
                or [row["central"], row["support"]] != h["rules"]
                or not 0 <= row["steps"] <= 32
                or not 0 < row["bond_min_lower_J"]
                or not 0 <= row["force_residual_N"] < 1e-9
                or not 0 <= row["envelope_upper_MPa"] - row["envelope_lower_MPa"] <= 1.00001e-4
            ):
                raise ValueError("元の釣り合いまたはせん断の区間が許容外です")
            check(row["envelope_lower_MPa"], p["shear_MPa"])
            check(row["witness_J"], q["J"])
            check(row["element"], q["element"])
            check(q["current_mm"], points[k]["current_mm"])
        if (i & 1) == (j & 1) == (k & 1):
            line = signals[a, b, c]
            check(line["shear_MPa"], p["shear_MPa"])
            check(line["isochoric_excess"], q["excess"])
        check(p["J"], q["J"])
        check(p["element"], q["element"])
    a = unique(values, "first second")
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
        row = a[names[i], names[j]]
        for k, val in common["partition"](tau, i, j).items():
            if not isinstance(val, str):
                check(row[k], val)
    for row in agents:
        i, j = (names.index(row[k]) for k in ("first", "second"))
        if (i, j) not in ((0, 2), (1, 3)):
            raise ValueError("線維のみを切り替えた比較が必要です")
        change = tau[j, j, j] - tau[i, i, i]
        check(row["change_MPa"], change)
        check(sum(row[k + "_MPa"] for k in ("volume", "isochoric", "fiber", "station")), change)
    return dict(
        id=key,
        fiber=hash_f,
        tip=first["tip"],
        shapeDepth=first["shape_depth"],
        wall=first["wall_depth"],
        distal=first["resample_wall"] == 4,
        ratio=h["partition"]["ratio"],
        regions=h["partition"]["regions"],
        rules=[int(r[-1]) for r in h["rules"]],
        depth=h["depth"],
        limits=limits,
        geometry=motions,
        values=values,
        agents=agents,
        tension=tensions,
        portions=portions,
        points=points,
        witnesses=witnesses,
        changes=[],
    )


def change(index, root):
    h, checksum = take(
        root,
        "effects.csv responses.csv contacts.csv witnesses.csv stations.csv multipliers.npy positions.npy bounds.csv",
    )
    data = index[h["source"]]
    code = h["material"]
    dist = h["distortion"]
    a, b = rows(root, "bounds", 2)
    (e,) = rows(root, "effects", 1)
    key = data["limits"][names.index(code)]
    if (
        any(q["material"] == code and q["coefficient"] == dist for q in data["changes"])
        or a["distortion"] != 0.25
        or b["distortion"] != dist
        or dist == 0.25
        or not 0 <= h["steps"] <= 32
        or not 0 <= b["force_residual_N"] < 1e-9
        or b["bond_min_lower_J"] <= 0
    ):
        raise ValueError("等容係数の交換に不備があります")
    for k in ("envelope_lower_MPa", "p2_p95_MPa", "element", "witness_J"):
        check(a[k], key[k])
    r = unique(rows(root, "stations", 8), "law motion station")
    cube = np.empty((2, 2, 2))
    for pos in np.ndindex(cube.shape):
        cube[pos] = r[tuple(dist if j else 0.25 for j in pos)]["shear_MPa"]
    for k, x in shape["effects"](cube).items():
        check(e[k], x)
    check(a["envelope_lower_MPa"], e["first_MPa"])
    check(b["envelope_lower_MPa"], e["second_MPa"])
    data["changes"].append(dict(id=checksum, material=code, coefficient=dist, steps=h["steps"], effects=e, peak=b))


def build(materials, changes):
    index = {}
    keys = set()
    for folder, fiber in materials:
        data = study(folder, fiber)
        k = (data["tip"], data["distal"], tuple(data["rules"]), data["ratio"])
        if data["id"] in index or k in keys:
            raise ValueError("条件が重複しています")
        index[data["id"]] = data
        keys.add(k)
    for path in changes:
        change(index, path)
    return list(index.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, nargs=2, action="append", metavar=("MATERIALS", "FIBERS"), required=True)
    p.add_argument("--shape", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = build(a.study, a.shape)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html, css, js = [(here / "pip-diagnostics" / ("rim-stress." + s)).read_text() for s in ("html", "css", "js")]
    doc = html.replace("/* style */", css).replace("/* script */", js).replace("/* data */", raw)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "index.html").write_text(doc)
    audit = [dict(materials=d["id"], fibers=d["fiber"], shapes=[c["id"] for c in d["changes"]]) for d in data]
    (a.out / "inputs.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(len(data), "studies", len(data) * 64, "witnesses", len(a.shape), "sensitivity runs")


if __name__ == "__main__":
    main()
