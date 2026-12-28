"""幅方向に追加した節点の拘束を変えた9往復を、一つのオフライン画面で比較する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker

root = Path(__file__).resolve().parent
study = runpy.run_path(str(root / "check-pip-coupled-release.py"))
names = [str(k) for k in study["modes"]]
columns = ["parent", *(f"release{k}" for k in names[1:])]
sides = ("a3_side", "inside", "fds_side")
inputs = ("release-trials.csv", "release-effects.csv")


def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def controls(table):
    """同一入力・同一積分次数の単独検査を通った全8条件と幅細分前の対照を求める。"""
    if [r["mode"] for r in table] != names or len({(r["parent"], r["xplt"], r["order"]) for r in table}) != 1:
        raise ValueError("同一の親に対する拘束条件が揃っていません")
    if len({r["trial"] for r in table}) != 9 or len({r["source"] for r in table}) != 9:
        raise ValueError("試行が重複しています")
    for r in table:
        if (
            r["anchor"] != "all"
            or r["cycle"] != "True"
            or r["accepted"] != "True"
            or r["failures"]
            or r["fdp_axis"] != "parent"
            or float(r["scale"]) != 1.0
            or int(r["states"]) != 205
            or any(int(r[k]) != 1 for k in "a3_t a3_c a3_l fds_t fds_w fds_l fdp_t fdp_l".split())
            or int(r["fdp_w"]) != (1 if r["mode"] == "parent" else 2)
        ):
            raise ValueError("拘束以外の条件が変わったか、単独検査に通っていません")
        proof = (r[k] for k in ("tie_peak_N", "tie_gap_mm", "full_balance_N", "tie_work_N_mm"))
        if r["mode"] not in ("parent", "7") and not all(math.isfinite(float(v)) for v in proof):
            raise ValueError("拘束を検査した結果がありません")
    return {k: table[0][k] for k in ("parent", "xplt", "order")}


def curve(table, key):
    if len(table) != 181:
        raise ValueError(f"{key} の姿勢数が違います")
    y = np.array([[float(r[k]) if r[k] else np.nan for r in table] for k in columns])
    pressure = key.endswith("_p95_MPa")
    points = []
    for j, (r, check) in enumerate(zip(table, study["compare"](y, key), strict=True)):
        if (
            int(r["index"]) != 24 + j
            or r["phase"] != ("flexion" if j <= 90 else "extension")
            or abs(float(r["angle_deg"]) - min(j, 180 - j)) > 1e-8
            or not math.isfinite(float(r["angle_deg"]))
            or r["peak"] != str(check["peak"])
            or int(r["available"]) != check["available"]
        ):
            raise ValueError(f"{key} の姿勢または最大差の位置が不正です")
        row = {}
        for k in table[0]:
            if k in ("quantity", "index", "phase", "angle_deg", "peak", "available"):
                continue
            if k.startswith("face_"):
                if pressure:
                    name = k.removeprefix("face_")
                    v = int(r[k]) if r[k] else None
                    if (v is None) != (check[columns[names.index(name)]] is None) or (v is not None and v < 0):
                        raise ValueError("主面と面圧が対応しません")
                    row[k] = v
                elif r[k]:
                    raise ValueError("主面は面圧にだけ対応します")
                continue
            v = float(r[k]) if r[k] else None
            want = check.get(k)
            if (v is None) != (want is None) or (
                v is not None and not math.isclose(v, want, rel_tol=1e-11, abs_tol=1e-13)
            ):
                raise ValueError(f"{key} の拘束差 {k} が一致しません")
            row[k] = v
        if not set(check) <= set(r) or (pressure and any("face_" + k not in row for k in names)):
            raise ValueError("必要な検算欄が欠けています")
        points.append(row)
    return points


def build(folder):
    files = {k: worker.digest(folder / k) for k in inputs}
    if files != json.loads((folder / "checks.json").read_text()):
        raise ValueError("検査時のCSVと一致しません")
    trials = read(folder / inputs[0])
    parent = controls(trials)
    records = read(folder / inputs[1])
    if set(r["quantity"] for r in records) != set(study["quantities"]):
        raise ValueError("出力対象の測定値が揃っていません")
    curves = {k: curve([r for r in records if r["quantity"] == k], k) for k in study["quantities"]}
    for key in study["keys"]:
        for p, area, load in zip(*(curves[key + q] for q in ("_p95_MPa", "_area_mm2", "_normal_N")), strict=True):
            for k in columns:
                if (
                    area[k] < 0
                    or load[k] < 0
                    or (area[k] == 0) != (p[k] is None)
                    or (area[k] == 0 and load[k] != 0)
                    or (p[k] is not None and p[k] < 0)
                ):
                    raise ValueError(f"{key} の非接触の扱いが不正です")
    return dict(origin=parent, files=files, curves=curves, trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = build(args.release)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html, css, js = [(root / "pip-diagnostics" / ("release." + suffix)).read_text() for suffix in ("html", "css", "js")]
    page = html.replace("/* style */", css).replace("/* script */", js).replace("/* payload */", payload)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "index.html").write_text(page)
    (args.out / "inputs.json").write_text(
        json.dumps({"parent": data["origin"], "files": data["files"]}, indent=2) + "\n"
    )
    print(len(data["trials"]), "trials", len(data["curves"]), "curves", len(data["curves"]["a3_strain"]), "steps")


if __name__ == "__main__":
    main()
