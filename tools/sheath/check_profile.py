"""行列構造の拡張前後で XML と共通時刻の状態を突き合わせる。"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fingersim.fem import worker, xplt


def load(directory):
    record = json.loads((directory / "worker.json").read_bytes())
    inp = directory / "input/model.feb"
    model = ET.parse(inp)
    if worker.digest(inp) != json.loads((directory / "case.json").read_bytes())["input_sha256"]:
        raise ValueError("入力不一致")
    path = directory / "raw/solve.xplt"
    if worker.digest(path) != record["files"]["solve.xplt"]:
        raise ValueError("一次出力不一致")
    t = xplt.saved_times(path)
    f = xplt.read(path, t)
    keys = list(model.find("Contact"))
    idx = next(i for i, c in enumerate(keys) if c.get("name") == "sheath_fdp")
    force = f["fs normal load", 2 * idx + 1][:, :, 0].sum(1, dtype=float)
    return model, t, f["displacement", 0], force, record


def compare(baseline, extended):
    a, t, x, f, left = load(baseline)
    b, u, y, g, right = load(extended)
    changed = []
    for pair in b.find("Contact"):
        if pair.get("type") == "refined-sliding-elastic":
            changed.append(pair.get("name"))
            pair.set("type", "sliding-elastic")
    if len(changed) != 4 or ET.tostring(a.getroot()) != ET.tostring(b.getroot()):
        raise ValueError("変化が行列構造以外にもあります")
    if left["binary_sha256"] != right["binary_sha256"] or left["threads"] != right["threads"] or right["returncode"]:
        raise ValueError("比較の前提が不成立です")
    common, i, j = np.intersect1d(t, u, return_indices=True)
    if common.size != len(t) or (not left["returncode"] and len(u) != len(t)):
        raise ValueError("比較時刻の相違")
    return dict(
        original_solver_exit=left["returncode"],
        extended_solver_exit=right["returncode"],
        common_states=len(t),
        last_common_ms=common[-1] * 1000.0,
        original_sha256=left["files"]["solve.xplt"],
        extended_sha256=right["files"]["solve.xplt"],
        max_abs_displacement_change_mm=float(np.abs(x[i] - y[j]).max()),
        max_abs_fdp_contact_change_N=float(np.abs(f[i] - g[j]).max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("labels", nargs="+", choices=["D", "E", "F"])
    args = p.parse_args()
    report = {}
    for label in args.labels:
        report[label] = compare(args.root / label, args.root / "matrix" / label)
        print(label, report[label], flush=True)
    args.target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
