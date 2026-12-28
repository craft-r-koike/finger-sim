"""同一の初期形状で、支持層の最大せん断応力の変化を場と積分位置に分ける。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import rim_field

field = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-field.py")))
gradient = field["gradient"]
checks = field["checks"]


def get(parent, path, bases, verified):
    info = json.loads((path / "source.json").read_text())
    base = bases[info["source"]]
    original = json.loads((base / "source.json").read_text())
    ((minimum, _),) = gradient["local_case"](path, {}, False, walls=verified, bases=bases)
    if (
        info["violations"]
        or not minimum["accepted"]
        or info["parent_fields"] != parent[2]["hashes"]["fields.npz"]
        or info["parent_xplt"] != parent[2]["parent"]["xplt_sha256"]
        or info["parent"] != parent[0].key
        or info["steps"] != original["indices"]
        or len(info["steps"]) != 1
        or minimum["angle_deg"] != 90
        or minimum["phase"] != "flexion"
    ):
        raise ValueError("同じ親の屈曲90度で検査に合格した解に限ります")
    args = checks["model_options"](original)
    if args != checks["model_options"](info):
        raise ValueError("切り出した格子の条件が異なります")
    model = field["api"]["Refined"](parent, **args)
    with np.load(base / "fields.npz", allow_pickle=False) as f:
        for k, ref in (("reference", model.X), ("grid", model.grid), ("mount", model.mount)):
            if not np.array_equal(f[k], ref):
                raise ValueError("初期形状が変わりました")
    (r,) = field["table"](path / "responses.csv")
    x = np.load(path / "positions.npy", allow_pickle=False)[0]
    keys = dict(checks["DEFAULTS"]) | args
    keys.update(step=info["steps"][0])
    contact = dict(info["conditions"])
    if contact.pop("layers") != len(model.mount) - 1:
        raise ValueError("壁の全厚を探索してください")
    keys["first_column"] = model.columns[model.rim - contact.pop("columns")]
    if keys.get("resample_wall"):
        keys["shape_depth"] = keys.get("shape_depth") or keys["tip_depth"]
    keys["contact"] = contact
    return (model, x, float(r["support_max_shear_MPa"])), keys, minimum["source"]


def compare(left, right):
    (a, x, pa), ak, i = left
    (b, y, pb), bk, j = right
    ak, bk = field["depth_pair"](ak, bk)
    axes = {k for k in set(ak) | set(bk) if ak.get(k) != bk.get(k)}
    if len(axes) != 1 or not axes <= {
        "tip",
        "tip_depth",
        "tendon_depth",
        "width",
        "length",
        "contact_split",
        "interior",
    }:
        raise ValueError(f"格子以外の条件または複数の条件が異なります {sorted(axes)}")
    key = axes.pop()
    if ak[key] >= bk[key]:
        raise ValueError("分割を増やす順に指定してください")
    first = rim_field.probe_grid(a, b, x, y, pa)
    second = rim_field.probe_grid(b, a, y, x, pb)
    field["check"](first["volume_mm3"], second["volume_mm3"], "volume_mm3")
    pair = dict(first=i, second=j, axis=key, low=ak[key], high=bk[key])
    return (
        dict(**pair, **rim_field.peak_split(first, second)),
        [dict(**pair, grid=source, **s) for source, s in ((i, first), (j, second))],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    for name in ("bases", "wall", "verified"):
        p.add_argument("--" + name, nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(a.wall) < 2 or a.out.exists():
        p.error("複数の格子と新しい出力先が必要です")
    parent = field["api"]["read"](a.parent)
    bases = {worker.digest(d / "source.json"): d for d in a.bases}
    verified = gradient["wall_index"](a.verified)
    prev = None
    summary, detail = [], []
    for path in a.wall:
        trial = get(parent, path, bases, verified)
        if prev is not None:
            result, rows = compare(prev, trial)
            summary.append(result)
            detail.extend(rows)
            print(
                result["axis"],
                result["low"],
                result["high"],
                result["delta_MPa"],
                result["deformation_MPa"],
                result["stations_MPa"],
                flush=True,
            )
        prev = trial
    a.out.mkdir(parents=True)
    files = {}
    for name, rows in (("peak-split.csv", summary), ("peak-fields.csv", detail)):
        file = a.out / name
        with file.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        files[name] = worker.digest(file)
    (a.out / "checks.json").write_text(json.dumps(dict(parent=parent[0].key, files=files), indent=2) + "\n")


if __name__ == "__main__":
    main()
