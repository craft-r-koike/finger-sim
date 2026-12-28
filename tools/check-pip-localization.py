"""中央索の停止縁近位で、立体の解と応力を読む材料位置を別々に入れ替える。

層数を変えると、最も表面に近い Gauss 点までの距離も変わる。
Cauchy 応力や J を補間せず、各材料点で変位の形状関数微分から求め直す。
"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip import constitutive
from fingersim.fem.pip.localization import CORNERS, Band, compare


def band(path):
    read = runpy.run_path(str(Path(__file__).with_name("check-pip-concentration.py")))["read"]
    d, f, info = read(path)
    c = d.case
    if c.volar or not c.layers or c.central_grid != "nested" or info["returncode"]:
        raise ValueError("完走した入れ子状の中央索立体を指定してください")
    s = d.sheets["central"]
    h, ny, nx = np.subtract(s.nodes.shape, 1)
    end = nx - c.footprint_cells
    start = end - 4 * 2**c.level
    grid = s.nodes[:, :, start : end + 1] - 1
    # 頂点の番号を XML と独立に組み、隣の組織や付着層を混ぜていないことを確認。
    nodes = np.stack([grid[z : z + h, y : y + ny, x : x + end - start] for x, y, z in (CORNERS + 1) // 2], -1)
    records = d.mesh.find("Elements[@name='central']")
    ids = np.asarray([e.text.split(",") for e in records], int).reshape(h, ny, nx, 8) - 1
    if not np.array_equal(ids[:, :, start:end], nodes):
        raise ValueError("中央索の停止縁と要素番号が異なります")
    points = d.pieces["central"][0][nodes]
    motion = np.stack([f["displacement", 0][i, nodes] for i in d.base_indices]).astype(float)
    params = constitutive.material(d.mat.find("material[@name='central']"))
    states = [
        (
            "preload" if k < c.preload else "flexion" if k <= c.angles.argmax() else "extension",
            float(c.angles[k]),
            int(i),
        )
        for k, i in enumerate(d.base_indices)
    ]
    return Band(c, info["files"]["solve.xplt"], points, motion, params, states)


def verify(rows, files):
    """元の二つの Gauss 点集合を --fields の記録と照合する。"""
    for side, source, path in zip(("first", "second"), ("aa", "bb"), files, strict=True):
        with path.open(encoding="utf-8") as fp:
            ref = [r for r in csv.DictReader(fp) if r["region"] == "near"]
        by_step = {int(r["step"]): r for r in ref}
        if len(by_step) != len(ref) or by_step.keys() != {r[side + "_step"] for r in rows}:
            raise ValueError("基準の姿勢が重複または欠落しています")
        for row in rows:
            r = by_step[row[side + "_step"]]
            if (
                r["id"] != row[side]
                or r["xplt_sha256"] != row[side + "_xplt"]
                or r["phase"] != row["phase"]
                or float(r["angle_deg"]) != row["angle_deg"]
                or not np.isclose(float(r[row["quantity"]]), row[source], rtol=1e-9, atol=1e-10)
            ):
                raise ValueError("局所領域の積分点値か一次出力が異なります")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--axis", choices=("solid_layers", "layer_spacing"), default="solid_layers")
    p.add_argument(
        "--fields", type=Path, nargs=2, required=True, help="check-pip-concentration --fields の出力を同じ順に指定"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = list(compare(band(args.first), band(args.second), axis=args.axis))
    verify(rows, args.fields)
    with args.out.open("x", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
