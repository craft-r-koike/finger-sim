"""側索の同一角の平衡点と微小荷重を、検査した立体の節点から表示する。"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.surfaces import boundary

root = Path(__file__).resolve().parent
template = root / "pip-turn"
scene = root.parent / "src/fingersim/fem/pip/viewer/scene.js"
api = runpy.run_path(str(root / "check-pip-dorsal.py"))


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def encode(x):
    if not np.isfinite(x).all():
        raise ValueError("有限な座標が必要です")
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f4").tobytes()).decode("ascii")


def geometry(d):
    """実際の骨の三角形と、組織の全外面の四辺形を出力する。"""
    X = np.vstack([a[0] for a in d.pieces.values()])
    bones = []
    for key, ids in d.bone_ids.items():
        tri = d.contacts[key + "_dorsal"][1][0].reshape(-1, 3)
        ref, index = np.unique(tri, return_inverse=True)
        if not np.array_equal(ref, ids):
            raise ValueError("剛体の節点が一致しません")
        bones.append(dict(name=key, v=encode(X[ids - 1]), f=index.ravel().tolist()))
    items = []
    exposed = []
    for name, sheet in d.sheets.items():
        used, quads, tris, edges = boundary(sheet.nodes.shape)
        nodes = sheet.nodes.ravel()[used] - 1
        exposed.append(nodes)
        outline = []
        if name == "band_radial":
            local = np.full(sheet.nodes.size, -1, int)
            local[used] = np.arange(len(used))
            edge = local.reshape(sheet.nodes.shape)
            outline = [edge[i, j, :].tolist() for i in (0, -1) for j in (0, -1)]
        items.append(
            dict(
                name=name,
                outline=outline,
                quads=quads.ravel().tolist(),
                f=tris.ravel().tolist(),
                lines=edges.ravel().tolist(),
                n=len(nodes),
            )
        )
    return X, np.concatenate(exposed), dict(bones=bones, soft=items)


def trace(required, prefix, src):
    parent = json.loads((prefix / "source.json").read_text())
    if (
        src["source"] != worker.digest(prefix / "source.json")
        or src["prefix"] != worker.digest(prefix / "steps.csv")
        or any(parent[k] != v for k, v in required.items())
    ):
        raise ValueError("経路の出発点、入力または親の一次出力が不一致です")


def family(d, required, X, visible, prefix, folder, probe):
    src = json.loads((folder / "source.json").read_text())
    trace(required, prefix, src)
    diag = json.loads((folder / "diagnostic.json").read_text())
    check = json.loads((probe / "checks.json").read_text())
    checks = check["checks"]
    if (
        src != check["source"]
        or check["diagnostic"] != worker.digest(folder / "diagnostic.json")
        or src["case"] != required["case"]
        or diag["accepted"]
        or diag["complete_cycle"]
        or check["accepted"]
        or not check["shapes_ok"]
        or not checks["between_steps"]["ok"]
        or not checks["surfaces"]["ok"]
        or checks["gap_violations"]
        or checks["max_upper_ratio"] > 1
    ):
        raise ValueError("形状検査、角度、親の条件を確認してください")
    for base, manifest, files in (
        (folder, diag, ("source.json", "curve.csv", "equal.csv")),
        (probe, check, ("normal.csv", "probe.csv", "response.csv")),
    ):
        for name in files:
            if manifest["hashes"][name] != worker.digest(base / name):
                raise ValueError(f"検査時とファイルが異なります {name}")
    pos = src["node"] - 1
    if not np.isin(pos, visible) or not np.isin(pos, d.sheets["band_radial"].nodes - 1):
        raise ValueError("橈側側索上の観測点が必要です")
    frame_cols = [
        "s_mm",
        "angle_deg",
        "time",
        "holding_N_mm",
        "p1_load_N",
        "p2_load_N",
        "lower_J",
        "error_N",
        "grip_dx_mm",
        "tissue_terms",
    ]
    coordinate = []

    def load(row, expected):
        path = folder / expected
        if path.name != row["file"] or worker.digest(path) != row["sha256"]:
            raise ValueError("変形後座標の照合に失敗しました")
        x = np.load(path, allow_pickle=False)
        if x.shape != X.shape:
            raise ValueError("座標数が不正です")
        r = {k: float(row[k]) for k in frame_cols}
        if (
            not r["lower_J"] > 0
            or not r["error_N"] < 1e-9
            or not np.isclose(np.dot(x[pos] - src["origin"], src["axis"]), r["s_mm"], rtol=0.0, atol=1e-9)
        ):
            raise ValueError("材料点の移動量または平衡の検査に失敗しました")
        coordinate.append(x[visible])
        return dict(**r, marker=x[pos].tolist(), v=encode(x[visible]))

    equal = [load(r, f"equal-{i}.npy") for i, r in enumerate(read(folder / "equal.csv"))]
    if len(equal) != 3 or diag["roots"] != 3 or any(abs(p["angle_deg"] - src["at_deg"]) > 1e-10 for p in equal):
        raise ValueError("同一角の三つの解を指定してください")
    if not np.all(np.diff([p["s_mm"] for p in equal]) > 0):
        raise ValueError("観測方向の順序が異なります")
    maximum = max(np.linalg.norm(a - b, axis=1).max() for a in coordinate for b in coordinate)
    curve = [load(r, f"step-{i:04d}.npy") for i, r in enumerate(read(folder / "curve.csv"))]
    if len(curve) != diag["points"] or len(curve) < 3 or not np.all(np.diff([p["s_mm"] for p in curve]) > 0):
        raise ValueError("経路の順序が異なります")
    drive = read(probe / "probe.csv")
    response = read(probe / "response.csv")
    if len(drive) != 42 or len(response) != 21:
        raise ValueError("両方向の七つの振幅を確認してください")
    for j, r in enumerate(drive):
        name = f"root-{r['root']}-{j:02d}.npy"
        if (
            r["file"] != name
            or worker.digest(probe / name) != r["sha256"]
            or float(r["error_N"]) >= 1e-11
            or not np.isclose(float(r["angle_deg"]), src["at_deg"])
        ):
            raise ValueError("微小荷重と座標の照合に失敗しました")
    for i, p in enumerate(equal):
        rows = sorted([r for r in response if int(r["root"]) == i], key=lambda r: float(r["delta_mm"]))
        p["response"] = []
        for j, r in enumerate(rows):
            h = float(r["delta_mm"])
            pair = [float(z["force_N"]) for z in drive if int(z["root"]) == i and abs(float(z["delta_mm"])) == h]
            if h != 0.0005 * 2**j or pair != [float(r["force_min_N"]), float(r["force_plus_N"])]:
                raise ValueError("反力の対応が不一致です")
            p["response"].append([h, *pair, float(r["central_N_mm"])])
        if len(rows) != 7:
            raise ValueError("振幅が不足しています")
        p["k"] = float(rows[0]["stiffness_N_mm"])
        p["err"] = float(rows[0]["tangent_relative"])
    return dict(
        at=src["at_deg"],
        origin=src["origin"],
        axis=src["axis"],
        node=src["node"],
        site=src["site"]["band_radial"][0],
        maxMove=maximum,
        equal=equal,
        curve=curve,
        check=dict(probe=worker.digest(probe / "checks.json"), source=src["source"], prefix=src["prefix"]),
        ratio=checks["max_upper_ratio"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--pair", nargs=3, action="append", required=True, type=Path, metavar=("HISTORY", "TURN", "PROBE"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d, req, *_ = api["source"](a.parent)
    X, visible, body = geometry(d)
    conditions = [family(d, req, X, visible, *pair) for pair in a.pair]
    if len({c["at"] for c in conditions}) != len(conditions):
        raise ValueError("同一角度を重複指定しました")
    data = json.dumps(
        dict(body=body, conditions=conditions), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = (template / "index.html").read_text()
    for name, file in (("style", template / "turn.css"), ("scene", scene), ("script", template / "turn.js")):
        html = html.replace("{{" + name + "}}", file.read_text())
    a.out.mkdir(parents=True)
    (a.out / "index.html").write_text(html)
    (a.out / "data.js").write_text("const experiment=" + data + ";\n")
    jobs.save(
        a.out / "viewer.json",
        dict(
            parent=req,
            inputs=[x["check"] for x in conditions],
            hashes={k: worker.digest(a.out / k) for k in ("index.html", "data.js")},
        ),
    )
    print(len(conditions), "angles", sum(len(c["curve"]) for c in conditions), "states", len(visible), "surface nodes")


if __name__ == "__main__":
    main()
