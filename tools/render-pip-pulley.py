"""A3 の節点・面荷重・接触面積を曲線と照らし合わせ、単一のオフライン HTML に収録。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.pressure import pressure_interval

here = Path(__file__).parent
assets = here / "pip-diagnostics"
analysis = runpy.run_path(str(here / "summarize-pip-pulley.py"))
metrics = analysis["PROPERTIES"] + ("whole_p95_MPa", "whole_area_mm2", "whole_load_N", "face_id", "grouped_face_id")
TICK = 0.0005


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compress(buf):
    return base64.b64encode(gzip.compress(buf, compresslevel=5, mtime=0)).decode("ascii")


def encode_coordinates(a):
    q = np.round(a / TICK)
    if not np.isfinite(q).all() or abs(q).max() > 32767 or abs(q * TICK - a).max() > 0.500001 * TICK:
        raise ValueError("描画用の座標範囲を超えました")
    # 時間差分。16 bit の剰余で表して、復号時に積算する。
    q = q.astype("<i2")
    q[1:] = q[1:] - q[:-1]
    return compress(q.tobytes())


def frame(a):
    """A3 の対向する付着端の中点と長手を基準にし、長さ・角度を保った局所表示にする。"""
    corner = a[:, [0, -1]][:, :, [0, -1]]
    u = np.diff(corner, axis=2).mean((1, 2))
    v = np.diff(corner, axis=1).mean((1, 2))

    def unit(q):
        n = np.linalg.norm(q, axis=-1)
        if not np.isfinite(q).all() or n.min() < 1e-8:
            raise ValueError("付着端から座標系を決められません")
        return q / n[:, None]

    x = unit(u)
    z = unit(np.cross(x, v))
    basis = np.stack([x, np.cross(z, x), z], 2)
    return corner.mean((1, 2)), basis


def wireframe(f, centres, basis):
    """接触面の格子を幅 20×長手 72 に間引いたうえで A3 に近い長手 15 列を表示。"""
    if (f.shape[1] - 1) % 20 or (f.shape[2] - 1) % 72:
        raise ValueError("深指屈筋腱の母格子が一致しません")
    f = f[:, :: (f.shape[1] - 1) // 20, :: (f.shape[2] - 1) // 72]
    # 屈伸で A3 を通る FDP の材料点が替わる。最近点を通る列を中心に取る。
    nearest = np.linalg.norm(f[:, 10] - centres[:, None], axis=-1).argmin(axis=1)
    start = np.clip(nearest - 7, 0, 73 - 15)
    ids = start[:, None] + np.arange(15)
    g = np.take_along_axis(f, ids[:, None, :, None], axis=2)
    return (g - centres[:, None, None]) @ basis[:, None], start.tolist()


def as_value(v):
    return float(v) if v else None


def poses(table):
    return [(r["phase"], float(r["angle_deg"])) for r in table]


def rank(area, load, row, prefix=""):
    result = pressure_interval(area, load)
    p = as_value(row[prefix + "p95_MPa"])
    k = as_value(row[prefix + "face_id"])
    if result is None:
        if p is not None or k is not None:
            raise ValueError("非接触と面圧の記録が矛盾します")
        return None
    if result["face_id"] != k or p is None or abs(result["p95_MPa"] - p) > 1e-10:
        raise ValueError("面圧と順位面が記録と異なります")
    return min(result["distance_to_low_mm2"], result["distance_to_high_mm2"])


def packet(folder, info, history):
    for f in ("input.json", "audit.json", "a3.npy", "fdp.npy", "surface.npy", "pulley.csv"):
        if info[f + "_sha256"] != worker.digest(folder / f):
            raise ValueError(f"集計後に記録が変わっています {folder.name}/{f}")
    h = json.loads((folder / "input.json").read_text())
    for k in ("key", "parent_xplt", "parent_input", "control", *analysis["SETTING"]):
        if str(h[k]) != info[k]:
            raise ValueError(f"入力条件が違います {k}")
    audit = json.loads((folder / "audit.json").read_text())
    if not audit["cycle"] or str(audit["local_checks_ok"]) != info["valid"]:
        raise ValueError("全往復の検査が一致しません")
    table = read(folder / "pulley.csv")
    ix = np.array([i for i, r in enumerate(table) if r["phase"] != "preload" and r["prescribed"] == "True"])
    observed = [table[i] for i in ix]
    if poses(observed) != poses(history) or len(ix) < 3:
        raise ValueError("往復の時刻が一致しません")
    values = {k: [as_value(r[k]) for r in history] for k in metrics}
    for k in set(metrics).intersection(observed[0]):
        if [as_value(r[k]) for r in observed] != values[k]:
            raise ValueError(f"測定値と履歴が一致しません {k}")
    xyz, fdp, surfaces = [
        np.load(folder / (s + ".npy"), allow_pickle=False, mmap_mode="r") for s in ("a3", "fdp", "surface")
    ]
    w, length = h["width"], h["length"]
    n, m = 60 * w, 14 * length
    if xyz.shape != (len(table), 2 * h["depth"] + 1, n + 1, m + 1, 3) or surfaces.shape != (len(table), n * m, 7):
        raise ValueError("A3 の形状が一致しません")
    # 内外表面を実寸で表示。FDP は、実際に A3 と接触する面のみを重ねる。
    a = xyz[ix, -1]
    centres, basis = frame(a)
    coords = (xyz[ix, :: 2 * h["depth"]] - centres[:, None, None, None]) @ basis[:, None, None]
    line, offset = wireframe(fdp[ix, 0], centres, basis)
    raw = surfaces[ix, :, :2]
    indices = np.arange(60 * 14).reshape(60, 14).repeat(w, 0).repeat(length, 1).ravel()
    margin = []
    grouped = []
    for q, r in zip(raw, history, strict=True):
        p = np.array([np.bincount(indices, weights=v, minlength=60 * 14) for v in q.T])
        margin.append(rank(*q.T, r))
        grouped.append(rank(*p, r, "grouped_"))
        if abs(q[:, 0].sum() - float(r["area_mm2"])) > 1e-10 or abs(q[:, 1].sum() - float(r["load_N"])) > 1e-10:
            raise ValueError("面積または法線力が一致しません")
    # 順位判定済みの面と曲線は倍精度を保持。個別の面の値も量子化しない。
    return dict(
        name=folder.name,
        key=h["key"],
        parent=h["parent_xplt"],
        valid=info["valid"] == "True",
        reasons=info["violations"],
        n=n,
        m=m,
        fdpGrid=[fdp.shape[2] - 1, fdp.shape[3] - 1],
        settings=analysis["settings"](h),
        control=h["control"],
        values=values,
        penetration=float(info["max_penetration_mm"]),
        work=float(info["work_fraction"]),
        lower=float(info["min_lower_J"]),
        margin=margin,
        grouped=grouped,
        offset=offset,
        a3=encode_coordinates(coords),
        fdp=encode_coordinates(line),
        surface=compress(raw.astype("<f8").tobytes()),
    )


def attribute(rows, pairs, states, model):
    """共通節点・追加節点と区画幅の内訳を、対応する往復曲線の両端値と照合。"""
    for r in rows:
        p = pairs[r["first"], r["second"]]
        if p["axis"] != r["axis"] or any(r["parent"] != model[p[k]]["parent"] for k in ("first", "second")):
            raise ValueError("比較する運動または区画が一致しません")
        if not r.get("change_MPa"):
            continue
        j = states.index((r["phase"], float(r["angle_deg"])))
        terms = p.setdefault("portions", [None] * len(states))
        if terms[j] is not None:
            raise ValueError("同じ姿勢の分解が重複しています")
        terms[j] = [float(r[k + "_MPa"]) for k in ("shared", "between", "averaging", "integration")]
        for k in ("first", "second"):
            analysis["check"](float(r[k + "_MPa"]), model[p[k]]["values"]["p95_MPa"][j], k)
        analysis["check"](sum(terms[j]), float(r["second_MPa"]) - float(r["first_MPa"]), "面圧の内訳")


def assemble(folders, data, pressure=()):
    history = read(data / "pulley-history.csv")
    checks = read(data / "pulley-trials.csv")
    info = {v["trial"]: v for v in checks}
    names = [p.name for p in folders]
    if len(set(names)) != len(folders) or set(names) != set(info) or len(names) != len(checks):
        raise ValueError("検査と同じ試行を重複なく指定してください")
    states = None
    model = []
    for f in folders:
        subset = [r for r in history if r["trial"] == f.name]
        if states is not None and poses(subset) != states:
            raise ValueError("同じ姿勢で計算した試行だけを比較できます")
        states = poses(subset)
        model.append(packet(f, info[f.name], subset))
        print(f.name, len(subset), flush=True)
    pairs = {}
    for row in read(data / "pulley-curves.csv"):
        a, b, axis = row["first"], row["second"], row["axis"]
        pair = pairs.setdefault((a, b), dict(first=names.index(a), second=names.index(b), axis=axis, metrics={}))
        if axis != pair["axis"] or row["metric"] in pair["metrics"]:
            raise ValueError("比較表の重複")
        j = states.index((row["branch"], float(row["angle_deg"]))) if row["angle_deg"] else None
        pair["metrics"][row["metric"]] = dict(
            peak=j, delta=as_value(row["max_abs"]), relative=as_value(row["relative"]), unmatched=int(row["unmatched"])
        )
    extra = data / "pulley-exchange.csv"
    if extra.is_file():
        for row in read(extra):
            pair = pairs[row["first"], row["second"]]
            comparison = pair.setdefault("exchange", dict(reduced=names.index(row["reduced"]), metrics={}))
            j = states.index((row["phase"], float(row["angle_deg"])))
            effects = comparison["metrics"].setdefault(row["metric"], [None] * len(states))
            if effects[j] is not None or comparison["reduced"] != names.index(row["reduced"]):
                raise ValueError("重複または異なる節点間隔です")
            key = row["metric"]
            outer = ("whole_" if row["whole"] == "True" else "") + key
            for k in ("first", "second"):
                vs = model[pair[k]]["values"]
                analysis["check"](vs[key][j], float(row[k + "_local"]), k)
                analysis["check"](vs[outer][j], float(row[k + "_value"]), k)
            analysis["check"](float(row["common_only"]), model[comparison["reduced"]]["values"][key][j], "共通節点")
            effects[j] = [float(row[k]) for k in ("change", "common_motion", "added_motion", "reproduction")]
            if abs(effects[j][0] - sum(effects[j][1:])) > 1e-10:
                raise ValueError("内訳が一致しません")
    for path in pressure:
        attribute(read(path), pairs, states, model)
    if not pairs:
        raise ValueError("一条件だけ異なる比較が必要です")
    return dict(states=states, model=model, pairs=list(pairs.values()), tick=TICK)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pressure", type=Path, nargs="+", default=[], help="A3 の面圧差の内訳 CSV")
    args = p.parse_args()
    data = assemble(args.folders, args.data, args.pressure)
    html = (assets / "pulley.html").read_text()
    for k in ("css", "js"):
        html = html.replace("@@" + k.upper() + "@@", (assets / ("pulley." + k)).read_text())
    packed = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    args.out.mkdir(parents=True)
    dest = args.out / "index.html"
    dest.write_text(html.replace("@@DATA@@", packed))
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
