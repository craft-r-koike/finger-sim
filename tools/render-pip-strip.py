"""同じ中央索の立体を細分し直したときの接触面と曲線。単一 HTML に格納する。"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import runpy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from fingersim.fem.pip.bone_control import control
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.pressure import pressure_interval

HERE = Path(__file__).parent
strip = runpy.run_path(str(HERE / "check-pip-strip.py"))
reference = strip["window"]
pen = runpy.run_path(str(HERE / "summarize-pip-strip.py"))
weak = runpy.run_path(str(HERE / "summarize-pip-weighted.py"))
project = runpy.run_path(str(HERE / "summarize-pip-projected.py"))
PROJ = "lambda_min_MPa peak_sample_pressure_MPa loaded_open_peak_mm projection_error_MPa".split()
KEYS = "p95_MPa grouped_p95_MPa area_mm2 load_N effective_area_mm2 normal_upper_mm mean_axial_MPa elastic_N_mm work_N_mm left_work_N_mm right_work_N_mm solver_error_N minimum_J".split()
KKT = "lambda_max_MPa loaded_open_fraction weighted_abs_gap_mm max_active_mean_gap_mm kkt_error_MPa".split()


def mapped(metrics, shape, factors, row):
    """全ての面を細分状態と元の区画で別々に順位付け。丸めた図から順位を推定しない。"""
    w, h = factors
    m, n = shape
    z = np.asarray(metrics, dtype=float)
    if z.shape != (m * n * w * h, 2):
        raise ValueError("接触面の数が一致しません")
    coarse = z.reshape(m, w, n, h, 2).sum(axis=(1, 3)).reshape(-1, 2)
    out = []
    for prefix, q in [("", z), ("grouped_", coarse)]:
        d = pressure_interval(*q.T)
        if d is None:
            if row[prefix + "p95_MPa"] or float(row[prefix + "load_N"]) or float(row[prefix + "area_mm2"]):
                raise ValueError("非接触の姿勢に荷重が記録されています")
            out.append(None)
            continue
        for key in ("area_mm2", "load_N", "p95_MPa", "face_area_mm2", "face_load_N"):
            val = d[key if key != "load_N" else "normal_N"]
            if not np.isclose(float(row[prefix + key]), val, rtol=2.0e-9, atol=1.0e-11):
                raise ValueError(f"接触面の再集計が一致しません {prefix}{key} {row['step']}")
        out.append(d["face_id"] - 1)
    # 表示用にも面積と荷重を別々に残す。
    ids = np.flatnonzero(z[:, 0])
    return [*out, [[int(i), *z[i].tolist()] for i in ids]]


@lru_cache(maxsize=1)
def triangles(parts, pn):
    b = bones()[0] if parts == 1 else control(parts, pn).bone
    return np.ascontiguousarray(b.vertices[b.faces], dtype=float)


def surface_fields(x, faces, target, stiffness, order, radius):
    """保存時刻の全自由度から接触荷重と面積を再構成する。"""
    out = np.zeros((len(faces), 5))
    strip["backend"]().patch_surface(
        len(faces),
        faces,
        x,
        np.full((len(faces), 16), -1, dtype=np.int32),
        len(target),
        target,
        order,
        radius,
        stiffness,
        np.zeros_like(x),
        None,
        out,
    )
    return out[:, :2]


def profile(ref, folder, model, rows):
    meta = json.loads((folder / "source.json").read_text())
    if meta["parent"] != ref.source:
        raise ValueError("親の一次出力と出典が一致しません")
    start, end = reference["span_indices"](ref, "middle")
    coarse = ref.grid[:, :, start : end + 1]
    shape = np.subtract(coarse.shape[1:3], 1)
    factors = (model["depth"], model["width"], model["length"])
    grid = tuple(np.subtract(coarse.shape[:3], 1) * factors + 1)
    if list(grid) + [3] != meta["grid"] or len(rows) != len(ref.case.times):
        raise ValueError("立体の分割または時刻数が異なります")
    offset = ref.case.preload
    is_weak = "constant_MPa_mm" in model
    if is_weak:
        file = folder / "positions.npy"
    else:
        if model["material"] != "inherited" or model["span"] != "middle":
            raise ValueError("同じ材料・区間を指定してください")
        k = model["penalty"]
        file = folder / f"positions-{k:g}.npy"
        target = triangles(model["bone_parts"], model["pn"])
        base = strip["Patch"](coarse, target, order=model["order"])
        kw = base.stiffness.reshape(shape).repeat(factors[1], axis=0).repeat(factors[2], axis=1)
        stiffness = np.ascontiguousarray(kw.ravel() * k)
        _, faces = strip["connectivity"](np.arange(np.prod(grid), dtype=np.int32).reshape(grid)[:2])
    frame = np.load(file, mmap_mode="r", allow_pickle=False)
    if frame.shape != (len(rows), *grid, 3) or frame.dtype != np.float64:
        raise ValueError("保存座標の形状が不正です")
    deck, _ = reference["build"](ref, "middle", ref.case.layers, "uniform")
    radius = float(deck.contact[0].findtext("search_radius"))
    maps = []
    for i, row in enumerate(rows):
        x = frame[i]
        ends = coarse[:, :, [0, -1]] + ref.displacement[i, :, :, [start, end]].transpose(1, 2, 0, 3)
        if not np.array_equal(x[:, :, [0, -1]], strip["refine"](ends, (factors[0], factors[1], 1))):
            raise ValueError(f"端面の運動が一致しません {i}")
        if i < offset:
            continue
        if is_weak:
            with np.load(folder / f"state-{i}.npz", allow_pickle=False) as s:
                q = s["measures"][:, :2]
        else:
            q = surface_fields(x, faces, target, stiffness, model["order"], radius)
        maps.append(mapped(q, shape, factors[1:], row))
    measurements = KEYS + ([k for k in KKT if k in rows[0]] if is_weak else []) + (PROJ if "lumped" in model else [])
    data = {k: [float(r[k]) if r.get(k) else None for r in rows[offset:]] for k in measurements}
    return dict(
        model=model,
        values=data,
        maps=maps,
        accepted=pen["accepted"](rows),
        violations=rows[0]["violations"],
        work=float(rows[0]["peak_work_fraction"]),
        maxGap=max(float(r["normal_upper_mm"]) for r in rows),
        maxError=max(float(r["solver_error_N"]) for r in rows),
        minJ=min(float(r["minimum_J"]) for r in rows),
    )


def data(args):
    ref = reference["read_reference"](args.parent)
    c = ref.case
    pivot = int(np.argmax(c.angles)) - c.preload
    first, last = reference["span_indices"](ref, "middle")
    output = dict(
        source=ref.source,
        shape=[c.layers, ref.grid.shape[1] - 1, last - first],
        start=first,
        angles=list(map(float, c.angles[c.preload :])),
        peak=pivot,
        trials=[],
    )
    for paths, field, reader in [
        (args.penalty, "conditions", pen),
        (args.weighted, "model", weak),
        (args.projected, "model", project),
    ]:
        if not paths:
            continue
        files = {}
        for folder in paths:
            model = json.loads((folder / "source.json").read_text())[field]
            group = (model["bone_parts"], model.get("pn", 1 if model["bone_parts"] > 1 else 0))
            files.setdefault(group, []).append(folder)
        for (parts, pn), folders in sorted(files.items()):
            if field == "conditions":
                base, controls, results = pen["read"](
                    args.reference, folders, bone_controls=args.bone_controls if parts > 1 else ()
                )
                checks, _, _ = pen["time_controls"](controls, results, folders, ref=ref, batch=args.replay_work)
                if not all(r["ok"] for r in checks):
                    raise ValueError("FEBio との局所再現試験が基準外です")
                props = dict(bone_parts=parts, pn=pn, order=c.section_order, span="middle", material="inherited")
            else:
                base, results = reader["read"](args.reference, folders)
                props = dict(pn=pn)
            if base != c:
                raise ValueError("親が異なります")
            for key, rows in sorted(results.items()):
                files_matching = [
                    folder
                    for folder in folders
                    if all(
                        json.loads((folder / "source.json").read_text())[field][name] == v
                        for name, v in asdict(key).items()
                        if name != "penalty"
                    )
                ]
                if len(files_matching) != 1:
                    raise ValueError("対応する保存変位が一意に決まりません")
                print(files_matching[0].name, getattr(key, "penalty", "mixed"), flush=True)
                output["trials"].append(profile(ref, files_matching[0], dict(**asdict(key), **props), rows))
    if not output["trials"]:
        raise ValueError("比較条件が指定されていません")
    with args.out.open("x") as fp:
        json.dump(output, fp, allow_nan=False, separators=(",", ":"))


def map_buffer(frames):
    """表示用。順位面の ID は丸める前の値、色と十字の読み取りだけ単精度にする。"""
    blocks = []
    for fine, base, cells in frames:
        p = np.array([[-1 if fine is None else fine, -1 if base is None else base, len(cells)]], dtype="<f4")
        q = np.asarray(cells, dtype=float).reshape(-1, 3)
        z = q.astype("<f4")
        if not (
            np.isfinite(z).all()
            and np.array_equal(z[:, 0], q[:, 0])
            and np.all(z[:, 1] > 0)
            and max(fine or 0, base or 0, len(cells)) < 2**24
        ):
            raise ValueError("表示用に面番号・面積・荷重を保存できません")
        blocks.extend((p.tobytes(), z.tobytes()))
    return b"".join(blocks)


def html(args):
    body = None
    keys = set()
    blocks = []
    for path in args.inputs:
        block = json.loads(path.read_text())
        rows = block.pop("trials")
        if body is None:
            body = dict(**block, trials=[])
        if block != {k: v for k, v in body.items() if k != "trials"}:
            raise ValueError("親の出力・切断面または指定姿勢が異なります")
        for r in rows:
            key = json.dumps(r["model"], sort_keys=True)
            if key in keys or len(r["maps"]) != len(block["angles"]):
                raise ValueError("条件の重複または試験の不足があります")
            keys.add(key)
            # 比較する二つの試験だけ面データを展開できるようにする。
            raw = map_buffer(r.pop("maps"))
            blocks.append(base64.b64encode(gzip.compress(raw, mtime=0, compresslevel=5)).decode())
            body["trials"].append(r)
    if len(keys) < 2:
        raise ValueError("照合先が必要です")
    packed = gzip.compress(json.dumps(body, allow_nan=False, separators=(",", ":")).encode(), mtime=0, compresslevel=6)
    source = HERE / "pip-diagnostics"
    page = (source / "strip.html").read_text()
    css = "\n".join((source / name).read_text() for name in ("sites.css", "strip.css"))
    result = page.replace("__CSS__", css).replace("__JS__", (source / "strip.js").read_text())
    with args.out.open("x") as fp:
        head, end = result.replace("__DATA__", base64.b64encode(packed).decode()).split("<!--MAPS-->")
        fp.write(head)
        for i, text in enumerate(blocks):
            fp.write(f'<script id="m-{i}" type="application/octet-stream">{text}</script>\n')
        fp.write(end)
    print(args.out, len(keys), len(body["angles"]), args.out.stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="command", required=True)
    d = command.add_parser("data")
    d.add_argument("parent", type=Path)
    d.add_argument("reference", type=Path)
    d.add_argument("--penalty", nargs="+", type=Path, default=[])
    d.add_argument("--weighted", nargs="+", type=Path, default=[])
    d.add_argument("--projected", nargs="+", type=Path, default=[])
    d.add_argument("--bone-controls", nargs="+", type=Path, default=[])
    d.add_argument("--replay-work", type=Path, help="局所 FEBio の自動細分の追加時刻でも釣り合いを取り直す")
    h = command.add_parser("html")
    h.add_argument("inputs", type=Path, nargs="+")
    for cmd in [d, h]:
        cmd.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    (data if args.command == "data" else html)(args)


if __name__ == "__main__":
    main()
