"""検証済みの保存点を、骨・軟組織ともに変位どおりに再生する。"""

import argparse
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from barrier import build

from fingersim.fem import worker
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.surfaces import boundary
from fingersim.fem.pip.wide_view import ASSETS, meshes


def encode(block, scale):
    scaled = np.rint(block * scale).astype(np.int64)
    delta = np.diff(scaled, axis=0, prepend=0)
    if np.max(abs(delta)) >= 2**31 or np.max(abs(scaled)) >= 2**31:
        raise ValueError("表示範囲を超えました")
    raw = gzip.compress(delta.astype("<i4").tobytes(), compresslevel=4, mtime=0)
    restored = np.frombuffer(gzip.decompress(raw), "<i4").reshape(scaled.shape).cumsum(0) / scale
    error = float(abs(restored.astype(np.float32) - block).max())
    return base64.b64encode(raw).decode("ascii"), error


def display(src, dest):
    summary = json.loads((src / "summary.json").read_bytes())
    clearance = json.loads((src / "clearance.json").read_bytes())
    if (
        clearance["states_sha256"] != summary["states_sha256"]
        or clearance["intervals"] != summary["states"] - 1
        or clearance["unresolved"]
        or not clearance["lower_bound_mm"] > 0
    ):
        raise ValueError("双一次面の全区間検査が必要です")
    if summary["intersection_free_intervals"] != summary["states"] - 1 or min(summary["minima"].values()) <= 0:
        raise ValueError("全区間の離隔・体積を先に検査してください")
    for name, key in (("states.npz", "states_sha256"), ("series.csv", "series_sha256")):
        if worker.digest(src / name) != summary[key]:
            raise ValueError(f"変更された出力 {name}")
    options = SimpleNamespace(**summary["settings"])
    s = build(options)
    d = s.deck
    if hashlib.sha256(d.xml()).hexdigest() != summary["input_sha256"]:
        raise ValueError("標準モデルと一致しません")
    rows = list(csv.DictReader((src / "series.csv").open(encoding="utf8")))

    def series(key):
        return np.array([float(r[key]) for r in rows])

    with np.load(src / "states.npz") as data:
        times = data["time_s"]
        np.testing.assert_array_equal(times, series("time_s"))
        q = data["unknowns"]
    if len(q) != len(times) or len(q) != summary["states"]:
        raise ValueError("保存数が不一致です")
    u = np.stack([s.pose(a) - s.x0 for a in q])
    pip = measured_angles(s.x0[s.p2], u[:, s.p2])
    dip, center, _ = measured_dip(s.x0[s.p3], u[:, s.p3], pip, axis=s.ax)
    np.testing.assert_allclose(pip, series("pip_deg"), atol=1.0e-8, rtol=0)
    np.testing.assert_allclose(dip, series("dip_deg"), atol=1.0e-8, rtol=0)
    # 基準格子の面・線維・追跡点を取得。全時刻は別に32ビット差分で符号化。
    body = meshes(d, u[:1], 250)
    scale = 100000
    error = count = 0
    for name, m in body.items():
        if name in d.sheets:
            sh = d.sheets[name]
            ids = sh.nodes.ravel()[boundary(sh.nodes.shape)[0]] - 1
        else:
            ids = d.bone_ids[name] - 1
        m["xyz"], dev = encode(s.x0[ids] + u[:, ids], scale)
        error = max(error, dev)
        count += len(ids) * len(q)
    if error > 1.0e-5 or 4 * error >= summary["minima"]["sheath_gap_lower_mm"]:
        raise ValueError("表示座標の精度不足")
    payload = dict(
        native=False,
        status="verified",
        scale=scale,
        bits=32,
        cutoff_um=1000 * options.distance,
        meshes=body,
        pivot=center.tolist(),
        time_s=times.tolist(),
        pip_deg=pip.tolist(),
        dip_deg=dip.tolist(),
    )
    for k, col in dict(
        fdp_N="fdp_input_N",
        fds_total_N="fds_total_input_N",
        edc_N="edc_input_N",
        sheath_gap_mm="sheath_gap_lower_mm",
        sheath_normal_N="sheath_resultant_N",
        minimum_corner="min_corner_J",
    ).items():
        payload[k] = series(col).tolist()
    folder = Path(__file__).resolve().parents[1] / "penetration"
    template = (folder / "view.html").read_text(encoding="utf8")
    for label, source in [
        ("SCENE", ASSETS / "scene.js"),
        ("SHEATH", ASSETS / "sheath.js"),
        ("VIEW", folder / "view.js"),
    ]:
        template = template.replace("@@" + label + "@@", source.read_text(encoding="utf8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        template.replace("@@DATA@@", json.dumps(payload, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
        newline="\n",
    )
    rec = dict(
        states=len(q),
        surface_nodes_compared=count,
        max_error_mm=error,
        series_sha256=summary["series_sha256"],
        html_sha256=worker.digest(dest),
    )
    dest.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf8")
    print(rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    display(**vars(p.parse_args()))
