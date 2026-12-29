"""連続膜の屈曲試験を全保存状態で表示。FEBio 本体と別積分の結果を区別する。"""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.surfaces import boundary
from fingersim.fem.pip.wide import WideCase, WideDeck
from fingersim.fem.pip.wide_study import corner_minimum
from fingersim.fem.pip.wide_view import ASSETS, meshes


def table(file):
    with file.open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load(root, native):
    if native:
        [(job, c, meta)] = jobs.batches(root)
        d = WideDeck(c)
        info = json.loads((root / "analysis/summary.json").read_bytes())
        if c.penetration_penalty is None or c.sheath != "full" or c.sheath_section != "base":
            raise ValueError("--allow-penetration で作成した計算が必要です")
        source = job / "input/model.feb"
        path = job / "raw/solve.xplt"
        if worker.digest(source) != meta["input_sha256"] or worker.digest(path) != info["xplt_sha256"]:
            raise ValueError("FEBio の一次出力と入力が不一致です")
        keys = table(root / "analysis" / ("partial.csv" if info["status"] == "failed" else "motion.csv"))
        for k, original in dict(
            sheath_gap_mm="sheath_peak_overlap_mm",
            sheath_normal_N="sheath_total_normal_N",
            sheath_corner="sheath_min_corner_ratio",
            fdp_N="fdp_input_N",
            fds_total_N="fds_total_input_N",
            edc_N="edc_input_N",
        ).items():
            keys[k] = keys[original]
        times = xplt.saved_times(path)
        np.testing.assert_allclose(times, keys["time_s"], rtol=2e-7, atol=1e-9)
        u = xplt.read(path, times, deck=d)["displacement", 0]
        keys["minimum_corner"] = np.minimum.reduce(
            [corner_minimum(s.reference + u[:, s.nodes - 1]) for s in d.sheets.values()]
        )
        status = info["status"]
    else:
        d = WideDeck(WideCase(sheath="full", duration=0.18, steps=60))
        source = root / "reference.feb"
        info = json.loads((root / "summary.json").read_bytes())
        if info["method"] != "supplemental backward Euler, finite corrections":
            raise ValueError("別積分の計算条件がありません")
        for f, key in (
            ("reference.feb", "input_sha256"),
            ("states.npz", "states_sha256"),
            ("motion.csv", "motion_csv_sha256"),
        ):
            if worker.digest(root / f) != info[key]:
                raise ValueError("保存ファイルが一致しません")
        keys = table(root / "motion.csv")
        with np.load(root / "states.npz") as data:
            np.testing.assert_array_equal(data["time_s"], keys["time_s"])
            u = data["displacement_mm"]
        status = "approximate"
    if source.read_bytes() != d.xml():
        raise ValueError("現行の連続膜との不一致")
    return d, keys, u, status


def display(root, native):
    d, signals, u, status = load(root, native)
    pip = measured_angles(d.pieces["p2"][0], u[:, d.bone_ids["p2"] - 1])
    dip, center, _ = measured_dip(d.pieces["p3"][0], u[:, d.bone_ids["p3"] - 1], pip, axis=d.dip_axis)
    np.testing.assert_allclose(signals["pip_deg"], pip, atol=1e-7, rtol=0)
    np.testing.assert_allclose(signals["dip_deg"], dip, atol=1e-7, rtol=0)
    scale = 250
    bodies = meshes(d, u, scale)
    # 圧縮を復号し、全表示表面を入力と変位に照合する。
    xyz = np.concatenate([v[0] for v in d.pieces.values()])
    error = 0.0
    count = 0
    for key, mesh in bodies.items():
        if key in d.sheets:
            s = d.sheets[key]
            ids = s.nodes.ravel()[boundary(s.nodes.shape)[0]] - 1
        else:
            ids = d.bone_ids[key] - 1
        buf = gzip.decompress(base64.b64decode(mesh["xyz"]))
        coordinates = np.frombuffer(buf, "<i2").reshape(len(u), len(ids), 3).cumsum(0) / scale
        count += len(u) * len(ids)
        error = max(error, float(abs(coordinates - (xyz[ids] + u[:, ids])).max()))
    if error > 0.5 / scale + 1e-9:
        raise ValueError("再生座標に不一致")
    measured = {
        key: signals[key].tolist()
        for key in (
            "time_s",
            "pip_deg",
            "dip_deg",
            "fdp_N",
            "fds_total_N",
            "edc_N",
            "sheath_normal_N",
            "sheath_gap_mm",
            "sheath_corner",
            "minimum_corner",
        )
    }
    payload = dict(native=native, status=status, meshes=bodies, pivot=center.tolist(), scale=scale, **measured)
    folder = Path(__file__).parent
    text = (folder / "view.html").read_text("utf8")
    for tag, source in (("SCENE", ASSETS / "scene.js"), ("SHEATH", ASSETS / "sheath.js"), ("VIEW", folder / "view.js")):
        text = text.replace("@@" + tag + "@@", source.read_text("utf8"))
    output = root / "flexion.html"
    output.write_text(
        text.replace("@@DATA@@", json.dumps(payload, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
        newline="\n",
    )
    jobs.save(
        root / "replay.json",
        dict(
            status=status, states=len(u), surface_points=count, max_error_mm=error, motion_sha256=worker.digest(output)
        ),
    )
    print(output, status, len(u), count, error)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--febio", action="store_true")
    args = cli.parse_args()
    display(args.directory, args.febio)
