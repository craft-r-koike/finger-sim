"""共通腱の FEBio 記録と単体 HTML の全表示節点、時系列、追跡標点を照合する。"""

import argparse
import base64
import csv
import gzip
import json
import re
from pathlib import Path

import h5py
import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.surfaces import boundary
from fingersim.fem.pip.wide import WideDeck


def check(root):
    [(folder, case, meta)] = jobs.batches(root)
    deck = WideDeck(case)
    report = root / "analysis"
    summary = json.loads((report / "summary.json").read_bytes())
    movie = report / "motion.html"
    table = report / "motion.csv"
    if not (
        summary["status"] == "completed"
        and summary["id"] == case.key
        and summary["motion_csv_sha256"] == worker.digest(table)
        and summary["input_sha256"] == meta["input_sha256"] == worker.digest(folder / "input/model.feb")
        and (folder / "input/model.feb").read_bytes() == deck.xml()
        and summary["xplt_sha256"] == worker.digest(folder / "raw/solve.xplt")
    ):
        raise ValueError("合格した試行と同じ入力・結果一式が必要です")
    data = json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', movie.read_text("utf8"))[1]
    )
    if data["status"] != "completed" or data["unloaded"] or data["scale"] not in (250, 500):
        raise ValueError("動画の条件が不正です")
    count, error = 0, 0.0
    with h5py.File(folder / "results/fields.h5", "r") as h:
        times = h["time_s"][:]
        u = h["fields/displacement/0"][:]
        ref = h["reference_nodes_mm"][:]
        np.testing.assert_array_equal(ref, np.vstack([part[0] for part in deck.pieces.values()]))
        np.testing.assert_allclose(data["times"], times, atol=5.1e-9, rtol=0)
        with table.open(encoding="utf8") as fp:
            rows = list(csv.DictReader(fp))
        np.testing.assert_array_equal([float(row["time_s"]) for row in rows], times)
        for k in (
            "pip_deg",
            "dip_deg",
            "fds_total_input_N",
            "edc_input_N",
            "fdp_input_N",
            "fds_balance_N",
            "edc_balance_N",
        ):
            np.testing.assert_array_equal([float(row[k]) for row in rows], h["series/" + k][:])
        for k, values in data["channels"].items():
            np.testing.assert_allclose(values, h["series/" + k][:], atol=5.1e-9, rtol=0)
        p2, p3 = (deck.bone_ids[k] - 1 for k in ("p2", "p3"))
        pip = measured_angles(ref[p2], u[:, p2])
        dip, center, _ = measured_dip(ref[p3], u[:, p3], pip, axis=deck.dip_axis)
        np.testing.assert_allclose(data["pivot"], center, atol=1e-9, rtol=0)
        for name, a in (("pip", pip), ("dip", dip)):
            np.testing.assert_allclose(data[name], a, atol=5.1e-9, rtol=0)
            if a.max() < 80 or a[a.argmax() :].min() > -10:
                raise ValueError(f"{name} の屈伸が目標に届きません")
        if data["meshes"].keys() != set(deck.bone_ids) | set(deck.sheets):
            raise ValueError("表示組織に過不足があります")
        for key, mesh in data["meshes"].items():
            if key in deck.bone_ids:
                ids = deck.bone_ids[key] - 1
            else:
                sheet = deck.sheets[key]
                ids = sheet.nodes.ravel()[boundary(sheet.nodes.shape)[0]] - 1
            buf = gzip.decompress(base64.b64decode(mesh["xyz"]))
            positions = np.frombuffer(buf, "<i2").reshape(len(times), len(ids), 3).cumsum(0) / data["scale"]
            exact = ref[ids] + u[:, ids]
            error = max(error, float(abs(positions - exact).max()))
            count += len(ids) * len(times)
            if key in ("volar_plate", "dip_plate"):
                np.testing.assert_array_equal(ids[mesh["tracker"]] + 1, sheet.nodes[1, 0])
                length = np.linalg.norm(np.diff(exact[:, mesh["tracker"]], axis=1), axis=-1).sum(1)
                np.testing.assert_allclose(length, h["series/" + key + "_edge_mm"][:], atol=1e-9, rtol=0)
    if error > 0.5 / data["scale"] + 1e-9:
        raise ValueError("表示節点と保存座標の差が丸めの限界を超えました")
    return dict(
        id=case.key,
        states=len(times),
        surface_points=count,
        max_coordinate_error_mm=error,
        scale=data["scale"],
        motion_html_sha256=worker.digest(movie),
        motion_csv_sha256=worker.digest(table),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = check(args.directory)
    jobs.save(args.directory / "analysis/replay-check.json", result)
    print(result)
