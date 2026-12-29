"""保存済みのA〜Gの時間、荷重、位置、接触検査を照合して比較表と図を作る。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(root, label):
    trial = json.loads((root / f"{label}.json").read_bytes())
    data = root / f"{label}.csv"
    if hashlib.sha256(data.read_bytes()).hexdigest() != trial["csv_sha256"]:
        raise ValueError(label)
    with data.open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    series = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    for col, stat in [
        ("pip_deg", "pip_deg"),
        ("dip_deg", "dip_deg"),
        ("flexors_gp_mm", "gp_mm"),
        ("a5_edge_mm", "edge_mm"),
        ("flexors_surface_mm", "surface_mm"),
    ]:
        values = series[col]
        if (
            float(max(values)) != trial[stat]["peak"]
            or 1000 * series["time_s"][values.argmax()] != trial[stat]["peak_ms"]
        ):
            raise ValueError(f"{label} {col}")
    if len(rows) != trial["states"] or not trial["completed"] or not np.all(np.diff(series["time_s"]) > 0):
        raise ValueError("不完全な計算です")
    return trial, series


def row(data):
    t, series = data
    j = int(np.argmin(abs(series["time_s"] - 0.03825)))
    if abs(series["time_s"][j] - 0.03825) > 1e-8:
        raise ValueError("比較時刻がありません")
    return dict(
        trial=t["trial"],
        max_dt_ms=t["max_interval_ms"],
        subdivision=t["divisions"],
        formulation="ALM" if t["augmented"] else "penalty",
        states=t["states"],
        first_over_4um_ms=t["first_excess_ms"],
        global_peak_um=t["surface_mm"]["peak"] * 1000,
        peak_time_ms=t["surface_mm"]["peak_ms"],
        a5_midpoint_peak_um=t["edge_mm"]["peak"] * 1000,
        a5_midpoint_at_38_25_ms_um=series["a5_edge_mm"][j] * 1000,
        gp_peak_um=t["gp_mm"]["peak"] * 1000,
        pip_deg=t["pip_deg"]["peak"],
        pip_ms=t["pip_deg"]["peak_ms"],
        dip_deg=t["dip_deg"]["peak"],
        dip_ms=t["dip_deg"]["peak_ms"],
        min_volume_bound_mm3=t["min_volume_lower_mm3"],
        action_reaction_error_N=t["max_force_pair_error_N"],
        edc_error_N=t["edc_balance_N"],
        fds_error_N=t["fds_balance_N"],
        extra_augmentations=t["augmentations"],
        accepted=t["screen_pass"],
    )


def figure(records, output):
    objects = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 622" width="1200" height="622">',
        "<title>連続型腱鞘の初期接触。保存時刻における最大貫入量の比較</title>",
        '<rect width="1200" height="622" rx="17" fill="#f6f8fa"/>',
        '<g font-family="Segoe UI, Yu Gothic UI, Hiragino Sans, Noto Sans CJK JP, sans-serif" fill="#16344b">',
    ]

    def text(x, y, s, size=17, fill="#16344b", bold=False, anchor="start"):
        objects.append(
            f'<text x="{x}" y="{y}" font-weight="{650 if bold else 400}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, x2, y2, color="#dbe5ea", w=1, style=""):
        objects.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" {style}/>')

    text(40, 45, "腱鞘の貫入量は、接触を測る位置で変わる", 29, bold=True)
    text(
        40,
        78,
        "FEBio 4.13 R5　初期接触を含む 0〜39 ms　｜　縁・全表面・積分点を各試行の全保存時刻で比較",
        17,
        "#405c70",
    )
    text(44, 126, "試行", 16, bold=True)
    text(122, 126, "刻み", 16, bold=True)
    text(216, 126, "分割", 16, bold=True)
    text(287, 126, "接触則", 16, bold=True)
    colors = ["#167a82", "#c25d19", "#805da9"]
    keys = ["global_peak_um", "a5_midpoint_peak_um", "gp_peak_um"]
    for i, (title, x) in enumerate([("全表面", 892), ("A5中央", 1003), ("積分点", 1114)]):
        text(x, 126, title + " (µm)", 15, colors[i], True, "middle")
    origin = 420
    width = 388
    limit = max(12, 4 * int(np.ceil(max(r["global_peak_um"] for r in records) / 4)))
    scale = width / limit
    for tick in range(0, limit + 1, 2 if limit <= 20 else 4):
        x = origin + tick * scale
        line(
            x,
            142,
            x,
            521,
            "#d46549" if tick == 4 else "#d9e1e7",
            1.8 if tick == 4 else 1,
            'stroke-dasharray="5 4"' if tick == 4 else "",
        )
        text(
            x, 126, "4 基準" if tick == 4 else str(tick), 14, "#a73119" if tick == 4 else "#4e6877", tick == 4, "middle"
        )
    for j, r in enumerate(records):
        y = 169 + j * 54
        line(40, y - 27, 1160, y - 27, "#c4d2dc" if j in (0, 3, 5) else "#e5eaee", 1.8 if j in (0, 3, 5) else 1)
        text(59, y + 7, r["trial"], 21, bold=True)
        text(116, y + 6, str(r["max_dt_ms"]), 16)
        text(230, y + 6, str(r["subdivision"]) + "×", 17)
        text(285, y + 6, "拡張ラグランジュ" if r["formulation"] == "ALM" else "ペナルティ", 14)
        for i, (k, offset) in enumerate(zip(keys, [-11, 0, 11], strict=True)):
            a = r[k]
            objects.append(
                f'<rect x="{origin}" y="{y + offset - 4}" width="{a * scale:.4f}" height="8" rx="3" fill="{colors[i]}"/>'
            )
            text(892 + 111 * i, y + 7, f"{a:.3f}", 18, colors[i], i == 0, "middle")
    line(40, 520, 1160, 520, "#c4d2dc")
    text(
        42,
        557,
        "刻みは 33〜39 ms の最大間隔（ms）。分割は鞘の対象面で各辺を分けた数。破線は許容値 4 µm。",
        16,
        "#405c70",
    )
    text(
        42,
        588,
        "全表面は鞘と屈筋腱の両側から測定。A5中央は出口の同一節点。積分点は FEBio が反力を評価した点。",
        16,
        "#405c70",
    )
    objects.append("</g></svg>")
    output.write_text("\n".join(objects) + "\n", encoding="utf8")


def export(root):
    runs = [read(root, k) for k in "ABCDEFG"]
    base = runs[0][0]["reference_sha256"]
    for t, series in runs:
        if t["reference_sha256"] != base or not t["original_nodes_and_attachments_identical"]:
            raise ValueError("基準モデルが一致しません")
        for key in ("fdp_input_N", "fds_total_input_N", "edc_input_N"):
            sample = np.interp(runs[0][1]["time_s"], series["time_s"], series[key])
            np.testing.assert_allclose(sample, runs[0][1][key], atol=1.0e-8, rtol=0)
    rows = [row(item) for item in runs]
    with (root / "trials.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    figure(rows, root / "trials.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(**vars(parser.parse_args()))
