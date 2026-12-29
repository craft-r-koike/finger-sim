"""角度、筋腱入力、最短距離を保存時刻のまま同じ横軸に描く。"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def draw(source, output):
    summary = json.loads((source / "summary.json").read_bytes())
    path = source / "series.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["series_sha256"]:
        raise ValueError("検算記録と時系列が異なります")
    with path.open(encoding="utf8") as fp:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fp)]
    end = rows[-1]["time_s"] * 1000
    start = summary["first_both_80_s"]
    angle_max = max(100, math.ceil(max(summary["pip"]["peak_deg"], summary["dip"]["peak_deg"]) / 20) * 20)
    cutoff = round(summary["settings"]["distance"] * 1000, 3)
    pts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 786" width="1200" height="786">',
        "<title>連続型腱鞘を通る屈筋腱と受動屈曲の検査</title>",
        '<rect width="1200" height="786" rx="16" fill="#f7f9fb"/>',
        '<g font-family="Segoe UI, Yu Gothic UI, Hiragino Sans, Noto Sans CJK JP, sans-serif">',
    ]

    def text(x, y, s, size=16, c="#1c3447", bold=False, align="start"):
        pts.append(
            f'<text x="{x}" y="{y}" font-weight="{650 if bold else 400}" font-size="{size}" fill="{c}" text-anchor="{align}">{s}</text>'
        )

    def line(x1, y1, x2, y2, c="#d4dee6", width=1, extra=""):
        pts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}" {extra}/>')

    def xp(ms):
        return 96 + 1034 * ms / end

    def curve(column, factor, high, top, height, c):
        xy = " ".join(
            f"{xp(v['time_s'] * 1000):.3f},{top + height * (1 - factor * v[column] / high):.3f}" for v in rows
        )
        pts.append(
            f'<polyline points="{xy}" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def panel(y, height, high, ticks, title, signals, marks=None):
        text(46, y - 20, title, 19, bold=True)
        for x, name, c in marks or []:
            line(x, y - 26, x + 23, y - 26, c, 4)
            text(x + 30, y - 20, name, 16, c, True)
        pts.append(f'<rect x="96" y="{y}" width="1034" height="{height}" fill="white"/>')
        for a, b in summary["both_80_windows_s"]:
            pts.append(
                f'<rect x="{xp(a * 1000)}" y="{y}" width="{xp(b * 1000) - xp(a * 1000)}" height="{height}" fill="#daf1ec"/>'
            )
        for ms in range(0, round(end) + 1, 30):
            if ms <= end + 1.0e-5:
                line(xp(ms), y, xp(ms), y + height, "#e4eaef")
        for tick in ticks:
            yp = y + height * (1 - tick / high)
            line(
                96,
                yp,
                1130,
                yp,
                "#597990" if tick == 80 else "#d9e2e9",
                1.5 if tick == 80 else 1,
                'stroke-dasharray="6 4"' if tick == 80 else "",
            )
            text(82, yp + 5, f"{tick:g}", 15, "#486074", tick == 80, "end")
        for col, scale, c in signals:
            curve(col, scale, high, y, height, c)
        if start is not None:
            line(xp(start * 1000), y, xp(start * 1000), y + height, "#52827c", 1.3, 'stroke-dasharray="4 4"')

    blue = "#12648e"
    orange = "#c6681b"
    green = "#0d7972"
    pink = "#974775"
    text(44, 47, "屈筋腱を引いたときの関節角と腱鞘の離隔", 29, bold=True)
    subtitle = "独立の動解析　／　連続型腱鞘・腱荷重のみを入力"
    if start is not None:
        subtitle += f"　　緑の範囲では両関節が 80° 以上（最初の保存点 {1000 * start:.3f} ms）"
    text(44, 78, subtitle, 16, "#516779")
    panel(
        140,
        224,
        angle_max,
        range(0, angle_max + 1, 20),
        "受動的に生じた屈曲角（°）",
        [("pip_deg", 1, blue), ("dip_deg", 1, orange)],
        [(892, "PIP", blue), (1011, "DIP", orange)],
    )
    panel(
        431,
        109,
        1.5,
        [0, 0.5, 1.0, 1.5],
        "近位端に入力した荷重（N）",
        [("fdp_input_N", 1, blue), ("fds_total_input_N", 1, green), ("edc_input_N", 1, pink)],
        [(761, "FDP", blue), (876, "FDS 合計", green), (1028, "EDC", pink)],
    )
    panel(
        608,
        100,
        cutoff,
        [0, cutoff / 2, cutoff],
        "屈筋腱と鞘の最小離隔（µm）",
        [("sheath_gap_lower_mm", 1000, green)],
        [(780, f"保存時刻での値（上限 {cutoff:g} µm）", green)],
    )
    for ms in range(0, round(end), 30):
        if end - ms >= 12:
            text(xp(ms), 735, str(ms), 15, "#486074", False, "middle")
    text(1130, 735, f"{end:g} ms", 15, "#486074", False, "middle")
    text(
        44,
        768,
        "骨の運動から関節ごとに測定。離隔がグラフの上限以上のときは上限値を描画。線は保存点を結んだもの。",
        15,
        "#516779",
    )
    pts.append("</g></svg>")
    output.write_text("\n".join(pts) + "\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    draw(**vars(ap.parse_args()))
