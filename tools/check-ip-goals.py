"""保存済みの骨角度から、指定した相対許容幅での到達時刻を再計測する。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker


def assess(times, values, tolerance_percent):
    if not 0 <= tolerance_percent < 100:
        raise ValueError("許容誤差は 0 以上 100 未満の百分率で指定してください")
    if values.shape != times.shape or not np.all(np.diff(times) > 0) or not np.isfinite(values).all():
        raise ValueError("関節角の時系列が不正です")
    factor = 1 - tolerance_percent / 100
    high, low = 80 * factor, -10 * factor
    peak = int(values.argmax())
    end = peak + int(values[peak:].argmin())
    flexed = np.flatnonzero(values >= high)
    extended = np.flatnonzero(values[peak + 1 :] <= low) + peak + 1
    return dict(
        flexion_limit_deg=high,
        extension_limit_deg=low,
        flexion_deg=float(values[peak]),
        flexion_s=float(times[peak]),
        extension_deg=float(values[end]),
        extension_s=float(times[end]),
        flexion_reached_s=float(times[flexed[0]]) if flexed.size else None,
        extension_reached_s=float(times[extended[0]]) if extended.size else None,
        reached_in_order=bool(flexed.size and extended.size),
    )


def evaluate(root, percent):
    analysis = root / "analysis"
    report = json.loads((analysis / "summary.json").read_text("utf8"))
    table = analysis / "motion.csv"
    if report["status"] not in ("completed", "rejected") or worker.digest(table) != report["motion_csv_sha256"]:
        raise ValueError("正常終了した解析と対応する CSV が必要です")
    if report["case"]["variant"] == "unloaded":
        raise ValueError("無荷重対照は可動域の判定対象外です")
    with table.open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    times = np.array([float(row["time_s"]) for row in rows])
    if len(times) != report["steps"] + 1 or not np.isclose(times[-1], report["case"]["duration"]):
        raise ValueError("必要な保存状態がありません")
    result = dict(id=report["id"], status=report["status"], tolerance_percent=percent, states=len(times))
    for joint in ("pip", "dip"):
        values = np.array([float(row[joint + "_deg"]) for row in rows])
        exact = assess(times, values, 0)
        for key in ("flexion_deg", "flexion_s", "extension_deg", "extension_s"):
            if exact[key] != report["checks"][joint][key]:
                raise ValueError("解析記録と角度が一致しません")
        result[joint] = dict(exact=exact, allowed=assess(times, values, percent))
    # 元の物理判定と時間積分の成否を引き継ぐ。許容誤差を貫入・反転に適用しない。
    result["failed_non_rom_checks"] = [k for k in report["violations"] if k not in ("pip", "dip")]
    result["both_reached"] = not result["failed_non_rom_checks"] and all(
        result[k]["allowed"]["reached_in_order"] for k in ("pip", "dip")
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--percent", type=float, default=5)
    args = parser.parse_args()
    verdict = evaluate(args.directory, args.percent)
    jobs.save(args.directory / "analysis/amplitude.json", verdict)
    print(json.dumps(verdict, indent=2))
