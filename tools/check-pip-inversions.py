"""停止試験の詳細ログを照合し、棄却された反復で負の J を生じた組織を特定する。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip.model import PipCase


def locations(deck):
    """入力の要素番号を用いる。領域間の連番や剛体の挿入位置を仮定しない。"""
    mapping = {}
    for group in ET.fromstring(deck.xml()).findall("Mesh/Elements"):
        name = group.attrib["name"]
        if group.attrib.get("type") != "hex8":
            continue
        ids = deck.deformable[name].nodes
        corners = np.stack([ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]], axis=-1)
        expected = np.concatenate([corners[:-1], corners[1:]], axis=-1)
        for ijk, element in zip(np.ndindex(*expected.shape[:3]), group.findall("elem"), strict=True):
            eid = int(element.attrib["id"])
            nodes = list(map(int, element.text.split(",")))
            if eid in mapping or not np.array_equal(expected[ijk], nodes):
                raise ValueError("要素番号・結合・組織の並びが一致しません")
            mapping[eid] = (name, *ijk)
    if not mapping:
        raise ValueError("立体の要素がありません")
    return mapping


def attempts(log, details=False, *, trial_points=False):
    """各試行増分について、全体の報告数とエラーの要素番号・積分点を照合する。"""
    begin = r"^=+ beginning time step (\d+) : (\S+) =+"
    parts = re.split(begin, log, flags=re.MULTILINE)
    event = (
        r"Negative jacobian was detected at element (\d+) at gauss point (\d+)\s*\*?\s*\*?\s*jacobian\s*=\s*([^*\s]+)"
    )
    result = []
    for j in range(1, len(parts), 3):
        step, t, block = parts[j : j + 3]
        final = re.findall(r"^-+\s+(converged|failed to converge) at time\s*:\s*(\S+)", block, re.MULTILINE)
        if len(final) != 1 or float(final[0][1]) != float(t):
            raise ValueError("増分の開始・終了が一致しません")
        count = sum(int(k or 1) for k in re.findall(r"\*\s+(?:(\d+) )?negative jacobians? detected\.", block, re.I))
        hits = [(int(eid), int(g), float(val)) for eid, g, val in re.findall(event, block, re.I)]
        # 探索中にも J を検査する診断ビルドでは、試行点の記録と
        # 増分を棄却した時だけ出力される総数は別の観測である。
        mismatch = details and len(hits) != count
        if trial_points:
            announced = len(re.findall("Negative jacobian was detected at element", block, re.I))
            if not details or len(hits) < count or len(hits) != announced:
                raise ValueError("探索点の反転記録に欠測があります")
            mismatch = False
        if mismatch or any(not np.isfinite(v) or v > 0 or not 1 <= g <= 8 for _, g, v in hits):
            raise ValueError("負のヤコビアンの数・積分点・値が不正です")
        result.append((int(step), float(t), final[0][0] == "converged", count, hits))
    if not result or result[-1][2] or not sum(r[3] for r in result):
        raise ValueError("反転を含む停止試験が必要です")
    return result


def read(folder, details, *, trace=False):
    meta = json.loads((folder / "case.json").read_text())
    case = PipCase(**meta["case"])
    if not case.layers or case.dynamic or case.volar:
        raise ValueError("背側の準静的な立体が必要です")
    jobs.verify_registration(folder, meta)
    stats = json.loads((folder / "worker.json").read_text())
    config = hashlib.sha256(worker.JACOBIAN_LOG).hexdigest() if details else None
    if stats.get("jacobian_log_config_sha256") != config or set(stats["files"]) != {
        "console.txt",
        "solve.log",
        "solve.xplt",
    }:
        raise ValueError("診断設定または一次ファイルに不一致があります")
    trial = jobs.read_trial(folder, case, meta)
    if trial.row["status"] != "failed" or "last_geometry" not in trial.row:
        raise ValueError("最後の収束姿勢を確認できた停止試験が必要です")
    frames = folder / "raw/solve.xplt"
    trial_points = trace and case.ls_check_jacobians
    if trial_points and (not details or not stats.get("trace_patch_sha256")):
        raise ValueError("探索中の詳細は停止時の診断専用です")
    steps = attempts((folder / "raw/solve.log").read_text(), details, trial_points=trial_points)
    times = xplt.saved_times(frames)
    values = xplt.read(frames, times, deck=trial.deck)
    return trial, stats, steps, times, values


def _comparison(a, b, *, independent=False, counts_only=False):
    left, base, steps, original, u = a
    right, detail, replay, times, v = b
    keys = ("threads", "binary_sha256", "exe_sha256", "libraries", "linear_solver", "returncode")
    if (
        any(base[k] != detail[k] for k in keys)
        or left.row["input_sha256"] != right.row["input_sha256"]
        or base["linear_solver"] != "pardiso"
        or [q[:3] for q in steps] != [q[:3] for q in replay]
        or (not counts_only and [q[3] for q in steps] != [q[3] for q in replay])
    ):
        raise ValueError("入力・実行条件・増分履歴が再現されません")
    if (
        not np.array_equal(times, original)
        or not u
        or set(u) != set(v)
        or any(u[k].shape != v[k].shape or not np.isfinite(u[k]).all() or not np.isfinite(v[k]).all() for k in u)
    ):
        raise ValueError("時刻・保存場の形・数値が不正です")
    delta = {str(k): float(np.max(np.abs(u[k].astype(float) - v[k].astype(float)), initial=0)) for k in u}
    same = all(np.array_equal(u[k], v[k]) for k in u)
    if not independent and not same:
        raise ValueError("詳細ログの試験で保存場が一致しません")
    return dict(
        input_sha256=left.row["input_sha256"],
        states=len(times),
        fields=len(u),
        attempts=len(steps),
        fields_identical=same,
        maximum_differences=delta,
        source=base["files"],
        detail=detail["files"],
        same_xplt=base["files"]["solve.xplt"] == detail["files"]["solve.xplt"],
        last_geometry=left.row["last_geometry"],
    )


def match(a, b, *, independent=False):
    """通常の再現検査。独立ログ同士の比較でも、反転数が異なれば不成立。"""
    return _comparison(a, b, independent=independent)


def discrepancy(a, b):
    """履歴の時刻・成否が同じで、反転数の異なる再試行の診断。再現結果には使わない。"""
    result = _comparison(a, b, independent=True, counts_only=True)
    diffs = []
    for i, (p, q) in enumerate(zip(a[2], b[2], strict=True), start=1):
        if p[3] != q[3]:
            diffs.append(dict(attempt=i, index=p[0], time=p[1], converged=p[2], original=p[3], diagnostic=q[3]))
    result.update(
        diagnostic_only=True,
        counts_match=not diffs,
        differences=diffs,
        original_total=sum(p[3] for p in a[2]),
        detailed_total=sum(q[3] for q in b[2]),
    )
    return result


def events(deck, steps):
    locations_by_id = locations(deck)
    previous = 0.0
    for attempt, (index, t, success, total, errors) in enumerate(steps, 1):
        for eid, g, v in errors:
            if eid not in locations_by_id:
                raise ValueError("反転した要素が立体にありません")
            name, layer, row, col = locations_by_id[eid]
            yield dict(
                attempt=attempt,
                index=index,
                previous_time=previous,
                target_time=t,
                previous_deg=np.interp(previous, deck.case.times, deck.case.angles),
                target_deg=np.interp(t, deck.case.times, deck.case.angles),
                converged=success,
                count=total,
                tissue=name,
                element=eid,
                gauss=g,
                jacobian=v,
                layer=layer,
                row=row,
                column=col,
            )
        if success:
            previous = t


def event_agreement(a, b):
    """同じ増分の中では並列処理でログの順序が替わる。重複を保ったまま要素と積分点を照合。"""

    def compare(fields):
        one, two = (Counter(tuple(r[k] for k in fields) for r in seq) for seq in (a, b))
        return dict(
            first=sum(one.values()), second=sum(two.values()), common=sum((one & two).values()), exact=one == two
        )

    return {
        keys[-1]: compare(keys)
        for keys in (("attempt", "tissue"), ("attempt", "element"), ("attempt", "element", "gauss"))
    }


def write_events(path, data):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("original", type=Path)
    cmd.add_argument("detailed", type=Path, help="同じ入力で worker.py --log-inversions を使った再試行")
    cmd.add_argument("--replicate", type=Path, help="もう一つの詳細ログ。元の保存場との不一致を残して再試行同士を比較")
    cmd.add_argument(
        "--diagnose-counts",
        action="store_true",
        help="試行時刻と成否が同じとき、反転数の相違を診断ファイルに出す。再現判定には使わない",
    )
    cmd.add_argument("--out", type=Path, required=True)
    args = cmd.parse_args()
    base = read(args.original, False)
    replay = read(args.detailed, True)
    checks = (
        discrepancy(base, replay)
        if args.diagnose_counts
        else match(base, replay, independent=args.replicate is not None)
    )
    data = list(events(replay[0].deck, replay[2]))
    checks.update(
        total=len(data),
        by_tissue=Counter(r["tissue"] for r in data),
        last_attempt=Counter(r["tissue"] for r in data if r["attempt"] == len(replay[2])),
    )
    if args.replicate:
        if args.replicate.samefile(args.detailed):
            cmd.error("独立した詳細ログの実行が必要です")
        second = read(args.replicate, True)
        checks["replicate"] = (
            discrepancy(base, second) if args.diagnose_counts else match(base, second, independent=True)
        )
        rep = list(events(second[0].deck, second[2]))
        checks["agreement"] = event_agreement(data, rep)
        checks["final_agreement"] = event_agreement(
            *([r for r in seq if r["attempt"] == len(replay[2])] for seq in (data, rep))
        )
        print(checks["agreement"], checks["final_agreement"])
    args.out.mkdir(parents=True, exist_ok=False)
    write_events(args.out / "inversions.csv", data)
    if args.replicate:
        write_events(args.out / "replicate.csv", rep)
    name = "diagnostic.json" if args.diagnose_counts else ("independent.json" if args.replicate else "verified.json")
    jobs.save(args.out / name, checks)
    print(checks["states"], checks["by_tissue"], checks["last_attempt"])


if __name__ == "__main__":
    main()
