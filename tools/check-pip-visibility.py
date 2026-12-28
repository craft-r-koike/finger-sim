"""骨外射影だけを除いた L2 背側シェルと対照の停止位置を、同じ実行バイナリで比較。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

from fingersim.fem import worker, xplt
from fingersim.fem.pip.insertion import minimum_states
from fingersim.fem.pip.mechanics import history

TOOLS = Path(__file__).resolve().parent
loading = runpy.run_path(str(TOOLS / "check-pip-shell-loading.py"))
inversions = runpy.run_path(str(TOOLS / "check-pip-inversions.py"))
TAG = b"      <fs_closed_bone>1</fs_closed_bone>\n"


def common_steps(x, y, preload):
    """時刻が初めて違ったら、それ以後の再一致を同一の履歴に数えない。"""
    for t in (x, y):
        if t.ndim != 1 or not len(t) or t[0] != 0 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
            raise ValueError("保存時刻の不整合")
    n = min(len(x), len(y))
    end = int(np.flatnonzero(x[:n] != y[:n]).min(initial=n))
    if end <= preload + 1:
        raise ValueError("屈曲中の共通区間がありません")
    return end


def settings(order):
    """実際にビルドに使った基礎パッチ、積分則、閉曲面判定とログ構成を固定する。"""
    if order not in (4, 16):
        raise ValueError("G4 または G16 が必要です")
    keys = dict(
        contact_patch_sha256="contact.patch",
        visibility_patch_sha256="visibility.patch",
        visibility_header_sha256="visibility.hpp",
    )
    if order == 16:
        keys["contact16_patch_sha256"] = "contact16.patch"
    return {
        **{k: worker.digest(TOOLS / ("febio-4.13-" + v)) for k, v in keys.items()},
        "jacobian_log_config_sha256": hashlib.sha256(worker.JACOBIAN_LOG).hexdigest(),
    }


def same_build(base, changed, xml, other, order):
    if TAG in xml or other.count(TAG) != 2 or other.replace(TAG, b"") != xml:
        raise ValueError("骨外を除外する 2 行以外に XML の差があります")
    keys = ("system", "threads", "binary_sha256", "exe_sha256", "libraries")
    if any(not base.get(k) or base[k] != changed.get(k) for k in keys):
        raise ValueError("実行条件またはバイナリに差があります")
    expect = settings(order)
    for stats in (base, changed):
        hashes = {k: v for k, v in stats.items() if k.endswith(("_patch_sha256", "_header_sha256", "_config_sha256"))}
        if (
            stats.get("returncode") != 1
            or stats.get("linear_solver") != "pardiso"
            or stats.get("timeout")
            or set(stats["files"]) != {"console.txt", "solve.log", "solve.xplt"}
            or not stats["libraries"].get("libfebioxml.so")
            or hashes != expect
        ):
            raise ValueError("PARDISO の停止試験、パッチまたは詳細ログ設定が不正です")


def shell_map(deck):
    """入力 XML の各番号をシェル要素の節点と照合。列は近位から、行は幅方向。"""
    mesh = ET.fromstring(deck.xml())
    mapping = {}
    for group in mesh.findall("Mesh/Elements"):
        if group.get("type") != "q4eas":
            continue
        name = group.attrib["name"]
        surface = deck.sheets[name].surface()
        for rc, element in zip(np.ndindex(surface.shape[:2]), group.findall("elem"), strict=True):
            eid = int(element.attrib["id"])
            if eid in mapping or not np.array_equal(surface[rc], list(map(int, element.text.split(",")))):
                raise ValueError("シェルの要素番号・組織・節点が不一致です")
            mapping[eid] = (name, *rc)
    if {t[0] for t in mapping.values()} != set(deck.sheets) or not mapping:
        raise ValueError("シェルの組織が不足しています")
    return mapping


def events(log, closed, mapping, sizes, times):
    """試行増分ごとに反転の要素位置と投影を除いた回数を記録。後者は同一点の反復を含む。"""
    verified = re.findall(r"fs_closed_bone interface (\d+) verified (\d+) triangles", log)
    if [(int(i), int(n)) for i, n in verified] != (list(enumerate(sizes, 1)) if closed else []):
        raise ValueError("剛体表面の有向閉曲面の検査記録が一致しません")
    attempts = inversions["attempts"](log, True)
    blocks = re.split(r"^=+ beginning time step \d+ : \S+ =+", log, flags=re.M)
    pattern = r"fs_closed_bone interface (\d+) screened (\d+) projections"
    if re.search(pattern, blocks[0]) or (not closed and re.search(pattern, log)):
        raise ValueError("骨外の除外が対照または増分外で起きています")
    accepted = [0] + [item[1] for item in attempts if item[2]]
    if len(accepted) != len(times) or not np.allclose(accepted, times, rtol=5e-6, atol=1e-10):
        raise ValueError("平衡時刻と保存履歴が不一致です")
    steps, hits = [], []
    for j, (entry, block) in enumerate(zip(attempts, blocks[1:], strict=True), 1):
        step, t, ok, count, points = entry
        screened = Counter()
        for group, amount in re.findall(pattern, block):
            if group not in ("1", "2") or not int(amount):
                raise ValueError("骨外の除外数が不正です")
            screened[int(group)] += int(amount)
        stamp = dict(attempt=j, step=step, proposed_time=t, converged=ok)
        steps.append(dict(**stamp, negatives=count, p1_screened=screened[1], p2_screened=screened[2]))
        for eid, gp, jac in points:
            if eid not in mapping:
                raise ValueError("反転要素がシェルに属しません")
            name, row, col = mapping[eid]
            hits.append(dict(**stamp, element=eid, tissue=name, row=row, column=col, solver_gp=gp, solver_jacobian=jac))
    return steps, hits


def fields(source):
    d = source.trial.deck
    d.set_steps(source.saved, np.arange(len(source.saved)))
    f = xplt.read(source.path, source.saved, deck=d)
    return history(d, f)


def states(pair, positions, common):
    """全組織の表裏節点を比較。ANS は raw が最小の同じ点での参考値。"""
    for closed, (source, pos) in enumerate(zip(pair, positions, strict=True)):
        d = source.trial.deck
        for name, grid in pos.items():
            diff = positions[1][name][:common] - positions[0][name][:common]
            maxima = np.linalg.norm(diff, axis=-1).reshape(common, -1).max(axis=1)
            for i, record in enumerate(minimum_states(grid)):
                if not record["J_raw"] > 0:
                    raise ValueError("保存時刻でシェルの表裏が反転しました")
                yield dict(
                    closed=bool(closed),
                    tissue=name,
                    step=i,
                    time=source.saved[i],
                    angle_deg=d.angles[i],
                    common=i < common,
                    max_node_difference_mm=maxima[i] if i < common else None,
                    **record,
                )


def check_points(samples, projections):
    """局所の実際の積分点で、骨外の点しかなければ荷重ゼロを確認する。"""
    by_face = {}
    for r in projections:
        if not r["actual_rule"]:
            continue
        key = r["step"], r["contact"], r["face"]
        by_face.setdefault(key, []).append(r)
    counts = Counter()
    for (i, name, _), group in by_face.items():
        positive = any(p["inside"] for p in group)
        if any((p["face_load_N"] > 0) != positive for p in group):
            raise ValueError("骨への投影の内外と荷重に矛盾があります")
        counts[i, name] += int(positive)
    if any(counts[r["step"], r["contact"]] != r["active_faces"] for r in samples):
        raise ValueError("中央索停止部で射影と荷重の対応が取れません")


def run(pair, stats, logs, order, common):
    tables = {k: [] for k in ("loading", "projection", "rule", "attempt", "negative")}
    mapping = shell_map(pair[0].trial.deck)
    if mapping != shell_map(pair[1].trial.deck):
        raise ValueError("シェルの並びが不一致です")
    for closed, (source, info, log) in enumerate(zip(pair, stats, logs, strict=True)):
        d = source.trial.deck
        sizes = [len(d.pieces[k][2]) for k in ("p1", "p2")]
        attempts, hits = events(log, bool(closed), mapping, sizes, source.saved)
        samples, projections, checks = loading["examine"](source, order, common, require_unloaded=False)
        if closed:
            check_points(samples, projections)
        for record in checks:
            for n in (4, 16):
                record.setdefault(f"g{n}_excluded", 0)
        for name, records in zip(tables, (samples, projections, checks, attempts, hits), strict=True):
            tables[name].extend(
                {**r, "closed": bool(closed), "order": order, "log_sha256": info["files"]["solve.log"]} for r in records
            )
    tables["tissue"] = [dict(order=order, **r) for r in states(pair, list(map(fields, pair)), common)]
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs=2, metavar="JOB", type=Path, help="骨外判定なし、ありの順")
    p.add_argument("--rule", type=int, choices=(4, 16), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    stats = [json.loads((path / "worker.json").read_text()) for path in a.jobs]
    xml = [(path / "input/model.feb").read_bytes() for path in a.jobs]
    same_build(*stats, *xml, a.rule)
    pair = [loading["cut"]["replay_input"](path, "observed", closed_bone=bool(i)) for i, path in enumerate(a.jobs)]
    common = common_steps(*(s.saved for s in pair), pair[0].case.preload)
    logs = [(path / "raw/solve.log").read_text() for path in a.jobs]
    tables = run(pair, stats, logs, a.rule, common)
    a.out.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        loading["write"](a.out, key, rows)
    print("verified", a.rule, common, {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
