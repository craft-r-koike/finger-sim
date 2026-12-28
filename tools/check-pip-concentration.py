"""全体モデルの中央索停止部と側索・横支靱帯接合部を全保存姿勢で再構成する。

途中終了した試行も最後の収束姿勢まで記録する。単独の合否は pip-study で判定する。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip import constitutive, normal
from fingersim.fem.pip.geometry import footprints, rotate
from fingersim.fem.pip.insertion import minimum_states, reactions
from fingersim.fem.pip.mechanics import history, work_steps
from fingersim.fem.pip.model import PipCase, make_pip


def read(job):
    meta = json.loads((job / "case.json").read_text())
    c = PipCase(**meta["case"])
    if c.volar or c.reverse or c.variant != "intact":
        raise ValueError("全付着の背側で軟部組織を主面とする試行が対象です")
    d = make_pip(c)
    jobs.verify_registration(job, meta)
    source = job / "input/model.feb"
    if d.xml() != source.read_bytes() or worker.digest(source) != meta["input_sha256"]:
        raise ValueError("中央索の入力不一致")
    info = json.loads((job / "worker.json").read_text())
    raw = job / "raw"
    for item in ("solve.log", "solve.xplt", "console.txt"):
        if worker.digest(raw / item) != info["files"][item]:
            raise ValueError("一次出力のハッシュ不一致")
    log = (raw / "solve.log").read_text(errors="replace")
    timeline = re.findall(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
    path = raw / "solve.xplt"
    saved = xplt.saved_times(path)
    if len(saved) != len(timeline) + 1 or not np.allclose(saved, [0, *map(float, timeline)], rtol=5e-6, atol=1e-10):
        raise ValueError("平衡時刻と XPLT が一致しません")
    if info["returncode"]:
        exact = {float(np.float32(v)): v for v in c.times}
        d.set_steps(np.array([exact.get(v, v) for v in saved]), np.arange(len(saved)))
    else:
        d.set_steps(*xplt.state_times(path, c.times))
    return d, xplt.read(path, d.times, deck=d), info


def regions(d):
    """同じ材料範囲を選ぶ。帯の接合は x = -2～+1 mm、その前後各 1 mm を含める。"""
    c = d.case
    k = 2**c.level
    central = d.sheets["central"]
    end = central.nodes.shape[2] - 1
    rim = end - c.footprint_cells
    yield "central", rim - 8 * k, end, rim
    for side in ("radial", "ulnar"):
        yield "band_" + side, (18 + c.extension) * k, (23 + c.extension) * k, (19 + c.extension) * k


def support(d, fields, x, rim):
    """固定縁の中央の骨面を共通の原点とし、支持条件ごとに拘束した節点だけを積算する。"""
    c = d.case
    if c.central_mount == "footprint":
        selected = np.s_[:, :1, :, rim:]
    elif c.central_mount == "edge":
        selected = np.s_[:, :1, :, rim : rim + 1]
    else:
        selected = np.s_[:, :, :, rim : rim + 1]
    origin = rotate(footprints(c.shift)["central"].grid()[3, 0], d.angles)
    if d.attachment is None:
        force = reactions(d.sheets["central"], fields)[selected].reshape(len(x), -1, 3)
        position = x[selected].reshape(len(x), -1, 3)
    else:
        ids = d.attachment.nodes[0].ravel() - 1
        force = -fields["reaction forces", 0][:, ids].astype(float)
        position = d.attachment.reference[0].reshape(-1, 3) + fields["displacement", 0][:, ids]
    work = np.r_[0.0, np.cumsum(work_steps(force, position))]
    f = force.sum(1)
    m = np.cross(position - origin[:, None], force).sum(1)
    return {
        **{f"support_{a}_N": f[:, j] for j, a in enumerate("xyz")},
        **{f"moment_{a}_N_mm": m[:, j] for j, a in enumerate("xyz")},
        "support_work_N_mm": work,
    }


def field_rows(job):
    """停止縁の直前・直後の一定の材料範囲で HEX8 の全ガウス点から再計算。"""
    for rows, *_ in field_states(*read(job)):
        yield from rows


def field_states(d, fields, info):
    """同じ材料点と領域を数表と分布表示の両方に渡す。"""
    c = d.case
    if not c.layers or c.central_grid != "nested" or info["returncode"]:
        raise ValueError("面内分割が入れ子の完走した立体を指定してください")
    s = d.sheets["central"]
    grid = s.nodes - 1
    k = 2**c.level
    nl, ny, nx = np.array(grid.shape) - 1
    rim = nx - c.footprint_cells
    x = s.reference + fields["displacement", 0][:, grid]
    reaction = support(d, fields, x, rim)
    region = np.s_[:, :, rim - 8 * k :]
    cells = d.mesh.find("Elements[@name='central']")
    nodes = np.array([e.text.split(",") for e in cells], dtype=int).reshape(nl, ny, nx, 8)[region].reshape(-1, 8) - 1
    X = d.pieces["central"][0][nodes]
    if not np.array_equal(grid[:-1, :-1, :-1][region].ravel(), nodes[:, 0]):
        raise ValueError("中央索の長手方向と要素順の不一致")
    grad, volume = constitutive.gradients(X)
    i, j, params = constitutive.material(d.mat.find("material[@name='central']"))
    axis = X[:, j] - X[:, i]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    col = np.broadcast_to(np.arange(-8 * k, c.footprint_cells), (nl, ny, nx - rim + 8 * k)).ravel()
    groups = {"near": (col >= -4 * k) & (col < 0), "rim": (col >= -k) & (col < 0), "proximal": col < -4 * k}
    if c.footprint_cells:
        groups["mounted"] = col >= 0
    peak = d.angles.argmax()
    start = d.base_indices[c.preload]
    for step in d.base_indices:
        u = fields["displacement", 0][step, nodes].astype(float)
        F = np.eye(3) + u.transpose(0, 2, 1)[:, None] @ grad
        stress, energy = constitutive.response(F, axis, *params)
        rows = [
            dict(
                id=c.key,
                xplt_sha256=info["files"]["solve.xplt"],
                step=int(step),
                phase="preload" if step < start else "flexion" if step <= peak else "extension",
                angle_deg=d.angles[step],
                mount=c.central_mount,
                level=c.level,
                layers=nl,
                **stats,
                **{k: v[step] for k, v in reaction.items()},
            )
            for stats in constitutive.regional_fields(F, axis, stress, energy, volume, groups)
        ]
        yield rows, F, axis, stress, volume


def bounds(job):
    d, fields, info = read(job)
    yield from normal.envelope(d, fields, info["files"]["solve.xplt"])


def rows(job):
    d, fields, info = read(job)
    x = history(d, fields)
    blocks = {}
    first = 0
    for name, sheet in d.sheets.items():
        count = sheet.surface(True).size // 4
        blocks[name] = slice(first, first + count)
        first += count
    c = d.case
    for key, start, stop, feature in regions(d):
        block = blocks[key]
        primary = d.sheets[key].surface(True)
        loads = {}
        for j, (contact, ((faces, _), _)) in enumerate(d.contacts.items()):
            if not np.array_equal(faces[block], primary.reshape(-1, 4)):
                raise ValueError("主面の要素順が一致しません")
            values = (
                fields["fs normal load", 2 * j + 1][:, block, 0].astype(float).reshape(len(d.times), *primary.shape[:2])
            )
            loads[contact + "_region_N"] = values[:, :, start:stop].sum((1, 2))
            loads[contact + "_tissue_N"] = values.sum((1, 2))
        y = x[key][:, :, :, start : stop + 1]
        dirs = y[:, -1] - y[:, 0]
        dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
        turn = np.degrees(np.arccos(np.clip(np.sum(dirs[:, :, :-1] * dirs[:, :, 1:], axis=-1), -1, 1)))
        for i, state in enumerate(minimum_states(y)):
            state["column"] += start
            state["from_distal"] += x[key].shape[3] - 1 - stop
            yield dict(
                id=c.key,
                returncode=info["returncode"],
                tissue=key,
                step=i,
                time=d.times[i],
                phase="preload"
                if d.times[i] < c.times[c.preload]
                else ("flexion" if d.times[i] <= c.times[c.angles.argmax()] else "extension"),
                angle_deg=d.angles[i],
                applied_N=d.forces[i],
                feature_column=feature,
                region_start=start,
                region_stop=stop,
                **state,
                peak_director_turn_deg=turn[i].max(),
                **{n: q[i] for n, q in loads.items()},
                xplt_sha256=info["files"]["solve.xplt"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fields", action="store_true", help="停止部近傍のガウス点の応力と支持反力")
    mode.add_argument("--envelope", action="store_true", help="未完了を含む保存状態で主面の法線貫入を検算")
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for folder in args.jobs:
            compute = field_rows if args.fields else bounds if args.envelope else rows
            for row in compute(folder):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
            print(folder.name, flush=True)


if __name__ == "__main__":
    main()
