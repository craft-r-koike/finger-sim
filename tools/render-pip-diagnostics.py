"""掌側の接触積分と、中央索局所試験の同一姿勢を比較する自己完結 HTML。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np

from fingersim.fem import worker, xplt
from fingersim.fem.contact_metrics import _volume_rule
from fingersim.fem.pip.constitutive import gauss_components
from fingersim.fem.pip.edge_records import check_frame, edge_series
from fingersim.fem.pip.geometry import Bone, bones, rotate
from fingersim.fem.pip.localization import load_comparison
from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.model import baselines
from fingersim.fem.pip.pressure import (
    SURFACE_AXES,
    mean_pressure_effects,
    motion_key,
    motion_values,
    sampling_pair,
    sampling_series,
)
from fingersim.fem.pip.study import plan
from fingersim.fem.solid import Solid

HERE = Path(__file__).resolve().parent
CONTACTS = ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2")
DENSE = 16384


def compact(x):
    return float(f"{x:.7g}") if x is not None and np.isfinite(x) else None


def surface_data(frozen, summary, key, i, n):
    raw = frozen.calc(key, i, 0)
    arr = frozen.section(key, i, -n) if n < 0 else frozen.calc(key, i, n) if n else raw
    stats = summary(arr, raw)
    active = np.flatnonzero(arr[:, 0] > 0)
    pressure = arr[active, 1] / arr[active, 0]
    ids = active[np.argsort(-pressure, kind="stable")]
    share = 0
    rows = []
    rank = stats["face_id"]
    for j in ids:
        a, force, gap = arr[j, :3]
        share += a / stats["area_mm2"]
        rows.append([int(j + 1), compact(force / a), compact(force), compact(a), compact(gap), compact(share)])
    return dict(
        p=compact(stats["p95_MPa"]),
        a=compact(stats["area_mm2"]),
        force=compact(stats["normal_N"]),
        resultant=compact(np.linalg.norm(frozen.f["contact force", 2 * frozen.par[key][0] + 1][i, 0].astype(float)))
        if n == 0
        else None,
        gap=compact(stats["gap_mm"]),
        rank=rank,
        faces=rows,
        deep=int(arr[:, 2].argmax() + 1) if len(ids) else None,
    )


def locations(quad, model, key, frame, face):
    """同一の参照面座標上で有効な点だけを記録。色とは別にマーカーを描く。"""
    c = model.d.case
    _, a, b, _, radius = model.par[key]
    x = model.x + model.f["displacement", 0][frame]
    primary = x[a[[face - 1]]]
    if c.section_order:
        pos = quad["sections"](primary, x[b], c.section_order, radius, samples=True)[:, :2]
    else:
        _, dots = model.profile(key, frame, face, c.contact_points)
        pos = quad["rule"](c.contact_points)[dots > 0, :2]
    return base64.b64encode(np.rint(255 * pos).astype("uint8").tobytes()).decode("ascii")


def snapshot(quad, left, right, key, step, i, j, methods):
    pair = [(left, i), (right, j)]
    cases = [[surface_data(o, quad["summary"], key, t, n) for o, t in pair] for n in methods]
    ids = list(dict.fromkeys(item["rank"] for group in cases for item in group if item["rank"]))
    for item in cases[-1]:
        if item["deep"] and item["deep"] not in ids:
            ids.append(item["deep"])
    # 色の格子と面積・荷重の積分は分離する。色は表示用の 32×32、注目姿勢だけ 64×64。
    detail = step in {"e48", "e44", "e68", "f6", "f10", "f88"}
    side = 64 if detail else 32
    profiles = []
    for face in ids:
        items = []
        for model, index in pair:
            if model.d.case.contact_points == 4 and not model.d.case.section_order:
                _, dots = model.profile(key, index, face, 4)
                points = dict(dots=dots.round(7).tolist())
            else:
                points = dict(active=locations(quad, model, key, index, face))
            _, dense = model.profile(key, index, face, side**2)
            level = np.rint(dense * 1000)
            if np.max(level) > 65535:
                raise ValueError("面圧の表示範囲を超えました")
            values = np.where(dense > 0, np.maximum(level, 1), 0).astype("<u2")
            items.append(dict(**points, data=base64.b64encode(values.tobytes()).decode("ascii")))
        profiles.append(dict(id=face, items=items))
    return dict(step=step, cases=cases, side=side, profiles=profiles)


def pressure_data(full):
    quad = runpy.run_path(str(HERE / "check-pip-quadrature.py"))
    mapping = json.loads((full / "pip-input.json").read_text())["cases"]
    return comparison_data(quad, full / mapping["volar_four"], full / mapping["volar_eight"], initial=True)


def comparison_data(quad, a, b, *, initial=False):
    left, right = [quad["Frozen"](path) for path in (a, b)]
    c = left.d.case
    if not (c.volar and c.layers in (2, 4, 8) and replace(c, solid_layers=c.layers * 2) == right.d.case):
        raise ValueError("厚み分割以外が一致し、層数を倍増した立体が必要です")
    base = replace(
        c,
        solid_layers=2,
        layer_spacing="uniform",
        tensor_penalty=False,
        nominal_penalty=False,
        paired_contact=False,
        section_order=0,
        contact_points=4,
    )
    if base != baselines()[1]:
        raise ValueError("表示対象の格子、荷重、角度が異なります")
    if initial and c != replace(baselines()[1], solid_layers=4):
        raise ValueError("初回の条件が必要です")
    methods = (0, DENSE, -8) if initial else (0, -8)
    packets = {key: [] for key in CONTACTS}
    for key in packets:
        faces = [m.x[m.par[key][1]] for m in (left, right)]
        if not np.array_equal(*faces):
            raise ValueError("主面の参照形状が一致しません")
    for number, ((step, i), (other, j)) in enumerate(zip(left.frames(None), right.frames(None), strict=True)):
        if step != other:
            raise ValueError("角度の不一致")
        for key, rows in packets.items():
            rows.append(snapshot(quad, left, right, key, step, i, j, methods))
        if number % 15 == 0:
            print(number, step, flush=True)
    return dict(
        contacts=packets,
        hashes=[m.info["files"]["solve.xplt"] for m in (left, right)],
        ids=[m.d.case.key for m in (left, right)],
        methods=methods,
        layers=[c.layers, right.d.case.layers],
        order=c.section_order,
        tensor=c.tensor_penalty,
        nominal=c.nominal_penalty,
        graded=c.layer_spacing == "graded",
        points=c.contact_points,
    )


def local_data(parent, folder, mode="short"):
    inspection = runpy.run_path(str(HERE / "check-pip-insertion.py"))
    ref = (
        inspection["reference"](parent, cycle=mode == "cycle")
        if mode in ("short", "cycle")
        else inspection["replay_reference"](parent, mode)
    )
    if ref[-1] != json.loads((folder / "source.json").read_text()):
        raise ValueError("局所試験の境界が異なります")
    records = {}
    for name in inspection["names"](ref):
        if mode == "cycle" and name in ("ans", "eas"):
            # 失敗した形式の不足区間を平衡姿勢で埋めない。30° 対照と停止前の再現だけに表示。
            continue
        args = inspection["CASES"][name]
        stats = list(inspection["measure"](ref, folder, name))
        d, _ = inspection["build"](ref, *args)
        path = folder / name / "raw/solve.xplt"
        times, ix = xplt.state_times(path, d.times)
        d.set_steps(times, ix)
        grid = history(d, xplt.read(path, times, deck=d))["central"][ix]
        values = np.full((len(ix), grid.shape[2] - 1, grid.shape[3] - 1), np.inf)
        for layer in Solid(grid, None).layers:
            for *_, dv in _volume_rule(layer):
                np.minimum(values, dv / dv[0], out=values)
        frames = []
        for i, row in enumerate(stats):
            if not np.isfinite(values[i]).all():
                raise ValueError("局所の体積比が非有限です")
            if not np.isclose(values[i].min(), row["J_raw"], rtol=1e-10):
                raise ValueError("局所の最小体積比が不一致")
            fields = {
                k: compact(row[k])
                for k in (
                    "angle_deg",
                    "J_raw",
                    "J_normal",
                    "J_ans",
                    "E13_raw",
                    "E13_ans",
                    "cut_work_N_mm",
                    "insertion_moment_y_N_mm",
                    "distal_axial_MPa",
                )
            }
            g = grid[i, [0, -1]]
            # 投影による短縮と区別し、対応する上下面節点の三次元直線距離を求める。
            distances = np.linalg.norm(g[1] - g[0], axis=-1)
            length = distances[[0, len(distances) // 2, -1]]
            if mode == "global":
                from fingersim.fem.pip.geometry import rotate

                g = rotate(g, -row["angle_deg"])
            faces = g[:, [0, -1]][:, :, :, [0, 2]]
            frames.append(
                dict(
                    **fields,
                    phase=row["phase"],
                    row=row["row"],
                    col=row["column"],
                    field=np.rint(values[i] * 10000).astype(int).tolist(),
                    edges=faces.round(6).tolist(),
                    lengths=length.round(8).tolist(),
                    jump_mm=compact(abs(np.diff(length[0])).max()),
                )
            )
        records[name] = dict(
            frames=frames, xplt=worker.digest(path), residual=compact(stats[0]["peak_balance_fraction"])
        )
        print(name, flush=True)
    return records


def bone_trace(edges):
    """表示する幅の下縁の (x,y) に対応する P2 の z を求める。投影図専用。"""
    u = np.arange(4)[:, None] / 4
    samples = edges[..., :-1, None, :] * (1 - u) + edges[..., 1:, None, :] * u
    edges = np.concatenate([samples.reshape(*edges.shape[:-2], -1, 3), edges[..., -1:, :]], axis=-2)
    points = edges.reshape(-1, 3)
    b = bones()[1]
    p = b.vertices[b.faces, :2]
    keep = np.all((p.max(1) >= points[:, :2].min(0)) & (p.min(1) <= points[:, :2].max(0)), axis=1)
    local = Bone(b.name, b.vertices, b.faces[keep])
    z = np.concatenate(
        [
            local.surface(*chunk[:, :2].T, dorsal=True, allow_missing=True)
            for chunk in np.array_split(points, 1 + len(points) // 256)
        ]
    )
    return np.stack([points[:, 0], z], axis=1).reshape(*edges.shape[:-1], 2)


def support_data(job):
    """停止縁の前後を P2 座標系に戻す。集計は全幅、断面表示は幅方向の三列。"""
    check = runpy.run_path(str(HERE / "check-pip-concentration.py"))
    d, fields, info = check["read"](job)
    c = d.case
    if info["returncode"] or not c.layers or c.central_mount not in ("clamp", "footprint"):
        raise ValueError("往復が完了した背側立体の全厚固定、面固定または支持層を指定してください")
    k, extra = 2**c.level, c.footprint_cells
    cols = 8 * k + extra
    s = d.sheets["central"]
    ix = d.base_indices
    ny = s.nodes.shape[1] - 1
    lanes = [0, ny // 2, ny - 1]

    def xyz(sheet, columns):
        index = np.s_[:, :, -columns - 1 :]
        u = fields["displacement", 0][ix[:, None, None, None], sheet.nodes[index] - 1]
        return rotate(sheet.reference[index] + u, -d.angles[ix, None, None, None])

    def tracks(grid):
        # 各幅要素の中央線。変位と同じ双一次補間。
        return (grid[:, :, lanes] + grid[:, :, np.add(lanes, 1)]) / 2

    def scaled(values):
        return np.rint(values * 10000).astype(int).tolist()

    coords = xyz(s, cols)
    tendon = tracks(coords)
    rim = 8 * k
    base = tendon[:, 0].copy()
    layer = None
    if d.attachment is not None:
        bond = xyz(d.attachment, extra)
        if np.max(abs(bond[:, -1] - coords[:, 0, :, rim:])) > 1e-8:
            raise ValueError("支持層と中央索の共有節点が不一致です")
        layer = tracks(bond)
        base[:, :, rim:] = layer[:, 0]
        motion = np.linalg.norm(bond[:, -1] - bond[0, -1], axis=-1).max(axis=(1, 2))
        minimum = np.minimum.reduce(
            [(v / v[0]).min(axis=(1, 2)) for part in Solid(bond, None).layers for *_, v in _volume_rule(part)]
        )
    boundary = bone_trace(base)
    frames = []
    names = (
        "minimum_J",
        "mean_axial_MPa",
        "peak_tensile_MPa",
        "peak_compressive_MPa",
        "peak_shear_MPa",
        "moment_y_N_mm",
    )
    for t, (rows, F, axis, stress, volume) in enumerate(check["field_states"](d, fields, info)):
        r = next(item for item in rows if item["region"] == "near")
        J, _, axial, shear = gauss_components(F, axis, stress)
        elem = dict(
            minimum_J=J.min(1),
            mean_axial_MPa=(axial * volume).sum(1) / volume.sum(1),
            peak_tensile_MPa=axial.max(1),
            peak_compressive_MPa=axial.min(1),
            peak_shear_MPa=shear.max(1),
        )
        maps = {name: v.reshape(c.layers, ny, cols) for name, v in elem.items()}
        for name, v in maps.items():
            mask = v[:, :, rim - 4 * k : rim]
            if name == "mean_axial_MPa":
                weights = volume.sum(1).reshape(c.layers, ny, cols)[:, :, rim - 4 * k : rim]
                agg = np.average(mask, weights=weights)
            else:
                agg = mask.min() if name in ("minimum_J", "peak_compressive_MPa") else mask.max()
            if not np.isclose(agg, r[name], rtol=1e-10, atol=1e-12):
                raise ValueError("表示と全幅の材料領域集計が不一致です")
        frames.append(
            dict(
                angle_deg=float(r["angle_deg"]),
                phase=r["phase"],
                **{name: compact(r[name]) for name in names},
                support_J=compact(minimum[t]) if layer is not None else None,
                motion_um=compact(motion[t] * 1000) if layer is not None else None,
                views=[
                    dict(
                        tissue=scaled(tendon[t, :, j][:, :, [0, 2]]),
                        bond=scaled(layer[t, :, j][:, :, [0, 2]]) if layer is not None else None,
                        bone=[scaled(pt) if np.isfinite(pt[1]) else None for pt in boundary[t, j]],
                        maps={name: scaled(v[:, lane]) for name, v in maps.items()},
                    )
                    for j, lane in enumerate(lanes)
                ],
            )
        )
    if len(frames) != len(c.times) or [(f["phase"], f["angle_deg"]) for f in frames].count(("flexion", 90.0)) != 1:
        raise ValueError("支持部の比較に必要な姿勢が不足しています")
    return dict(
        id=c.key,
        sha256=info["files"]["solve.xplt"],
        mount=c.central_mount,
        layers=c.layers,
        spacing=c.layer_spacing,
        support=c.support_layers,
        modulus=c.support_modulus,
        resolution=c.support_resolution,
        order=c.section_order,
        points=c.contact_points,
        tensor=c.tensor_penalty,
        level=c.level,
        rim=rim,
        ny=ny,
        frames=frames,
    )


def add_localization(paths, supports):
    """停止縁の差を、断面を取り出した全体モデル二つと照合する。"""
    cases = {s["id"]: s for s in supports}
    pairs = []
    seen = set()
    fields = (
        "aa",
        "ab",
        "ba",
        "bb",
        "difference",
        "position_change",
        "field_change",
        "second_at_first_peak",
        "first_at_second_peak",
        "first_from_bottom_mm",
        "second_from_bottom_mm",
        "first_from_top_mm",
        "second_from_top_mm",
        "first_row",
        "second_row",
        "first_column_from_rim",
        "second_column_from_rim",
    )
    for path in paths:
        raw = load_comparison(path)
        info = raw["minimum_J"][0]
        key = info["first"], info["second"]
        if key in seen or not all(k in cases for k in key):
            raise ValueError("停止縁の断面がないか比較が重複しています")
        seen.add(key)
        for side, col, k in zip(("first", "second"), ("aa", "bb"), key, strict=True):
            s = cases[k]
            if info[side + "_xplt"] != s["sha256"]:
                raise ValueError("停止縁の比較と断面データの一次出力が異なります")
            for name, values in raw.items():
                if name not in s["frames"][0]:
                    continue
                for r, f in zip(values, s["frames"], strict=True):
                    if (
                        r["phase"] != f["phase"]
                        or r["angle_deg"] != f["angle_deg"]
                        or not np.isclose(f[name], r[col], rtol=1e-6, atol=1e-11)
                    ):
                        raise ValueError("停止縁の比較の姿勢または極値が不一致です")
        curves = {
            name: [{f: compact(r[f]) for f in fields} for r in seq]
            for name, seq in raw.items()
            if name in cases[key[0]]["frames"][0]
        }
        pairs.append(dict(ids=key, axis=info["axis"], curves=curves))
    return pairs


def add_rank(paths, body, names, status, differences, motion_paths=(), margins=()):
    """面ごとの寄与を出典・姿勢で照合し、画面に必要な項目だけを付加する。"""
    groups = {tuple(g["ids"]): g for g in [body, *body["others"]]}
    by_id = {}
    for row in differences.values():
        if row["axis"] in SURFACE_AXES and row["defined"] == "True":
            k = names[row["first"]], names[row["second"]], row["quantity"].removesuffix("_p95_MPa")
            by_id.setdefault(k, []).append(row)
    peaks, motions = set(), {}
    samples = []
    for path in margins:
        with path.open(encoding="utf-8") as stream:
            samples.extend(csv.DictReader(stream))
    groups_by_pose = sampling_series(samples)
    used = set()
    for path in motion_paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                k = motion_key(row)
                if k in motions:
                    raise ValueError("表面運動の内訳が重複しています")
                motions[k] = row
    for path in paths:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if r["method"] != "solver":
                    continue
                motion = motions.pop(motion_key(r), None)
                values = motion_values(motion, r) if motion else {}
                if not r["signed_change_MPa"]:
                    continue
                pair = r["first"], r["second"]
                contact = r["contact"]
                angle = float(r["angle_deg"])
                key = (*pair, contact)
                if [status[p][1] for p in pair] != [r["first_xplt"], r["second_xplt"]]:
                    raise ValueError("P95 分解に使った一次出力が台帳と異なります")
                value = float(r["signed_change_MPa"])
                parts = {}
                for name, columns in (
                    ("field", ("integration_MPa", "direct_stiffness_MPa", "equilibrated_shape_MPa")),
                    ("face", ("tracked_load_contribution_MPa", "tracked_area_contribution_MPa", "face_switch_MPa")),
                ):
                    if r.get(columns[0]):
                        nums = [float(r[col]) for col in columns]
                        if not np.isclose(sum(nums), value, atol=1e-11, rtol=1e-10):
                            raise ValueError("P95 の寄与の和が不一致です")
                        parts[name] = [compact(v) for v in nums]
                if not parts:
                    continue
                if motion and "field" in parts:
                    parts["motion"] = dict(
                        missing=int(motion["missing"]),
                        size=int(motion["combinations"]),
                        values=[
                            [
                                compact(v),
                                compact(float(motion[name + "_min_MPa"])),
                                compact(float(motion[name + "_max_MPa"])),
                            ]
                            for name, v in values.items()
                        ],
                    )
                parts.update(delta=compact(value), ids=[int(r[k]) for k in ("first_face", "second_face")])
                parts["axis"] = r.get("axis", "solid_layers")
                if parts["axis"] not in SURFACE_AXES:
                    raise ValueError("順位の分解に異なる面を対応付けています")
                if effect := mean_pressure_effects(r):
                    whole = [effect[k + "_effect_MPa"] for k in ("normal", "total_area", "distribution")]
                    if not np.isclose(sum(whole), value, atol=1e-11, rtol=1e-9):
                        raise ValueError("接触領域全体の差の分解が不一致です")
                    parts["whole"] = list(map(compact, whole))
                    parts["factor"] = [compact(effect["factor_" + name]) for name in ("first", "second")]
                    parts["total"] = [
                        [compact(float(r[name + "_" + k])) for k in ("normal_N", "area_mm2")]
                        for name in ("first", "second")
                    ]
                if groups_by_pose and (series := sampling_pair(groups_by_pose, r)):
                    parts["samples"] = series
                    used.update((name, *motion_key(r)[2:]) for name in pair)
                parts["shares"] = []
                for which in ("first", "second"):
                    high, through, area = (
                        float(r[f"{which}_{key}"]) for key in ("share_above", "share_through", "area_mm2")
                    )
                    if not (0 <= high <= 0.05 + 1e-12 and 0.05 - 1e-12 <= through <= 1 + 1e-12 and area > 0):
                        raise ValueError("面積累積が 95% の順位を挟んでいません")
                    parts["shares"].append([high, through, area])
                if r["at_peak"] == "True":
                    if key in peaks:
                        raise ValueError("P95 分解の重複です")
                    peaks.add(key)
                    for row in by_id.get(key, []):
                        if (
                            row["axis"] != parts["axis"]
                            or row["branch"] != r["phase"]
                            or float(row["angle_deg"]) != angle
                            or not np.isclose(abs(value), float(row["max_abs"]), atol=1e-11, rtol=1e-9)
                        ):
                            raise ValueError("比較表の P95 の差が最大となる姿勢が不一致です")
                        row["breakdown"] = parts
                if pair in groups and contact in groups[pair]["contacts"]:
                    frame = groups[pair]["contacts"][contact][int(angle if r["phase"] == "flexion" else 180 - angle)]
                    step = ("f" if r["phase"] == "flexion" else "e") + str(int(angle))
                    a, b = frame["cases"][0]
                    if (
                        frame["step"] != step
                        or parts["ids"] != [a["rank"], b["rank"]]
                        or not np.isclose(b["p"] - a["p"], value, atol=2e-6, rtol=2e-6)
                    ):
                        raise ValueError("面圧分布図と選ばれた面が不一致です")
                    frame["breakdown"] = parts
    if motions:
        raise ValueError("表面運動の出典と対応する順位表がありません")
    if groups_by_pose.keys() != used:
        raise ValueError("同一姿勢での順位検算に対応する順位表がありません")


def projection_trials(paths, body):
    """試験片の終端変位を照合した 8 条件。局所解の相違を明記し、未完了状態は描かない。"""
    cases = {"short": body["local"], **body["localTrials"]}
    output = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        sources = {r["source"] for r in rows}
        if len(sources) != 1 or len({r["parent_xplt_sha256"] for r in rows}) != 1:
            raise ValueError("局所再平衡の親が一致しません")
        source = sources.pop()
        if source not in cases or source in output or source == "cycle":
            raise ValueError("局所再平衡の境界が未指定または重複しています")
        probes = cases[source]
        expected = probes["standard"]["frames"]
        bounds = [0.0, 0.0, 0.0]
        result = {}
        failed = set()
        mismatches = []
        for r in rows:
            flags = [r[name] for name in ("tt", "rt", "st")]
            if not set(flags) <= {"True", "False"}:
                raise ValueError("局所再平衡の成分指定が不正です")
            code = sum(2**i for i, v in enumerate(flags) if v == "True")
            title = "-".join(k for k, v in zip(("tt", "rt", "st"), flags, strict=True) if v == "True") or "direct"
            slot = result.setdefault(code, [])
            j = len(slot)
            if (
                r["projection"] != title
                or code in failed
                or int(r["step"]) != j
                or j >= len(expected)
                or not np.isclose(float(r["angle_deg"]), expected[j]["angle_deg"], atol=1e-6)
            ):
                raise ValueError("補間成分または両端運動の時刻列が一致しません")
            if r["solved"] == "False":
                if not r["reason"]:
                    raise ValueError("未完了の理由がありません")
                failed.add(code)
                continue
            if r["solved"] != "True":
                raise ValueError("局所の平衡状態が不明です")
            if code in (0, 7):
                native = probes["ans" if code else "standard"]
                errors = [float(r[v]) for v in ("max_delta_mm", "max_force_delta_N")]
                matched = max(errors) <= 1e-6
                if (
                    native["xplt"] != r["febio_xplt_sha256"]
                    or r["reference_match"] != str(matched)
                    or not np.isfinite(errors).all()
                    or min(errors) < 0
                    or (matched and abs(float(r["J_raw"]) - native["frames"][j]["J_raw"]) > 1e-4)
                ):
                    raise ValueError("基準となるシェルの出典・判定値が不整合です")
                if not matched:
                    mismatches.append(dict(code=code, step=j, errors=errors))
                bounds[:2] = [max(bound, error) for bound, error in zip(bounds[:2], errors, strict=True)]
            vals = [float(r[k]) for k in ("J_raw", "min_J_used", "energy_N_mm", "free_residual_N")]
            if not np.isfinite(vals).all() or min(vals[:2]) <= 0 or vals[3] > 1e-9:
                raise ValueError("局所解の体積比または釣り合いが不正です")
            bounds[2] = max(bounds[2], vals[3])
            slot.append([*vals[:3], r["positive_definite"] == "True"])
        if set(result) != set(range(8)) or any(len(v) != len(expected) and k not in failed for k, v in result.items()):
            raise ValueError("局所の 8 条件に不足があります")
        output[source] = dict(
            states=result,
            bounds=bounds,
            failed=sorted(failed),
            mismatches=mismatches,
            parent=rows[0]["parent_xplt_sha256"],
        )
    return output


def stability_data(folder, body):
    """局所解での出典、体積比と最小固有値の差分検算を照合する。"""

    def read(name):
        with (folder / (name + ".csv")).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    states = read("states")
    if not states:
        raise ValueError("剛性の検査値がありません")
    source = states[0]["source"]
    trial = body["projection"][source]
    if "modes" in trial:
        raise ValueError("剛性の検証が重複しています")
    local = body["local"] if source == "short" else body["localTrials"][source]
    seen = set()
    unstable = []
    for row in states:
        name, k = row["name"], int(row["step"])
        if (name, k) in seen or name not in ("standard", "ans") or row["verified"] != "True":
            raise ValueError("剛性の試験が重複または未照合です")
        seen.add((name, k))
        frame = local[name]["frames"][k]
        if (
            row["source"] != source
            or row["parent_xplt_sha256"] != trial["parent"]
            or row["xplt_sha256"] != local[name]["xplt"]
            or not np.isclose(frame["angle_deg"], float(row["angle_deg"]), atol=1e-6)
            or not np.isclose(frame["J_raw"], float(row["J_raw"]), atol=1.0e-4)
            or float(row["max_delta_mm"]) > 1.0e-6
            or float(row["max_force_delta_N"]) > 1.0e-6
            or float(row["free_residual_N"]) > 1.0e-10
        ):
            raise ValueError("剛性の検査値と局所シェルの出典が不整合です")
        if row["positive_definite"] == "False":
            unstable.append((name, k))
        elif row["positive_definite"] != "True":
            raise ValueError("剛性の判定が不明です")
    if len(seen) != sum(len(local[n]["frames"]) for n in ("standard", "ans")):
        raise ValueError("剛性の保存点が不足しています")
    trial["tested"] = len(states)
    trial["modes"] = []
    if not unstable:
        return
    spectra = read("modes")
    approaches = read("approach")
    for name, k in unstable:

        def match(r, name=name, k=k):
            return (
                r["name"] == name
                and int(r["step"]) == k
                and r["source"] == source
                and r["xplt_sha256"] == local[name]["xplt"]
                and r["parent_xplt_sha256"] == trial["parent"]
            )

        profiles = [r for r in spectra if match(r)]
        curves = [r for r in approaches if match(r)]
        if not curves or not profiles:
            raise ValueError("非正定値の試験に再計算がありません")
        label = f"{name}-{k}-"
        cases = ["febio"] + [f"solution{j}" for j in sorted({int(r["solution"]) for r in curves})]
        entry = dict(step=k, name=name, series=[], paths=[])
        with np.load(folder / "points.npz", allow_pickle=False) as data:
            base = data[label + "x"]
            for kind in cases:
                values = sorted((r for r in profiles if r["kind"] == kind), key=lambda r: float(r["delta_mm"]))
                if [float(r["delta_mm"]) for r in values] != [0.00025, 0.0005, 0.001]:
                    raise ValueError("微小摂動の検証が不完全です")
                rows = values[0]
                raw = kind == "febio"
                delta = data[label + "delta"] if raw else data[label + kind] - base
                if not np.isfinite(delta).all() or np.max(abs(delta[:, :, [0, -1]])) > 1.0e-12:
                    raise ValueError("両端が固定されていません")
                amplitude = np.linalg.norm(delta, axis=-1)
                if raw:
                    if not np.isclose(np.linalg.norm(delta), 1.0):
                        raise ValueError("固有ベクトルの大きさの不一致")
                elif not np.isclose(amplitude.max(), float(rows["max_delta_mm"]), atol=1.0e-10):
                    raise ValueError("解の変位の不一致")
                stiffness = float(rows["lambda_N_per_mm"])
                probes = []
                for r in values:
                    step, minus, plus, slope = (
                        float(r[c]) for c in ("delta_mm", "minus_change_N_mm", "plus_change_N_mm", "curvature_N_per_mm")
                    )
                    if (
                        not np.isclose((minus + plus) / step**2, slope, atol=1.0e-8)
                        or (slope > 0) != (stiffness > 0)
                        or (minus < 0) != (stiffness < 0)
                        or (plus < 0) != (stiffness < 0)
                    ):
                        raise ValueError("エネルギーの両側差分と接線の符号が不一致です")
                    probes.append([step, minus, plus, slope])
                entry["series"].append(
                    dict(
                        kind=kind,
                        stiffness=stiffness,
                        energy=float(rows["energy_N_mm"]),
                        field=amplitude.round(10).tolist(),
                        probes=probes,
                    )
                )
        for row in curves:
            j = int(row["solution"])
            change = float(row["delta_energy_N_mm"])
            if abs(entry["series"][j]["energy"] - entry["series"][0]["energy"] - change) > 1.0e-10:
                raise ValueError("再計算のひずみエネルギーが一致しません")
            entry["paths"].append([row["approach"], int(row["divisions"]), j])
        trial["modes"].append(entry)


def branch_data(path, body):
    """15° まで同じ境界を与えた局所試験のみを接線の検査と合わせて表示する。"""
    with path.open(encoding="utf-8") as stream:
        items = list(csv.DictReader(stream))
    trial = body["projection"]["short"]
    local = body["local"]["ans"]
    (point,) = (m for m in trial["modes"] if m["name"] == "ans" and local["frames"][m["step"]]["angle_deg"] == 17)
    if [int(r["division"]) for r in items] != [1, 2, 4, 8, 16] or items[0]["xplt_sha256"] != local["xplt"]:
        raise ValueError("17° の再計算の出典が一致しません")
    point["steps"] = []
    for r in items:
        n, lam, d0, d1 = (float(r[k]) for k in ("division", "lambda_N_per_mm", "base_delta_mm", "descent_delta_mm"))
        if (
            r["completed"] != "True"
            or r["parent_xplt_sha256"] != trial["parent"]
            or float(r["angle_deg"]) != 17
            or float(r["boundary_error_mm"]) > 1e-6
            or float(r["earlier_delta_mm"]) > 1e-6
            or int(r["steps_to_17"]) < n
            or (n == 1 and not np.isclose(point["series"][0]["stiffness"], lam, atol=1e-8))
        ):
            raise ValueError("刻みの細分により比較条件が異なります")
        point["steps"].append([int(n), lam, d0, d1])


def energy_paths(paths, body):
    """既に入っている 2 解と条件、角度、変形、出典が一致する仮想変形だけを載せる。"""
    cases = {"short": body["local"], **body["localTrials"]}
    grouped = {}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                k = "short" if row["source"] == "solid" else row["source"]
                target = row["target"]
                if k not in cases or target not in ("ans", "eas"):
                    raise ValueError("エネルギーの比較元がありません")
                for key, name in (("standard", "standard"), (target, "target")):
                    trial = cases[k][key]
                    if trial["xplt"] != row[name + "_xplt_sha256"]:
                        raise ValueError("エネルギーの試験片の出典が異なります")
                    if not np.isclose(trial["frames"][-1]["angle_deg"], float(row["angle_deg"]), atol=1e-6):
                        raise ValueError("エネルギーの計測角度が異なります")
                alpha = float(row["alpha"])
                if 0 <= alpha <= 1:
                    grouped.setdefault(k, {}).setdefault(target, []).append(
                        [alpha]
                        + [float(row[name]) for name in ("direct_N_mm", "normal_only_N_mm", "ans_N_mm", "J_raw")]
                    )
    for k, targets in grouped.items():
        if set(targets) != {"ans", "eas"}:
            raise ValueError("変形の比較に不足があります")
        for target, rows in targets.items():
            x = np.array(rows)
            if x[0, 0] != 0 or x[-1, 0] != 1 or np.any(np.diff(x[:, 0]) <= 0) or not np.isfinite(x).all():
                raise ValueError("変形の補間列が不正です")
            for j, name in ((0, "standard"), (-1, target)):
                if not np.isclose(x[j, 4], cases[k][name]["frames"][-1]["J_raw"], atol=1e-6):
                    raise ValueError("比較端の最小体積比が異なります")
    return grouped


def local_sections(body, path):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "boundary",
                "form",
                "index",
                "phase",
                "angle_deg",
                "line",
                "cells",
                "min_mm",
                "max_mm",
                "max_neighbor_difference_mm",
                "cell_at_max",
                "xplt_sha256",
            ]
        )
        for mode, group in {"short": body["local"], **body["localTrials"]}.items():
            for form, trial in group.items():
                for n, frame in enumerate(trial["frames"]):
                    for line, lengths in zip(("ulnar", "middle", "radial"), frame["lengths"], strict=True):
                        differences = abs(np.diff(lengths))
                        peak = int(differences.argmax())
                        writer.writerow(
                            [
                                mode,
                                form,
                                n,
                                frame["phase"],
                                frame["angle_deg"],
                                line,
                                len(differences),
                                min(lengths),
                                max(lengths),
                                differences[peak],
                                peak,
                                trial["xplt"],
                            ]
                        )


def add_flexor_edges(body, paths, status):
    registry = {
        c.key: c
        for suite in ("sections", "profiles", "edges", "grading", "thickness", "grids")
        for c in plan(suite).values()
    }

    def records():
        for path in paths:
            with path.open() as f:
                yield from csv.DictReader(f)

    edges = edge_series(records(), status, registry)
    for g in [body, *body["others"]]:
        for j, uid in enumerate(g["ids"]):
            if uid in edges:
                for pair, series in edges[uid]["contacts"].items():
                    for frame, sample in zip(g["contacts"][pair], series, strict=True):
                        check_frame(frame["cases"][0][j], sample)
    body["edges"] = list(edges.values())


def compressed(obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    return base64.b64encode(gzip.compress(raw, mtime=0, compresslevel=6)).decode("ascii")


def render(args):
    folder = HERE / "pip-diagnostics"
    page = (folder / "index.html").read_text()
    source = "\n".join((folder / f"{name}.js").read_text() for name in ("support", "energy", "window", "edges", "view"))
    css = (folder / "style.css").read_text()
    body = json.loads(args.data.read_bytes())
    if getattr(args, "window", None):
        target = body["window"] = dict(pairs=[], results={}, scans=[])
        for path in args.window if isinstance(args.window, list) else [args.window]:
            payload = json.loads(path.read_bytes())
            if payload["results"].keys() & target["results"].keys():
                raise ValueError("接触域の局所試験が重複しています")
            target["results"].update(payload["results"])
            target["pairs"].extend(payload["pairs"])
            target["scans"].extend(payload.get("scans", []))
    body["others"] = [json.loads(path.read_bytes()) for path in args.additional]
    body["localTrials"] = {}
    for path in args.local_trials:
        probe = json.loads(path.read_bytes())
        if probe["mode"] in body["localTrials"]:
            raise ValueError("局所試験の重複")
        body["localTrials"][probe["mode"]] = probe["local"]
    body["energyPaths"] = energy_paths(args.energy, body)
    body["projection"] = projection_trials(getattr(args, "projection", ()), body)
    for folder in getattr(args, "stability", ()):
        stability_data(folder, body)
    if getattr(args, "branch", None):
        branch_data(args.branch, body)
    if args.local_sections:
        local_sections(body, args.local_sections)
    status, names = {}, {}
    for path in args.trials:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                key = r["id"]
                if names.setdefault(r["name"], key) != key:
                    raise ValueError("試験名と試行 ID の対応が一意ではありません")
                record = r["status"], r["xplt_sha256"]
                if status.setdefault(key, record) != record:
                    raise ValueError("単独判定が試験群間で一致しません")
    for group in [body, *body["others"]]:
        if status:
            group["status"] = [status[key][0] for key in group["ids"]]
            if group["hashes"] != [status[key][1] for key in group["ids"]]:
                raise ValueError("試験台帳と一次出力のハッシュが異なります")
    body["supports"] = []
    for path in args.supports:
        item = json.loads(path.read_bytes())
        key = item["id"]
        if key in {entry["id"] for entry in body["supports"]}:
            raise ValueError("支持試験の重複")
        if status:
            item["status"], sha = status[key]
            if sha != item["sha256"]:
                raise ValueError("支持試験の台帳と一次出力のハッシュが異なります")
        if body["supports"]:
            before = body["supports"][0]
            if [(f["phase"], f["angle_deg"]) for f in item["frames"]] != [
                (f["phase"], f["angle_deg"]) for f in before["frames"]
            ]:
                raise ValueError("中央索の姿勢が揃っていません")
        body["supports"].append(item)
    body["localization"] = add_localization(getattr(args, "localization", ()), body["supports"])
    differences = {}
    for path in args.differences:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if not r["quantity"].endswith("_p95_MPa"):
                    continue
                key = (r["first"], r["second"], r["quantity"])
                if key in differences:
                    old = differences[key]
                    if any(old[k] != v for k, v in r.items() if k != "diagnostic_only"):
                        raise ValueError("比較表の重複行に不一致があります")
                    if old["diagnostic_only"] != r["diagnostic_only"]:
                        # 二段階の比較と三段階の傾向の検査で同じ組の扱いが違う場合。
                        old["diagnostic_only"] = "mixed"
                    continue
                differences[key] = r
    if differences:
        body["differences"] = list(differences.values())
    if (args.motion or getattr(args, "margins", ())) and not args.rank:
        raise ValueError("表面運動と積分則の表示には順位面の出典が必要です")
    if args.rank:
        if not status:
            raise ValueError("P95 分解を表示するには試験の台帳も必要です")
        add_rank(args.rank, body, names, status, differences, args.motion, getattr(args, "margins", ()))
    if getattr(args, "flexor_edges", ()):
        add_flexor_edges(body, args.flexor_edges, status)
    # 切り替え時に必要な組だけ展開する。追加試験を増やしても初回のメモリ消費を抑える。
    blocks = []
    for i, group in enumerate(body["others"]):
        if set(group["contacts"]) != set(body["contacts"]):
            raise ValueError("表示できる接触の組が異なります")
        group["block"] = f"additional-{i}"
        value = compressed(group.pop("contacts"))
        blocks.append(f'<script id="{group["block"]}" type="application/octet-stream">{value}</script>')
    data = compressed(body)
    with args.out.open("x", encoding="utf8") as out:
        html = page.replace("/*STYLE*/", css).replace("/*APP*/", source).replace("__DATA__", data)
        start, end = html.split("<!--BLOCKS-->")
        out.write(start)
        out.writelines(blocks)
        out.write(end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("extract", help="一次出力から表示用数値を計算")
    prep.add_argument("full", type=Path)
    prep.add_argument("parent", type=Path)
    prep.add_argument("local", type=Path)
    prep.add_argument("data", type=Path)
    pair = actions.add_parser("contact", help="厚さ分割の層数を倍増して再求解した試行を比較")
    pair.add_argument("coarse", type=Path)
    pair.add_argument("fine", type=Path)
    pair.add_argument("data", type=Path)
    bond = actions.add_parser("support", help="全体モデルの停止部での応力・変形と P2 の輪郭")
    bond.add_argument("job", type=Path)
    bond.add_argument("data", type=Path)
    extra = actions.add_parser("local", help="中央索の停止直前の再現または一往復の局所照合")
    extra.add_argument("mode", choices=("cycle", "observed", "global", "rigid"))
    extra.add_argument("parent", type=Path)
    extra.add_argument("local", type=Path)
    extra.add_argument("data", type=Path)
    html = actions.add_parser("render", help="台帳と数値を埋め込む")
    html.add_argument("data", type=Path)
    html.add_argument("out", type=Path)
    html.add_argument("--local-sections", type=Path, help="局所の上下面節点間距離と隣接差を CSV に保存")
    html.add_argument("--stability", type=Path, nargs="+", default=[], help="局所の最小固有値と分岐の検証フォルダ")
    html.add_argument("--branch", type=Path, help="短い切り出しの 17° だけを再計算した CSV")
    html.add_argument("--window", type=Path, nargs="+", help="骨接触を残した中央索の局所試験の window.json")
    for key in (
        "differences",
        "trials",
        "additional",
        "local-trials",
        "supports",
        "localization",
        "rank",
        "motion",
        "margins",
        "flexor-edges",
        "energy",
        "projection",
    ):
        html.add_argument("--" + key, type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.action == "render":
        return render(args)
    if args.action == "support":
        obj = support_data(args.job)
    elif args.action == "local":
        obj = dict(mode=args.mode, local=local_data(args.parent, args.local, args.mode))
    elif args.action == "contact":
        obj = comparison_data(runpy.run_path(str(HERE / "check-pip-quadrature.py")), args.coarse, args.fine)
    else:
        obj = dict(local=local_data(args.parent, args.local), **pressure_data(args.full))
    with args.data.open("x", encoding="utf8") as out:
        json.dump(obj, out, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
