"""支持層の三段階で、対照・材料変更の全ての平衡解に共通の積分点を配置して再計算する。"""

from __future__ import annotations

import argparse
import itertools
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, fold_bounds, rim_depth, rim_subcells

law = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-law.py")))
jump, layers, depth, io = (law[k] for k in ("jump", "layers", "depth", "io"))
KEYS = ("control", "changed")


def source_options(folders):
    """元のパラメータ、辺上の分割、再分割の順序を復元。署名と照合する実体は呼出元だけで指定する。"""
    if len(folders) < 2 or len({q.resolve() for q in folders}) != len(folders):
        raise ValueError("各段階で厚さ格子と材料変更、再分割があればその履歴が必要です")
    initial, *roots = folders
    src = json.loads((roots[0] / "input.json").read_text())
    end = json.loads((roots[-1] / "input.json").read_text())
    if (
        (len(roots) > 1 and not src.get("edge_depth"))
        or "adapt" in src
        or ("ramp" in src and (src.get("ramp_saved") is not True or src.get("edge_depth") is not None))
        or not src.get("finite_ridges")
        or not src.get("bonded_fan")
        or len(end.get("adapt", ())) != len(roots) - 1
    ):
        raise ValueError("有限面を検査した辺の分割と全ての再分割が必要です")
    adapt = [(p, row["ratio"]) for p, row in zip(roots[:-1], end.get("adapt", ()), strict=True)]
    return SimpleNamespace(
        depth=initial,
        parameter=src["parameter"],
        value=src["variation"],
        finite_contact=True,
        bonded_fan=True,
        edge_depth=src.get("edge_depth"),
        edge_levels=src.get("edge_levels"),
        predict_separation=src.get("predict_separation", False),
        energy_predictor=src.get("energy_predictor"),
        width_predictor=src.get("width_predictor", False),
        tendon_vertices=src.get("tendon_vertices", False),
        lateral_edges=src.get("lateral_edges", False),
        ramp_parts=len(src["ramp"]) + 1 if "ramp" in src else None,
        secant_at=list(law["secant_indices"](src)),
        target_secant=law["target_secant"](src),
        adapt=law["adapt_settings"](adapt, src.get("edge_depth"), None),
    )


def load_level(folders, study, base, opts, history, cfg, origins):
    a = source_options(folders)
    m = law["prepare"](a, study, base, opts, history, cfg, origins)
    if m.head.get("split_side", "both") != "both":
        raise ValueError("厚さ境界の両側を細分してください")
    full = opts | m.extra
    args = study, m.old, m.new
    n = len(m.contact.ids)
    control = None
    verified_ramp = None
    if a.width_predictor:
        m.info["width_predictor"] = True
    if a.ramp_parts:
        m.info["ramp"] = law["ramp_values"](a.parameter, m.info["baseline"], a.value, a.ramp_parts)
        m.info["ramp_saved"] = True
        if a.secant_at:
            m.info["secant_at"] = a.secant_at
        if a.target_secant:
            m.info["target_secant"] = True
        law["ramp_seed"](m.new, m.contact, m.plan, m.x, m.mu, m.info, None, False, prior=folders[-1])
        verified_ramp = worker.digest(folders[-1] / "predict.json")
    if a.edge_depth is None:
        # 材料試験の対照は外部の厚さ格子の平衡解。形状の一致に加え、追加の全候補で検査し直す。
        state = rim_subcells.expanded(m.old, m.plan).evaluate(m.x, tangent=False)
        fold.audit_ridges(m.contact, m.x, m.mu)
        fold.check_prediction(m.contact, state, m.mu)
        control = m.x, m.mu, m.before
        del state
    del m.contact
    if a.adapt:
        m.info, _, m.plan, _ = law["adapt_pair"](a.adapt, m.info, *args, m.x, m.plan, full, n)
    m.seeds, m.sha = law["read_pair"](
        folders[-1], m.info, *args, m.plan, full, n, control=control, verified_ramp=verified_ramp
    )
    return m


def validate(levels):
    if [m.head["factor"] for m in levels] != [2, 4, 8]:
        raise ValueError("厚さの 2・4・8 等分を順に指定してください")
    for m, n in itertools.pairwise(levels):
        rim_depth.check_seed(m.head, n.head)
        if (
            any(
                m.info.get(k) != n.info.get(k)
                for k in (
                    "parameter",
                    "baseline",
                    "variation",
                    "predict_separation",
                    "energy_predictor",
                    "width_predictor",
                    "ramp",
                    "ramp_saved",
                    "secant_at",
                    "target_secant",
                    "path_history",
                )
            )
            or m.extra != n.extra
        ):
            raise ValueError("同じ材料、接触、予測条件、境界運動が必要です")


def common(levels, ratio):
    """最細格子に延長した 6 解を使い、元の初期形状も含めて一区画ずつ行列式を検査する。"""
    top = levels[-1]
    physical = [rim_depth.prolong(m.old, top.old, m.seeds[role][0]) for m in levels for role in KEYS]
    plan = rim_subcells.partition(top.old.blocks[1], physical[0], ratio, others=physical[1:], max_depth=60)
    results = []
    for i, m in enumerate(levels):
        if m is top:
            section, order = plan, np.arange(len(plan.element))
        else:
            section, order = rim_depth.coarsen(m.old, top.old, plan)
        match = {}
        for j, role in enumerate(KEYS):
            a, b = (m.old, top.old) if j == 0 else (m.new, top.new)
            match[role] = rim_depth.audit(a, b, section, plan, order, m.seeds[role][0], physical[2 * i + j])
        results.append((section, match))
    return plan, results


def read_check(root, proof):
    """点の同一性、対別の入力と保存ファイルを、再構成した共通区画に対して検査する。"""
    path = root / "diagnostic.json"
    data = json.loads(path.read_text())
    files = {"plan.json", "comparison.csv", "maxima.csv", "motions.csv"}
    if (
        data.get("diagnostic_only") is not True
        or data.get("aligned") != proof
        or json.loads((root / "plan.json").read_text()) != proof
        or set(data["files"]) != files
        or any(worker.digest(root / file) != data["files"][file] for file in files)
        or set(data["levels"]) != {"2", "4", "8"}
        or any(worker.digest(root / k / "diagnostic.json") != sha for k, sha in data["levels"].items())
    ):
        raise ValueError("検査元の共通区画または結果が一致しません")
    return data["levels"], worker.digest(path)


def motion_summary(detail, effects):
    """混成配置が反転したら J だけを記録する。順序の一部を選んで平均しない。"""
    result = {k: effects[k] for k in ("total", "available", "admissible")}
    if set(detail) != set(np.ndindex(2, 2, 2)):
        raise ValueError("最大点の比較に必要な 8 配置を指定してください")
    for k, d in detail.items():
        suffix = "".join(map(str, k))
        result["J_" + suffix] = d["J"]
        result["shear_" + suffix + "_MPa"] = d["shear_MPa"] if d["J"] > 0 else None
    terms = effects["all_terms"]
    delta = detail[1, 1, 1]["shear_MPa"] - detail[0, 0, 0]["shear_MPa"]
    if bool(terms) != all(d["J"] > 0 for d in detail.values()) or (
        terms
        and not np.isclose(delta, sum(terms[f + "_MPa"] for f in ("shared", "added", "position")), atol=1e-7, rtol=1e-7)
    ):
        raise ValueError("共通節点、追加節点、測定位置の寄与を再現できません")
    result["delta_MPa"] = delta
    for role in ("shared", "added", "position"):
        for tag in ("_MPa", "_min_MPa", "_max_MPa"):
            result[role + tag] = terms.get(role + tag)
    return result


def solve(study, opts, m, plan, info, folder, verbose, expected=None):
    if expected is None:
        folder.mkdir()
        jobs.save(folder / "input.json", info)
    else:
        saved, sha = law["accepted_pair"](folder, info)
        if sha != expected:
            raise ValueError("保存した平衡解と入力が対応していません")
    answers = []
    states = {}
    for role, model in zip(KEYS, (m.old, m.new), strict=True):
        dest = folder / role
        if expected is None:
            h = fold.wall_contacts(model.X, model.grid, model.mount, **m.kw)
            x, mu, _ = m.seeds[role]
            states[role] = depth["details"](study, model, h, m.opt, plan, x.copy(), mu.copy(), info, dest, verbose)
            del h
        else:
            states[role] = saved[role]
        answers.append(layers["verify"](dest, states[role], info, study, model, plan, opts | m.extra, True))
    (x, p, before), (y, q, after) = answers
    rows, effects = law["compare_fields"]((m.old, m.new), (x, y), (p, q))
    offsets = law["adapt_results"](folder, (m.old, m.new), m.seeds, m.plan, plan, ((x, before), (y, after)))
    summary = dict(factor=m.head["factor"], **effects, **offsets)
    for role, data in zip(KEYS, (before, after), strict=True):
        summary.update({role + "_" + k: v for k, v in data.items()})
    if expected is not None:
        return answers, summary, expected
    io["write"](folder / "stations.csv", rows)
    io["write"](folder / "summary.csv", [summary])
    files = {f: worker.digest(folder / f) for f in ("summary.csv", "stations.csv", "input.json")}
    jobs.save(folder / "diagnostic.json", dict(**info, diagnostic_only=True, **states, files=files))
    _, sha = law["accepted_pair"](folder, info)
    return answers, summary, sha


def summarize(groups):
    maxima = []
    motions = []
    for role, group in groups.items():
        rim_depth.same_integration(group, required=True)
        maxima.extend(dict(role=role, **r) for r in rim_depth.track_maxima(group))
        for left, right in itertools.pairwise(group):
            a, _, m, x, p, _ = left
            b, _, n, y, q, _ = right
            _, _, detail, effects = rim_depth.decompose_peaks(m, n, x, y, p, q)
            motions.append(dict(role=role, first=a["factor"], second=b["factor"], **motion_summary(detail, effects)))
    return maxima, motions


def contact_intervals(x, grid, mount, columns):
    """旧検査と狭い幅で囲んだ上下界を照合する。比較用の細分は合否に使わない。"""
    side, skin = fold_bounds.faces(x, grid, mount, columns)
    fan = fold_bounds.triangles(skin)
    for name, left, right in (("hex", side, skin), ("mixed", side, fan), ("display", fold_bounds.triangles(side), fan)):
        initial = fold_bounds.penetration(left, right)
        if initial.status != "within":
            raise ValueError("合格した平衡を元の面内許容値で再現できません")
        fine = fold_bounds.penetration(left, right, tol=1e-8, accuracy=1e-9, max_count=400000)
        if fine.status == "unresolved":
            # 接線方向に近い組合せでは候補が多い。許容値や精度を維持し、調べる区画だけ増やす。
            previous = fine
            fine = fold_bounds.penetration(left, right, tol=1e-8, accuracy=1e-9, max_count=1600000)
            if fine.upper_mm + 1e-10 < previous.lower_mm or fine.lower_mm > previous.upper_mm + 1e-10:
                raise ValueError("追加探索前後で上下界が交わりません")
        if fine.upper_mm + 1e-10 < initial.lower_mm or fine.lower_mm > initial.upper_mm + 1e-10:
            raise ValueError("再細分した貫入範囲が元の上下界と交わりません")
        yield dict(
            surface=name,
            lower_mm=initial.lower_mm,
            upper_mm=initial.upper_mm,
            detail_lower_mm=fine.lower_mm,
            detail_upper_mm=fine.upper_mm,
            detail_status=fine.status,
            visits=fine.visited,
            depth=fine.depth,
            wall=fine.side,
            face=fine.face,
        )


def remeasure(opts, levels, groups):
    """各格子の元の積分と共通積分の両方。条件を加えた側だけを選ばない。"""
    for role in KEYS:
        for m, (head, _, model, x, _, _) in zip(levels, groups[role], strict=True):
            grid, mount = model.grid, model.mount
            sides = [("free", grid, mount, opts["columns"])]
            other = m.kw.get("bonded_columns", 0)
            if other:
                sides.append(("bonded", *fold.bonded_side(grid, mount, other), other))
            for state, y in (("source", m.seeds[role][0]), ("aligned", x)):
                for name, g, s, n in sides:
                    for r in contact_intervals(y, g, s, n):
                        yield dict(role=role, factor=head["factor"], state=state, side=name, **r)


def run(a):
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    history = worker.digest(a.history / "diagnostic.json")
    levels = [load_level(paths, study, base, opts, history, cfg, origins) for paths in a.level]
    validate(levels)
    top, plans = common(levels, a.ratio)
    coarse, _ = rim_depth.coarsen(base, levels[-1].old, top)
    proof = dict(coarse_sha=coarse.signature()["sha256"], full=top.signature(), sources=[m.sha for m in levels])
    print("common", proof, flush=True)
    expected, src = ({}, None) if a.verify is None else read_check(a.verify, proof)
    a.out.mkdir(parents=True)
    jobs.save(a.out / "plan.json", proof)
    groups = {key: [] for key in KEYS}
    checks = []
    signatures = {}
    for m, (plan, agreement) in zip(levels, plans, strict=True):
        k = str(m.head["factor"])
        # マッピングの証拠は浮動小数点の区画署名と、各姿勢での全積分点の検算を両方残す。
        info = m.info | dict(
            aligned=proof, aligned_plan=plan.signature(), aligned_agreement=agreement, aligned_source=m.sha
        )
        result, row, sha = solve(study, opts, m, plan, info, (a.verify or a.out) / k, a.verbose, expected.get(k))
        signatures[k] = sha
        checks.append(row)
        for role, model, (y, q, metrics) in zip(KEYS, (m.old, m.new), result, strict=True):
            groups[role].append((dict(m.head, plan_factor=8), proof, model, y, q, metrics))
        print(
            "rechecked" if a.verify else "rebalanced", k, row["control_peak_MPa"], row["changed_peak_MPa"], flush=True
        )
    maxima, motions = summarize(groups)
    for name, rows in (("comparison", checks), ("maxima", maxima), ("motions", motions)):
        io["write"](a.out / (name + ".csv"), rows)
    if a.verify is not None:
        for name in ("comparison.csv", "maxima.csv"):
            if worker.digest(a.verify / name) != worker.digest(a.out / name):
                raise ValueError("共通区画で再現した数値が一致しません " + name)
    if getattr(a, "detail_contact", False):
        io["write"](a.out / "contact_bounds.csv", list(remeasure(opts, levels, groups)))
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            aligned=proof,
            **({"verified_source": src} if expected else {}),
            levels=signatures,
            files={p.name: worker.digest(p) for p in a.out.iterdir() if p.is_file()},
        ),
    )
    print("checked", len(maxima), len(motions), flush=True)
    return study, levels, plans, groups, src


def arguments(p):
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument(
        "--level",
        nargs="+",
        action="append",
        type=Path,
        required=True,
        help="厚さ細分、材料対照、実施した再分割の全フォルダを順に。倍率ごとに指定",
    )
    p.add_argument("--ratio", type=float, required=True, help="全解に共通な積分区画の行列式の最小と最大の比")
    p.add_argument("--verify", type=Path, help="計算済みの共通区画で 6 解の検算・比較を別に行う")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", type=Path, required=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--detail-contact", action="store_true", help="検算時、自由側と接着側の貫入の上下界をさらに狭くする")
    a = p.parse_args()
    if a.detail_contact and a.verify is None:
        p.error("--detail-contact は --verify と併用してください")
    if a.out.exists() or len(a.case) != 4 or len(a.level) != 3 or not 0 < a.ratio < 1:
        p.error("未使用の出力先、4 組の元データ、3 段階の細分と 0〜1 の間の積分比が必要です")
    run(a)


if __name__ == "__main__":
    main()
