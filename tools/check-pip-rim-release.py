"""共通積分での厚さ細分を、壁とその奥に分けて再平衡する。診断専用。"""

from __future__ import annotations

import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_arc, rim_depth, rim_release, rim_subcells, volume

aligned = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-aligned.py")))
depth, layers, io = (aligned[k] for k in ("depth", "layers", "io"))
ITEMS = ("peak_MPa", "mean_MPa", "min_lower_J", "p2_MPa", "support_energy_N_mm", "energy_N_mm")
MODES = ("neither", "wall", "interior", "both")


def compare(measures, quantity):
    """全て解き直した 4 条件について解放順序の効果を併記する。"""
    if set(measures) != set(MODES):
        raise ValueError("壁と内部それぞれの拘束・解放の 4 解が必要です")
    a, b, c, d = [float(measures[q][quantity]) for q in MODES]
    effect = dict(
        neither=a,
        wall=b,
        interior=c,
        both=d,
        change=d - a,
        wall_first=b - a,
        wall_last=d - c,
        interior_first=c - a,
        interior_last=d - b,
        wall_average=((b - a) + (d - c)) * 0.5,
        interior_average=((c - a) + (d - b)) * 0.5,
        interaction=d - b - c + a,
    )
    if not np.isfinite(list(effect.values())).all() or not np.isclose(
        effect["wall_average"] + effect["interior_average"], d - a, rtol=1e-10, atol=1e-10
    ):
        raise ValueError("解放順序の寄与を再現できません")
    return dict(quantity=quantity, **effect)


def read_mu(folder, x, count, step):
    head = json.loads((folder / "diagnostic.json").read_text())
    name = f"state-{step:03}.npz"
    pos, mu, _ = depth["path"]["saved"](folder / name, head["files"][name], x, count)
    if not np.array_equal(x, pos):
        raise ValueError("検証済みの平衡解と拘束力が対応していません")
    return mu


def anchored(old, new, x, coarse, plan, opts, source, step):
    """変形と接触を粗い壁のまま固定し、追加点での内力を調べる。"""
    ties = rim_release.Ties(old, new, "neither")
    initial = rim_depth.prolong(old, new, x)
    h = fold.wall_contacts(new.X, new.grid, ties.mount, **opts)
    ties.check_wall(h)
    mu = read_mu(source, x, len(h.ids), step)
    prior = rim_subcells.expanded(old, coarse).evaluate(x, tangent=False)
    raw = rim_subcells.expanded(new, plan).evaluate(initial, tangent=False)
    slow = ties.condense(raw)
    # 加算順序が変わっても、共有節点の内力、骨接触、蓄積エネルギーが一致する。
    shared = np.full(len(x), -1, dtype=int)
    shared[old.grid] = new.grid
    shared[old.mount] = ties.old
    if len(np.unique(shared)) != len(shared) or np.min(shared) < 0:
        raise ValueError("全共有点が一対一に対応していません")
    diff = dict(
        internal_error_N=float(np.linalg.norm(slow.internal[shared] - prior.internal)),
        p2_error_N=float(np.linalg.norm(slow.contact[shared] - prior.contact)),
        energy_error_N_mm=abs(float(slow.volume[:, 1].sum() - prior.volume[:, 1].sum())),
    )
    if max(diff.values()) > 1e-9:
        raise ValueError("粗い配置に戻したときに力またはエネルギーの不一致があります")
    proof = fold.check_prediction(h, slow, mu)
    fold.audit_ridges(h, initial, mu)
    diff.update(ties.reactions(raw))
    diff.update(projected_residual_N=proof["force_N"], complement=proof["complementarity"])
    # 壁の内力は接触反力を割り当てる前の値。壁以外の追加節点に接触はない。
    forces = raw.internal[ties.new]
    lengths = np.linalg.norm(forces, axis=-1)
    cells = []
    for (j, k, col), v in np.ndenumerate(lengths):
        u = forces[j, k, col]
        cells.append(
            dict(
                depth=float(new.z_mount[ties.added[j]]),
                width=int(k),
                column=int(col),
                wall=col == 0,
                force_x_N=u[0],
                force_y_N=u[1],
                force_z_N=u[2],
                norm_N=v,
            )
        )
    diff.update(
        wall_norm_N=float(np.linalg.norm(lengths[:, :, 0])), interior_norm_N=float(np.linalg.norm(lengths[:, :, 1:]))
    )
    return initial, mu, diff, cells


def starting_state(ties, h, x, y, mu, source, info):
    """外した拘束の反力を仮定せず、壁の格子が同じときだけ既存の反力を使う。"""
    if info.get("initial_state", "coarse") == "fine":
        pos = ties.expand(y)
        if ties.release_wall:
            return pos, read_mu(source, y, len(h.ids), info["step"])
        return pos, mu
    if info.get("initial_state", "coarse") != "coarse":
        raise ValueError("初期値の指定を確認してください")
    return x, np.zeros(len(h.ids)) if ties.release_wall else mu


def prediction_prefix(folder, requested):
    """収束した予測段階だけを新しい予測の同一接頭部で再検査する。"""
    inputs = folder / "input.json"
    old = json.loads(inputs.read_text())
    log = json.loads((folder / "predict.json").read_text())
    count = len(log["stages"])

    def steps(info):
        prescribed = [("stiffness_N_mm", k) for k in info.get("release_stiffness", [])]
        arc = [("arc_mm", s) for s in info.get("arc_steps", [])]
        return (prescribed + arc)[:count]

    def options(info):
        # 再利用する最後の段階の後の予測設定は、今回の要請で変更できる。
        return {
            k: v
            for k, v in info.items()
            if k not in ("release_stiffness", "arc_steps") and (k != "fine_damping_from" or v <= count)
        }

    sequence = steps(old)
    if (
        not count
        or len(sequence) != count
        or sequence != steps(requested)
        or options(old) != options(requested)
        or log["input_sha"] != worker.digest(inputs)
        or log["diagnostic_only"] is not True
        or any(
            s.get(key) != value or ("arc_mm" in s) != (key == "arc_mm") or not s.get("saved_sha")
            for s, (key, value) in zip(log["stages"], sequence, strict=True)
        )
    ):
        raise ValueError("補間ばねの予測条件か保存状態が一致しません")
    return log["stages"]


def wall_force(h, x, mu):
    tendon, support = h.resultants(x, mu)
    return -tendon - support


def unload(old, new, plan, ties, h, x, mu, info, folder, verbose, previous=None, *, work=None):
    """拘束力を抜く途中の予測。最後は外力のない本来の問題から検査する。"""
    ties.check_wall(h)
    locked = rim_release.Ties(old, new, "neither")
    model = ties.model(rim_subcells.expanded(new, plan))
    origin_model = rim_release.ReleasePredictor(model, locked, x)
    origin = fold.check_prediction(h, origin_model.evaluate(x, tangent=False), mu)
    rates = info.get("release_stiffness")
    interim = rim_release.ElasticRelease(model, locked, x) if rates else origin_model
    fixed = np.ones(len(x), bool)
    fixed[new.movable] = False
    stages = []
    record = dict(
        diagnostic_only=True,
        input_sha=worker.digest(folder / "input.json"),
        origin=origin,
        force_norm_N=np.linalg.norm(origin_model.bias),
        stages=stages,
    )
    prefix = prediction_prefix(previous, info) if previous else []
    arc_steps = info.get("arc_steps", [])
    parts = len(rates) + len(arc_steps) + 1 if rates else info["unload_parts"]
    replay = previous == folder
    if replay and len(prefix) != parts - 1:
        raise ValueError("予測の全段階が必要です")
    last = None
    for j in range(1, parts):
        arc = None
        if rates and j > len(rates):
            length = arc_steps[j - len(rates) - 1]
            arc = rim_arc.Arc.secant(
                last, x, stages[-2]["stiffness_N_mm"], stages[-1]["stiffness_N_mm"], interim.movable, length
            )
            if j <= len(prefix):
                interim.rate = prefix[j - 1]["stiffness_N_mm"]
        elif rates:
            interim.rate = rates[j - 1]
            interim.fine_damping = j >= info.get("fine_damping_from", parts)
            if interim.fine_damping and not info.get("energy_predictor"):
                raise ValueError("対角項の細分にはエネルギー予測が必要です")
        else:
            interim.share = (parts - j) / parts
        if j <= len(prefix):
            step = prefix[j - 1]
            position, nu, n = depth["path"]["saved"](previous / f"state-{j:03}.npz", step["saved_sha"], x, len(mu))
            if step["steps"] != n:
                raise ValueError("補間ばねの保存反復数が一致しません")
            history = step["history"]
            state = interim.evaluate(position, tangent=False)
            if not np.array_equal(state.x, position):
                raise ValueError("解放予測の従属点を再現できません")
        elif arc is not None:
            state, nu, n, history = arc.solve(interim, h, mu, verbose=verbose)
        else:
            contact = fold.separation_predictor(h) if info.get("predict_separation") else h
            state, nu, n, _, history = depth["attempt"](
                interim,
                contact,
                h,
                x,
                mu,
                folder / f"predict-{j:02d}",
                verbose,
                energy_predictor=info.get("energy_predictor"),
            )
        state.tangent = None
        check = fold.check_prediction(h, state, nu)
        if h.finite_ridges:
            fold.audit_ridges(h, state.x, nu)
        if not np.array_equal(state.x[fixed], x[fixed]):
            raise ValueError("解放の予測で固定節点が動きました")
        ties.audit(state.x)
        limits = []
        for block in new.blocks:
            ref, cur = (volume.determinants(v)[0] for v in (block.reference, state.x[block.cells]))
            limits.append(volume.bound(ref, cur).lower)
        if rates:
            delta = interim.offset @ state.x
            force = interim.offset.T @ (interim.rate * delta)
            error = np.linalg.norm(force.sum(0))
            moment = np.linalg.norm(np.cross(state.x, force).sum(0))
            if not (error < 1e-10 and moment < 1e-10):
                raise ValueError("補間力の合計とモーメントが釣り合いません")
            parameter = dict(
                stiffness_N_mm=interim.rate,
                moment_N_mm=moment,
                net_force_N=error,
                max_offset_mm=np.linalg.norm(delta, axis=1).max(),
                norm_N=np.linalg.norm(force),
            )
            if arc is not None:
                parameter.update(arc.verify(state.x, interim.rate))
        else:
            parameter = dict(remaining=interim.share)
        stages.append(
            dict(
                **parameter,
                steps=n,
                history=history,
                lower_J=limits,
                extra_energy_N_mm=interim.predictor_potential(state.x),
                max_shift_mm=np.linalg.norm(state.x - x, axis=1).max(),
                **check,
            )
        )
        if rates and not replay:
            stages[-1]["saved_sha"] = depth["path"]["save_state"](folder, j, state.x, nu, n)
        if j <= len(prefix) and any(
            not np.allclose(stages[-1][k], step[k], atol=1e-12, rtol=1e-10)
            for k in stages[-1]
            if k not in ("history", "saved_sha")
        ):
            raise ValueError("補間ばねの予測解を再現できません")
        if not replay:
            jobs.save(folder / "predict.json", record)
        if not np.all(np.asarray(limits) > 0):
            raise ValueError("解放の予測中に非正の体積比があります")
        if work is not None and j >= len(rates):
            work.add(j, interim.rate, interim.offset, state, wall_force(h, state.x, nu))
        last, x, mu = x, state.x, nu
        print("unloaded", j, parts, n, check, limits, parameter, flush=True)
    return x, mu


def fixed_boundary_seed(new, plan, ties, h, x, mu, folder, verbose):
    """壁の形と接触相手を維持したまま、厚さ内部の追加点の初期値を求める。"""
    ties.check_wall(h)
    if np.isin(h.ids, ties.interior).any():
        raise ValueError("内部節点に壁の接触が作用します")
    m = ties.model(rim_subcells.expanded(new, plan))
    y, log = rim_release.interior_start(m, x, verbose=verbose)
    if not np.array_equal(h.gaps(x), h.gaps(y)) or not np.array_equal(h.eligible(x), h.eligible(y)):
        raise ValueError("内部の解で接触面または隙間が変わりました")
    state = m.evaluate(y, tangent=False)
    f, r = fold.errors(state, h, mu)
    limits = []
    for g in new.blocks:
        ref, cur = (volume.determinants(v)[0] for v in (g.reference, y[g.cells]))
        limits.append(volume.bound(ref, cur).lower)
    jobs.save(
        folder / "predict.json",
        dict(
            diagnostic_only=True,
            input_sha=worker.digest(folder / "input.json"),
            lower_J=limits,
            shared_residual_N=f,
            complementarity=r,
            **log,
        ),
    )
    if not np.all(np.asarray(limits) > 0):
        raise ValueError("内部の初期値に非正の体積比があります")
    print("interior seed", len(log["steps"]), log["residual_N"], f, limits, flush=True)
    return y


def transition(info):
    """同じ内部節点を解放した材料変更側の解から、元の正の係数へ戻す。"""
    if (
        info["role"] != "control"
        or info["released"] != "interior"
        or any(
            k in info
            for k in ("initial_state", "unload_parts", "interior_start", "release_stiffness", "ramp", "ramp_saved")
        )
    ):
        raise ValueError("材料を戻す予測は元の材料の内部解放だけに使えます")
    values = aligned["law"]["ramp_values"](
        info["parameter"], info["variation"], info["baseline"], info["transition_parts"]
    )
    return dict(info, ramp=values, ramp_saved=True)


def transition_state(study, m, new, plan, ties, h, info, folder, verbose, source, *, replay):
    """保存した起点と途中の各解を元の接触条件で照合する。"""
    name = f"changed-{info['first']}-interior"
    other = {k: v for k, v in info.items() if k not in ("transition_parts", "ramp", "ramp_saved")}
    other["role"] = "changed"
    root = folder / "basis"
    if not replay:
        import shutil

        inputs, _, _ = gathered([source], {name}, info["source_aligned"])
        sha, extras = inputs[name]
        if extras or other != json.loads((source / name / "input.json").read_text()):
            raise ValueError("元となる材料変更側の検査条件が異なります")
        root.mkdir()
        for file in (
            "diagnostic.json",
            "responses.csv",
            "bounds.csv",
            "witnesses.csv",
            "contacts.csv",
            "field.json",
            f"state-{info['step']:03}.npz",
        ):
            shutil.copyfile(source / name / "solution" / file, root / file)
    else:
        sha = worker.digest(root / "diagnostic.json")
    ties.check_wall(h)
    if m.old is not new or not np.array_equal(m.new.X, new.X):
        raise ValueError("材料変更前後で拘束または格子が変わりました")
    x, _, _ = layers["verify"](root, sha, other, study, m.new, plan, m.opt, True, ties=ties)
    mu = read_mu(root, x, len(h.ids), info["step"])
    prior = folder if replay else None
    y, mu = aligned["law"]["ramp_seed"](
        new, h, plan, x, mu, info, None if replay else folder, verbose, prior=prior, ties=ties
    )
    return y, mu, dict(variation_sha=sha, transition_sha=worker.digest(folder / "predict.json"))


def solve(
    study,
    m,
    old,
    new,
    plan,
    mode,
    initial,
    mu,
    y,
    source,
    info,
    dest,
    verbose,
    expect=None,
    previous=None,
    variation=None,
    work=None,
):
    ties = rim_release.Ties(old, new, mode)
    # 体積と幾何検査は常に細かい格子で行う。接触の幅方向は同一。
    opt = m.opt
    if expect is None or "transition_parts" in info or "arc_steps" in info:
        h = fold.wall_contacts(new.X, new.grid, ties.mount, **(m.kw | dict(layers=len(ties.mount) - 1)))
    if "transition_parts" in info:
        initial, start, proof = transition_state(
            study, m, new, plan, ties, h, info, dest.parent, verbose, variation, replay=expect is not None
        )
        info = info | proof
    if expect is None:
        if "transition_parts" not in info:
            initial, start = starting_state(ties, h, initial, y, mu, source, info)
        if start.shape != (len(h.ids),):
            raise ValueError("壁の拘束と反力数が異なります")
        if info.get("interior_start"):
            initial = fixed_boundary_seed(new, plan, ties, h, initial, start, dest.parent, verbose)
            info = dict(info, interior_sha=worker.digest(dest.parent / "predict.json"))
        if "unload_parts" in info or "release_stiffness" in info:
            initial, start = unload(old, new, plan, ties, h, initial, start, info, dest.parent, verbose, previous)
            info = dict(info, unload_sha=worker.digest(dest.parent / "predict.json"))
        expect = depth["details"](study, new, h, opt, plan, initial, start, info, dest, verbose, ties=ties)
        del h
    elif "unload_parts" in info or "release_stiffness" in info or info.get("interior_start"):
        if "arc_steps" in info:
            unload(old, new, plan, ties, h, initial, mu, info, dest.parent, verbose, dest.parent, work=work)
        log = dest.parent / "predict.json"
        if json.loads(log.read_text())["input_sha"] != worker.digest(dest.parent / "input.json"):
            raise ValueError("解放の予測条件が不一致です")
        info = info | {("interior_sha" if info.get("interior_start") else "unload_sha"): worker.digest(log)}
    x, peak, result = layers["verify"](dest, expect, info, study, new, plan, opt, True, ties=ties)
    if work is not None:
        # 終点では補間ばねを含まない元のエネルギーを再評価する。
        model = ties.model(rim_subcells.expanded(new, plan))
        final = model.evaluate(x, tangent=False)
        forces = read_mu(dest, x, len(mu), info["step"])
        fold.check_prediction(h, final, forces)
        locked = rim_release.Ties(old, new, "neither")
        offset = (ties.P - locked.P)[ties.interior].tocsr()
        count = len(info["release_stiffness"]) + len(info["arc_steps"])
        work.add(count + 1, 0, offset, final, wall_force(h, final.x, forces))
        if len(work.rows) != len(info["arc_steps"]) + 1:
            raise ValueError("弧長予測またはばね解放の仕事の計測に欠落があります")
    return x, peak, result, expect


def release(a, study, group, role, src, levels, plans, root, record):
    out = a.out
    groups = []
    rows = []
    fields = []
    summary = []
    arc_rows = []
    proofs = {}
    for j, (left, right) in enumerate(itertools.pairwise(group)):
        small, _, old, x, p, base = left
        large, _, new, y, q, end = right
        pair = dict(role=role, first=small["factor"], second=large["factor"])
        if pair["first"] not in a.first:
            continue
        marker = role + "-" + str(pair["first"])
        print("testing", marker, flush=True)
        m = levels[j + 1]
        plan = plans[j + 1][0]
        initial, mu, diff, forces = anchored(
            old, new, x, plans[j][0], plan, levels[j].kw, a.verify / str(pair["first"]) / role, m.info["step"]
        )
        groups.append(dict(**pair, **diff))
        print("projected", marker, diff, flush=True)
        fields.extend(pair | pt for pt in forces)
        measures = dict(neither=base, both=end)
        states = dict(neither=(initial, p, old), both=(y, q, new))
        for mode in a.modes:
            name = marker + "-" + mode
            details = m.info | dict(
                source_aligned=src,
                released=mode,
                role=role,
                first=pair["first"],
                second=pair["second"],
                aligned_plan=plan.signature(),
            )
            if a.seed == "fine" or a.seed == mode:
                details["initial_state"] = "fine"
            if a.interior_start and mode == "interior":
                details["interior_start"] = True
            if a.unload_parts and mode == "interior":
                details["unload_parts"] = a.unload_parts
            if a.release_stiffness and mode == "interior":
                details["release_stiffness"] = a.release_stiffness
                if a.fine_damping_from:
                    details["fine_damping_from"] = a.fine_damping_from
                if a.arc_steps:
                    details["arc_steps"] = a.arc_steps
            if a.transition_parts:
                details["transition_parts"] = a.transition_parts
            origin = root
            if a.collect:
                expect, opt = record[name]
                origin = root[name]
                details.update(opt)
            elif a.repeat:
                expect = record[name]
            else:
                expect = None
                (out / name).mkdir()
            if "transition_parts" in details:
                details = transition(details)
            if expect is None:
                jobs.save(out / name / "input.json", details)
            if json.loads((origin / name / "input.json").read_text()) != details:
                raise ValueError("解放試験の入力の不一致")
            work = rim_arc.ArcWork() if a.collect and details.get("arc_steps") else None
            pos, peak, metrics, proof = solve(
                study,
                m,
                old,
                new,
                plan,
                mode,
                initial,
                mu,
                y,
                a.verify / str(pair["second"]) / role,
                details,
                origin / name / "solution",
                a.verbose,
                expect,
                a.predict_from / name if a.predict_from else None,
                a.from_variation,
                work=work,
            )
            if work is not None:
                arc_rows.extend(dict(**pair, mode=mode, **pt) for pt in work.rows)
            measures[mode] = metrics
            states[mode] = (pos, peak, new)
            proofs[name] = proof
        for mode, (position, peak, mesh) in states.items():
            coords, _ = rim_depth.site(mesh, peak)
            rel = rim_release.Ties(old, new, mode)
            common, rest = rim_depth.decompose(old, new, x, position)
            extra = rest[1] - rest[0]

            def norm(v):
                return float(np.linalg.norm(v, axis=-1).max())

            z = dict(
                peak_width=coords[1],
                peak_depth=coords[2],
                peak_length=coords[0],
                shared_shift_mm=norm(rest[0] - common[0]),
                wall_added_mm=norm(extra[rel.wall]),
                interior_added_mm=norm(extra[rel.interior]),
            )
            if (not rel.release_wall and z["wall_added_mm"] > 1e-12) or (
                not rel.release_interior and z["interior_added_mm"] > 1e-12
            ):
                raise ValueError("未解放の節点に追加変形があります")
            rows.append(
                dict(
                    **pair,
                    mode=mode,
                    **{
                        k: measures[mode].get(k)
                        for k in ITEMS
                        + (
                            "replay_force_N",
                            "replay_complement",
                            "tie_reaction_norm_N",
                            "tie_force_error_N",
                            "tie_moment_error_N_mm",
                            "tie_projected_error_N",
                            "tied_nodes",
                        )
                    },
                    **z,
                )
            )
        if set(measures) == set(MODES):
            for item in ITEMS:
                summary.append(pair | compare(measures, item))
        print("done", marker, [(k, s["peak_MPa"]) for k, s in measures.items()], flush=True)
    return dict(balance=groups, fields=fields, states=rows, effects=summary, arc_work=arc_rows), proofs


def gathered(folders, requested, verified):
    """個別に解いた試行の署名を確認する。平衡と表は後で各保存変位から作り直す。"""
    inputs, roots, digests = {}, {}, {}
    for folder in folders:
        head = folder / "diagnostic.json"
        h = json.loads(head.read_text())
        if (
            h["verified_source"] != verified
            or h["diagnostic_only"] is not True
            or set(h["files"])
            != {"balance.csv", "fields.csv", "states.csv"} | ({"effects.csv"} if len(h["modes"]) == 2 else set())
            or any(worker.digest(folder / k) != v for k, v in h["files"].items())
            or "replayed" in h
            or "collected" in h
        ):
            raise ValueError("解放試験の共通区画または保存した検査の署名が異なります")
        for role, n, mode in itertools.product(h["roles"], h.get("first", [2, 4]), h["modes"]):
            name = f"{role}-{n}-{mode}"
            if name not in requested or name in roots or mode not in ("wall", "interior"):
                raise ValueError("依頼と異なる試行または重複した解放条件があります")
            opt = {}
            if h.get("seed") in ("fine", mode):
                opt["initial_state"] = "fine"
            if h.get("interior_start") and mode == "interior":
                opt["interior_start"] = True
            if "unload_parts" in h and mode == "interior":
                opt["unload_parts"] = h["unload_parts"]
            if "release_stiffness" in h and mode == "interior":
                opt["release_stiffness"] = h["release_stiffness"]
                if "fine_damping_from" in h:
                    opt["fine_damping_from"] = h["fine_damping_from"]
                if "arc_steps" in h:
                    opt["arc_steps"] = h["arc_steps"]
            if "transition_parts" in h:
                opt["transition_parts"] = h["transition_parts"]
            path = folder / name / "solution" / "diagnostic.json"
            if worker.digest(path) != h["solutions"][name]:
                raise ValueError("個別の平衡解の署名が不一致です")
            inputs[name] = (h["solutions"][name], opt)
            roots[name] = folder
            digests[name] = worker.digest(head)
    if set(inputs) != requested:
        raise ValueError("指定した全ての解放試験を検査できません")
    return inputs, roots, digests


def run(a):
    a.out.mkdir(parents=True)
    folder = a.out
    a.out = folder / "common"
    study, levels, plans, groups, src = aligned["run"](a)
    a.out = folder
    root = a.repeat or folder
    request = dict(verified_source=src, roles=a.roles, modes=a.modes, diagnostic_only=True)
    if a.seed != "coarse" or a.first != [2, 4]:
        request.update(seed=a.seed, first=a.first)
    if a.interior_start:
        request.update(interior_start=True)
    if a.unload_parts:
        request.update(unload_parts=a.unload_parts)
    if a.release_stiffness:
        request.update(release_stiffness=a.release_stiffness)
        if a.fine_damping_from:
            request.update(fine_damping_from=a.fine_damping_from)
        if a.arc_steps:
            request.update(arc_steps=a.arc_steps)
    if a.transition_parts:
        request.update(transition_parts=a.transition_parts)
    record = {}
    if a.collect:
        requested = {f"{role}-{n}-{mode}" for role, n, mode in itertools.product(a.roles, a.first, a.modes)}
        record, root, who = gathered(a.collect, requested, src)
        request.update(collected=who)
    if a.repeat:
        prev = json.loads((root / "diagnostic.json").read_text())
        if any(prev.get(k) != v for k, v in request.items()):
            raise ValueError("照合対象と材料・細分・解放の条件が異なります")
        record = prev["solutions"]
    tables = {}
    solutions = {}
    for role in a.roles:
        records, proofs = release(a, study, groups[role], role, src, levels, plans, root, record)
        for key, rows in records.items():
            if rows:
                tables.setdefault(key, []).extend(rows)
        solutions.update(proofs)
    for name, rows in tables.items():
        io["write"](folder / (name + ".csv"), rows)
    files = {p.name: worker.digest(p) for p in folder.glob("*.csv")}
    if a.repeat:
        if solutions != record or files != prev["files"] or any(worker.digest(root / k) != v for k, v in files.items()):
            raise ValueError("再検査した内力や自由度の寄与が一致しません")
        request.update(replayed=worker.digest(root / "diagnostic.json"))
    jobs.save(folder / "diagnostic.json", dict(**request, files=files, solutions=solutions))
    print("checked", len(solutions), len(tables["states"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    aligned["arguments"](p)
    p.add_argument("--roles", choices=aligned["KEYS"], nargs="+", default=list(aligned["KEYS"]))
    p.add_argument("--modes", choices=("interior", "wall"), nargs="+", default=["interior", "wall"])
    p.add_argument(
        "--seed",
        choices=("coarse", "fine", "wall", "interior"),
        default="coarse",
        help="初期値を全拘束または全解放から作る。wall, interior は指定条件だけ全解放から始める",
    )
    p.add_argument(
        "--first", nargs="+", type=int, choices=(2, 4), default=[2, 4], help="2→4、4→8 のうち先頭段階を指定する"
    )
    p.add_argument("--interior-start", action="store_true", help="追加の内部節点だけを動かした予備問題の解から始める")
    p.add_argument(
        "--unload-parts",
        type=int,
        choices=(2, 4, 8, 16),
        help="壁を保って内部を解放する場合、粗い配置で必要な拘束力を指定回数に分けて取り除く",
    )
    p.add_argument(
        "--release-stiffness",
        type=float,
        nargs="+",
        help="内部変位の線形補間からのずれを抑えるばね係数を大きい順に指定する (N/mm)。最後は 0 で再求解",
    )
    p.add_argument(
        "--collect", type=Path, nargs="+", help="個別の解放試験を再検査し、壁と内部の効果を同じ基準で比較する"
    )
    p.add_argument(
        "--fine-damping-from",
        type=int,
        help="指定した予測段階（1始まり）から、ばね付き問題の探索方向の移動量を細分する",
    )
    p.add_argument(
        "--arc-steps", type=float, nargs="+", help="指定した補間係数列の後、変位と係数を同時に解く割線への投影長の列 mm"
    )
    p.add_argument("--predict-from", type=Path, help="同じ補間ばねの段階まで確認した予測解を再検査して続ける")
    p.add_argument("--repeat", type=Path, help="解放試験の出力先を指定し、全解の釣り合いと結果表を再検証する")
    p.add_argument(
        "--transition-parts",
        type=int,
        choices=(2, 4, 6, 8, 16),
        help="共通積分で変更側から基準の材料へ戻す予測の等比増分数",
    )
    p.add_argument("--from-variation", type=Path, help="同じ壁・内部の拘束で材料変更側を解いた出力先")
    a = p.parse_args()
    if (
        a.out.exists()
        or bool(a.from_variation) != bool(a.transition_parts and not a.repeat)
        or a.transition_parts
        and (
            a.collect
            or a.roles != ["control"]
            or a.modes != ["interior"]
            or len(a.first) != 1
            or a.unload_parts
            or a.release_stiffness
            or a.interior_start
            or a.seed != "coarse"
        )
        or len(a.case) != 4
        or len(a.level) != 3
        or not 0 < a.ratio < 1
        or a.verify is None
        or a.arc_steps
        and (
            not a.release_stiffness
            or len(a.release_stiffness) < 2
            or not np.isfinite(a.arc_steps).all()
            or min(a.arc_steps) <= 0
        )
        or a.fine_damping_from is not None
        and (not a.release_stiffness or not 1 <= a.fine_damping_from <= len(a.release_stiffness))
        or a.predict_from
        and (a.repeat or a.collect or not a.release_stiffness)
        or (a.collect and (a.repeat or a.unload_parts or a.interior_start or a.release_stiffness or a.seed != "coarse"))
        or (
            a.release_stiffness
            and (
                a.unload_parts
                or a.interior_start
                or "interior" not in a.modes
                or a.seed in ("fine", "interior")
                or not np.isfinite(a.release_stiffness).all()
                or not np.all(np.diff(a.release_stiffness + [0.0]) < 0)
            )
        )
        or (a.interior_start and (a.unload_parts or a.seed in ("fine", "interior") or "interior" not in a.modes))
        or a.unload_parts
        and ("interior" not in a.modes or a.seed in ("fine", "interior"))
        or len(set(a.roles)) != len(a.roles)
        or len(set(a.first)) != len(a.first)
        or len(set(a.modes)) != len(a.modes)
    ):
        p.error("未使用の出力先、元データ 4 組、厚さの 3 段階、検査する共通区画と重複のない解放条件が必要です")
    run(a)


if __name__ == "__main__":
    main()
