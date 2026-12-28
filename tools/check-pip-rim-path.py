"""同じ材料・積分区画で中央索付着部の角度履歴を再平衡し、全支持要素の最大を照合する。"""

from __future__ import annotations

import argparse
import json
import runpy
import time
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_field, rim_subcells

fibers = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-fibers.py")))
common = fibers["common"]
solver, io = common["solver"], common["contact"]
api = solver["api"]


def lift(old, grid, columns, rim, cut, bottom, source):
    """親から与える切断面の変位増分だけを延長。縁と支持層は前回の解から始める。"""
    if (
        old.shape != source.shape
        or not np.isfinite(source[cut]).all()
        or len(columns) != grid.shape[-1]
        or not np.all(np.diff(columns) > 0)
        or not 1 <= rim < len(columns)
        or not columns[0] == 0
        or not columns[rim] > 0
        or not np.array_equal(np.sort(grid[:, :, 0].ravel()), np.sort(cut.ravel()))
    ):
        raise ValueError("切断端または付着縁の初期値が対応しません")
    s = np.minimum(1, columns / columns[rim])
    w = (1 - s) ** 2 * (1 + 2 * s)
    seed = old.copy()
    p = grid[:, :, 0]
    delta = source[p] - old[p]
    seed[grid] += delta[:, :, None, :] * w[None, None, :, None]
    seed[cut] = source[cut]
    if not np.array_equal(seed[bottom], old[bottom]) or not np.array_equal(
        seed[grid[:, :, rim:]], old[grid[:, :, rim:]]
    ):
        raise ValueError("予測で骨または付着縁を移動しています")
    return seed


def path_indices(size, peak, start, end):
    if not 0 < peak < size - 1 or not 0 <= end < size or start not in ("zero", "turn"):
        raise ValueError("角度範囲を確認してください")
    first = 0 if start == "zero" else peak
    step = 1 if end >= first else -1
    return list(range(first, end + step, step))


def secant(earlier, old, source, cut, bottom):
    """切断面の増分との内積で直前の変形を外挿する。切断面と骨には元の値を使う。"""
    prior = old[cut] - earlier[cut]
    requested = source[cut] - old[cut]
    length2 = (prior * prior).sum()
    if not (length2 > 0 and np.isfinite(length2)) or not np.array_equal(old[bottom], earlier[bottom]):
        raise ValueError("骨の移動がなく異なる2組の端面が必要です")
    t = (prior * requested).sum() / length2
    guess = old + t * (old - earlier)
    if not np.isfinite(guess).all():
        raise ValueError("予測した変形が不正です")
    guess[cut] = source[cut]
    return guess


def continued(active, h, m, old, source, mu, count, verbose):
    """予測用に端面変位を段階的に与える。補助平衡点も合計の反復数に含める。"""
    if count not in (2, 4, 8):
        raise ValueError("端面予測の分割数が不正です")
    used = 0
    x = old
    for k in range(1, count + 1):
        position = source
        if k < count:
            position = old.copy()
            position[m.cut] = old[m.cut] + k / count * (source[m.cut] - old[m.cut])
        start = lift(x, m.grid, m.columns, m.rim, m.cut, m.bottom, position)
        state, mu, n = solve(active, h, start, mu, verbose, budget=32 - used)
        used += n
        if used > 32 or not np.array_equal(state.x[m.cut], position[m.cut]):
            raise ValueError("境界位置または反復上限が不一致です")
        x = state.x
        if k < count:
            print("predict", k, count, "steps", n, "total", used, flush=True)
            del state
    return state, mu, used


SECANT_PREDICTION = ("secant", "secant-switch")
ENERGY_PREDICTION = {"energy": "initial", "energy-delayed": "delayed"}


def strategies(settings, order):
    result = {}
    for i, mode in settings:
        j = int(i)
        if (
            j not in order[1:]
            or mode not in (*SECANT_PREDICTION, "2", "4", "8", *ENERGY_PREDICTION)
            or (mode in SECANT_PREDICTION and j == order[1])
            or j in result
        ):
            raise ValueError("端面予測に使う姿勢の番号または方法が不正です")
        result[j] = mode
    return result


def solve(active, h, seed, mu, verbose, *, budget=32, energy_predictor=None, switch=False, switch_stalls=False):
    # 反力なしから始める場合はまず自由な壁で釣り合わせる。全拘束が満たされないときは
    # 同じ反復数の上限の中で直ちに片側接触を解く。離隔の打切りや反力の持越しはしない。
    start = seed
    before = 0
    if not np.any(mu):
        trial, log = active.solve(seed, 1, maxit=budget)
        before = len(log)
        start = trial.x
        if h.gaps(start)[h.eligible(start)].min(initial=0) >= -1e-10:
            return trial, mu, before
        del trial
    if switch:
        trial, mu, prediction = fold.switching_step(
            active, h, active.evaluate(start), mu, budget - before, verbose=verbose
        )
        start = trial.x
        before += len(prediction)
        del trial
    state, next_mu, log = fold._stage(
        active,
        h,
        start.copy(),
        mu.copy(),
        budget - before,
        verbose,
        True,
        True,
        provisional=False,
        free_stations=True,
        follow_edges=True,
        energy_predictor=energy_predictor,
        **(dict(switch_stalls=True) if switch_stalls else {}),
    )
    return state, next_mu, before + len(log)


def work(rows, forces, maps, positions, m):
    """仕事には平衡を解いた区画のエネルギーだけを用いる。"""
    pos = np.asarray(positions)
    adjusted = [r | dict(energy_N_mm=r["integrated_energy_N_mm"]) for r in rows]
    bad = api["check_history"](adjusted, m, forces, [dict(p2_contact=p) for p, _ in maps], pos, True)
    work = 0.0
    for j, (r, after) in enumerate(zip(rows, adjusted, strict=True)):
        for k in (
            "cut_work_N_mm",
            "p2_work_N_mm",
            "work_error_N_mm",
            "peak_work_fraction",
            "net_work_error_N_mm",
            "net_work_fraction",
        ):
            r[k] = after[k]
        if j:
            work -= 0.5 * np.sum((maps[j][1] + maps[j - 1][1]) * (pos[j] - pos[j - 1]))
        r["wall_work_N_mm"] = work
        r["including_wall_work_error_N_mm"] = r["net_work_error_N_mm"] + work
    denom = sum(np.abs(np.diff([r[k] for r in rows])).sum() for k in ("cut_work_N_mm", "p2_work_N_mm"))
    if not denom > 0:
        raise ValueError("切断面と接触力の仕事がゼロです")
    ratio = max(abs(r["including_wall_work_error_N_mm"]) for r in rows) / denom
    if not 0 <= ratio <= 0.02:
        bad.append("wall_work")
    for r in rows:
        r["including_wall_work_fraction"] = ratio
    return bad


def save_state(dst, i, position, mu, steps):
    if np.any(mu < 0) or not np.isfinite(mu).all() or not np.isfinite(position).all():
        raise ValueError("位置または接触反力が不正です")
    ids = np.flatnonzero(mu > 0)
    path = dst / f"state-{i:03}.npz"
    np.savez(path, x=position, active=ids, force=mu[ids], steps=steps)
    return worker.digest(path)


def saved(path, sha, seed, n):
    if worker.digest(path) != sha:
        raise ValueError("履歴の保存値が変わっています")
    with np.load(path, allow_pickle=False) as raw:
        x, ids, force, steps = (raw[k] for k in ("x", "active", "force", "steps"))
    if (
        x.shape != seed.shape
        or not np.isfinite(x).all()
        or ids.dtype.kind not in "iu"
        or ids.ndim != 1
        or force.shape != ids.shape
        or (ids < 0).any()
        or (ids >= n).any()
        or not np.array_equal(ids, np.unique(ids))
        or not np.all((force > 0) & np.isfinite(force))
        or steps.shape
        or steps.dtype.kind not in "iu"
        or not 0 <= steps.item() <= 32
    ):
        raise ValueError("保存した反力または反復数が不正です")
    mu = np.zeros(n)
    mu[ids] = force
    return x, mu, int(steps)


def wall_options(ridge_wall, tangent_screen, finite_wall, bonded_columns):
    if not all(type(f) is bool for f in (ridge_wall, tangent_screen, finite_wall)):
        raise ValueError("壁の接触形式は真偽値で指定してください")
    if ridge_wall and not bonded_columns:
        raise ValueError("新しい稜・壁面の検査は接着側も対象とします")
    if finite_wall and (not ridge_wall or tangent_screen):
        raise ValueError("有限面での全候補の検査には稜・壁面の接触を加え、横辺の予測分離を外してください")
    result = {}
    if ridge_wall:
        result["ridge_wall"] = True
    if tangent_screen:
        result["tangent_screen"] = True
    if finite_wall:
        result.update(finite_ridges=True, transverse_support=True, bonded_fan=True)
    return result


def inputs(a):
    study = fibers["inputs"](a)
    j = common["names"].index(a.material)
    original, x, mu, params = fibers["motion"](study, j)
    s = dict(params["settings"])
    peak = s.pop("step")
    s.pop("first_column")
    parent = study.parent
    case = parent[0]
    if not case.angles[peak] == 90 or peak != int(np.argmax(case.angles)) or not s["p2_order"]:
        raise ValueError("90度の折り返しを含む骨接触試験が必要です")
    rules = study.head["rules"]
    m = io["Contact"](parent, **(s | dict(rule=rules[1], tendon_rule=rules[0])))
    solver["same_grid"](original, m)
    options = dict(params["parameters"])
    density = options.pop("audit")
    extra = getattr(a, "bonded_columns", 0)
    if extra:
        options["bonded_columns"] = extra
    finite = getattr(a, "finite_wall", False)
    options.update(wall_options(getattr(a, "ridge_wall", False), getattr(a, "tangent_screen", False), finite, extra))
    outer = getattr(a, "outer_edges", False)
    if outer:
        if not finite or a.begin != "zero":
            raise ValueError("外縁の全探索には無荷重からの開始と有限面の検査が必要です")
        options.update(tendon_vertices=True, lateral_edges=True)
    h = fold.wall_contacts(m.X, m.grid, m.mount, **options)
    if extra and len(mu) == h.free.ridge_start:
        mu = np.pad(mu, (0, len(h.ids) - len(mu)))
    if len(h.ids) != len(mu):
        raise ValueError("壁の反力候補が違います")
    opts = options | dict(audit=density)
    config = dict(
        source=worker.digest(study.source),
        material=a.material,
        partition=study.signature,
        configuration=params,
        rules=rules,
        begin=a.begin,
        **({"bonded_columns": extra} if extra else {}),
        **({"tangent_screen": True} if options.get("tangent_screen") else {}),
        **({"ridge_wall": True} if options.get("ridge_wall") else {}),
        **({"finite_wall": True} if finite else {}),
        **({"outer_edges": True} if outer else {}),
    )
    return study, m, h, opts, peak, x, mu, config


def verified_states(folder, config, order, methods=None):
    methods = methods or {}
    final = folder / "diagnostic.json"
    if final.is_file():
        head = json.loads(final.read_text())
        if (
            head["configuration"] != config
            or head["diagnostic_only"] is not True
            or head["indices"] != order[: len(head["indices"])]
            or head["violations"]
            or head.get("predictions", {}) != {str(i): methods[i] for i in head["indices"] if i in methods}
            or set(head["files"]) != {"responses.csv", "contacts.csv", "points.json"}
            or set(head["states"]) != {str(i) for i in head["indices"]}
            or any(worker.digest(folder / k) != v for k, v in head["files"].items())
        ):
            raise ValueError("先行する履歴の条件、検査またはファイルが不一致です")
        return head["states"]
    # 途中結果は初期推定値に使う。残差、接触、エネルギー、最大点の計算も全てやり直す。
    src = folder / "input.json"
    if json.loads(src.read_text()) != config:
        raise ValueError("途中で止まった履歴の境界条件または元の解が違います")
    states = {}
    prev = worker.digest(src)
    for i in order:
        stamp = folder / f"step-{i:03}.json"
        if not stamp.is_file():
            break
        report = json.loads(stamp.read_text())
        if report["step"] != i or report["previous"] != prev or report.get("prediction") != methods.get(i):
            raise ValueError("途中結果の保存順序が不正です")
        states[str(i)] = report["sha256"]
        prev = worker.digest(stamp)
    if not states:
        raise ValueError("再検算できる途中結果がありません")
    return states


def earlier_constraints(h, config, before):
    """以前の両側探索を読み直す。旧姿勢も新候補を含め全て検算する。"""
    if not before:
        return config, None
    if not config.get("ridge_wall") or not config.get("bonded_columns") or config["begin"] != "zero":
        raise ValueError("無荷重の両側探索から稜を追加するときに限り旧候補を対応させます")
    base = dict(config)
    del base["ridge_wall"]
    # 反力は自由側、接着側それぞれの末尾に新候補を加え、その初期値をゼロにする。
    ids = np.r_[0 : h.free.ridge_start, h.offset : h.offset + h.bonded.ridge_start]
    return base, ids


def previous_wall(m, h, config, before):
    """既存の履歴へ自由側の節点と外縁の辺を追加。変更できるのは候補だけ。"""
    if not (config.get("outer_edges") and config["begin"] == "zero" and config.get("finite_wall")):
        raise ValueError("無荷重からの往復と有限面の検査が必要です")
    different = {"tangent_screen", "ridge_wall", "finite_wall", "outer_edges"}
    if "outer_edges" in before or {k: v for k, v in config.items() if k not in different} != {
        k: v for k, v in before.items() if k not in different
    }:
        raise ValueError("接触候補以外の条件が違うか、既に外縁を追加した履歴です")
    kw = dict(before["configuration"]["parameters"])
    kw.pop("audit")
    n = before["bonded_columns"]
    kw.update(
        bonded_columns=n,
        **wall_options(
            before.get("ridge_wall", False), before.get("tangent_screen", False), before.get("finite_wall", False), n
        ),
    )
    old = fold.wall_contacts(m.X, m.grid, m.mount, **kw)
    return old, fold.wall_indices(old, h)


def extend_contacts(active, h, previous, state, mu, original, steps, verbose):
    """元の反復を合算し、同じ運動で追加の接触条件も満たす釣り合いを求める。"""
    x = state.x
    check = fold.check_prediction(previous, state, original)
    if previous.finite_ridges:
        fold.audit_ridges(previous, x, original)
    f, r = fold.errors(state, h, mu)
    valid = h.eligible(x)
    gaps = h.gaps(x)
    if not np.isclose(check["force_N"], f, atol=1e-12, rtol=2e-10):
        raise ValueError("既存の反力を移したときに節点力が変わりました")
    if fold.balanced_contact(f, valid, gaps, mu) and not h.locked(x, mu):
        return state, mu, steps, None
    new = np.flatnonzero(valid & (gaps < -1e-10))
    if not len(new) or np.any(new < h.free.vertex_start) or np.any(new >= h.offset) or steps >= 32:
        raise ValueError("追加の外縁だけで説明できない不釣合いか反復上限です")
    updated, loads, count = solve(active, h, x, mu, verbose, budget=32 - steps)
    result = fold.check_prediction(h, updated, loads)
    if count < 1 or count + steps > 32:
        raise ValueError("外縁の補正と元の反復の合計が範囲外です")
    before = check | dict(steps=steps, expanded_complementarity=r)
    after = result | dict(steps=count)
    return (
        updated,
        loads,
        steps + count,
        dict(
            before=before,
            after=after,
            shift_mm=float(np.linalg.norm(updated.x - x, axis=1).max()),
            contacts=[
                dict(
                    index=int(k),
                    facet=int(h.coords[k, 4]),
                    gap_mm=float(gaps[k]),
                    nodes=h.ids[k].tolist(),
                    load_N=float(loads[k]),
                )
                for k in new
            ],
        ),
    )


def run(a):
    study, m, h, opts, peak, turn, turn_mu, config = inputs(a)
    data = study.parent
    case = data[0]
    order = path_indices(len(case.times), peak, a.begin, a.end)
    full = order == list(range(len(case.times)))
    methods = strategies(a.predict_at, order)
    base, earlier = earlier_constraints(h, config, a.before_ridges)
    previous = None
    corrections = {}
    if a.extend_contacts:
        base = json.loads((a.replay / "input.json").read_text())
        previous, earlier = previous_wall(m, h, config, base)
    replay = verified_states(a.replay, base, order, methods) if a.replay else {}
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", config)
    prev_hash = worker.digest(a.out / "input.json")
    active = rim_subcells.expanded(m, study.plan)
    states = {}
    rows = []
    forces, maps, positions, contacts, points = [], [], [], [], []
    pending = []
    old = turn if a.begin == "turn" else m.X
    mu = turn_mu.copy() if a.begin == "turn" else np.zeros_like(turn_mu)
    site = study.points[common["names"].index(a.material)]
    e = site["element"] - 1
    fixed = site["local"]
    g = m.blocks[1]

    def capture(force, p2, wall):
        forces.append(force.copy())
        maps.append((p2.copy(), wall.copy()))

    for j, i in enumerate(order):
        t = time.monotonic()
        source = m.interpolate(data[5][i])
        seed = lift(old, m.grid, m.columns, m.rim, m.cut, m.bottom, source)
        mode = methods.get(i)
        if mode in SECANT_PREDICTION:
            seed = secant(positions[-2], old, source, m.cut, m.bottom)
        if str(i) in replay:
            n = len(mu) if earlier is None else len(earlier)
            y, nu, steps = saved(a.replay / f"state-{i:03}.npz", replay[str(i)], seed, n)
            if earlier is not None:
                old_mu, nu = nu, np.zeros_like(mu)
                nu[earlier] = old_mu
            state = active.evaluate(y, tangent=False)
            if previous is not None:
                state, nu, steps, changed = extend_contacts(active, h, previous, state, nu, old_mu, steps, a.verbose)
                if changed:
                    corrections[str(i)] = changed
                    y = state.x
                    print("outer", i, changed, flush=True)
        elif j == 0 and a.begin == "turn" and opts.get("bonded_columns"):
            state, nu, steps = solve(active, h, old, mu, a.verbose)
            y = state.x
        elif j == 0:
            state = active.evaluate(old.copy(), tangent=False)
            y, nu, steps = state.x, mu, 0
        elif mode in ("2", "4", "8"):
            state, nu, steps = continued(active, h, m, old, source, mu, int(mode), a.verbose)
            y = state.x
        else:
            state, nu, steps = solve(
                active,
                h,
                seed,
                mu,
                a.verbose,
                energy_predictor=ENERGY_PREDICTION.get(mode),
                switch=mode == "secant-switch",
            )
            y = state.x
        state.tangent = None
        measured = solver["fixed_samples"](m, state, study.plan)
        row, links, _, bad = solver["inspect"](
            data, i, m, y, nu, h, state, steps, seed, opts, capture=capture, previous=(order[j - 1], old) if j else None
        )
        row.update(measured)
        report = io["review"](dict(violations=bad, conditions=opts), [row], [y], m.grid, m.mount)
        if report["violations"]:
            rejected = a.out / "rejected"
            rejected.mkdir()
            digest = save_state(rejected, i, y, nu, steps)
            io["write"](rejected / "responses.csv", [row])
            io["write"](rejected / "contacts.csv", links)
            jobs.save(
                rejected / "failure.json",
                dict(step=i, state=digest, violations=report["violations"], previous=prev_hash),
            )
            raise ValueError(f"姿勢 {i} の接触条件の検査に失敗しました {report['violations']}")
        extra, witness = common["bounds"]["audit"](m, h, y, nu, source, i, row, config["rules"], 1e-4, study.plan)
        # 90 度での最大点も追跡し、最大位置が別の要素へ動いたことと区別する。
        w = common["evaluate"](m, [y], [site])[0][0]
        F = rim_field.evaluate_cells(g.reference[e : e + 1], y[g.cells[e : e + 1]], np.asarray([fixed]))[2][0]
        shape = fibers["local_shape"](F, g.axis[e])
        if not np.isclose(shape["J"], w["J"], atol=1e-10, rtol=1e-10):
            raise ValueError("固定点での体積比が一致しません")
        if (
            a.begin == "turn"
            and not opts.get("bonded_columns")
            and j == 0
            and (witness != site or not np.array_equal(y, turn) or not np.array_equal(nu, turn_mu))
        ):
            raise ValueError("参照した折り返し姿勢の復元に失敗しました")
        row.update(
            **{
                "envelope_" + k: v
                for k, v in extra.items()
                if k not in ("central", "support", "envelope_lower_MPa", "envelope_upper_MPa")
            },
            envelope_lower_MPa=extra["envelope_lower_MPa"],
            envelope_upper_MPa=extra["envelope_upper_MPa"],
            fixed_element=e + 1,
            fixed_J=w["J"],
            fixed_shear_MPa=w["shear_MPa"],
            fixed_min_stretch=shape["stretches"][-1],
            delta_turn_mm=float(np.linalg.norm(y - turn, axis=1).max()) if i == peak else None,
            delta_turn_force_N=float(abs(nu - turn_mu).max(initial=0)) if i == peak else None,
        )
        proof = {}
        if h.finite_ridges:
            proof = dict(finite_wall=fold.audit_ridges(h, y, nu))
            fold.check_prediction(h, state, nu)
        points.append(dict(step=i, maximum=witness, fixed=w, shape=shape, **proof))
        states[str(i)] = save_state(a.out, i, y, nu, steps)
        stamp = a.out / f"step-{i:03}.json"
        jobs.save(stamp, dict(step=i, sha256=states[str(i)], previous=prev_hash, prediction=mode))
        prev_hash = worker.digest(stamp)
        rows.append(row)
        contacts.extend(dict(step=i, **link) for link in links)
        positions.append(y.copy())
        old, mu = y, nu
        print(
            i,
            case.angles[i],
            steps,
            len(links),
            extra["element"],
            extra["envelope_lower_MPa"],
            w["shear_MPa"],
            row["bond_min_lower_J"],
            round(time.monotonic() - t, 2),
            flush=True,
        )
        del state
    if full:
        pending = work(rows, forces, maps, positions, m)
    io["write"](a.out / "responses.csv", rows)
    io["write"](a.out / "contacts.csv", contacts)
    jobs.save(a.out / "points.json", points)
    files = {k: worker.digest(a.out / k) for k in ("responses.csv", "contacts.csv", "points.json")}
    result = dict(
        diagnostic_only=True,
        configuration=config,
        indices=order,
        cycle=full,
        **({"earlier_without_ridges": list(map(int, replay))} if a.before_ridges else {}),
        **(
            {
                "extension": dict(
                    source=worker.digest(a.replay / "diagnostic.json"), states=replay, corrections=corrections
                )
            }
            if a.extend_contacts
            else {}
        ),
        predictions={str(k): v for k, v in methods.items()},
        violations=pending,
        states=states,
        files=files,
    )
    jobs.save(a.out / "diagnostic.json", result)
    print("checked", len(rows), pending, flush=True)
    return pending


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--material", choices=common["names"], required=True)
    p.add_argument(
        "--begin", choices=("zero", "turn"), required=True, help="無荷重の初期形状か、共通の90度の平衡点から計算"
    )
    p.add_argument("--end", type=int, required=True, help="最終姿勢の番号。間の全姿勢を検査する")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=Path, help="短い履歴も読込可能。初期姿勢から再検算し続きは通常どおり解く")
    p.add_argument(
        "--predict-at",
        action="append",
        nargs=2,
        default=[],
        metavar=("STEP", "MODE"),
        help="姿勢別に secant、secant-switch、2・4・8 段階、energy、energy-delayed で予測する。判定と合計 32 回の上限は共通",
    )
    p.add_argument(
        "--tangent-screen", action="store_true", help="接着側で法線と辺に直交する方向に離れている横辺を分離する"
    )
    p.add_argument("--bonded-columns", type=int, default=0, help="同じ壁から接着面側も探索する列数")
    p.add_argument("--finite-wall", action="store_true", help="各姿勢の壁と中央索で有限な稜の離隔を全候補から確かめる")
    p.add_argument("--outer-edges", action="store_true", help="自由側の節点と幅両端の辺同士の探索を追加")
    p.add_argument(
        "--extend-contacts", action="store_true", help="--replay の元の反復数を含めて追加接触のある姿勢を再平衡"
    )
    p.add_argument("--ridge-wall", action="store_true", help="中央索下面の三角面の稜と壁の双一次面の内部接触を加える")
    p.add_argument(
        "--before-ridges",
        action="store_true",
        help="--replay の接着側展開済みの履歴へ稜・壁面の条件を追加して再検算する",
    )
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if a.extend_contacts and (
        a.before_ridges or not a.outer_edges or not a.replay or not (a.replay / "diagnostic.json").is_file()
    ):
        p.error("--outer-edges と完了済みの --replay が必要です")
    if a.before_ridges and (not a.replay or not a.ridge_wall):
        p.error("--before-ridges には --replay と --ridge-wall が必要です")
    if len(a.case) != 4 or a.out.exists():
        p.error("同じ共通区画の4組と新しい出力先が必要です")
    if run(a):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
