"""共有面に接する支持層だけを割り、体積積分をそろえて中央索と壁を再平衡する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_depth, rim_jump, rim_subcells

layers = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-layers.py")))
jump = layers["jump"]
path = jump["path"]
solver = path["solver"]
io = path["io"]


def prepare(a):
    root = a.history
    src = root / "diagnostic.json"
    head = json.loads(src.read_text())
    cfg = head["configuration"]
    a.material, a.begin = cfg["material"], cfg["begin"]
    a.bonded_columns = cfg.get("bonded_columns", 0)
    a.tangent_screen = cfg.get("tangent_screen", False)
    a.ridge_wall = cfg.get("ridge_wall", False)
    a.finite_wall = cfg.get("finite_wall", False)
    a.outer_edges = cfg.get("outer_edges", False)
    study, m, h, opts, peak, turn, mu, c = path["inputs"](a)
    order, states = jump["verify_history"](root, head, c, study.parent[0], peak)
    if a.step not in order or opts["layers"] != len(m.mount) - 1:
        raise ValueError("対象の姿勢または壁の候補層が異なります")
    x, load, it = path["saved"](root / f"state-{a.step:03}.npz", states[str(a.step)], turn, len(mu))
    detail = io["read"](root / "responses.csv")[order.index(a.step)]
    stamp = json.loads((root / "points.json").read_text())[order.index(a.step)]
    row = jump["validate"](
        detail, stamp, a.step, study.parent[0], it, study.points[path["common"]["names"].index(a.material)]
    )
    info = dict(
        source=worker.digest(src),
        configuration=cfg,
        step=a.step,
        origin=row,
        boundary=a.boundary,
        factor=a.factor,
        ratio=a.ratio,
    )
    # 履歴で有効にした壁の検査を、厚さを変えた後の再検査にも引き継ぐ。
    for key in (
        "finite_ridges",
        "finite_edges",
        "shared_normals",
        "transverse_support",
        "bonded_fan",
        "tendon_vertices",
        "lateral_edges",
    ):
        if opts.get(key):
            info[key] = True
    return study, m, h, opts, x, load, info


def rejected_snapshot(dest, model, x, mu):
    """不採用の候補を幾何検査専用に記録する。再始動用の解には含めない。"""
    path = dest.with_name(dest.name + "-rejected.npz")
    active = np.flatnonzero(mu != 0)
    with path.open("xb") as f:
        np.savez_compressed(
            f, position=x, reference=model.X, grid=model.grid, mount=model.mount, indices=active, multipliers=mu[active]
        )
    return dict(name=path.name, sha256=worker.digest(path))


def attempt(model, contact, original, initial, forces, dest, verbose, *, energy_predictor=None, width_predictor=False):
    """棄却した予測を平衡解と混ぜず、元の候補と照合できる記録だけを保存する。"""
    history = []
    phase = "iteration"
    final = None
    try:
        state, nu, log = fold._stage(
            model,
            contact,
            initial.copy(),
            forces.copy(),
            32,
            verbose,
            True,
            True,
            provisional=False,
            free_stations=True,
            follow_edges=True,
            history=history,
            energy_predictor=energy_predictor,
            width_predictor=width_predictor,
        )
        if (energy_predictor or width_predictor) and contact is original:
            phase = "original"
            final = fold.check_prediction(original, state, nu)
        if contact is not original:
            phase = "original"
            final = fold.check_prediction(original, state, nu)
            print("rechecked", final, contact.screen_log["max_count"], flush=True)
    except (RuntimeError, ArithmeticError) as error:
        record = dict(
            diagnostic_only=True,
            status="rejected",
            phase=phase,
            input_sha=worker.digest(dest.parent / "input.json"),
            candidates=len(forces),
            error=type(error).__name__,
            reason=str(error),
            history=history,
        )
        if contact is not original:
            record["separation"] = contact.screen_log
        if phase == "original" and isinstance(original, fold.RimEdges):
            record["final_contacts"] = fold.contact_failures(original, state.x, nu)
            record["snapshot"] = rejected_snapshot(dest, model, state.x, nu)
        jobs.save(dest.with_name(dest.name + "-rejected.json"), record)
        raise
    return state, nu, len(log), final, history


def details(study, g, h, opts, plan, initial, forces, info, dest, verbose, *, ties=None):
    i = info["step"]
    active = rim_subcells.expanded(g, plan)
    if ties is not None:
        ties.check_wall(h)
        ties.audit(initial)
        active = ties.model(active)
    start = fold.errors(active.evaluate(initial, tangent=False), h, forces)
    print("start", dest.name, plan.signature(), start, flush=True)
    # 予測中にだけ四辺形の分離を使う。元の全候補で検査し直した解だけを残す。
    separate = info.get("predict_separation", False) and dest.name != "coarse"
    contact = fold.separation_predictor(h) if separate else h
    state, nu, count, final, history = attempt(
        active,
        contact,
        h,
        initial,
        forces,
        dest,
        verbose,
        energy_predictor=info.get("energy_predictor") if dest.name != "coarse" else None,
        width_predictor=info.get("width_predictor", False) and dest.name != "coarse",
    )
    x = state.x
    state.tangent = None
    print("balanced", dest.name, count, fold.errors(state, h, nu), flush=True)
    del active
    fixed = solver["fixed_samples"](g, state, plan, ties=ties)
    row, links, witness, bad = solver["inspect"](study.parent, i, g, x, nu, h, state, count, initial, opts)
    row.update(fixed)
    checks = io["review"](dict(violations=bad, conditions=opts), [row], [x], g.grid, g.mount)

    def reject(phase, violations):
        # 積分点のつり合いと要素全体での反転を区別する。合格解の保存先は作らない。
        rejection = dest.with_name(dest.name + "-rejected")
        rejection.mkdir()
        path["save_state"](rejection, i, x, nu, count)
        io["write"](rejection / "responses.csv", [row])
        fields = {
            k: row[k]
            for k in row
            if k.startswith(("central_min_", "bond_min_"))
            or k in ("bond_across", "bond_from_rim", "bond_depth", "residual_N", "complementarity")
        }
        failure = dict(
            diagnostic_only=True,
            phase=phase,
            input_sha=worker.digest(dest.parent / "input.json"),
            files={v.name: worker.digest(v) for v in rejection.iterdir()},
            violations=violations,
            steps=count,
            history=history,
            metrics=fields,
            plan=plan.signature(),
        )
        jobs.save(dest.with_name(dest.name + "-rejected.json"), failure)
        print("rejected", violations, fields, flush=True)

    if checks["violations"]:
        reject("review", checks["violations"])
        raise ValueError("再平衡後の検査に失敗しました " + str(checks["violations"]))
    source = g.interpolate(study.parent[5][i])
    try:
        report, p = path["common"]["bounds"]["audit"](
            g, h, x, nu, source, i, row, info["configuration"]["rules"], 1e-4, plan, ties=ties
        )
    except (RuntimeError, ValueError) as exc:
        reject("envelope", [str(exc)])
        raise
    print(
        "verified", dest.name, p["element"], p["shear_MPa"], report["bond_min_lower_J"], row["p2_p95_MPa"], flush=True
    )
    dest.mkdir()
    path["save_state"](dest, i, x, nu, count)
    for key, record in (("responses", [row]), ("contacts", links), ("witnesses", witness), ("bounds", [report])):
        io["write"](dest / (key + ".csv"), record)
    local = rim_jump.measure(g, x, p, orders=(4, 8), clustered=(16, 32, 64))
    jobs.save(dest / "field.json", dict(witness=p, **local))
    r = dict(
        steps=count,
        # history は呼出元の姿勢履歴の署名。非線形反復と区別する。
        iteration_history=history,
        plan=plan.signature(),
        initial=start,
        peak=p,
        files={f.name: worker.digest(f) for f in dest.iterdir()},
        violations=[],
    )
    if info.get("finite_ridges"):
        r["ridge_check"] = fold.audit_ridges(h, x, nu)
    if separate:
        r["separation"] = dict(**contact.screen_log, original=final)
    jobs.save(dest / "diagnostic.json", dict(diagnostic_only=True, **info, **r))
    return worker.digest(dest / "diagnostic.json")


def warm_start(root, info, study, base, fine, plan, opts, x):
    """平衡解を今回の配置へ移す。同じ格子のときだけ反力も初期値に使う。"""
    origins = {info["step"]: (info["origin"], x)}
    head, src = layers["match"](root, info["source"], info["configuration"], origins)
    rim_depth.check_seed(head, info)
    _, middle, _, prev = layers["reconstruct"](root, study, base, head, x)
    u, _, fields = layers["verify"](root / "fine", head["fine"], src, study, middle, prev, opts, True)
    seed = rim_depth.prolong(middle, fine, u)
    parent, order = rim_depth.coarsen(middle, fine, plan)
    err = rim_depth.audit(middle, fine, parent, plan, order, u, seed)
    if not np.array_equal(seed[fine.cut], x[base.cut]) or not np.array_equal(seed[fine.bottom], fine.X[fine.bottom]):
        raise ValueError("初期値で端面条件または骨面が変わりました")
    info["seed_depth"] = dict(
        source=worker.digest(root / "diagnostic.json"), factor=head["factor"], agreement=err, equilibrium=fields
    )
    info["seed_depth"]["counts"] = rim_depth.counts(head)
    print("extended", rim_depth.counts(head), "to", rim_depth.counts(info), err, flush=True)
    if rim_depth.counts(head) == rim_depth.counts(info):
        # 自由度が同じで体積積分だけを変える対照。全節点と接触候補の番号が同一。
        if any(not np.array_equal(getattr(middle, k), getattr(fine, k)) for k in ("X", "grid", "mount")):
            raise ValueError("同じ節点で積分区画だけを替える必要があります")
        info["seed_depth"]["same_grid"] = True
        state = f"state-{info['step']:03}.npz"
        folder = root / "fine"
        files = json.loads((folder / "diagnostic.json").read_text())["files"]
        (row,) = io["read"](folder / "responses.csv")
        saved, mu, _ = path["saved"](folder / state, files[state], fine.X, int(row["contact_constraints"]))
        if not np.array_equal(u, saved) or not np.array_equal(seed, u):
            raise ValueError("直前の支持層の変形が一致しません")
        return u, mu
    return seed, None


def run(a):
    study, m, h, opts, x, mu, info = prepare(a)
    if a.side != "both":
        info["split_side"] = a.side
    if a.plan_factor is not None:
        info["plan_factor"] = a.plan_factor
    if a.full_order:
        if a.plan_factor is None or a.plan_factor <= a.factor or a.side != "both":
            raise ValueError("最細格子の順に戻すには、両側の分割より細かい積分格子を指定してください")
        info["full_order"] = True
    _, other, y, fine, before, order, extra = layers["meshes"](study, m, info, x)
    if extra is not None:
        info["common_grid"] = extra
    err = rim_depth.audit(m, other, before, fine, order, x, y)
    print("matched", len(order), err, flush=True)
    info.update(agreement=err, coarse_layers=len(m.mount) - 1, fine_layers=len(other.mount) - 1)
    previous = None
    if a.seed_depth is not None:
        y, previous = warm_start(a.seed_depth, info, study, m, other, fine, opts, x)
    if a.energy_predictor:
        info["energy_predictor"] = a.energy_predictor
    if a.predict_separation:
        info["predict_separation"] = True
    if a.width_predictor:
        info["width_predictor"] = True
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", info)
    np.savez(a.out / "plan.npz", element=fine.element, center=fine.center, radius=fine.radius, order=order)
    first = details(study, m, h, opts, before, x, mu, info, a.out / "coarse", a.verbose)
    del h
    split = opts | dict(layers=len(other.mount) - 1)
    kw = dict(split)
    kw.pop("audit")
    tool = fold.wall_contacts(other.X, other.grid, other.mount, **kw)
    if previous is not None and previous.shape != (len(tool.ids),):
        raise ValueError("同じ格子の反力数と壁の候補数が異なります")
    guess = np.zeros(len(tool.ids)) if previous is None else previous
    second = details(study, other, tool, split, fine, y, guess, info, a.out / "fine", a.verbose)
    jobs.save(
        a.out / "diagnostic.json",
        dict(diagnostic_only=True, **info, coarse=first, fine=second, plan=worker.digest(a.out / "plan.npz")),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--boundary", type=int, required=True, help="骨側を0とする厚さ方向の内部境界番号")
    p.add_argument(
        "--plan-factor", type=int, choices=(2, 4, 8), help="体積積分の区画を作るときだけ両側を指定倍率で等分する"
    )
    p.add_argument("--factor", type=int, choices=(2, 4, 8), required=True)
    p.add_argument("--full-order", action="store_true", help="親要素内の積分区画の順序も最細格子から直接復元する")
    p.add_argument(
        "--side",
        choices=("bone", "tendon", "both", "baseline"),
        default="both",
        help="指定した側を一段先に分ける。baseline は両側とも半分の分割数で積分点だけを両側細分と共通にする（4 または 8）",
    )
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--ratio", type=float, choices=(0.3, 0.4, 0.6), default=0.4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed-depth", type=Path, help="直前の倍率で検査済みの厚さ細分試行。初期変位だけに使う")
    p.add_argument(
        "--energy-predictor",
        choices=("delayed", "initial"),
        help="予測限定で保存エネルギーも使う。delayed は縮小を繰り返してから、initial は最初から",
    )
    p.add_argument("--predict-separation", action="store_true", help="厚さを変えた側の予測だけで四辺形の分離を調べる")
    p.add_argument("--width-predictor", action="store_true", help="細分した側の予測に幅端の接触候補を用いる")
    p.add_argument("--verbose", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
