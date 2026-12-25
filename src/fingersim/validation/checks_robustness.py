"""物理検証スイート（頑健性・運用面: V13〜V20、V23、V24）。

組織の付け外し・発散・重力の向き・同梱シナリオの釣り合い・監視機能そのものの検証を扱う。
V18〜V20 と V24 は、検証の過程で見つかった中核コードの問題を再現するために置いた項目である。4 項目とも問題は
中核コード側で直ったので現在は合格し、再発の見張りとして残してある（直るまでは、弱めずに不合格のまま残していた）。
内容は docs/validation.md の 4 章を参照。
"""

from __future__ import annotations

import json
import math
import random
import time
from typing import Any

import mujoco
import numpy as np

from ..model.build import build_model
from ..model.builder import JOINTS
from ..model.scenario import Scenario
from ..model.tissues import PRESETS
from ..scenarios import list_scenarios, load_scenario
from ..sim.diagnostics import JumpDetector
from ..sim.engine import CommandError, Engine, EngineConfig
from ._common import (
    LOADS_STRONG,
    event_counts,
    finite_tree,
    independent_equilibrium,
    joint_deg,
    make_engine,
    random_state,
    reference_residual,
    set_state,
    settle,
)
from .checks import _confirm_discontinuity, record_session, rewrite_jsonl
from .reference import ReferenceModel
from .report import check, outcome

MM = 1.0e-3
TWO_PI = 2.0 * math.pi


# =============================================================================== V13
def _attach_run(order: list[str], velocity: dict[str, float], loads: dict[str, float], *, free_time: float,
                hold_time: float, final_time: float) -> dict[str, Any]:
    """ぶら下がった骨だけの指に、組織を 1 つずつ張り付けていく。張り付けの瞬間の連続性を調べる。"""
    engine = make_engine(Scenario.from_preset("bare", muscle_forces=loads, initial_velocity_deg_s=velocity,
                                              initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0}))
    engine.step(int(round(free_time / engine.timestep)))
    max_dq = max_dv = max_node = worst_len = 0.0
    unwound = []
    missing_event = 0
    for tissue in order:
        names = engine.built.qpos_names()
        q0 = dict(zip(names, engine.data.qpos.copy(), strict=True))
        v0 = dict(zip(names, engine.data.qvel.copy(), strict=True))
        n_events = len(engine.events)
        engine.apply({"type": "attach", "tissue": tissue})
        rebuilt = [e for e in engine.events[n_events:] if e["type"] == "rebuilt"]
        if len(rebuilt) != 1:
            missing_event += 1
            turns = {}
        else:
            turns = rebuilt[0].get("unwound_turns", {})
        names = engine.built.qpos_names()
        q1 = dict(zip(names, engine.data.qpos.copy(), strict=True))
        v1 = dict(zip(names, engine.data.qvel.copy(), strict=True))
        for joint in JOINTS:
            k = int(turns.get(joint, 0))
            max_dq = max(max_dq, abs(q1[joint] - (q0[joint] - TWO_PI * k)))
            max_dv = max(max_dv, abs(v1[joint] - v0[joint]))
            if k:
                unwound.append({"tissue": tissue, "joint": joint, "turns": k,
                                "before_deg": math.degrees(q0[joint]), "after_deg": math.degrees(q1[joint])})
        for name in q0:
            if name not in JOINTS and name in q1:  # すでにあった結節点は位置・速度をそのまま引き継ぐ
                max_node = max(max_node, abs(q1[name] - q0[name]), abs(v1[name] - v0[name]))
        ref = ReferenceModel(engine.built)
        chunk = 100
        hold = final_time if tissue == order[-1] else hold_time  # 最後は剛性の立ち上げが終わるまで見る
        for _ in range(int(round(hold / engine.timestep)) // chunk):
            if engine.step(chunk) < chunk:
                break
            if engine.model.ntendon:
                worst_len = max(worst_len, float(np.abs(engine.data.ten_length - ref.lengths(engine.data.qpos)).max()))
        if engine.halted:
            break
    counts = event_counts(engine.events)
    return {
        "order": order, "halted": engine.halted, "path_jump_events": counts.get("path_jump", 0),
        "max_joint_angle_step_rad": max_dq, "max_joint_velocity_step_rad_s": max_dv,
        "max_node_state_step": max_node, "max_length_vs_closed_form_m": worst_len, "unwound": unwound,
        "missing_rebuilt_events": missing_event, "events": counts, "attached": len(engine.scenario.tissues),
        "final_deg": dict(zip(JOINTS, joint_deg(engine).tolist(), strict=True)),
    }


#: 立ち上げの効果を測る場面: 過伸展させて静止している指に、その姿勢で引き伸ばされる掌側板を張り付ける
RAMP_CASES = [
    ("volar_plate_mcp", {"mcp": -35.0}),
    ("volar_plate_pip", {"pip": -20.0}),
    ("volar_plate_dip", {"dip": -20.0}),
]


def _prestretched_attach(tissue: str, pose: dict[str, float], *, ramp: bool, duration: float = 0.3) -> dict[str, Any]:
    """静止している指に、引き伸ばされた状態になる組織を張り付け、その直後の張力と関節の加速度を 1 ステップずつ測る。

    ``ramp=False`` は陰性対照で、剛性の立ち上げを切ったエンジン（EngineConfig(ramp_time=0)）を使う。
    張力の変化率は、張り付ける前（組織が無いので 0 N）から数える。角加速度はエンジンの qacc ではなく、
    1 ステップごとの角速度の差から求める。
    """
    scenario = Scenario(tissues=["joint_viscosity"], initial_pose_deg=pose, options={"gravity": [0.0, 0.0, 0.0]})
    engine = make_engine(scenario) if ramp else Engine(scenario, EngineConfig(ramp_time=0.0))
    engine.step(50)
    rest_speed = float(np.abs(engine.data.qvel).max())
    n_events = len(engine.events)
    engine.apply({"type": "attach", "tissue": tissue})
    ref = ReferenceModel(engine.built)
    string = engine.built.strings[tissue]
    stretch = ref.length(tissue, engine.data.qpos) - ref.rest_length(tissue)  # 張り付けた姿勢での伸び（独立計算）
    dt, t0 = engine.timestep, engine.time
    dofs = [engine.built.joint_dof[j] for j in JOINTS]
    tension = engine.tensions()[tissue]
    at_attach = tension
    rate = abs(tension) / dt  # 張り付ける前は 0 N
    peak, accel, kinetic = tension, 0.0, 0.0
    omega = engine.data.qvel[dofs].copy()
    for _ in range(int(round(duration / dt))):
        if engine.step(1) < 1:
            break
        now = engine.tensions()[tissue]
        rate, peak, tension = max(rate, abs(now - tension) / dt), max(peak, now), now
        accel = max(accel, float(np.abs(engine.data.qvel[dofs] - omega).max()) / dt)
        omega = engine.data.qvel[dofs].copy()
        kinetic = max(kinetic, ref.kinetic_energy(engine.data.qpos, engine.data.qvel))
    done = [ev["time"] - t0 for ev in engine.events[n_events:] if ev["type"] == "ramp_done"]
    return {
        "stretch_mm": stretch / MM, "stiffness_N_per_m": string.stiffness, "full_spring_force_N": string.stiffness * stretch,
        "tension_at_attach_N": at_attach, "peak_tension_N": peak, "max_tension_rate_N_per_s": rate,
        "max_joint_accel_rad_s2": accel, "peak_kinetic_energy_mJ": kinetic * 1e3, "speed_before_attach": rest_speed,
        "ramp_done_after_s": done, "timestep": dt, "halted": engine.halted, "steps": engine.step_count,
    }


def _ramp_guarantee() -> dict[str, Any]:
    """剛性の立ち上げが保証すること（張力が 0 から滑らかに立ち上がる）を、立ち上げを切った対照と並べて測る。"""
    ramp_time = EngineConfig().ramp_time
    rows = {}
    for tissue, pose in RAMP_CASES:
        soft = _prestretched_attach(tissue, pose, ramp=True)
        hard = _prestretched_attach(tissue, pose, ramp=False)
        force = soft["full_spring_force_N"]
        # 剛性が k·smoothstep(t/T) で立ち上がり、伸び x が張り付けた瞬間の x0 から増えなければ、張力の変化率は
        # k·x0·max(smoothstep') / T = 1.5·k·x0 / T を超えない（smoothstep の傾きの最大は中央での 1.5）
        bound = 1.5 * force / ramp_time if ramp_time > 0 else 0.0
        rows[tissue] = {
            "pose_deg": pose, "ramp": soft, "no_ramp_control": hard, "tension_rate_bound_N_per_s": bound,
            "tension_rate_vs_bound": soft["max_tension_rate_N_per_s"] / bound if bound else math.inf,
            "accel_vs_control": soft["max_joint_accel_rad_s2"] / hard["max_joint_accel_rad_s2"],
            "tension_rate_vs_control": soft["max_tension_rate_N_per_s"] / hard["max_tension_rate_N_per_s"],
            "ok": bool(
                soft["halted"] is None and hard["halted"] is None and soft["speed_before_attach"] == 0.0
                and force > 10.0  # 前提: 張り付けた瞬間に、立ち上げが無ければ 10 N を超える力が掛かる場面である
                and soft["tension_at_attach_N"] < 1.0e-9 and soft["max_tension_rate_N_per_s"] <= bound
                and len(soft["ramp_done_after_s"]) == 1
                and abs(soft["ramp_done_after_s"][0] - ramp_time) <= 1.5 * soft["timestep"]
                # 対照: 立ち上げを切ると、張り付けた瞬間にばねの力がそのまま掛かる（比較に検出力があることの確認）
                and abs(hard["tension_at_attach_N"] - force) < 1.0e-6 * force and not hard["ramp_done_after_s"]
                and hard["max_tension_rate_N_per_s"] > 100.0 * bound
                and soft["max_joint_accel_rad_s2"] < 0.02 * hard["max_joint_accel_rad_s2"]),
        }
    return {"ramp_time_s": ramp_time, "cases": rows, "ok": all(r["ok"] for r in rows.values())}


@check(
    "V13", "ソフトアタッチ（張り付けの瞬間の連続性）",
    "ぶら下がった骨だけの指に全 15 組織を 1 つずつ張り付ける。順番（カタログ順・逆順・乱数順）と状態"
    "（静かに揺れている／何周も回っている／筋力を指定済み）を変えて、(1) 一度も停止（発散）しない、"
    "(2) path_jump イベント 0 件、かつ腱長が閉形式の連続関数と一致し続ける（差 < 1e-9 m）、"
    "(3) 張り付けの前後で関節角・角速度・既存の結節点の状態が連続（差 < 1e-9 rad）。ただし周回数を保持する"
    "要素がまだ無い関節は主値に畳まれる仕様なので、rebuilt イベントの unwound_turns が示す 2π·k を引いた上で"
    "比べる（畳み込みはこの値で厳密に説明できなければならない）。1e-9 rad は倍精度の代入誤差だけを許す値。"
    "(4) 剛性の立ち上げ（既定 0.2 s）が保証すること。(1)〜(3) は立ち上げを切っても成り立つので、別に測る。"
    "過伸展させて静止している指（無重力）に、その姿勢で 0.7〜1.8 mm 引き伸ばされる掌側板を張り付ける 3 例で、"
    "張り付けた瞬間の張力が 0 N（< 1e-9 N）、張力の変化率が終始 1.5·k·x0/T 以下（k は剛性、x0 は張り付けた瞬間の"
    "伸びで独立計算、T は立ち上げ時間。剛性が k·smoothstep(t/T) で増え、伸びが x0 から増えないときの上限）、"
    "ramp_done が T 後（± 1.5 ステップ）に 1 回出る。陰性対照として、立ち上げを切ったエンジン"
    "（EngineConfig(ramp_time=0)）で同じ張り付けをすると、張り付けた瞬間に k·x0（22〜55 N）がそのまま掛かり"
    "（差 < 1e-6）、張力の変化率は上の上限の 100 倍を超える。関節の角加速度の最大値（1 ステップごとの角速度の差から"
    "求める）は、立ち上げありが対照の 2 % 未満であること（実測は 0.4 % 以下。立ち上げが効いていなければ 100 %）。",
)
def v13_soft_attach(quick: bool):
    tissues = list(PRESETS["full"])
    shuffles = {}
    for seed in ((21,) if quick else (21, 22, 23)):
        order = tissues[:]
        random.Random(seed).shuffle(order)
        shuffles[f"乱数順（種 {seed}）"] = order
    spin = {"mcp": 3000.0, "pip": -2500.0, "dip": 4000.0}
    plan: list[tuple[str, list[str], dict[str, float], dict[str, float]]] = [
        ("カタログ順・何周も回っている", tissues, spin, {}),
    ]
    for label, order in shuffles.items():
        plan.append((f"{label}・静かに揺れている・筋力を指定済み", order, {}, LOADS_STRONG))
    if not quick:
        plan += [("カタログ順・静かに揺れている", tissues, {}, {}), ("逆順・何周も回っている", tissues[::-1], spin, {}),
                 ("逆順・静かに揺れている・筋力を指定済み", tissues[::-1], {}, LOADS_STRONG)]
        plan += [(f"{label}・何周も回っている", order, spin, {}) for label, order in shuffles.items()]
    runs = {}
    for label, order, velocity, loads in plan:
        runs[label] = _attach_run(order, velocity, loads, free_time=0.5 if quick else 1.0,
                                  hold_time=0.1 if quick else 0.3, final_time=0.4 if quick else 0.6)
    halted = [k for k, r in runs.items() if r["halted"]]
    jumps = sum(r["path_jump_events"] for r in runs.values())
    dq = max(r["max_joint_angle_step_rad"] for r in runs.values())
    dv = max(r["max_joint_velocity_step_rad_s"] for r in runs.values())
    dn = max(r["max_node_state_step"] for r in runs.values())
    dl = max(r["max_length_vs_closed_form_m"] for r in runs.values())
    n_unwound = sum(len(r["unwound"]) for r in runs.values())
    complete = all(r["attached"] == len(tissues) and r["missing_rebuilt_events"] == 0 for r in runs.values())
    ramp = _ramp_guarantee()
    cases = ramp["cases"].values()
    ok = (not halted and jumps == 0 and dq < 1.0e-9 and dv < 1.0e-9 and dn < 1.0e-9 and dl < 1.0e-9 and complete
          and ramp["ok"])
    return outcome(
        ok,
        f"{len(runs)} 通り × {len(tissues)} 回の張り付け: 停止 {len(halted)} 件、path_jump {jumps} 件、"
        f"張り付け前後の関節角の差 最大 {dq:.1e} rad・角速度の差 {dv:.1e} rad/s（基準 < 1e-9）。"
        f"周回の畳み込み {n_unwound} 回は全て unwound_turns で説明できた。腱長と閉形式の差 最大 {dl:.1e} m。"
        f"引き伸ばされた掌側板の張り付け {len(ramp['cases'])} 例: 張り付けた瞬間の張力 最大 "
        f"{max(c['ramp']['tension_at_attach_N'] for c in cases):.1e} N（立ち上げを切った対照は "
        f"{min(c['no_ramp_control']['tension_at_attach_N'] for c in cases):.0f}〜"
        f"{max(c['no_ramp_control']['tension_at_attach_N'] for c in cases):.0f} N）、張力の変化率は上限の "
        f"{max(c['tension_rate_vs_bound'] for c in cases):.0%} 以下、角加速度の最大は対照の "
        f"{max(c['accel_vs_control'] for c in cases):.2%} 以下（基準 < 2 %）",
        runs=runs, halted_runs=halted, total_path_jump_events=jumps, max_joint_angle_step_rad=dq,
        max_joint_velocity_step_rad_s=dv, max_node_state_step=dn, max_length_vs_closed_form_m=dl,
        unwinding_cases=n_unwound, ramp_guarantee=ramp,
    )


# =============================================================================== V14
def _stress_case(label: str, scenario_kwargs: dict[str, Any], commands: list[dict[str, Any]], steps: int) -> dict[str, Any]:
    out: dict[str, Any] = {"label": label}
    try:
        scenario = Scenario.from_preset("full", muscle_forces=LOADS_STRONG,
                                        initial_pose_deg={"mcp": 10.0, "pip": 30.0, "dip": 10.0}, **scenario_kwargs)
        engine = make_engine(scenario)
    except ValueError as exc:  # 設定の段階で断られた（これも安全な結果）
        return {**out, "result": "rejected", "clean": True, "reason": str(exc)[:200]}
    out["build_warnings"] = list(engine.built.warnings)
    out["integrator"] = engine.built.integrator
    for command in commands:
        engine.apply(command)
    done = engine.step(steps)
    snap = engine.snapshot()
    state = engine.state_vector()
    try:
        json.dumps(snap, allow_nan=False)
        json_ok = True
    except ValueError:
        json_ok = False
    finite = bool(np.isfinite(state).all()) and finite_tree(snap) and json_ok
    finite = finite and bool(np.isfinite(engine.data.qpos).all() and np.isfinite(engine.data.qvel).all())
    out.update(steps_requested=steps, steps_done=done, halted=engine.halted, state_finite=finite,
               sim_time=engine.time, max_abs_qvel=float(np.abs(engine.data.qvel).max()))
    if engine.halted:
        halted_events = [e for e in engine.events if e["type"] == "halted"]
        t_before = engine.time
        more = engine.step(10)
        frozen = more == 0 and engine.time == t_before and bool(np.array_equal(state, engine.state_vector()))
        engine.apply({"type": "reset"})
        reset_ok = engine.halted is None and bool(np.isfinite(engine.state_vector()).all())
        out.update(result="halted", halted_event=bool(halted_events), stays_stopped=frozen, reset_clears_halt=reset_ok,
                   reported_in_snapshot=snap["diag"]["halted"] == out["halted"],
                   clean=finite and bool(halted_events) and frozen and reset_ok and done < steps)
    else:
        out.update(result="stable", clean=finite and done == steps)
    return out


@check(
    "V14", "発散の扱い（止まる・漏らさない）",
    "意図的に不安定な設定（陽解法 RK4 を dt=1 ms、Euler を dt=2 ms、索の剛性 100 倍を RK4 で、など）や"
    "上限いっぱいの入力（±20000°/s のはじきと 5 N m のトルク）で走らせる。合格 = 各ケースが「きれいに停止」か"
    "「安定に完走」のどちらか。きれいに停止とは: halted に理由が入り、halted イベントが出て、状態・スナップショット"
    "に NaN/inf が無く（直前の健全な状態に戻っている）、以後 step() は 0 を返して状態が変わらず、reset で復帰する。"
    "不合格 = NaN/inf が外に出る、または例外が外に漏れる。不安定な設定のうち少なくとも 1 ケースは実際に停止まで"
    "進むこと（どのケースも停止しなければ、停止の手順を一度も通らないまま合格してしまうため）。さらに、NaN/inf を含む"
    "コマンドは CommandError で断られ、状態がビット単位で変わらないこと。",
)
def v14_divergence(quick: bool):
    stiff = {t: {"stiffness_scale": 100.0} for t in ("central_slip", "terminal_tendon", "lateral_band")}
    violent = [{"type": "kick", "joint": "mcp", "deg_s": 20000.0}, {"type": "kick", "joint": "pip", "deg_s": -20000.0},
               {"type": "kick", "joint": "dip", "deg_s": 20000.0}, {"type": "set_joint_torque", "joint": "dip", "torque": 5.0},
               {"type": "set_joint_torque", "joint": "mcp", "torque": -5.0}]
    cases = [
        _stress_case("RK4・dt=1 ms（陽解法の安定限界を超える）", {"options": {"integrator": "RK4", "timestep": 1.0e-3}}, [], 500),
        _stress_case("Euler・dt=2 ms", {"options": {"integrator": "Euler", "timestep": 2.0e-3}}, [], 250),
        _stress_case("索の剛性 100 倍・RK4・dt=0.2 ms", {"options": {"integrator": "RK4", "timestep": 2.0e-4},
                                                   "tissue_settings": stiff}, [], 2500),
        _stress_case("索の剛性 100 倍・自動選択", {"tissue_settings": stiff}, [], 2500),
        _stress_case("discrete・dt=5 ms（粗い刻み）", {"options": {"integrator": "discrete", "timestep": 5.0e-3}}, [], 200),
        _stress_case("既定の設定・上限いっぱいのはじきとトルク", {}, violent, 5000),
    ]
    # --- 非有限値を含むコマンドは断られ、状態が変わらないこと -----------------------------------
    engine = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG), monitor=False)
    engine.step(200)
    before = engine.state_vector().copy()
    bad_commands = [
        {"type": "kick", "joint": "pip", "deg_s": float("nan")},
        {"type": "kick", "joint": "pip", "deg_s": float("inf")},
        {"type": "set_muscle_force", "muscle": "edc", "force": float("nan")},
        {"type": "set_muscle_force", "muscle": "edc", "force": float("inf")},
        {"type": "set_joint_torque", "joint": "dip", "torque": float("nan")},
        {"type": "set_pose", "pose_deg": {"pip": float("nan")}},
        {"type": "lock_joint", "joint": "pip", "deg": float("nan")},
        {"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": float("nan")},
        {"type": "set_options", "timestep": float("nan")},
        {"type": "set_options", "gravity": [0.0, float("inf"), 0.0]},
    ]
    accepted = []
    for command in bad_commands:
        try:
            engine.apply(command)
            accepted.append(command)
        except CommandError:
            pass
    unchanged = bool(np.array_equal(before, engine.state_vector()))
    engine.step(200)
    still_finite = bool(np.isfinite(engine.state_vector()).all()) and engine.halted is None
    bad_ok = not accepted and unchanged and still_finite

    n_halted = sum(1 for c in cases if c["result"] == "halted")
    n_stable = sum(1 for c in cases if c["result"] == "stable")
    n_rejected = sum(1 for c in cases if c["result"] == "rejected")
    dirty = [c["label"] for c in cases if not c["clean"]]
    ok = not dirty and bad_ok and n_halted >= 1
    return outcome(
        ok,
        f"{len(cases)} ケース: きれいに停止 {n_halted}、安定に完走 {n_stable}、設定時に拒否 {n_rejected}、"
        f"NaN/inf の漏れ・例外 {len(dirty)}。非有限値のコマンド {len(bad_commands)} 個のうち受理 {len(accepted)} 個、"
        f"状態は{'不変' if unchanged else '変化した'}",
        cases=cases, dirty_cases=dirty, halted=n_halted, stable=n_stable, rejected=n_rejected,
        non_finite_commands={"tried": len(bad_commands), "accepted": [str(c) for c in accepted],
                             "state_unchanged": unchanged, "finite_afterwards": still_finite},
    )


# =============================================================================== V15
@check(
    "V15", "実行速度（参考）",
    "合否なし。全組織モデルを既定の設定（integrator=auto・指定 dt=0.2 ms・監視あり。実際に選ばれた積分器と刻みは"
    "結果に示す）で進めたときの毎秒ステップ数と、実時間比（= 毎秒ステップ数 × 実際の刻み。1 以上なら実時間より速い）。"
    "他の処理の負荷で大きく変わるので基準は置かない。",
)
def v15_performance(quick: bool):
    def rate(scenario: Scenario, monitor: bool, steps: int) -> dict[str, Any]:
        engine = make_engine(scenario, monitor=monitor)
        engine.step(200)  # 立ち上がりを除く
        t0 = time.perf_counter()
        done = engine.step(steps)
        wall = time.perf_counter() - t0
        return {"steps_per_s": done / wall, "realtime_factor": done * engine.timestep / wall, "steps": done,
                "wall_s": wall, "integrator": engine.built.integrator, "timestep": engine.timestep, "halted": engine.halted}

    n = 2000 if quick else 20000
    full = Scenario.from_preset("full", muscle_forces=LOADS_STRONG)
    rows = {
        "全組織・監視あり": rate(full, True, n),
        "全組織・監視なし": rate(full, False, n),
        "組織なし・監視あり": rate(Scenario.from_preset("bare", initial_pose_deg={"mcp": 20.0, "pip": 30.0}), True, n),
    }
    engine = make_engine(full)
    engine.step(500)
    t0 = time.perf_counter()
    for _ in range(50):
        engine.snapshot()
    snapshot_ms = (time.perf_counter() - t0) / 50 * 1e3
    main = rows["全組織・監視あり"]
    return outcome(
        "info",
        f"全組織・監視あり（{main['integrator']}・dt={main['timestep'] * 1e3:g} ms）: {main['steps_per_s']:.0f} ステップ/s"
        f" = 実時間の {main['realtime_factor']:.2f} 倍（監視なし {rows['全組織・監視なし']['steps_per_s']:.0f} ステップ/s"
        f" = {rows['全組織・監視なし']['realtime_factor']:.2f} 倍）。snapshot() 1 回 {snapshot_ms:.2f} ms。"
        f"計測時の負荷に左右される",
        rates=rows, snapshot_ms=snapshot_ms, steps_measured=n,
    )


# =============================================================================== V16
def _modal_period(q_eq: np.ndarray, mode: np.ndarray, mass: np.ndarray, period: float, amplitude_deg: float = 0.5):
    """骨だけの指を固有モードの形に少し変位させて放し、モード座標の零交差から周期を測る。"""
    q0 = q_eq + math.radians(amplitude_deg) * mode / np.abs(mode).max()
    engine = make_engine(Scenario.from_preset("bare", initial_pose_deg=dict(zip(JOINTS, np.degrees(q0).tolist(), strict=True))),
                         monitor=False)
    weight = mode @ mass
    every = 2
    n = int(round(6.25 * period / engine.timestep / every))
    times, values = [0.0], [float(weight @ (engine.data.qpos - q_eq))]
    for _ in range(n):
        engine.step(every)
        times.append(engine.time)
        values.append(float(weight @ (engine.data.qpos - q_eq)))
    t, p = np.array(times), np.array(values)
    idx = np.flatnonzero(np.sign(p[:-1]) != np.sign(p[1:]))
    crossings = t[idx] - p[idx] * (t[idx + 1] - t[idx]) / (p[idx + 1] - p[idx])
    if crossings.size < 3:
        return float("nan"), int(crossings.size), engine.built.integrator
    return float(2.0 * (crossings[-1] - crossings[0]) / (crossings.size - 1)), int(crossings.size), engine.built.integrator


@check(
    "V16", "重力・慣性と符号の約束（手計算・微小振動の周期）",
    "(1) 基準姿勢（指を水平に伸ばし、背側が上）での重力トルクが手計算 g·Σ mᵢ xᵢ（質量・重心は params）と一致し、"
    "符号が正（屈曲方向 = 指先が掌側へ下がる向き）。(2) 全組織モデルの乱数姿勢 × 重力の向き 4 通りで、MuJoCo の"
    "重力項と独立計算の一般化力が相対 1e-9 以内で一致。(3) 運動は矢状面内なので、屈曲軸（y）方向の重力は何の力も"
    "生まない（< 1e-12）。(4) 慣性: 乱数の状態で運動エネルギーが独立計算（平行軸の定理による手組み）と相対 1e-9 以内。"
    "(5) 骨だけの指を真下にぶら下げたときの微小振動の周期 3 つ（独立に作った質量行列と重力の剛性行列の固有値から"
    "予測）を、実際のシミュレーションの零交差から測った周期と比べて 0.1 % 以内（振幅 0.5° の非線形補正は 5e-6）。",
)
def v16_gravity_inertia(quick: bool):
    # --- (1) 手計算 ---------------------------------------------------------------------
    bare = build_model(Scenario.from_preset("bare"))
    p = bare.params
    g = 9.81
    x_pp, x_mp, x_dp = p.pp.com, p.pp.length + p.mp.com, p.pp.length + p.mp.length + p.dp.com
    hand = {
        "mcp": g * (p.pp.mass * x_pp + p.mp.mass * x_mp + p.dp.mass * x_dp),
        "pip": g * (p.mp.mass * p.mp.com + p.dp.mass * (p.mp.length + p.dp.com)),
        "dip": g * (p.dp.mass * p.dp.com),
    }
    d = mujoco.MjData(bare.model)
    set_state(bare.model, d, np.zeros(bare.model.nq))
    engine_torque = {j: float(-d.qfrc_bias[bare.joint_dof[j]]) for j in JOINTS}
    hand_err = max(abs(engine_torque[j] - hand[j]) / hand[j] for j in JOINTS)
    sign_ok = all(engine_torque[j] > 0 for j in JOINTS)
    gravity_default = [float(v) for v in bare.model.opt.gravity]

    # --- (2)(3)(4) 乱数の状態 ------------------------------------------------------------
    rng = np.random.default_rng(16)
    grav_err = ke_err = y_force = 0.0
    directions = [(0.0, 0.0, -9.81), (0.0, 0.0, 9.81), (9.81, 0.0, 0.0), (3.0, 4.0, -5.0)]
    for direction in directions:
        built = build_model(Scenario.from_preset("full", options={"gravity": list(direction)}))
        ref = ReferenceModel(built)
        d = mujoco.MjData(built.model)
        for _ in range(10 if quick else 40):
            q, qd = random_state(ref, rng, joint_range_deg=180.0)
            set_state(built.model, d, q)
            expected = ref.gravity_force(q)
            grav_err = max(grav_err, float(np.linalg.norm(-d.qfrc_bias - expected) / max(np.linalg.norm(expected), 1e-12)))
            set_state(built.model, d, q, qd)
            mass = np.zeros((built.model.nv, built.model.nv))
            mujoco.mj_fullM(built.model, d, mass)
            ke = 0.5 * float(qd @ mass @ qd)
            ke_err = max(ke_err, abs(ke - ref.kinetic_energy(q, qd)) / ke)
    built = build_model(Scenario.from_preset("full", options={"gravity": [0.0, 9.81, 0.0]}))
    ref = ReferenceModel(built)
    d = mujoco.MjData(built.model)
    for _ in range(10):
        q, _ = random_state(ref, rng, joint_range_deg=180.0, velocity=False)
        set_state(built.model, d, q)
        y_force = max(y_force, float(np.abs(d.qfrc_bias).max()))

    # --- (5) 微小振動 --------------------------------------------------------------------
    ref = ReferenceModel(bare)
    q_eq = np.array([math.pi / 2.0, 0.0, 0.0])  # 重力 -z のとき、屈曲 +90° で真下を向く
    eq_force = float(np.abs(ref.gravity_force(q_eq)).max())
    nv = ref.nv
    unit = np.eye(nv)
    mass = np.zeros((nv, nv))
    for i in range(nv):
        for j in range(nv):
            mass[i, j] = (ref.kinetic_energy(q_eq, unit[i] + unit[j]) - ref.kinetic_energy(q_eq, unit[i])
                          - ref.kinetic_energy(q_eq, unit[j]))
    stiff = np.zeros((nv, nv))
    h = 1.0e-5
    for j in range(nv):
        stiff[:, j] = -(ref.gravity_force(q_eq + h * unit[j]) - ref.gravity_force(q_eq - h * unit[j])) / (2.0 * h)
    stiff = 0.5 * (stiff + stiff.T)
    chol = np.linalg.cholesky(mass)
    inv = np.linalg.inv(chol)
    eigval, eigvec = np.linalg.eigh(inv @ stiff @ inv.T)
    modes = (inv.T @ eigvec).T
    periods = []
    for k in range(nv):
        predicted = TWO_PI / math.sqrt(eigval[k])
        measured, crossings, integrator = _modal_period(q_eq, modes[k], mass, predicted)
        periods.append({"predicted_s": predicted, "measured_s": measured, "rel_err": abs(measured - predicted) / predicted,
                        "zero_crossings": crossings, "mode_shape": (modes[k] / np.abs(modes[k]).max()).tolist(),
                        "integrator": integrator})
    period_err = max(row["rel_err"] for row in periods)
    stable = bool(np.all(eigval > 0))

    ok = (hand_err < 1.0e-9 and sign_ok and grav_err < 1.0e-9 and y_force < 1.0e-12 and ke_err < 1.0e-9
          and eq_force < 1.0e-12 and stable and period_err < 1.0e-3 and gravity_default == [0.0, 0.0, -9.81])
    return outcome(
        ok,
        f"基準姿勢の重力トルク MCP/PIP/DIP = {engine_torque['mcp'] * 1e3:.3f}/{engine_torque['pip'] * 1e3:.3f}/"
        f"{engine_torque['dip'] * 1e3:.4f} mN m（屈曲方向、手計算との相対差 {hand_err:.1e}）。重力項 {grav_err:.1e}・"
        f"運動エネルギー {ke_err:.1e}（相対、基準 < 1e-9）、y 方向重力の力 {y_force:.1e}。"
        f"微小振動の周期 {periods[0]['measured_s'] * 1e3:.1f}/{periods[1]['measured_s'] * 1e3:.1f}/"
        f"{periods[2]['measured_s'] * 1e3:.1f} ms は予測と最大 {period_err:.1e} の相対差（基準 < 1e-3）",
        gravity_default=gravity_default, gravity_torque_at_reference_Nm={"engine": engine_torque, "hand": hand},
        hand_rel_err=hand_err, flexion_positive=sign_ok, gravity_force_rel_err=grav_err, gravity_directions=directions,
        kinetic_energy_rel_err=ke_err, y_gravity_max_force=y_force, hanging_pose_deg=[90.0, 0.0, 0.0],
        hanging_pose_gravity_force=eq_force, hanging_pose_stable=stable, small_oscillation=periods,
        max_period_rel_err=period_err,
    )


# =============================================================================== V17
#: 張った索が無く、関節の粘性だけで揺れが収まるシナリオ。静止まで 10 s 以上かかるので quick では省く
SLOW_TO_SETTLE = frozenset({"02_passive_joints"})


@check(
    "V17", "同梱シナリオの静止姿勢（独立に解いた釣り合いとの一致）",
    "同梱シナリオ 02〜08 をそのまま走らせて静止させ（quick では、減衰が遅く静止に 10 s 以上かかる 02 を省く）、(1) その姿勢で参照モデル（MuJoCo を使わない独立計算）の"
    "一般化力の残差が関節 1e-6 N m 未満・結節点 1e-4 N 未満（指先 0.1 m での 0.01 mN 相当）、(2) 姿勢を 2°・0.2 mm "
    "ずらした点から参照モデルだけで解き直した釣り合いが 0.02° 以内で同じ姿勢に戻る（= 独立に計算したポテンシャルの"
    "極小になっている）こと。動力学（MuJoCo）と静力学（参照モデル）という別経路の一致を見る。",
)
def v17_scenario_equilibria(quick: bool):
    rows = {}
    skipped: list[str] = []
    for item in list_scenarios():
        scenario = load_scenario(item["id"])
        if not any(t not in ("joint_viscosity",) for t in scenario.tissues):
            continue  # 組織なしのシナリオは保存系で、静止しない
        if quick and item["id"] in SLOW_TO_SETTLE:
            skipped.append(item["id"])
            continue
        engine = make_engine(scenario, monitor=False)
        info = settle(engine, 8.0 if quick else 40.0, vel_tol=1.0e-5)
        res = reference_residual(engine)
        indep = independent_equilibrium(engine)
        rows[item["id"]] = {
            "deg": dict(zip(JOINTS, joint_deg(engine).tolist(), strict=True)), "settled": bool(info["settled"]),
            "settle_time_s": float(info["sim_time"]), "halted": engine.halted, "max_vel": info["max_vel"],
            "residual_joint_Nm": res["max_joint_torque"], "residual_node_N": res["max_node_force"],
            "independent_diff_deg": indep["max_joint_diff_deg"], "independent_node_diff_mm": indep["max_node_diff_mm"],
            "independent_converged": indep["converged"], "locked": dict(scenario.locked_joints_deg),
            "integrator": engine.built.integrator,
        }
    worst_res = max(r["residual_joint_Nm"] for r in rows.values())
    worst_node = max(r["residual_node_N"] for r in rows.values())
    worst_diff = max(r["independent_diff_deg"] for r in rows.values())
    unsettled = [k for k, r in rows.items() if not r["settled"]]
    ok = (len(rows) >= 6 and not unsettled and all(r["halted"] is None and r["independent_converged"] for r in rows.values())
          and worst_res < 1.0e-6 and worst_node < 1.0e-4 and worst_diff < 0.02)
    return outcome(
        ok,
        f"{len(rows)} シナリオ: 静止姿勢での独立計算の残差 関節 {worst_res:.1e} N m・結節点 {worst_node:.1e} N、"
        f"解き直した釣り合いとの差 最大 {worst_diff:.1e}°（基準 < 0.02°）"
        + (f"。整定しなかった: {', '.join(unsettled)}" if unsettled else "")
        + (f"。quick では省略: {', '.join(skipped)}" if skipped else ""),
        scenarios=rows, skipped_in_quick=skipped, max_residual_joint_Nm=worst_res, max_residual_node_N=worst_node,
        max_independent_diff_deg=worst_diff, unsettled=unsettled,
    )


# =============================================================================== V18
def _watch_jumps(engine, steps: int) -> dict[str, Any]:
    """1 ステップずつ進め、path_jump が出たステップを細分して本当に経路が跳んだかを確かめる。

    あわせて、エンジンの一次判定と同じ計器（JumpDetector）を横に並べて、候補が挙がった回数を数える。
    候補が 1 つも挙がらない操作では確認役が呼ばれないので、「誤検出 0 件」は何も起きなかったことしか示さない。
    """
    false_alarms, real = [], []
    shadow = JumpDetector()
    shadow.reset(engine.model, engine.data)
    node_ids = [i for i, n in enumerate(engine.built.qpos_names()) if n not in JOINTS]
    candidates, node_travel = 0, 0.0
    for k in range(steps):
        q_before, n_events = engine.data.qpos.copy(), len(engine.events)
        if engine.step(1) < 1:
            break
        candidates += len(shadow.update(engine.model, engine.data, k + 1))
        if node_ids:
            node_travel = max(node_travel, float(np.abs(engine.data.qpos - q_before)[node_ids].max()))
        for ev in engine.events[n_events:]:
            if ev["type"] != "path_jump":
                continue
            tid = engine.built.strings[ev["tendon"]].tendon_id
            largest = _confirm_discontinuity(engine.model, q_before, engine.data.qpos.copy(), tid, n=1000)
            names = engine.built.qpos_names()
            moved = np.abs(engine.data.qpos - q_before)
            row = {"step": ev["step"], "time_s": ev["time"], "tendon": ev["tendon"], "reported_size_mm": ev["size_mm"],
                   "largest_increment_over_1000_substeps_mm": largest / MM,
                   "moved_most": names[int(np.argmax(moved / np.where(np.arange(len(names)) < 3, 1.0, 1e-2)))],
                   "node_travel_mm": {n: float(moved[i] / MM) for i, n in enumerate(names) if n not in JOINTS}}
            (real if largest > 1.0e-5 else false_alarms).append(row)
    return {"false_alarms": false_alarms, "real_jumps": real, "halted": engine.halted, "steps": engine.step_count,
            "first_stage_candidates": candidates, "max_node_travel_per_step_mm": node_travel / MM}


def _silent_pose_edit() -> dict[str, Any]:
    """連続な経路の上で、一次判定に必ず候補を挙げさせる（確認役が退けることの確認）。

    エンジンに知らせずに PIP の角度を 5° 書き換えると、PIP をまたぐ索の長さが、速度では説明できない量
    （モーメントアーム × 5° ≈ 0.4 mm）だけ変わる。一次判定（JumpDetector）はこれを候補に挙げるが、経路そのものは
    連続なので、エンジンは path_jump を出してはならない。一次判定が候補を挙げたことは、同じ状態から始めた
    同じ計器で確かめる。
    """
    engine = make_engine(Scenario.from_preset("extensor_mechanism", options={"gravity": [0.0, 0.0, 0.0]}))
    engine.step(20)
    shadow = JumpDetector()
    shadow.reset(engine.model, engine.data)
    q_before, n_events = engine.data.qpos.copy(), len(engine.events)
    engine.data.qpos[engine.built.joint_qpos["pip"]] += math.radians(5.0)
    done = engine.step(1)
    candidates = shadow.update(engine.model, engine.data, 1)
    q_after = engine.data.qpos.copy()
    largest = max((_confirm_discontinuity(engine.model, q_before, q_after, engine.built.strings[c.tendon].tendon_id, n=1000)
                   for c in candidates), default=0.0)
    after = engine.events[n_events:]
    reported = [ev for ev in after if ev["type"] == "path_jump"]
    # unresolved_step が出たステップでは、エンジンは一次判定を飛ばす（確認役まで進まない）。それでは確認にならない
    skipped = sum(1 for ev in after if ev["type"] == "unresolved_step")
    return {"pip_edit_deg": 5.0, "steps_done": done, "halted": engine.halted, "unresolved_step_events": skipped,
            "first_stage_candidates": {c.tendon: c.size / MM for c in candidates},
            "largest_increment_over_1000_substeps_mm": largest / MM, "path_jump_events": len(reported),
            "path_jumps_in_snapshot": int(engine.snapshot(paths=False)["diag"]["path_jumps"])}


@check(
    "V18", "不連続検出器の特異性（連続な経路で誤検出しない）",
    "V04 の陽性対照の裏側。(1) 結節点が速く動く操作（EDC だけを張って 8 N で引く、全組織から EDC だけを残して"
    "張り直す、中央索を切ってはじく）を 1 ステップずつ進め、path_jump イベントが出たステップがあれば、その前後の"
    "姿勢を直線で 1000 分割して腱長の増分の最大値を調べる。経路が連続なら増分は元の 1/1000 程度（数 µm 以下）に"
    "縮み、本当の不連続なら 1 区間に飛びがそのまま残る。合格 = 「本当の不連続 0 件」かつ「連続なのに発火した"
    "誤検出 0 件」（検出器の説明では、発火はモデルかエンジンの異常を意味する）。(2) (1) の操作で一次判定"
    "（JumpDetector）が候補を 1 つも挙げなければ、確認役は一度も呼ばれず、(1) は何も確かめていないことになる。"
    "そこで、エンジンに知らせずに PIP を 5° 書き換えて一次判定に必ず候補を挙げさせ（候補が 1 本以上あることを、"
    "同じ計器を横に並べて確かめる）、経路は連続（1000 分割した増分 < 10 µm）なので path_jump が 0 件のままで"
    "あること（そのステップでエンジンが unresolved_step を出して一次判定を飛ばしていないことも見る）。",
)
def v18_detector_specificity(quick: bool):
    flows = {}
    engine = make_engine(Scenario(tissues=["edc"], muscle_forces={"edc": 8.0}))
    flows["EDC だけ・8 N"] = _watch_jumps(engine, 400)

    engine = make_engine(Scenario.from_preset("full", muscle_forces={**LOADS_STRONG, "edc": 30.0}))
    engine.step(1500)
    engine.apply({"type": "set_tissues", "tissues": ["edc", "joint_viscosity"]})
    engine.step(1500)
    engine.apply({"type": "detach", "tissue": "edc"})
    engine.step(1500)
    engine.apply({"type": "attach", "tissue": "edc"})
    flows["全組織 → EDC だけ → 外す → 張り直す（30 N）"] = _watch_jumps(engine, 1500)

    engine = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG))
    engine.step(1000)
    engine.apply({"type": "detach", "tissue": "central_slip"})
    engine.apply({"type": "kick", "joint": "pip", "deg_s": 5000.0})
    flows["全組織・中央索を切ってはじく"] = _watch_jumps(engine, 1500)

    forced = _silent_pose_edit()
    n_forced = len(forced["first_stage_candidates"])
    forced_ok = (n_forced >= 1 and forced["path_jump_events"] == 0 and forced["path_jumps_in_snapshot"] == 0
                 and forced["largest_increment_over_1000_substeps_mm"] < 1.0e-2 and forced["steps_done"] == 1
                 and forced["halted"] is None and forced["unresolved_step_events"] == 0)

    n_false = sum(len(f["false_alarms"]) for f in flows.values())
    n_real = sum(len(f["real_jumps"]) for f in flows.values())
    n_candidates = sum(f["first_stage_candidates"] for f in flows.values())
    halted = [k for k, f in flows.items() if f["halted"]]
    first = next((f["false_alarms"][0] for f in flows.values() if f["false_alarms"]), None)
    ok = n_false == 0 and n_real == 0 and not halted and forced_ok
    detail = ""
    if first is not None:
        detail = (f"。例: {first['tendon']} が {first['reported_size_mm']:.3f} mm の飛びと報告されたが、同じ区間を "
                  f"1000 分割した増分は最大 {first['largest_increment_over_1000_substeps_mm'] * 1e3:.2f} µm（連続）")
    return outcome(
        ok,
        f"{len(flows)} 通りの操作: 本当の不連続 {n_real} 件、連続な経路での誤検出 {n_false} 件（一次判定の候補は "
        f"{n_candidates} 件）。黙って PIP を 5° 書き換えた 1 ステップ: 一次判定の候補 {n_forced} 本、"
        f"path_jump {forced['path_jump_events']} 件（期待 0 件）" + detail,
        flows=flows, false_alarms=n_false, real_jumps=n_real, halted_flows=halted,
        first_stage_candidates_in_flows=n_candidates, forced_candidates=forced,
    )


# =============================================================================== V19
@check(
    "V19", "記録と再生: チェックポイントと同じ tick のコマンド",
    "V07 と同じ記録経路で、状態を書き換えるコマンド（張っている中央索の切り離しと、はじき）をちょうど"
    "チェックポイントの tick（1000 の倍数）で送る。記録側はチェックポイントを書いてからコマンドを適用するので、再生側も同じ順で"
    "なければならない。基準は V07 と同じ「不一致 0 件」。当初の replay() は順序が逆で、コマンドを送った tick の"
    "チェックポイントを不一致と誤報していた（中核コード側で修正済み。再発の見張りとして残す）。"
    "陰性対照（この項目が見ている「同じ tick の中の順序」と「コマンドの tick」を、記録の写しの上で 1 か所だけ"
    "変える。どれも不一致として報告されなければならない）: (a) tick 2000 のチェックポイントを「切り離しを適用した"
    "後に取った」ことにする（同じ tick の順序を逆にする）→ tick 2000 で不一致。(b) 切り離しの tick を 2001 に"
    "遅らせる → tick 2000 までは一致し、次のチェックポイント（tick 3000）で不一致。(c) 切り離しの tick を 1999 に"
    "早める → tick 2000 のチェックポイント（コマンド 0 個の後）より前のコマンドになるので、記録の食い違いとして"
    "報告される。3 つとも、最初の不一致の tick と、一致を確認できた最後の tick（verified_tick）まで照合する。",
)
def v19_replay_on_checkpoint_tick(quick: bool):
    interval = 1000
    # 切り離すのは、この時点で張っている中央索（約 6 N）。たるんでいる組織（この姿勢の斜支靱帯など）を切り離しても
    # 積分状態は変わらず、tick を 1 つずらした記録を照合では見分けられない（陰性対照 (b) が成り立たない）
    script = [
        (2000, [{"type": "detach", "tissue": "central_slip"}]),
        (1000, [{"type": "kick", "joint": "pip", "deg_s": 500.0}]),
        (2000, []),
    ]

    def checkpoint_after_command(run):
        def edit(rows):
            for row in rows:
                if row["tick"] == 2000:
                    row["commands"] += 1
        rewrite_jsonl(run / "checkpoints.jsonl", edit)

    def move_detach(to: int):
        def tamper(run):
            def edit(rows):
                for row in rows:
                    if row["command"].get("type") == "detach":
                        row["tick"] = to
            rewrite_jsonl(run / "commands.jsonl", edit)
        return tamper

    # 名前 -> (記録の書き換え, 最初の不一致の tick, 一致を確認できた最後の tick)
    controls = {
        "同じ tick の順序を逆にする": (checkpoint_after_command, 2000, 1000),
        "コマンドを 1 tick 遅らせる": (move_detach(2001), 3000, 2000),
        "コマンドを 1 tick 早める": (move_detach(1999), 1999, 2000),
    }
    out = record_session(script, interval=interval, controls={k: v[0] for k, v in controls.items()})
    rep = out["replay"]
    on_checkpoint = [t for t in out["command_ticks"] if t % interval == 0]
    detected = {}
    for label, (_, first_tick, verified) in controls.items():
        got = out["controls"][label]
        first = got["mismatches"][0].get("tick") if got["mismatches"] else None
        detected[label] = {"replay_ok": got["ok"], "first_mismatch_tick": first, "expected_first_mismatch_tick": first_tick,
                           "verified_tick": got["verified_tick"], "expected_verified_tick": verified,
                           "mismatches": got["mismatches"],
                           "ok": got["ok"] is False and first == first_tick and got["verified_tick"] == verified}
    controls_ok = all(d["ok"] for d in detected.values())
    ok = (rep["ok"] and not rep["mismatches"] and rep["checkpoints"] == out["ticks"] // interval and len(on_checkpoint) == 2
          and rep["verified_tick"] == out["ticks"] and rep["unverified_commands"] == 0
          and out["checkpoint_commands"] == [0, 0, 1, 2, 2] and controls_ok)
    return outcome(
        ok,
        f"{out['ticks']} tick・コマンド {rep['commands']} 個（tick {on_checkpoint} で送信）: チェックポイント "
        f"{rep['checkpoints']} 個のうち不一致 {len(rep['mismatches'])} 件"
        + (f"（tick {[m.get('tick') for m in rep['mismatches']]}）" if rep["mismatches"] else "")
        + f"。陰性対照 {len(detected)} 通り（" + "、".join(
            f"{k} → {'tick ' + str(d['first_mismatch_tick']) + ' で不一致' if d['replay_ok'] is False else '検出できず'}"
            for k, d in detected.items())
        + f"）は{'全て期待どおり' if controls_ok else '期待と異なる'}",
        ticks=out["ticks"], checkpoint_interval=interval, command_ticks=out["command_ticks"],
        checkpoint_ticks=out["checkpoint_ticks"], checkpoint_commands=out["checkpoint_commands"], replay=rep,
        negative_controls=detected,
    )


# =============================================================================== V20
#: 関節保持の拘束の設計値（docs/model.md 4.7 節: solref = (0.002, 1)、solimp = (0.9999, …)）。予測の入力として
#: ここに書き下す。コンパイル済みのモデルから読むと、モデルが設計値と違っていても予測が一緒にずれて気付けない
LOCK_DESIGN = {"timeconst_s": 0.002, "dampratio": 1.0, "impedance": 0.9999}


@check(
    "V20", "関節保持の硬さ（負荷によるずれと、手で導いた式）",
    "関節を 1 つ保持し、無重力でその関節に 0.05 N m の外部トルク（FDP を約 8 N で引いたときに DIP に掛かる大きさ）を"
    "掛けたときの、保持角からのずれ。(1) 全関節で 0.1° 未満（関節角の臨床的な測定精度 約 1° の 1/10。これを超えると"
    "「保持した」とは言いにくい）。(2) 保持トルクが外部トルクと釣り合う（差 < 1e-6 N m）。(3) ずれの大きさが、手で"
    "導いた式 Δθ = τ·(1−d)·τc²·ζ² / I_eff と 0.1 % 以内で一致する（実測の差は 1e-8 以下。0.1 % は整定の打ち切りに"
    "対する余裕）。この式は、MuJoCo の文書にある柔らかい拘束の定義（参照加速度 a_ref = −b·v − k·r、"
    "k = 1/(d·τc²·ζ²)、正則化 R = (1−d)/d·A、A = 1/I_eff。拘束力 f は (A + R)·f = a_ref − a0 を満たす）に、静止"
    "（v = 0、a0 = A·τ、f = −τ）を代入して得られる。入力はコンパイル済みのモデルからは読まない: τc = 2 ms・ζ = 1・"
    "d = 0.9999 は設計値（docs/model.md 4.7 節）をここに書き下したもの、I_eff（保持する関節から見た有効慣性 = "
    "質量行列の逆行列の対角成分の逆数）は、params の質量・重心・慣性から参照モデルで組み立てた質量行列から求める。"
    "したがって (3) が確かめているのは「拘束が設計値どおりに組み込まれ、質量分布が params どおりで、MuJoCo が文書の"
    "定義どおりに働いている」ことである。拘束の定義そのもの（MuJoCo の仕様）は前提であり、検証の対象ではない。",
)
def v20_lock_stiffness(quick: bool):
    torque = 0.05
    timeconst, dampratio, impedance = (LOCK_DESIGN[k] for k in ("timeconst_s", "dampratio", "impedance"))
    rows = {}
    for joint in JOINTS:
        engine = make_engine(Scenario(tissues=["joint_viscosity"], locked_joints_deg={joint: 0.0},
                                      options={"gravity": [0.0, 0.0, 0.0]}), monitor=False)
        m = engine.model
        ref = ReferenceModel(engine.built)
        mass = ref.mass_matrix(engine.data.qpos)
        inertia_eff = 1.0 / float(np.linalg.inv(mass)[ref.index[joint], ref.index[joint]])
        predicted = torque * (1.0 - impedance) * timeconst ** 2 * dampratio ** 2 / inertia_eff
        compiled = np.zeros((m.nv, m.nv))  # 参考: MuJoCo の質量行列と、コンパイル済みモデルの拘束の定数（予測には使わない）
        mujoco.mj_fullM(m, engine.data, compiled)
        eq = engine.built.lock_eq[joint]
        engine.apply({"type": "set_joint_torque", "joint": joint, "torque": torque})
        info = settle(engine, 5.0, vel_tol=1.0e-7)
        snap = engine.snapshot(paths=False)
        rows[joint] = {
            "deviation_deg": float(snap["joints"][joint]["deg"]), "predicted_deg": math.degrees(predicted),
            "lock_torque_Nm": float(snap["joints"][joint]["lock_torque"]), "settled": bool(info["settled"]),
            "effective_inertia_kgm2": inertia_eff,
            "mass_matrix_vs_mujoco_max_abs_diff": float(np.abs(mass - compiled).max()) if mass.shape == compiled.shape else None,
            "compiled_solref": [float(v) for v in m.eq_solref[eq]], "compiled_solimp_d": float(m.eq_solimp[eq, 0]),
            "equivalent_stiffness_Nm_per_rad": torque / max(abs(math.radians(float(snap["joints"][joint]["deg"]))), 1e-300),
        }
    worst = max(abs(r["deviation_deg"]) for r in rows.values())
    balance = max(abs(r["lock_torque_Nm"] + torque) for r in rows.values())
    theory = max(abs(r["deviation_deg"] - r["predicted_deg"]) / abs(r["predicted_deg"]) for r in rows.values())
    ok = worst < 0.1 and balance < 1.0e-6 and theory < 1.0e-3 and all(r["settled"] for r in rows.values())
    return outcome(
        ok,
        f"0.05 N m でのずれ: MCP {rows['mcp']['deviation_deg']:.2g}°、PIP {rows['pip']['deviation_deg']:.2g}°、"
        f"DIP {rows['dip']['deviation_deg']:.2g}°（基準 < 0.1°）。設計値と独立な質量行列から手で導いた式の予測との差 "
        f"{theory:.1e}（相対。基準 < 1e-3）。拘束の硬さが有効慣性に比例するため、軽い遠位の関節ほど柔らかい",
        external_torque_Nm=torque, lock_design=LOCK_DESIGN, joints=rows, max_deviation_deg=worst,
        torque_balance_err_Nm=balance, theory_rel_err=theory,
    )


# =============================================================================== V23
@check(
    "V23", "エネルギー収支の閉じ方（索つき・RK4 の刻み収束）",
    "索と筋を含むモデルで減衰を全て 0 にすると、筋の一定張力をポテンシャルに含めた全エネルギーが保存する。"
    "RK4 で刻みを 0.05 → 0.025 → 0.0125 ms と半分にしたとき、(1) エンジンの収支残差が、独立に計算した"
    "全エネルギー（参照モデル）の変化と一致（差 < 残差の 1 % + 1e-9 J）、(2) 残差が刻み半分ごとに 1/3 以下になる、"
    "(3) 最も細かい刻みで相対残差 < 1e-2。(2) の根拠: 索が張る／たるむ点で力の微分が不連続なので、4 次の RK4 でも"
    "切り替わりをまたぐステップの誤差は 2 次まで落ちる（2 次なら 1/4、滑らかな区間だけなら 1/16）。減衰が無いと"
    "切り替わりが多数回起きるので、1/4 に余裕を見た値を基準にする。収支に説明のつかない項（筋の仕事の数え落とし"
    "など）があれば、(1) が崩れるか、刻みを細かくしても残差が残る。"
    "(1)〜(3) は減衰も保持も無い運動なので、収支計の「減衰の仕事」と「拘束の仕事」の項は 0 のままで、何も確かめて"
    "いない。そこで 2 つを別に測る。(4) 減衰の仕事: 同じ運動を減衰を既定値に戻して（関節の粘性も付けて）0.05 ms で"
    "走らせると、全エネルギー（筋の一定張力のポテンシャルを含む）は減衰が奪った分だけ減る。収支計の「減衰の仕事」が、"
    "参照モデルで計算したこの減少と 1 % 以内で一致し、減少が 1 mJ 以上あること（実測は約 32 mJ・差 1e-4 以下。"
    "数え落とせば 100 % ずれる）。(5) 拘束の仕事: 骨だけの指の 3 関節を保持し、重力に逆らって MCP の保持角を "
    "0° → −60° へ 120°/s で動かす。減衰も筋も無いので、拘束がした仕事は力学的エネルギーの増加に等しい。収支計の"
    "「拘束の仕事」が、参照モデルで計算したエネルギーの増加と 1 % 以内で一致し、増加が 1 mJ 以上あり、"
    "energy_created が出ないこと。既定の設定（RK4。保持角を動かす刻みでは拘束の仕事を収支から逆算する）と "
    "discrete（刻みの間の拘束力 × 変位で数える）の両方で確かめる。1 % は、台形則の見積もりの誤差（O(h)）に対する"
    "余裕で、項をまるごと落とす誤り（100 %）や 1 割の数え落としとは 1 桁以上離れている。",
    slow=True,
)
def v23_energy_closure(quick: bool):
    tissues = [t for t in PRESETS["extensor_mechanism"] if t != "joint_viscosity"]
    loads = {"edc": 3.0, "intrinsic": 1.0}
    duration = 0.5
    rows = []
    for dt in (5.0e-5, 2.5e-5, 1.25e-5):
        scenario = Scenario(tissues=tissues, muscle_forces=loads, initial_pose_deg={"mcp": 30.0, "pip": 40.0, "dip": 20.0},
                            param_overrides={"cable_damping_ratio": 0.0, "muscle_damping": 0.0},
                            options={"integrator": "RK4", "timestep": dt})
        engine = make_engine(scenario)
        ref = ReferenceModel(engine.built)
        forces = {name: float(engine.data.ctrl[a]) for name, a in engine.built.muscles.items()}
        e0 = ref.potential_energy(engine.data.qpos, forces) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
        engine.step(int(round(duration / dt)))
        e1 = ref.potential_energy(engine.data.qpos, forces) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
        energy = engine.snapshot(paths=False)["energy"]
        rows.append({"timestep": dt, "residual_J": float(energy["residual"]), "residual_rel": float(energy["residual_rel"]),
                     "independent_energy_change_J": float(e1 - e0), "work_actuator_J": float(energy["work_actuator"]),
                     "work_damper_J": float(energy["work_damper"]), "scale_J": float(energy["scale"]),
                     "halted": engine.halted, "forces_constant": forces == {**{k: 0.0 for k in forces}, **loads},
                     "tension_chatter_events": event_counts(engine.events).get("tension_chatter", 0)})
    res = [abs(r["residual_J"]) for r in rows]
    ratios = [res[0] / res[1], res[1] / res[2]]
    ledger_ok = all(abs(r["residual_J"] - r["independent_energy_change_J"]) < 0.01 * abs(r["residual_J"]) + 1.0e-9
                    for r in rows)
    damped = _damper_work_control(loads, duration)
    locks = {integrator: _constraint_work_control(integrator) for integrator in ("auto", "discrete")}
    ok = (all(r["halted"] is None and r["forces_constant"] for r in rows) and ledger_ok
          and all(ratio > 3.0 for ratio in ratios) and abs(rows[-1]["residual_rel"]) < 1.0e-2
          and damped["ok"] and all(r["ok"] for r in locks.values()))
    return outcome(
        ok,
        f"残差 {rows[0]['residual_J']:+.2e} → {rows[1]['residual_J']:+.2e} → {rows[2]['residual_J']:+.2e} J"
        f"（刻み半分ごとに 1/{ratios[0]:.1f}、1/{ratios[1]:.1f}。基準 1/3 以下）。最細刻みの相対残差 "
        f"{rows[-1]['residual_rel']:+.1e}。独立計算のエネルギー変化と{'一致' if ledger_ok else '不一致'}。"
        f"減衰の仕事 {damped['work_damper_J'] * 1e3:+.3f} mJ / 独立計算 {damped['independent_energy_change_J'] * 1e3:+.3f} mJ"
        f"（相対差 {damped['rel_err']:.1e}、基準 < 1e-2）。拘束の仕事 "
        + "、".join(f"{r['integrator_used']} {r['work_constraint_J'] * 1e3:+.4f} mJ" for r in locks.values())
        + f" / 独立計算 {locks['auto']['independent_energy_change_J'] * 1e3:+.4f} mJ"
        f"（相対差 最大 {max(r['rel_err'] for r in locks.values()):.1e}、基準 < 1e-2）",
        duration_s=duration, tissues=tissues, loads_N=loads, runs=rows, reduction_per_halving=ratios,
        ledger_matches_independent_energy=ledger_ok, damper_work_control=damped, constraint_work_control=locks,
    )


def _damper_work_control(loads: dict[str, float], duration: float, dt: float = 5.0e-5) -> dict[str, Any]:
    """減衰を既定値に戻した伸展機構の運動で、収支計の「減衰の仕事」を、独立に計算した全エネルギーの減少と比べる。

    筋の張力は一定なので、ポテンシャル F·L を含めた全エネルギーは、減衰（関節の粘性・索と筋の減衰）が奪った分だけ減る。
    """
    scenario = Scenario(tissues=list(PRESETS["extensor_mechanism"]), muscle_forces=loads,
                        initial_pose_deg={"mcp": 30.0, "pip": 40.0, "dip": 20.0},
                        options={"integrator": "RK4", "timestep": dt})
    engine = make_engine(scenario)
    ref = ReferenceModel(engine.built)
    forces = {name: float(engine.data.ctrl[a]) for name, a in engine.built.muscles.items()}
    e0 = ref.potential_energy(engine.data.qpos, forces) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
    done = engine.step(int(round(duration / dt)))
    e1 = ref.potential_energy(engine.data.qpos, forces) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
    energy = engine.snapshot(paths=False)["energy"]
    change, counted = float(e1 - e0), float(energy["work_damper"])
    rel = abs(counted - change) / abs(change) if change else math.inf
    return {
        "timestep": dt, "steps": done, "halted": engine.halted, "work_damper_J": counted,
        "independent_energy_change_J": change, "rel_err": rel, "residual_J": float(energy["residual"]),
        "work_actuator_J": float(energy["work_actuator"]), "work_constraint_J": float(energy["work_constraint"]),
        "forces_constant": forces == {**{k: 0.0 for k in forces}, **loads},
        "energy_created_events": event_counts(engine.events).get("energy_created", 0),
        "ok": bool(engine.halted is None and done == int(round(duration / dt)) and change < -1.0e-3 and rel < 1.0e-2
                   and forces == {**{k: 0.0 for k in forces}, **loads}),
    }


def _constraint_work_control(integrator: str, target_deg: float = -60.0, rate_deg_s: float = 120.0) -> dict[str, Any]:
    """保持角を動かして重力に逆らって指を持ち上げ、収支計の「拘束の仕事」を、独立に計算したエネルギーの増加と比べる。

    骨だけの指（減衰も筋も無い）の 3 関節を保持しているので、エネルギーを出し入れするのは拘束だけである。
    保持角が目標に着いてから 0.2 s 待って、動きが止まったところで比べる。
    """
    scenario = Scenario.from_preset("bare", locked_joints_deg=dict.fromkeys(JOINTS, 0.0),
                                    options={"integrator": integrator, "timestep": 1.0e-4})
    engine = make_engine(scenario)
    ref = ReferenceModel(engine.built)
    e0 = ref.potential_energy(engine.data.qpos, {}) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
    engine.apply({"type": "lock_joint", "joint": "mcp", "deg": target_deg, "rate_deg_s": rate_deg_s})
    steps = int(round((abs(target_deg) / rate_deg_s + 0.2) / engine.timestep))
    done = engine.step(steps)
    e1 = ref.potential_energy(engine.data.qpos, {}) + ref.kinetic_energy(engine.data.qpos, engine.data.qvel)
    energy = engine.snapshot(paths=False)["energy"]
    counts = event_counts(engine.events)
    change, counted = float(e1 - e0), float(energy["work_constraint"])
    rel = abs(counted - change) / abs(change) if change else math.inf
    reached = float(joint_deg(engine)[0])
    return {
        "integrator": integrator, "integrator_used": engine.built.integrator, "timestep": engine.timestep, "steps": done,
        "halted": engine.halted, "target_deg": target_deg, "rate_deg_s": rate_deg_s, "reached_deg": reached,
        "work_constraint_J": counted, "independent_energy_change_J": change, "rel_err": rel,
        "work_damper_J": float(energy["work_damper"]), "created_J": float(energy["created"]),
        "energy_created_events": counts.get("energy_created", 0), "lock_reached_events": counts.get("lock_reached", 0),
        "ok": bool(engine.halted is None and done == steps and abs(reached - target_deg) < 0.1
                   and counts.get("lock_reached", 0) == 1 and change > 1.0e-3 and rel < 1.0e-2
                   and counts.get("energy_created", 0) == 0),
    }


# =============================================================================== V24
STATIC_ATTACH_CASES = (
    # (張り付ける組織, 3 関節を保持する姿勢 [deg])。どれも結節点を持たず、この姿勢で伸びる索
    ("volar_plate_mcp", {"mcp": -35.0, "pip": 0.0, "dip": 0.0}),
    ("volar_plate_pip", {"mcp": 0.0, "pip": -20.0, "dip": 0.0}),
    ("volar_plate_dip", {"mcp": 0.0, "pip": 0.0, "dip": -20.0}),
    ("fdp", {"mcp": -20.0, "pip": -10.0, "dip": -10.0}),
)


def _energy_monitor_control(omega: float = 10.0) -> dict[str, Any]:
    """陽性対照: 説明のつかないエネルギーを実際に入れて、監視がその量を数え、警告を出すことを確かめる。

    骨だけの指を真下にぶら下げて静止させ、エンジンに知らせずに MCP の角速度を ``omega`` [rad/s] だけ書き足す。
    増えた運動エネルギーはどの仕事にも数えられないので、収支計の「湧いたエネルギー」（created）は、参照モデルで
    計算した運動エネルギーの増分に一致するはずである。
    """
    engine = make_engine(Scenario.from_preset("bare", initial_pose_deg={"mcp": 90.0, "pip": 0.0, "dip": 0.0}))
    ref = ReferenceModel(engine.built)
    engine.step(200)
    created_before = float(engine.snapshot(paths=False)["energy"]["created"])
    first_event = len(engine.events)
    q = engine.data.qpos.copy()
    kinetic_before = ref.kinetic_energy(q, engine.data.qvel)
    engine.data.qvel[engine.built.joint_dof["mcp"]] += omega
    injected = ref.kinetic_energy(q, engine.data.qvel) - kinetic_before
    done = engine.step(1)
    energy = engine.snapshot(paths=False)["energy"]
    warnings = [ev for ev in engine.events[first_event:] if ev["type"] == "energy_created"]
    return {"added_speed_rad_s": omega, "steps_done": done, "halted": engine.halted,
            "injected_mJ": injected * 1e3, "created_before_mJ": created_before * 1e3,
            "ledger_created_mJ": float(energy["created"]) * 1e3, "scale_mJ": float(energy["scale"]) * 1e3,
            "warnings": len(warnings), "reported_created_mJ": [float(ev["created_mJ"]) for ev in warnings]}


@check(
    "V24", "エネルギー監視の特異性（止まっている指への張り付けで誤警報を出さない）",
    "energy_created イベントは「数値誤差で力学的エネルギーが増えた」ことの警告。3 関節を保持して無重力で静止させた指"
    "（速度 0）に、その姿勢で伸びる索を 1 本張り付ける。何も動かないので数値誤差でエネルギーが湧く余地は無く、"
    "警告は 0 件であるべき。張り付けの直後は剛性 k を 0.2 s かけて立ち上げるので、索の弾性エネルギーは ½·Δk·伸び² ずつ"
    "増える。これはパラメータを変えたことによる増加で、数値誤差ではない。(1) 警告が 0 件、(2) 収支計が「湧いた"
    "エネルギー」（created）に数えた量が、この増加分を独立に積算した値の 0.1 % 未満、(3) どの例でも立ち上げで "
    "1 mJ 以上のエネルギーが実際に入っている（索が伸びていない例では何も確かめられないため）。"
    "(4) 陽性対照: 静止した骨だけの指に、エンジンに知らせずに角速度 10 rad/s を書き足すと（運動エネルギー約 2 mJ を"
    "どの仕事にも数えずに注入）、created が注入量と 0.1 % 以内で一致し、energy_created がちょうど 1 件出ること"
    "（監視が「何も数えないだけの装置」ではないことの確認）。",
)
def v24_energy_monitor_specificity(quick: bool):
    control = _energy_monitor_control()
    control_ok = (control["steps_done"] == 1 and control["halted"] is None and control["injected_mJ"] > 1.0
                  and abs(control["created_before_mJ"]) < 1.0e-3 * control["injected_mJ"]
                  and abs(control["ledger_created_mJ"] - control["injected_mJ"]) < 1.0e-3 * control["injected_mJ"]
                  and control["warnings"] == 1
                  and abs(control["reported_created_mJ"][0] - control["injected_mJ"]) < 1.0e-3 * control["injected_mJ"])
    rows = []
    for tissue, pose in STATIC_ATTACH_CASES:
        engine = make_engine(Scenario(tissues=["joint_viscosity"], initial_pose_deg=pose, locked_joints_deg=pose,
                                      options={"gravity": [0.0, 0.0, 0.0]}))
        engine.step(500)
        first_event = len(engine.events)
        engine.apply({"type": "attach", "tissue": tissue})
        m, d = engine.model, engine.data
        steps = int(round(1.25 * engine.config.ramp_time / engine.timestep))
        parametric, speed, ramp_done = 0.0, 0.0, False
        sample = {"created_mJ": 0.0, "parametric_mJ": 0.0}
        for i in range(steps):
            k0, length = m.tendon_stiffness.copy(), d.ten_length.copy()
            n_events = len(engine.events)
            if engine.step(1) < 1:
                break
            ramp_done = ramp_done or any(ev["type"] == "ramp_done" for ev in engine.events[n_events:])
            if ramp_done:
                break  # 立ち上げが終わると収支計は取り直される
            stretch = np.maximum(length - m.tendon_lengthspring[:, 1], 0.0)
            parametric += float(0.5 * ((m.tendon_stiffness - k0) * stretch * stretch).sum())
            speed = max(speed, float(np.abs(d.qvel).max()))
            if i % 20 == 19:
                created = float(engine.snapshot(paths=False)["energy"]["created"])
                if created >= sample["created_mJ"] * 1e-3:
                    sample = {"created_mJ": created * 1e3, "parametric_mJ": parametric * 1e3}
        tid = engine.built.strings[tissue].tendon_id
        stretch = float(d.ten_length[tid] - m.tendon_lengthspring[tid, 1])
        warnings = [{k: ev[k] for k in ("step", "time", "created_mJ", "relative", "integrator")}
                    for ev in engine.events[first_event:] if ev["type"] == "energy_created"]
        rows.append({
            "tissue": tissue, "locked_pose_deg": pose, "integrator": engine.built.integrator, "halted": engine.halted,
            "ramp_done": ramp_done, "max_speed_during_ramp": speed, "warnings": warnings,
            "ledger_created_mJ": sample["created_mJ"], "independent_ramp_energy_mJ": sample["parametric_mJ"],
            "final_stretch_mm": stretch * 1e3, "stiffness_N_per_m": float(m.tendon_stiffness[tid]),
            "final_elastic_energy_mJ": 0.5 * float(m.tendon_stiffness[tid]) * max(stretch, 0.0) ** 2 * 1e3,
        })
    n_warn = sum(len(r["warnings"]) for r in rows)
    static = max(r["max_speed_during_ramp"] for r in rows)
    counted = max(r["ledger_created_mJ"] / max(r["independent_ramp_energy_mJ"], 1e-12) for r in rows)
    created = max(r["ledger_created_mJ"] for r in rows)
    ramp = max(r["independent_ramp_energy_mJ"] for r in rows)
    smallest_ramp = min(r["independent_ramp_energy_mJ"] for r in rows)
    ok = (n_warn == 0 and all(r["halted"] is None and r["ramp_done"] for r in rows) and counted < 1.0e-3
          and smallest_ramp > 1.0 and control_ok)
    return outcome(
        ok,
        f"保持して止めた指（張り付け中の最大速度 {static:.1e} rad/s）に索を 1 本張り付ける {len(rows)} 例: energy_created {n_warn} 件。"
        f"剛性の立ち上げで索に入ったエネルギー ½Δk·伸び²（独立な積算）は最大 {ramp:.3f} mJ、収支計が「湧いた」と数えた量は"
        f"最大 {created:.2e} mJ（立ち上げ分に対する比は最大 {counted:.1e}）。陽性対照: 黙って注入した "
        f"{control['injected_mJ']:.3f} mJ に対して収支計は {control['ledger_created_mJ']:.3f} mJ と数え、警告 "
        f"{control['warnings']} 件（期待 1 件）",
        cases=rows, warnings=n_warn, max_speed_during_ramp=static, max_ramp_energy_mJ=ramp, max_ledger_created_mJ=created,
        max_created_over_ramp_energy=counted, min_ramp_energy_mJ=smallest_ramp, positive_control=control,
    )
