"""物理検証スイート（数値計算の正しさ: V01〜V09）。

各項目は独立な関数で、期待値は解析解か :mod:`fingersim.validation.reference` の独立計算から作る。
「エンジンがいま出している値」をそのまま期待値にはしない（同語反復になるため）。
生体力学的な挙動の検証は :mod:`fingersim.validation.checks_behavior`、頑健性・運用面は
:mod:`fingersim.validation.checks_robustness` にある。
"""

from __future__ import annotations

import copy
import json
import math
import random
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..model.build import build_model
from ..model.builder import JOINTS
from ..model.scenario import Scenario
from ..model.tissues import PRESETS
from ..sim.diagnostics import JumpDetector, cable_tensions, path_discontinuity, tendon_jacobian
from ..sim.engine import PATH_JUMP_CONFIRM, Engine, EngineConfig
from ..sim.recorder import replay, state_digest
from ..sim.session import SessionConfig, SimSession
from ._common import (
    LOADS_STRONG,
    event_counts,
    independent_equilibrium,
    joint_deg,
    make_engine,
    muscle_forces,
    random_state,
    set_state,
    settle,
)
from .reference import ReferenceModel
from .report import check, outcome

MM = 1.0e-3
TWO_PI = 2.0 * math.pi


# =============================================================================== V01
@check(
    "V01", "エネルギー保存（組織なし・RK4）",
    "組織のない 3 節の鎖は保存系なので、力学的エネルギーは厳密に一定のはず。RK4・dt=0.2 ms で 10 s の"
    "カオス的な自由振動の後、エネルギー収支の残差（相対値）が 1e-6 未満であること。エンジンの収支計とは別に、"
    "params の質量・重心・慣性から自前で計算した全エネルギーのドリフトも同じ基準で確認する。",
)
def v01_energy_conservation(quick: bool):
    duration = 10.0
    pose = {"mcp": 20.0, "pip": 30.0, "dip": 20.0}
    engine = make_engine(Scenario.from_preset("bare", initial_pose_deg=pose))
    twin = make_engine(Scenario.from_preset("bare", initial_pose_deg={**pose, "mcp": 20.0 + 1.0e-7}), monitor=False)
    ref = ReferenceModel(engine.built)

    def energy() -> tuple[float, float]:
        q, qd = engine.data.qpos, engine.data.qvel
        return ref.potential_energy(q), ref.kinetic_energy(q, qd)

    pe, ke = energy()
    e0 = pe + ke
    scale, drift = max(abs(pe), abs(ke)), 0.0
    q_lo, q_hi = engine.data.qpos.copy(), engine.data.qpos.copy()
    steps = int(round(duration / engine.timestep))
    chunk = 250
    twin_time, separation = 3.0, 0.0
    for _ in range(steps // chunk):
        engine.step(chunk)
        if twin.time < twin_time - 1.0e-9:  # 初期値のわずかな差がどれだけ広がるかは、最初の 3 s だけ見れば十分
            twin.step(chunk)
            separation = float(np.max(np.abs(np.degrees(engine.data.qpos - twin.data.qpos))))
        pe, ke = energy()
        scale = max(scale, abs(pe), abs(ke))
        drift = max(drift, abs(pe + ke - e0))
        q_lo, q_hi = np.minimum(q_lo, engine.data.qpos), np.maximum(q_hi, engine.data.qpos)
    snap = engine.snapshot(paths=False)
    residual_rel = float(snap["energy"]["residual_rel"])
    drift_rel = drift / scale
    turns = float(np.max(q_hi - q_lo) / TWO_PI)
    ok = (engine.built.integrator == "RK4" and engine.halted is None and abs(residual_rel) < 1.0e-6
          and drift_rel < 1.0e-6)
    return outcome(
        ok,
        f"収支残差 {residual_rel:+.2e}（相対）、独立計算のドリフト {drift_rel:.2e}（基準 < 1e-6）。"
        f"10 s で最大 {turns:.0f} 回転、初期値 1e-7° の差は 3 s で {separation:.0f}° に拡大（カオス的）",
        integrator=engine.built.integrator, timestep=engine.timestep, duration_s=duration, steps=engine.step_count,
        residual_rel=residual_rel, residual_J=snap["energy"]["residual"], energy_scale_J=snap["energy"]["scale"],
        independent_drift_J=drift, independent_drift_rel=drift_rel, independent_scale_J=scale,
        joint_range_deg={j: [float(np.degrees(q_lo[i])), float(np.degrees(q_hi[i]))] for i, j in enumerate(JOINTS)},
        twin_initial_offset_deg=1.0e-7, twin_separation_deg=separation, twin_time_s=twin_time, halted=engine.halted,
    )


# =============================================================================== V02
def _chord_arm(chord, theta: float) -> float:
    """弦の閉形式モーメントアーム dL/dθ。近位端 a（固定）、遠位端 b を θ 回した b' について
    L = |b' - a|,  dL/dθ = (b' - a)·perp(b') / L,  perp(x, z) = (z, -x)。"""
    (ax, az), (bx, bz) = chord.prox, chord.dist
    c, s = math.cos(theta), math.sin(theta)
    px, pz = bx * c + bz * s, -bx * s + bz * c
    dx, dz = px - ax, pz - az
    return (dx * pz - dz * px) / math.hypot(dx, dz)


#: モーメントアームの符号の約束。モデルにも参照モデルにも依らない言明として、ここに書き下す。
#: 骨の座標は +x が遠位・+z が背側、関節は +y まわりのヒンジで、正の角度が屈曲である。関節の背側を通る伸筋側の索は、
#: その関節が伸びると縮む（屈曲で伸びる）ので dL/dθ > 0。掌側を通る屈筋側の索は、屈曲で縮むので dL/dθ < 0。
#: 掌側板は過伸展を止める靱帯なので、過伸展側で dL/dθ < 0（伸展で伸びる）。
#: 各行は (索, 関節, 符号, 確かめる関節角 [°])。解剖学的に符号がはっきりしている範囲だけを挙げる。屈筋腱の弦は
#: 92〜103° で、側索は 80.5° でアームが 0 を横切る設計（docs/model.md 4.3 節）なので、その手前までとする。
#: 斜支靱帯は PIP の軸の掌側を通るが、伸展位ではアームがほぼ 0 なので、屈曲位だけを見る。
ANATOMICAL_SIGNS: list[tuple[str, str, int, tuple[float, ...]]] = [
    ("edc", "mcp", +1, (0.0, 30.0, 60.0, 90.0)),
    ("central_slip", "pip", +1, (0.0, 30.0, 60.0, 90.0)),
    ("medial_slip", "pip", +1, (0.0, 30.0, 60.0, 90.0)),
    ("terminal_tendon", "dip", +1, (0.0, 30.0, 60.0, 80.0)),
    ("lateral_band", "pip", +1, (-20.0, 0.0, 30.0)),
    ("fdp", "mcp", -1, (0.0, 30.0, 60.0, 80.0)),
    ("fdp", "pip", -1, (0.0, 30.0, 60.0, 80.0)),
    ("fdp", "dip", -1, (0.0, 30.0, 60.0, 80.0)),
    ("fds", "mcp", -1, (0.0, 30.0, 60.0, 80.0)),
    ("fds", "pip", -1, (0.0, 30.0, 60.0, 80.0)),
    ("intrinsic", "mcp", -1, (0.0, 30.0, 60.0, 80.0)),
    ("orl", "pip", -1, (30.0, 60.0, 90.0)),
    ("volar_plate_mcp", "mcp", -1, (-30.0, -15.0, 0.0)),
    ("volar_plate_pip", "pip", -1, (-30.0, -15.0, 0.0)),
    ("volar_plate_dip", "dip", -1, (-30.0, -15.0, 0.0)),
]


@check(
    "V02", "モーメントアーム（設計値・閉形式・数値微分・MuJoCo ヤコビアンの一致）",
    "全ての索 × 全ての座標について、(1) 腱長の中心差分 dL/dq、(2) MuJoCo の腱ヤコビアン、(3) 経由点座標から"
    "自前で導いた閉形式、の 3 つが 1e-6 m 以内で一致すること。さらに設計値との一致: ドラムを巻いている区間は"
    "±ドラム半径、弦区間は params の座標から計算した閉形式。"
    "過伸展・90° 超の屈曲・何周も回した姿勢を含む。基準 1e-6 m は腱長 0.1 m に対して 1e-5（倍精度の"
    "中心差分の誤差 ~1e-10 m より十分大きく、モデル化の誤り ~mm より十分小さい）。"
    "符号は、モデルが自分で持っているラベル（ドラムの背側・掌側の区別、参照モデルの巻き付きの状態）からではなく、"
    "独立に書き下した約束から確かめる: 正の角度が屈曲で、関節の背側を通る伸筋側の索（EDC の MCP、中央索・内側索の "
    "PIP、終止腱の DIP、伸展位の側索の PIP）は屈曲で伸びる（dL/dθ > 0）、掌側を通る屈筋側の索（FDP・FDS・内在筋・"
    "屈曲位の斜支靱帯）は屈曲で縮む（dL/dθ < 0）、掌側板は過伸展側で dL/dθ < 0。解剖学的に符号がはっきりしている"
    "角度だけを挙げた 15 組 × 3〜4 姿勢で、MuJoCo のヤコビアンの符号がこの約束どおりで、大きさが 0.5 mm を超えること。",
)
def v02_moment_arms(quick: bool):
    built = build_model(Scenario.from_preset("full"))
    m = built.model
    d = mujoco.MjData(m)
    ref = ReferenceModel(built)
    p = built.params
    rng = np.random.default_rng(2)

    def pose(mcp, pip, dip, nodes=0.0):
        q = np.zeros(ref.nv)
        for j, deg in zip(JOINTS, (mcp, pip, dip), strict=True):
            q[ref.index[j]] = math.radians(deg)
        for n in ref.nodes:
            q[ref.node_slide[n]] = nodes
        return q

    poses = {
        "基準 (0,0,0)": pose(0, 0, 0),
        "機能肢位 (30,45,20)": pose(30, 45, 20, 1.0e-3),
        "過伸展 (-25,-20,-15)": pose(-25, -20, -15, -1.0e-3),
        "深屈曲 (95,110,80)": pose(95, 110, 80, 2.0e-3),
        "ドラム繰り出し域 (-60,-50,-45)": pose(-60, -50, -45),
        "掌側ドラム繰り出し域 (60,75,70)": pose(60, 75, 70),
        "多回転 (400,-380,765)": pose(400, -380, 765, 1.0e-3),
    }
    for k in range(12 if quick else 40):
        poses[f"乱数 {k}"] = random_state(ref, rng, joint_range_deg=180.0, turns=2 if k % 3 == 0 else 0,
                                        velocity=False)[0]

    h = 1.0e-6
    err_fd = err_ref = err_len = err_drum = err_chord = 0.0
    n_drum = n_chord = 0
    worst: dict[str, Any] = {}
    chord_design = {
        ("fdp", "mcp"): p.fdp_mcp, ("fdp", "pip"): p.fdp_pip, ("fdp", "dip"): p.fdp_dip,
        ("fds", "mcp"): p.fds_mcp, ("fds", "pip"): p.fds_pip,
        ("intrinsic", "mcp"): p.intrinsic_mcp, ("lateral_band", "pip"): p.lateral_band_pip,
    }
    drum_rows = []
    for label, q in poses.items():
        set_state(m, d, q)
        length, jac = d.ten_length.copy(), tendon_jacobian(m, d)
        fd = np.zeros_like(jac)
        for i in range(ref.nv):
            qp, qm = q.copy(), q.copy()
            qp[i] += h
            qm[i] -= h
            set_state(m, d, qp)
            lp = d.ten_length.copy()
            set_state(m, d, qm)
            fd[:, i] = (lp - d.ten_length) / (2.0 * h)
        jac_ref, len_ref = ref.jacobian(q), ref.lengths(q)
        for name, value in (("fd", np.abs(fd - jac).max()), ("ref", np.abs(jac_ref - jac).max()),
                            ("len", np.abs(len_ref - length).max())):
            if value > worst.get(name, (0.0, ""))[0]:
                worst[name] = (float(value), label)
        err_fd, err_ref = max(err_fd, np.abs(fd - jac).max()), max(err_ref, np.abs(jac_ref - jac).max())
        err_len = max(err_len, np.abs(len_ref - length).max())
        # --- 設計値: ドラム ---------------------------------------------------------------
        for name in ref.string_names:
            s = built.strings[name]
            for drum_name, state in ref.spool_states(name, q).items():
                drum = built.drums[drum_name]
                jg = p.joint(drum.joint)
                design_r = jg.r_ext if drum.side == "dorsal" else jg.r_vol
                if state.regime == "paid_out":
                    continue
                sign = 1.0 if state.regime == "wound" else -1.0
                got = float(jac[s.tendon_id, ref.index[drum.joint]])
                err_drum = max(err_drum, abs(got - sign * design_r))
                n_drum += 1
                if label.startswith("基準"):
                    drum_rows.append({"string": name, "joint": drum.joint, "side": drum.side,
                                      "design_mm": sign * design_r / MM, "mujoco_mm": got / MM})
        # --- 設計値: 弦 -----------------------------------------------------------------
        for (name, joint), chord in chord_design.items():
            got = float(jac[built.strings[name].tendon_id, ref.index[joint]])
            err_chord = max(err_chord, abs(got - _chord_arm(chord, float(q[ref.index[joint]]))))
            n_chord += 1

    # モデル自身のラベルとの整合（基準姿勢で 背側ドラム > 0、掌側ドラム < 0）。ラベルごと間違っていれば通ってしまうので、
    # 符号の判定そのものは、下の独立な約束（ANATOMICAL_SIGNS）で行う
    labels_ok = all((row["mujoco_mm"] > 0) == (row["side"] == "dorsal") for row in drum_rows)
    sign_rows = []
    for name, joint, expected, angles_deg in ANATOMICAL_SIGNS:
        arms = []
        for deg in angles_deg:
            set_state(m, d, pose(*(deg if j == joint else 0.0 for j in JOINTS)))
            arms.append(float(tendon_jacobian(m, d)[built.strings[name].tendon_id, ref.index[joint]]) / MM)
        sign_rows.append({"string": name, "joint": joint, "expected_sign": expected, "angles_deg": list(angles_deg),
                          "moment_arm_mm": arms, "ok": all(expected * a > 0.5 for a in arms)})
    wrong_signs = [f"{r['string']}@{r['joint']}" for r in sign_rows if not r["ok"]]
    signs_ok = labels_ok and not wrong_signs
    # 自然長（基準姿勢の経路長 + slack）の独立計算
    rest_err = max(abs(ref.rest_length(n) - built.strings[n].rest_length) for n in ref.string_names)
    rest_model_err = max(abs(float(m.tendon_lengthspring[built.strings[n].tendon_id, 1]) - built.strings[n].rest_length)
                         for n in ref.string_names)
    # 側索の PIP モーメントアーム: 0° で 5 mm、0 になる角度（params の出典メモでは 80.5°）
    lb, pip = built.strings["lateral_band"].tendon_id, ref.index["pip"]

    def lb_arm(deg: float) -> float:
        set_state(m, d, pose(0, deg, 0))
        return float(tendon_jacobian(m, d)[lb, pip])

    lo, hi = 60.0, 100.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lb_arm(mid) > 0 else (lo, mid)
    (ax, az), (bx, bz) = p.lateral_band_pip.prox, p.lateral_band_pip.dist
    zero_closed = math.degrees(math.atan2(ax, az) + math.pi - math.atan2(bx, bz))

    tol = 1.0e-6
    ok = (max(err_fd, err_ref, err_len, err_drum, err_chord, rest_err, rest_model_err) < tol and signs_ok
          and abs(0.5 * (lo + hi) - zero_closed) < 1.0e-6)
    return outcome(
        ok,
        f"{len(poses)} 姿勢 × {m.ntendon} 索 × {ref.nv} 座標: 数値微分との差 {err_fd:.1e} m、閉形式との差 {err_ref:.1e} m、"
        f"ドラム半径との差 {err_drum:.1e} m（{n_drum} 例）、弦の設計式との差 {err_chord:.1e} m（{n_chord} 例）（基準 < 1e-6 m）。"
        f"符号の約束（伸筋側は屈曲で伸び、屈筋側は縮む）: {len(sign_rows)} 組のうち違反 {len(wrong_signs)} 組"
        + (f"（{'、'.join(wrong_signs)}）" if wrong_signs else ""),
        poses=len(poses), strings=m.ntendon, coordinates=ref.names,
        max_err_central_difference_m=float(err_fd), max_err_closed_form_m=float(err_ref),
        max_err_length_m=float(err_len), max_err_drum_design_m=float(err_drum), drum_cases=n_drum,
        max_err_chord_design_m=float(err_chord), chord_cases=n_chord,
        max_err_rest_length_m=float(rest_err), max_err_rest_length_in_model_m=float(rest_model_err),
        worst_pose={k: v[1] for k, v in worst.items()}, sign_convention_ok=signs_ok,
        drum_side_labels_ok=labels_ok, anatomical_signs=sign_rows, anatomical_sign_violations=wrong_signs,
        drum_moment_arms_at_reference=drum_rows,
        lateral_band_pip_arm_mm={"0deg": lb_arm(0.0) / MM, "45deg": lb_arm(45.0) / MM, "90deg": lb_arm(90.0) / MM},
        lateral_band_zero_arm_deg={"mujoco": 0.5 * (lo + hi), "closed_form": zero_closed},
    )


# =============================================================================== V03
@check(
    "V03", "ケーブル張力則と受動力（-Jᵀ T の一致）",
    "乱数の姿勢・速度（張った索とたるんだ索が混在）で、cable_tensions() の張力 T から作った一般化力 "
    "-Jᵀ T + 関節ばね -k(q-q₀) + 関節粘性 -c q̇ が、MuJoCo の受動力 qfrc_spring + qfrc_damper"
    "（= qfrc_passive。MuJoCo 4.2 ではばね分と減衰分が別の欄に出る）に相対誤差 1e-9 未満で一致すること。"
    "同じ比較を、参照モデル（自前のヤコビアンと自前の張力則）でも行う。1e-9 は倍精度の積和の丸め"
    "（~1e-13）より十分大きく、式の違い（減衰項の扱いなど、% オーダ）を確実に検出できる値。",
)
def v03_cable_tension_law(quick: bool):
    built = build_model(Scenario.from_preset("full"))
    m = built.model
    d = mujoco.MjData(m)
    ref = ReferenceModel(built)
    rng = np.random.default_rng(3)
    n_states = 150 if quick else 600
    jidx = np.array([ref.index[j] for j in JOINTS])
    cables = [s for s in built.strings.values() if s.stiffness > 0.0]
    taut_count = {s.name: 0 for s in cables}
    err = {"engine_passive": 0.0, "reference_passive": 0.0, "spring_part": 0.0, "damper_part": 0.0,
           "actuator": 0.0, "passive_sum": 0.0, "tension": 0.0}
    max_force = 0.0
    for k in range(n_states):
        span = (25.0, 70.0, 130.0)[k % 3]
        q, qd = random_state(ref, rng, joint_range_deg=span)
        ctrl = {name: float(rng.uniform(0.0, built.strings[name].fmax)) for name in built.muscles}
        for name, act in built.muscles.items():
            d.ctrl[act] = ctrl[name]
        set_state(m, d, q, qd)
        jac = tendon_jacobian(m, d)
        tension = cable_tensions(m, d)
        joint_spring = np.zeros(m.nv)
        joint_damper = np.zeros(m.nv)
        joint_spring[jidx] = -ref.joint_k[jidx] * (q[jidx] - ref.joint_ref[jidx])
        joint_damper[jidx] = -ref.joint_c[jidx] * qd[jidx]
        passive = d.qfrc_spring + d.qfrc_damper
        scale = max(float(np.linalg.norm(passive)), 1.0e-12)
        max_force = max(max_force, scale)
        implied = -(jac.T @ tension) + joint_spring + joint_damper
        err["engine_passive"] = max(err["engine_passive"], float(np.linalg.norm(implied - passive)) / scale)
        err["passive_sum"] = max(err["passive_sum"], float(np.linalg.norm(d.qfrc_passive - passive)) / scale)
        f_ref = ref.generalized_force(q, qd, ctrl)
        implied_ref = f_ref["cable"] + f_ref["joint_spring"] + f_ref["joint_damper"]
        err["reference_passive"] = max(err["reference_passive"], float(np.linalg.norm(implied_ref - passive)) / scale)
        # ばね分 S と減衰分 T - S の内訳（文書: qfrc_spring = -S, qfrc_damper = -(T - S)）
        hi = m.tendon_lengthspring[:, 1]
        stretch = d.ten_length - hi
        spring = np.where(stretch > 0.0, m.tendon_stiffness * stretch, 0.0)
        s_scale = max(float(np.linalg.norm(d.qfrc_spring)), 1.0e-12)
        err["spring_part"] = max(err["spring_part"],
                                 float(np.linalg.norm(-(jac.T @ spring) + joint_spring - d.qfrc_spring)) / s_scale)
        d_scale = max(float(np.linalg.norm(d.qfrc_damper)), 1.0e-12)
        err["damper_part"] = max(err["damper_part"], float(
            np.linalg.norm(-(jac.T @ (tension - spring)) + joint_damper - d.qfrc_damper)) / d_scale)
        act = np.zeros(m.ntendon)
        for name, a in built.muscles.items():
            act[built.strings[name].tendon_id] = d.ctrl[a]
        a_scale = max(float(np.linalg.norm(d.qfrc_actuator)), 1.0e-12)
        err["actuator"] = max(err["actuator"], float(np.linalg.norm(-(jac.T @ act) - d.qfrc_actuator)) / a_scale)
        t_ref = ref.tensions(q, qd, None, passive_only=True)
        err["tension"] = max(err["tension"], float(np.max(np.abs(t_ref - tension)) / max(float(tension.max()), 1.0e-12)))
        for s in cables:
            taut_count[s.name] += int(tension[s.tendon_id] > 0.0)
    never_taut = [n for n, c in taut_count.items() if c == 0]
    never_slack = [n for n, c in taut_count.items() if c == n_states]
    worst = max(err.values())
    ok = worst < 1.0e-9 and not never_taut and not never_slack
    return outcome(
        ok,
        f"{n_states} 状態: cable_tensions 由来の一般化力の相対誤差 {err['engine_passive']:.1e}、参照モデル由来 "
        f"{err['reference_passive']:.1e}、ばね分 {err['spring_part']:.1e}、減衰分 {err['damper_part']:.1e}（基準 < 1e-9）。"
        f"全 {len(cables)} 本が張り・たるみの両方を経験",
        states=n_states, max_relative_error=err, max_passive_force_norm=max_force,
        taut_fraction={n: c / n_states for n, c in taut_count.items()}, never_taut=never_taut, never_slack=never_slack,
        mujoco_fields="qfrc_spring + qfrc_damper (= qfrc_passive; gravcomp/fluid は 0)",
    )


# =============================================================================== V04
JUMP_CONTROL_XML = """
<mujoco model="jump_positive_control">
  <option timestep="2e-4" gravity="0 0 0" integrator="RK4"/>
  <worldbody>
    <site name="origin" pos="-0.03 0 0.012"/>
    <body name="link">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <inertial pos="0.02 0 0" mass="0.02" diaginertia="1e-6 1e-5 1e-5"/>
      <geom name="wrap" type="cylinder" size="0.008 0.004" zaxis="0 1 0" contype="0" conaffinity="0" density="0"/>
      <site name="side" pos="0 0 0.012"/>
      <site name="insertion" pos="0.03 0 0.006"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="classic_wrap">
      <site site="origin"/>
      <geom geom="wrap" sidesite="side"/>
      <site site="insertion"/>
    </spatial>
  </tendon>
</mujoco>
"""


def _sweep_unexplained(m: mujoco.MjModel, d: mujoco.MjData, base: np.ndarray, col: int, angles: np.ndarray):
    """座標 ``col`` を ``angles`` で準静的に動かし、腱長の増分と J·dq（台形則）の差を返す。"""
    nt = m.ntendon
    addr = np.full(nt, -1)
    for i in range(nt):
        a, n = int(m.ten_J_rowadr[i]), int(m.ten_J_rownnz[i])
        hit = np.flatnonzero(m.ten_J_colind[a: a + n] == col)
        if hit.size:
            addr[i] = a + int(hit[0])
    has = addr >= 0
    lengths = np.empty((len(angles), nt))
    arms = np.zeros((len(angles), nt))
    q = base.copy()
    for k, a in enumerate(angles):
        q[col] = a
        d.qpos[:] = q
        mujoco.mj_fwdPosition(m, d)
        lengths[k] = d.ten_length
        arms[k, has] = d.ten_J[addr[has]]
    dq = np.diff(angles)[:, None]
    unexplained = np.diff(lengths, axis=0) - 0.5 * (arms[1:] + arms[:-1]) * dq
    return unexplained, lengths, arms


def _confirm_discontinuity(m: mujoco.MjModel, q0: np.ndarray, q1: np.ndarray, tendon: int, n: int = 400) -> float:
    """q0 -> q1 を直線で n 分割し、分割ごとの腱長の増分のうち最大のものを返す [m]。

    経路が連続なら分割を細かくすれば増分は 0 に近づく。本当の不連続なら 1 区間に飛びが残る。
    """
    d = mujoco.MjData(m)
    prev, worst = None, 0.0
    for k in range(n + 1):
        d.qpos[:] = q0 + (q1 - q0) * (k / n)
        mujoco.mj_fwdPosition(m, d)
        cur = float(d.ten_length[tendon])
        if prev is not None:
            worst = max(worst, abs(cur - prev))
        prev = cur
    return worst


def _bisect_jump(m: mujoco.MjModel, q0: np.ndarray, q1: np.ndarray, tendon: int) -> tuple[float, np.ndarray, float]:
    """q0 -> q1 の線分の上で腱長が不連続になる点を二分法で挟む。

    返すのは (両側の腱長の差 [m]、その点の姿勢、q1 での腱長 [m])。エンジンの計器（JumpDetector /
    path_discontinuity）は使わず、モデルの写しに姿勢を入れて mj_forward を呼ぶだけである。連続な部分の変化は
    区間の幅とともに 0 に近づくので、幅 2^-50 の区間に残る差が、不連続そのものの大きさになる。
    """
    twin = copy.copy(m)
    d = mujoco.MjData(twin)

    def length(t: float) -> float:
        d.qpos[:] = q0 + t * (q1 - q0)
        mujoco.mj_forward(twin, d)
        return float(d.ten_length[tendon])

    lo, hi = 0.0, 1.0
    l_lo, l_hi = length(lo), length(hi)
    l_end = l_hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        l_mid = length(mid)
        if abs(l_mid - l_lo) > abs(l_hi - l_mid):  # 跳びは、長さが大きく変わった側の半分にある
            hi, l_hi = mid, l_mid
        else:
            lo, l_lo = mid, l_mid
    return l_hi - l_lo, q0 + lo * (q1 - q0), l_end


def _real_jump_in_engine(steps: int = 600, crossing: float = 2.0e-3) -> dict[str, Any]:
    """動いているエンジンの中で本物の経路の不連続を起こし、エンジンの報告と、独立に測った跳びを並べて返す。

    終止腱だけを張って 3 関節を 0° に保持し、重力を遠位向き（+x）にして結節点 T をレールに沿って滑らせる。
    組み立てが済んだ後で、コンパイル済みモデルの DIP 背側ドラムの半径だけを、T が基準位置から ``crossing`` だけ
    滑った点が円筒の面に乗る大きさに書き換える。MuJoCo は経由点が巻き付けの円筒の内側にあると巻き付けをやめて
    直線で結ぶので、T が面を横切る瞬間に、終止腱の長さが姿勢の関数として不連続になる。半径の書き換えそのものは
    同じ姿勢での長さを変えるだけで跳びではないので、書き換えた後で監視の基準を取り直させる（姿勢も速度も変えない
    set_pose）。終止腱には 25 mm のたるみを与えてあり、張力は終始 0 なので、跳びは力を生まない。
    """
    scenario = Scenario(tissues=["terminal_tendon"], tissue_settings={"terminal_tendon": {"slack_mm": 25.0}},
                        locked_joints_deg=dict.fromkeys(JOINTS, 0.0), options={"gravity": [9.81, 0.0, 0.0]})
    engine = Engine(scenario, EngineConfig(relax_nodes=False))  # T を基準位置から滑り出させる（初期の釣り合わせをしない）
    built, m = engine.built, engine.model
    node, drum = built.nodes["T"], built.drums["dip_ext"]
    tid, slide = built.strings["terminal_tendon"].tendon_id, built.node_qpos["T"]
    # ドラムの軸（DIP の軸）は中節骨の座標で x = 中節骨の長さ、z = 0。レール上の点 (x0 + crossing, z) までの距離を半径にする
    radius = math.hypot(built.params.mp.length - (node.x0 + crossing), node.z)
    m.geom_size[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, drum.geom), 0] = radius
    engine.apply({"type": "set_pose", "pose_deg": {}, "zero_velocity": False})
    n_events = len(engine.events)
    crossed_at, reported = [], []
    deepest = max_tension = 0.0
    for _ in range(steps):
        before, seen = engine.data.qpos.copy(), len(engine.events)
        if engine.step(1) < 1:
            break
        after = engine.data.qpos.copy()
        if (before[slide] >= crossing) != (after[slide] >= crossing):  # 幾何から言える「円筒の面を横切ったステップ」
            crossed_at.append(engine.step_count)
        deepest = max(deepest, float(after[slide]))
        max_tension = max(max_tension, float(engine.tensions()["terminal_tendon"]))
        for ev in engine.events[seen:]:
            if ev["type"] != "path_jump":
                continue
            jump, at, length = _bisect_jump(m, before, after, built.strings[ev["tendon"]].tendon_id)
            reported.append({"step": ev["step"], "tendon": ev["tendon"], "reported_size_mm": ev["size_mm"],
                             "true_jump_mm": jump / MM, "size_error_um": (ev["size_mm"] * MM - jump) * 1e6,
                             "reported_length_mm": ev["length_mm"], "true_length_mm": length / MM,
                             "slide_at_jump_mm": float(at[slide]) / MM})
    counted = int(engine.snapshot(paths=False)["diag"]["path_jumps"])
    ok = (
        # 前提: T は円筒の面を 1 回だけ横切ってレールの端まで滑り、終止腱はたるんだままで、計算は最後まで進んだ
        len(crossed_at) == 1 and deepest > node.hi - node.x0 and max_tension == 0.0
        and engine.step_count == steps and engine.halted is None
        # 判定: 横切ったその 1 ステップで・終止腱について・1 件だけ報告し、大きさ・位置・長さが独立な測定と合い、件数に数える
        and len(reported) == 1 and reported[0]["tendon"] == "terminal_tendon" and reported[0]["step"] == crossed_at[0]
        and reported[0]["true_jump_mm"] < -1.0 and abs(reported[0]["size_error_um"]) < 1.0
        and abs(reported[0]["slide_at_jump_mm"] - crossing / MM) < 1.0e-6
        and abs(reported[0]["reported_length_mm"] - reported[0]["true_length_mm"]) < 1.0e-9
        and counted == 1
    )
    return {
        "string": "terminal_tendon", "tendon_id": tid, "drum": drum.name,
        "drum_radius_mm": {"design": drum.radius / MM, "edited": radius / MM},
        "crossing_slide_mm": crossing / MM, "steps": engine.step_count, "crossing_steps": crossed_at,
        "deepest_slide_mm": deepest / MM, "rail_end_slide_mm": (node.hi - node.x0) / MM, "max_tension_N": max_tension,
        "path_jump_events": reported, "events": event_counts(engine.events[n_events:]),
        "path_jumps_in_snapshot": counted, "halted": engine.halted, "ok": bool(ok),
    }


@check(
    "V04", "無限回転での経路の連続性（+ 不連続検出器の陽性対照）",
    "(a) 全組織を張った状態で各関節を ±720° まで 0.25° 刻みで準静的に回し、腱長の増分が J·dq（台形則）と "
    "1 µm 以内で一致すること（経路の飛びは最小でも mm オーダなので 1 µm で確実に見分けられる。滑らかな経路の"
    "台形則の誤差は 0.25° 刻みで 0.03 µm 以下）。(b) 弦だけの索は 2π 周期（差 < 1e-12 m）。"
    "(c) 全組織モデルを ±20000°/s ではじき続ける動的実行で path_jump イベントが 0 件、かつ腱長が閉形式の"
    "連続関数と一致し続けること。弦と EDC だけのモデルでは実際に 2 回転以上させて同じことを確認する。"
    "(d) 陽性対照: サイドサイト付きの通常の巻き付け（MuJoCo では 1 回転ごとに腱長が跳ぶ）を無制限ヒンジで"
    "回すと、同じ判定が飛びを検出し、JumpDetector（一次判定）も発火すること。さらに、エンジンが候補の確認に使う "
    "path_discontinuity（確認役）が、発火した 2 ステップの飛びをどちらも実際の大きさ（± 5 %）で返し、"
    "エンジンの報告しきい値を超えること、発火しなかったステップでは 1 µm 未満を返すこと（検出器が"
    "「何も検出しない」だけの装置ではないことの確認）。(e) 動いているエンジンの中での陽性対照: 終止腱だけを張って "
    "3 関節を保持し、組み立てた後のモデルの DIP 背側ドラムの半径だけを大きくして、結節点 T のレールの途中が"
    "巻き付けの円筒の内側に入るようにする（MuJoCo は経由点が円筒の内側にあると巻き付けをやめるので、T が円筒の面を"
    "横切る瞬間に、腱長が姿勢の関数として跳ぶ）。重力で T を滑り込ませたとき、エンジンが path_jump を、面を横切った"
    "その 1 ステップで・終止腱について・1 件だけ出し、その大きさが独立に測った跳び（その 1 ステップの前後の姿勢の"
    "間を二分法で挟み、モデルの写しで測った両側の腱長の差。約 −21 mm）と 1 µm 以内で一致し、跳ぶ位置が幾何から"
    "決まる位置（T の軸からの距離 = 半径）と 1e-9 m 以内で一致し、diag.path_jumps が 1 件と数え、計算が止まらない"
    "こと。1 µm は、その 1 ステップでの連続な変化（約 6 µm。一次判定の候補の大きさにはこれが混ざる）より小さく、"
    "確認役が 64 分割で取り除いた残り（約 0.1 µm）より大きい値である。",
)
def v04_path_continuity(quick: bool):
    built = build_model(Scenario.from_preset("full"))
    m = built.model
    d = mujoco.MjData(m)
    ref = ReferenceModel(built)
    tol = 1.0e-6
    angles = np.radians(np.arange(-720.0, 720.0 + 1e-9, 0.25))

    # --- (a) 準静的掃引 ------------------------------------------------------------------
    bases = {"他関節 0°": np.zeros(ref.nv)}
    other = np.zeros(ref.nv)
    for j, deg in zip(JOINTS, (25.0, 40.0, 30.0), strict=True):
        other[ref.index[j]] = math.radians(deg)
    for n in ref.nodes:
        other[ref.node_slide[n]] = 1.5e-3
    bases["他関節 (25,40,30)°・ノード +1.5 mm"] = other
    if quick:
        del bases["他関節 0°"]
    sweep_max, arm_step_max, ref_len_err = 0.0, 0.0, 0.0
    sweep_worst = ""
    for label, base in bases.items():
        for joint in JOINTS:
            col = ref.index[joint]
            un, lengths, arms = _sweep_unexplained(m, d, base, col, angles)
            worst = float(np.abs(un).max())
            if worst > sweep_max:
                k, t = np.unravel_index(int(np.abs(un).argmax()), un.shape)
                sweep_max = worst
                sweep_worst = f"{joint} {math.degrees(angles[k]):.2f}° {ref.string_names[t]}（{label}）"
            arm_step_max = max(arm_step_max, float(np.abs(np.diff(arms, axis=0)).max()))
            for k in range(0, len(angles), 97 if quick else 31):  # 閉形式の連続関数との一致（抜き取り）
                q = base.copy()
                q[col] = angles[k]
                ref_len_err = max(ref_len_err, float(np.abs(ref.lengths(q) - lengths[k]).max()))

    # --- (b) 周期性 ----------------------------------------------------------------------
    rng = np.random.default_rng(4)
    chord_names = [n for n in ref.string_names if ref.is_chord_only(n)]
    chord_ids = [built.strings[n].tendon_id for n in chord_names]
    spool_ids = [built.strings[n].tendon_id for n in ref.string_names if not ref.is_chord_only(n)]
    period_err, spool_turn = 0.0, 0.0
    for _ in range(40):
        q, _ = random_state(ref, rng, joint_range_deg=180.0, velocity=False)
        set_state(m, d, q)
        l0 = d.ten_length.copy()
        for joint in JOINTS:
            q2 = q.copy()
            q2[ref.index[joint]] += TWO_PI * int(rng.choice([-2, -1, 1, 2]))
            set_state(m, d, q2)
            period_err = max(period_err, float(np.abs(d.ten_length[chord_ids] - l0[chord_ids]).max()))
            spool_turn = max(spool_turn, float(np.abs(d.ten_length[spool_ids] - l0[spool_ids]).max()))

    # --- (c) 動的実行 --------------------------------------------------------------------
    def dynamic(scenario: Scenario, kicks: dict[int, list[tuple[str, float]]], steps: int, every: int):
        engine = make_engine(scenario)
        rm = ReferenceModel(engine.built)
        worst, lo, hi = 0.0, engine.data.qpos.copy(), engine.data.qpos.copy()
        false_alarms, real_jumps = 0, 0
        for k in range(0, steps, every):
            for joint, rate in kicks.get(k, []):
                engine.apply({"type": "kick", "joint": joint, "deg_s": rate})
            q_before, n_events = engine.data.qpos.copy(), len(engine.events)
            if engine.step(every) < every:
                break
            if k % 25 == 0:  # 閉形式の連続関数との照合は 25 ステップごと（純 Python なので間引く）
                worst = max(worst, float(np.abs(engine.data.ten_length - rm.lengths(engine.data.qpos)).max()))
            lo, hi = np.minimum(lo, engine.data.qpos), np.maximum(hi, engine.data.qpos)
            for ev in engine.events[n_events:]:
                if ev["type"] == "path_jump" and every == 1:  # 発火した 1 ステップを細分して本当に跳んだか確かめる
                    tid = engine.built.strings[ev["tendon"]].tendon_id
                    if _confirm_discontinuity(engine.model, q_before, engine.data.qpos.copy(), tid) > 1.0e-5:
                        real_jumps += 1
                    else:
                        false_alarms += 1
        counts = event_counts(engine.events)
        span = (hi - lo)[[rm.index[j] for j in JOINTS]]
        return {"path_jump_events": counts.get("path_jump", 0), "halted": engine.halted, "steps": engine.step_count,
                "max_length_vs_closed_form_m": worst, "max_joint_travel_turns": float(span.max() / TWO_PI),
                "integrator": engine.built.integrator, "events": counts, "confirmed_real_jumps": real_jumps,
                "detector_false_alarms": false_alarms}

    scale = 0.5 if quick else 1.0
    full_kicks = {
        int(k * scale): v for k, v in {
            500: [("mcp", 20000.0)], 1500: [("pip", -20000.0)], 2500: [("dip", 20000.0)], 4000: [("mcp", -20000.0)],
            5000: [("pip", 20000.0)], 6000: [("dip", -20000.0)],
            7500: [("mcp", 15000.0), ("pip", 15000.0), ("dip", 15000.0)],
        }.items()
    }
    dyn_full = dynamic(Scenario.from_preset("full", muscle_forces=LOADS_STRONG), full_kicks, int(10000 * scale), 25)
    spin_kicks = {100: [("mcp", 20000.0), ("pip", -20000.0), ("dip", 20000.0)], 4000: [("mcp", -20000.0)]}
    dyn_spin = dynamic(Scenario(tissues=["edc", "fdp", "fds"], muscle_forces={"fdp": 1.0, "fds": 1.0}),
                       spin_kicks, 5000 if quick else 12000, 1)

    # --- (d) 陽性対照 --------------------------------------------------------------------
    cm = mujoco.MjModel.from_xml_string(JUMP_CONTROL_XML)
    cd = mujoco.MjData(cm)
    un, _, _ = _sweep_unexplained(cm, cd, np.zeros(1), 0, angles)
    control_hits = np.flatnonzero(np.abs(un[:, 0]) > tol)
    control_size = float(np.abs(un[:, 0]).max())
    cd = mujoco.MjData(cm)
    cd.qvel[0] = math.radians(720.0)
    mujoco.mj_forward(cm, cd)
    detector = JumpDetector()
    detector.reset(cm, cd)
    scratch = mujoco.MjData(cm)
    fired, confirmed, quiet = [], [], 0.0
    q_seen = cd.qpos.copy()
    for step in range(1, 5001):  # 1 s = 2 回転
        mujoco.mj_step(cm, cd)
        mujoco.mj_forward(cm, cd)
        candidates = detector.update(cm, cd, step)
        if candidates or step % 10 == 0:
            # エンジンと同じ手順: 前の姿勢から今の姿勢までを細分して、飛びの大きさを確かめる（確認役）。
            # 発火しなかったステップは 10 回に 1 回だけ調べる（連続な区間で 0 に近い値を返すことの確認）。
            size = float(path_discontinuity(cm, scratch, q_seen, cd.qpos, [0])[0])
            if candidates:
                confirmed.append(size)
            else:
                quiet = max(quiet, abs(size))
        fired += candidates
        q_seen = cd.qpos.copy()
    detector_ok = (len(fired) == 2 and all(abs(abs(ev.size) - control_size) < 0.05 * control_size for ev in fired))
    confirm_ok = (len(confirmed) == 2 and quiet < 1.0e-6
                  and all(abs(s) > PATH_JUMP_CONFIRM and abs(abs(s) - control_size) < 0.05 * control_size
                          for s in confirmed))
    control_ok = len(control_hits) == 4 and control_size > 1.0e-3 and detector_ok and confirm_ok

    # --- (e) 動いているエンジンの中での陽性対照 --------------------------------------------
    live = _real_jump_in_engine()
    jumps = live["path_jump_events"]
    live_text = "path_jump なし"
    if jumps:
        live_text = (f"path_jump {len(jumps)} 件・報告 {jumps[0]['reported_size_mm']:.4f} mm / 独立に測った跳び "
                     f"{jumps[0]['true_jump_mm']:.4f} mm（差 {abs(jumps[0]['size_error_um']):.2f} µm、基準 < 1 µm）・"
                     f"件数 {live['path_jumps_in_snapshot']}・{'停止なし' if live['halted'] is None else '停止'}")

    ok = (sweep_max < tol and ref_len_err < 1.0e-9 and period_err < 1.0e-12
          and dyn_full["path_jump_events"] == 0 and dyn_full["halted"] is None
          and dyn_full["max_length_vs_closed_form_m"] < 1.0e-9
          and dyn_spin["confirmed_real_jumps"] == 0 and dyn_spin["halted"] is None
          and dyn_spin["max_length_vs_closed_form_m"] < 1.0e-9 and dyn_spin["max_joint_travel_turns"] >= 2.0
          and control_ok and live["ok"])
    return outcome(
        ok,
        f"±720° 掃引: 説明のつかない腱長変化の最大 {sweep_max:.1e} m（基準 < 1e-6）、弦の周期誤差 {period_err:.1e} m。"
        f"動的: 全組織 path_jump {dyn_full['path_jump_events']} 件、{dyn_spin['max_joint_travel_turns']:.1f} 回転させた"
        f"モデルで実不連続 {dyn_spin['confirmed_real_jumps']} 件。陽性対照: {control_size / MM:.1f} mm の飛びを "
        f"掃引で {len(control_hits)} 回・検出器で {len(fired)} 回検出、確認役は {len(confirmed)} 回とも"
        f"{'同じ大きさと判定' if confirm_ok else '正しく判定できず'}。エンジンの中で起こした本物の飛び: {live_text}",
        sweep_step_deg=0.25, sweep_range_deg=[-720, 720], sweep_bases=list(bases),
        sweep_max_unexplained_m=sweep_max, sweep_worst_at=sweep_worst, sweep_max_arm_change_per_step_m=arm_step_max,
        sweep_length_vs_closed_form_m=ref_len_err,
        chord_only_strings=chord_names, chord_period_error_m=period_err,
        spool_strings_max_change_over_turns_m=spool_turn,
        dynamic_full=dyn_full, dynamic_multi_turn=dyn_spin,
        positive_control={"jump_mm": control_size / MM, "sweep_detections": int(len(control_hits)),
                          "sweep_jump_angles_deg": [float(math.degrees(angles[k])) for k in control_hits],
                          "detector_events": len(fired), "detector_sizes_mm": [ev.size / MM for ev in fired],
                          "confirm_sizes_mm": [s / MM for s in confirmed], "confirm_threshold_mm": PATH_JUMP_CONFIRM / MM,
                          "confirm_max_on_quiet_steps_m": quiet},
        live_engine_control=live,
    )


# =============================================================================== V05
@check(
    "V05", "刻み幅・積分器の収束",
    "全組織モデルを釣り合いから外れた姿勢 (10°,30°,10°) から放した過渡応答で、関節角の軌道を RK4 dt=0.025 ms の"
    "基準解と比べる。結果は決定的（同じ計算機・同じコードなら毎回同じ値）なので、基準は余裕を大きく取らず、"
    "取り違えうる別の解法の誤差との間に置く。"
    "(1) 既定の設定（integrator=auto・指定 dt=0.2 ms。実際に選ばれた積分器と刻みは結果に示す）が RMS 1e-4° 未満・"
    "最大 1e-3° 未満で一致し、かつ同じ刻み 0.1 ms の discrete（1 次精度）の誤差の 1/100 未満である。1e-4° は、"
    "既定の積分器が 1 次精度の解法に落ちたときの誤差（discrete 0.1 ms の実測 0.008〜0.013°）の約 1/100 で、"
    "既定（RK4 0.1 ms）の実測（1.5e-7〜2.4e-7°）に対しては 400 倍以上の余裕がある。(2) 明示的に選べる discrete は 1 次精度の"
    "陰的解法なので、dt=0.2 ms で 0.1° 未満・0.1 ms で 0.05° 未満（実測の 4〜6 倍。0.1° は関節角の臨床的な測定精度 "
    "約 1° の 1/10）、かつ刻みを半分にすると誤差も半分になる（誤差の比が 1.8〜2.2。1 次収束なら 2、2 次なら 4、"
    "収束していなければ 1。実測 1.99）。(3) 基準解そのものの信頼性は RK4 dt=0.05 ms との差で確認する"
    "（< 1e-5°。(1) の基準の 1/10 未満でなければ、(1) を測る物差しにならない。実測 1.6e-7〜2.6e-7°）。",
)
def v05_timestep_convergence(quick: bool):
    duration = 0.6 if quick else 1.5
    sample = 0.005
    pose = {"mcp": 10.0, "pip": 30.0, "dip": 10.0}

    def trajectory(integrator: str, dt: float):
        sc = Scenario.from_preset("full", muscle_forces=LOADS_STRONG, initial_pose_deg=pose,
                                  options={"integrator": integrator, "timestep": dt})
        engine = make_engine(sc, monitor=False)
        n = sample / engine.timestep  # auto は指定より細かい刻みを選ぶことがあるので、実際の刻みで数える
        if abs(n - round(n)) > 1.0e-6:
            raise ValueError(f"sampling interval is not a multiple of the timestep {engine.timestep}")
        n = int(round(n))
        rows = [joint_deg(engine)]
        for _ in range(int(round(duration / sample))):
            if engine.step(n) < n:
                break
            rows.append(joint_deg(engine))
        return np.array(rows), engine

    ref_traj, ref_engine = trajectory("RK4", 2.5e-5)
    cases = [("RK4", 5.0e-5), ("discrete", 1.0e-4), ("discrete", 2.0e-4), ("auto", 2.0e-4)]
    rows = {}
    for integrator, dt in cases:
        traj, engine = trajectory(integrator, dt)
        n = min(len(traj), len(ref_traj))
        diff = traj[:n] - ref_traj[:n]
        rows[f"{integrator} dt={dt:g}"] = {
            "rms_deg": float(np.sqrt(np.mean(diff ** 2))), "max_deg": float(np.abs(diff).max()),
            "rms_per_joint_deg": dict(zip(JOINTS, np.sqrt(np.mean(diff ** 2, axis=0)).tolist(), strict=True)),
            "integrator_used": engine.built.integrator, "timestep_used": engine.timestep, "halted": engine.halted,
            "samples": n,
        }
    excursion = float(np.abs(ref_traj - ref_traj[0]).max())
    e2, e1 = rows["discrete dt=0.0002"]["rms_deg"], rows["discrete dt=0.0001"]["rms_deg"]
    ratio = e2 / e1 if e1 > 0 else float("inf")
    self_conv = rows["RK4 dt=5e-05"]["rms_deg"]
    auto = rows["auto dt=0.0002"]
    ok = (ref_engine.halted is None and len(ref_traj) == int(round(duration / sample)) + 1
          and all(r["halted"] is None and r["samples"] == len(ref_traj) for r in rows.values())
          and auto["rms_deg"] < 1.0e-4 and auto["max_deg"] < 1.0e-3 and auto["rms_deg"] < 0.01 * e1
          and e2 < 0.1 and e1 < 0.05 and 1.8 < ratio < 2.2 and self_conv < 1.0e-5 and excursion > 5.0)
    return outcome(
        ok,
        f"RK4 dt=0.025 ms に対する RMS 差: 既定（auto → {auto['integrator_used']} {auto['timestep_used'] * 1e3:g} ms）"
        f"= {auto['rms_deg']:.1e}°（基準 < 1e-4°）、discrete 0.2 ms = {e2:.4f}°（< 0.1°）、0.1 ms = {e1:.4f}°（< 0.05°）、"
        f"discrete の誤差比 {ratio:.2f}（基準 1.8〜2.2 = 1 次収束）。基準解の自己収束 {self_conv:.1e}°（< 1e-5°）。"
        f"過渡の振れ幅 {excursion:.1f}°",
        duration_s=duration, sample_s=sample, initial_pose_deg=pose, reference="RK4 dt=2.5e-05",
        results=rows, error_ratio_dt2e4_over_dt1e4=ratio, transient_excursion_deg=excursion,
        final_reference_deg=dict(zip(JOINTS, ref_traj[-1].tolist(), strict=True)),
    )


# =============================================================================== V06
_SCRIPT = [
    (350, {"type": "set_muscle_force", "muscle": "fdp", "force": 6.0}),
    (650, {"type": "detach", "tissue": "orl"}),
    (1050, {"type": "kick", "joint": "pip", "deg_s": 800.0}),
    (1450, {"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 1.5}),
    (1850, {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 180.0}),
    (2250, {"type": "attach", "tissue": "orl"}),
    (2650, {"type": "set_joint_torque", "joint": "dip", "torque": 0.004}),
]
_SCRIPT_END = 3200


def _run_script(batch, *, monitor: bool = True, shift: int = 0, end: int = _SCRIPT_END):
    """コマンド列を決まった tick で適用しながら進める。``batch(残り)`` が 1 回に進めるステップ数を返す。

    ``shift`` は陰性対照用で、はじき（kick）のコマンドだけをその tick 数だけ遅らせる。
    """
    engine = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG), monitor=monitor)
    tick = 0
    for at, command in [*_SCRIPT, (end, None)]:
        target = at + (shift if command is not None and command["type"] == "kick" else 0)
        while tick < target:
            n = min(batch(target - tick), target - tick)
            done = engine.step(n)
            tick += done
            if done < n:
                raise RuntimeError(f"engine halted at tick {tick}: {engine.halted}")
        if command is not None:
            engine.apply(command)
    return engine


@check(
    "V06", "決定論性（ビット単位の再現）",
    "同じシナリオに同じコマンド列を同じ tick で適用した 2 回の実行で、積分状態 state_vector()（時刻・位置・"
    "速度・ウォームスタート・入力）がビット単位で一致すること。ステップの刻み方（step(1)×N、step(N)、"
    "不揃いな分割）や監視の有無でも変わらないこと。基準は「完全一致」（許容誤差なし）。"
    "陰性対照として、コマンドを 1 tick ずらした実行は一致しないことを確認する（比較に検出力があることの確認）。",
)
def v06_determinism(quick: bool):
    rnd = random.Random(6)
    a = _run_script(lambda left: left)
    b = _run_script(lambda left: left)
    c = _run_script(lambda left: 1)
    dd = _run_script(lambda left: rnd.choice((1, 2, 3, 7, 13, 64, 250)), monitor=False)
    shifted = _run_script(lambda left: left, shift=1)
    base = a.state_vector()
    same = {
        "2 回目の実行": bool(np.array_equal(base, b.state_vector())),
        "step(1) の繰り返し": bool(np.array_equal(base, c.state_vector())),
        "不揃いな分割・監視なし": bool(np.array_equal(base, dd.state_vector())),
    }
    digests = {state_digest(x) for x in (a, b, c, dd)}
    control_differs = not np.array_equal(base, shifted.state_vector())
    meta_same = len({(x.epoch, x.step_count, x.time, x.built.model_hash) for x in (a, b, c, dd)}) == 1
    ok = all(same.values()) and len(digests) == 1 and control_differs and meta_same and bool(np.isfinite(base).all())
    return outcome(
        ok,
        f"{_SCRIPT_END} tick・コマンド {len(_SCRIPT)} 個: " + "、".join(f"{k} {'一致' if v else '不一致'}" for k, v in same.items())
        + f"。陰性対照（コマンドを 1 tick ずらす）は{'不一致（期待どおり）' if control_differs else '一致してしまった'}",
        ticks=_SCRIPT_END, commands=[c for _, c in _SCRIPT], bitwise_equal=same, state_size=int(base.size),
        distinct_digests=len(digests), digest=next(iter(digests)) if len(digests) == 1 else sorted(digests),
        negative_control_differs=control_differs, epoch=a.epoch, final_deg=a.joint_angles_deg(),
        max_abs_diff_negative_control=float(np.max(np.abs(base - shifted.state_vector()))),
    )


# =============================================================================== V07
def _wait(predicate, deadline: float = 60.0) -> bool:
    """条件が成り立つまで待つ（壁時計の速さには依存しない。上限は余裕を持って 60 s）。"""
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def rewrite_jsonl(path: Path, edit: Callable[[list[dict[str, Any]]], None]) -> None:
    """JSON Lines のファイルを読み、``edit(行のリスト)`` で書き換えて書き戻す（陰性対照で記録を改変するため）。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    edit(rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def record_session(script: list[tuple[int, list[dict[str, Any]]]], *, interval: int,
                   controls: dict[str, Callable[[Path], None]] | None = None) -> dict[str, Any]:
    """一時停止状態の SimSession を「コマ送り」で駆動して記録し、replay() の結果を返す。

    ``script`` は (進めるステップ数, その後に送るコマンド列) の列。実行記録は一時ディレクトリに作り、
    終わったら消す。サーバと同じ記録経路（SimSession + RunRecorder）を通す。

    ``controls`` は陰性対照で、名前 -> 「記録のディレクトリを書き換える関数」。それぞれ記録の写しを作って
    書き換え、その再生結果を ``controls`` に入れて返す（元の記録は変えない）。
    """
    tmp = tempfile.mkdtemp(prefix="fingersim_validation_")
    session = None
    try:
        session = SimSession(Scenario.from_preset("full", muscle_forces=LOADS_STRONG),
                             config=SessionConfig(start_paused=True, checkpoint_interval=interval), runs_dir=tmp)
        session.start()
        tick = 0
        for n, commands in script:
            if n:
                session.submit({"type": "step", "n": n}, timeout=60.0)
                tick += n
                target = tick
                if not _wait(lambda target=target: session.status()["tick"] >= target or session.crashed is not None):
                    raise TimeoutError(f"session did not reach tick {target}: {session.status()}")
                if session.crashed:
                    raise RuntimeError(f"simulation thread crashed: {session.crashed}")
            for command in commands:
                session.submit(command, timeout=60.0)
        run_dir = Path(session.status()["run_dir"])
        session.stop(timeout=30.0)
        session = None
        commands_log = [json.loads(line) for line in (run_dir / "commands.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        checkpoints = [json.loads(line) for line in
                       (run_dir / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        result = replay(run_dir)
        control_results = {}
        for label, tamper in (controls or {}).items():
            twin = Path(tmp) / f"control_{len(control_results)}"
            shutil.copytree(run_dir, twin)
            tamper(twin)
            control_results[label] = replay(twin).as_dict()
        # 陰性対照: 記録したコマンドを 1 つ書き換えると、再生は不一致を報告しなければならない
        tampered = None
        for row in commands_log:
            if row["command"].get("type") == "set_muscle_force":
                row["command"]["force"] = float(row["command"]["force"]) + 1.0
                (run_dir / "commands.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in commands_log), encoding="utf-8")
                tampered = replay(run_dir)
                break
        return {"replay": result.as_dict(), "ticks": tick, "command_ticks": [r["tick"] for r in commands_log],
                "checkpoint_ticks": [r["tick"] for r in checkpoints],
                "checkpoint_commands": [r.get("commands") for r in checkpoints], "controls": control_results,
                "tampered_ok": None if tampered is None else tampered.ok,
                "tampered_mismatches": None if tampered is None else len(tampered.mismatches)}
    finally:
        if session is not None:
            session.stop(timeout=30.0)
        shutil.rmtree(tmp, ignore_errors=True)


@check(
    "V07", "記録と再生（チェックポイントの一致）",
    "サーバと同じ記録経路（SimSession をコマ送りで駆動 + RunRecorder）で、組織の付け外し・筋力変更・はじき・"
    "関節保持を含む操作列を記録し、replay() が全チェックポイント（1000 tick ごとの積分状態の SHA-256）の一致を"
    "報告すること。基準は「不一致 0 件」。陰性対照として、記録した筋力を 1 N 書き換えた記録は不一致になること。",
)
def v07_record_replay(quick: bool):
    script = [
        (1300, [{"type": "set_muscle_force", "muscle": "fdp", "force": 5.0}]),
        (900, [{"type": "detach", "tissue": "orl"}]),
        (700, [{"type": "kick", "joint": "pip", "deg_s": 600.0}]),
        (600, [{"type": "lock_joint", "joint": "mcp", "deg": 15.0, "rate_deg_s": 120.0},
               {"type": "attach", "tissue": "orl"}]),
        (1500 if quick else 6500, []),
    ]
    interval = 1000
    out = record_session(script, interval=interval)
    rep = out["replay"]
    expected_checkpoints = out["ticks"] // interval
    on_checkpoint = [t for t in out["command_ticks"] if t % interval == 0]
    ok = (rep["ok"] and rep["mismatches"] == [] and rep["checkpoints"] == expected_checkpoints
          and rep["commands"] == sum(len(c) for _, c in script) and rep["ticks"] == out["ticks"]
          and out["tampered_ok"] is False and not on_checkpoint)
    return outcome(
        ok,
        f"{out['ticks']} tick・コマンド {rep['commands']} 個: チェックポイント {rep['checkpoints']}/{expected_checkpoints} 個が一致、"
        f"不一致 {len(rep['mismatches'])} 件。陰性対照（筋力を 1 N 改変）は"
        f"{'不一致を検出' if out['tampered_ok'] is False else '検出できず'}",
        ticks=out["ticks"], checkpoint_interval=interval, commands=rep["commands"], checkpoints=rep["checkpoints"],
        mismatches=rep["mismatches"], notes=rep["notes"], command_ticks=out["command_ticks"],
        negative_control_replay_ok=out["tampered_ok"], negative_control_mismatches=out["tampered_mismatches"],
    )


# =============================================================================== V08
@check(
    "V08", "履歴非依存性（張り付け順によらない）",
    "同じ組織集合を異なる順番で 1 つずつ張り付けて整定させた結果が、シナリオから直接組み立てた場合と同じ"
    "釣り合い姿勢（関節角の差 < 0.05°、結節点の位置の差 < 0.01 mm）・同じ model_hash になり、途中で停止も path_jump も"
    "起きないこと。0.05° は整定の打ち切り誤差（速度 2e-6 rad/s 未満で停止）より 2 桁大きく、別の釣り合い点に落ちた"
    "場合（度オーダ）を検出できる値。さらに、どの順番でも同じになるその姿勢が正しい釣り合いであることを、エンジンとは"
    "独立に確かめる: 直接組み立てた場合の静止姿勢を関節 2°・結節点 0.2 mm ずらした点から、参照モデルのポテンシャル"
    "だけで釣り合いを解き直し、収束して同じ姿勢（同じ基準: 0.05°、0.01 mm）に戻ること（順番によらず同じ「誤った」"
    "姿勢に落ちる場合を見逃さないため）。「収束」はソルバの自己申告では判定しない: 返ってきた姿勢で一般化力を"
    "評価し直し、残差が関節 1e-8 N m・結節点 1e-6 N 未満であることを見る。解き直しがエンジンと独立であることの対照"
    "として、答えが設計値から分かる問題（無重力で関節包の弾性だけを付けた指。釣り合いはばねの中立角 30°/35°/15°）を、"
    "エンジンを 1 ステップも進めずに、中立角から 25° 以上離れた点から解かせ、中立角に 1e-6 rad 以内で着くことも"
    "確かめる（エンジンの姿勢を写して返すだけのソルバは、この対照で 15° 以上外れる）。",
)
def v08_history_independence(quick: bool):
    tissues = list(PRESETS["full"])
    orders = {} if quick else {"カタログ逆順": tissues[::-1]}
    for seed in ((11,) if quick else (11, 12, 13)):
        shuffled = tissues[:]
        random.Random(seed).shuffle(shuffled)
        orders[f"乱数順（種 {seed}）"] = shuffled
    dwell = 0.15 if quick else 0.25  # 張り付けの間隔 [s]（quick では剛性の立ち上げが重なる）
    direct = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG), monitor=False)
    info = settle(direct, 6.0)
    base_deg, base_hash = joint_deg(direct), direct.built.model_hash
    ref = ReferenceModel(direct.built)
    base_nodes = {n: float(direct.data.qpos[direct.built.node_qpos[n]]) for n in direct.built.nodes}
    rows = {}
    for label, order in orders.items():
        engine = make_engine(Scenario.from_preset("bare", muscle_forces=LOADS_STRONG,
                                                  initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0}))
        engine.step(int(round(0.3 / engine.timestep)))
        for tid in order:
            engine.apply({"type": "attach", "tissue": tid})
            engine.step(int(round(dwell / engine.timestep)))
        s = settle(engine, 6.0)
        counts = event_counts(engine.events)
        diff = joint_deg(engine) - base_deg
        node_diff = max(abs(float(engine.data.qpos[engine.built.node_qpos[n]]) - base_nodes[n]) for n in base_nodes)
        rows[label] = {
            "order": order, "max_joint_diff_deg": float(np.abs(diff).max()), "max_node_diff_mm": node_diff / MM,
            "same_model_hash": engine.built.model_hash == base_hash, "settled": s["settled"], "halted": engine.halted,
            "deg": dict(zip(JOINTS, joint_deg(engine).tolist(), strict=True)), "epoch": engine.epoch,
            "path_jump_events": counts.get("path_jump", 0),
        }
    indep = independent_equilibrium(direct, ref)
    worst = max(r["max_joint_diff_deg"] for r in rows.values())
    worst_node = max(r["max_node_diff_mm"] for r in rows.values())
    indep_ok = bool(indep["converged"] and indep["max_joint_diff_deg"] < 0.05 and indep["max_node_diff_mm"] < 0.01)
    hash_ok = all(r["same_model_hash"] for r in rows.values())
    quiet = all(r["halted"] is None and r["path_jump_events"] == 0 for r in rows.values())
    trouble = (("model_hash は全て一致" if hash_ok else "model_hash が直接組立と異なる順番がある") + "、"
               + ("途中の停止・path_jump なし" if quiet else "途中で停止または path_jump があった"))
    ok = (info["settled"] and direct.halted is None and indep_ok
          and all(r["settled"] and r["halted"] is None and r["same_model_hash"]
                  and r["max_joint_diff_deg"] < 0.05 and r["max_node_diff_mm"] < 0.01 and r["path_jump_events"] == 0
                  for r in rows.values()))
    return outcome(
        ok,
        f"{len(orders)} 通りの順番（各 {len(tissues)} 回の張り付け）: 直接組立との関節角の差は最大 {worst:.1e}°"
        f"（基準 < 0.05°）、結節点の差は最大 {worst_node:.1e} mm（< 0.01 mm）、{trouble}。独立に解き直した釣り合いとの差 {indep['max_joint_diff_deg']:.1e}°・"
        f"{indep['max_node_diff_mm']:.1e} mm（{'収束' if indep['converged'] else '収束せず'}。解いた姿勢での残差 "
        f"{indep['verified_residual_joint_Nm']:.1e} N m・{indep['verified_residual_node_N']:.1e} N、ソルバの対照は中立角との差 "
        f"{indep['solver_control']['max_err_deg']:.1e}°）",
        direct_deg=dict(zip(JOINTS, base_deg.tolist(), strict=True)), model_hash=base_hash, orders=rows,
        loads_N=LOADS_STRONG, independent_static_solution={**indep, "ok": indep_ok},
    )


# =============================================================================== V09
@check(
    "V09", "仮想仕事による静的釣り合い（保持トルク）",
    "3 関節を全て保持（ロック）して EDC などに張力を与え、snapshot() の保持トルク lock_torque を独立計算と比べる。"
    "独立計算は 3 通り: (A) エンジンが報告した張力 × 自前のモーメントアーム + 自前の重力トルク（質量・重心は "
    "params から）、(B) 参照モデルの一般化力をエンジンの姿勢で評価、(C) ノードの釣り合いから参照モデルだけで"
    "解き直した値（エンジンの張力もノード位置も使わない）。いずれも差が 1e-4 N m または 1 % 未満であること"
    "（1e-4 N m は指先 0.1 m に 1 mN ≈ 0.1 gf を掛けたトルクで、計測可能な下限より小さい）。",
)
def v09_virtual_work(quick: bool):
    cases = {
        "EDC + 中央索": (["edc", "central_slip"], {"edc": 5.0}),
        "伸展機構の縦一列": (["edc", "central_slip", "lateral_slip", "lateral_band", "terminal_tendon"], {"edc": 5.0}),
        "全組織": (list(PRESETS["full"]), {"edc": 6.0, "intrinsic": 1.5, "fdp": 2.0, "fds": 1.0}),
    }
    poses = [(0, 0, 0), (30, 45, 20), (60, 90, 50)]
    if not quick:
        poses += [(-15, 10, -5), (10, 100, 5), (80, 20, 60)]
    rows = []
    worst_abs, worst_rel_fail = 0.0, 0.0
    all_ok = True
    for label, (tissues, loads) in cases.items():
        for pose in poses:
            locks = dict(zip(JOINTS, map(float, pose), strict=True))
            engine = make_engine(Scenario(tissues=tissues, muscle_forces=loads, locked_joints_deg=locks),
                                 monitor=False)
            info = settle(engine, 3.0, vel_tol=1.0e-7)
            snap = engine.snapshot(paths=False)
            ref = ReferenceModel(engine.built)
            q = engine.data.qpos.copy()
            forces = muscle_forces(engine)
            jidx = [ref.index[j] for j in JOINTS]
            reported = np.array([snap["joints"][j]["lock_torque"] for j in JOINTS])
            f_ref = ref.generalized_force(q, None, forces)
            tension = np.array([snap["strings"][n]["tension"] for n in ref.string_names])
            lock_a = (ref.jacobian(q).T @ tension - f_ref["gravity"] - f_ref["joint_spring"])[jidx]
            lock_b = -f_ref["total"][jidx]
            q0 = np.zeros(ref.nv)
            q0[jidx] = q[jidx]
            nodes = [n for n in ref.names if n not in JOINTS]
            sol, sinfo = ref.solve_equilibrium(q0, nodes, forces) if nodes else (q0, {"converged": True})
            lock_c = -ref.generalized_force(sol, None, forces)["total"][jidx]
            errs = {k: float(np.abs(v - reported).max()) for k, v in (("A", lock_a), ("B", lock_b), ("C", lock_c))}
            scale = float(np.abs(reported).max())
            case_ok = (info["settled"] and sinfo["converged"]
                       and all(e < 1.0e-4 or e < 0.01 * scale for e in errs.values()))
            all_ok = all_ok and case_ok
            worst_abs = max(worst_abs, *errs.values())
            if not case_ok:
                worst_rel_fail = max(worst_rel_fail, max(errs.values()) / max(scale, 1e-12))
            rows.append({
                "case": label, "pose_deg": list(pose), "lock_torque_Nm": dict(zip(JOINTS, reported.tolist(), strict=True)),
                "gravity_torque_Nm": dict(zip(JOINTS, f_ref["gravity"][jidx].tolist(), strict=True)),
                "abs_err_Nm": errs, "ok": case_ok, "settled": info["settled"],
                "angle_offset_from_lock_deg": float(np.abs(np.degrees(q[jidx]) - np.array(pose)).max()),
                "node_solver_converged": bool(sinfo["converged"]),
            })
    biggest = max(max(abs(v) for v in r["lock_torque_Nm"].values()) for r in rows)
    return outcome(
        all_ok,
        f"{len(rows)} 例（{len(cases)} 組織構成 × {len(poses)} 姿勢）: 保持トルク（最大 {biggest:.3f} N m）と独立計算 A/B/C の差は"
        f"最大 {worst_abs:.1e} N m（基準 < 1e-4 N m または 1 %）",
        cases=rows, max_abs_err_Nm=worst_abs, max_lock_torque_Nm=biggest,
        note="保持は柔らかい等式拘束なので実際の関節角は保持角から少しずれる。独立計算は実際の関節角で評価している",
    )
