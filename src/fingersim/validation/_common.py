"""検証項目で共通に使う小道具（整定待ち・状態の取り出し・乱数状態など）。

エンジンの非公開属性には触れない。過渡状態（ソフトアタッチの立ち上げ・筋力の追従・保持角の駆動）は
公開されているモデル／データの値から判定する。
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from ..model.builder import JOINTS
from ..model.scenario import Scenario
from ..sim.engine import Engine, EngineConfig
from .reference import ReferenceModel

#: 検証で繰り返し使う筋力の組（同梱シナリオ 05・06 と同じ）
LOADS_STRONG = {"edc": 8.0, "intrinsic": 2.0, "fdp": 2.0, "fds": 1.0}


def make_engine(scenario: Scenario, *, monitor: bool = True) -> Engine:
    return Engine(scenario, EngineConfig(monitor=monitor))


def in_transition(engine: Engine) -> bool:
    """剛性の立ち上げ・筋力の追従・保持角の駆動のいずれかが進行中か。"""
    m, d, b = engine.model, engine.data, engine.built
    for s in b.strings.values():
        if s.stiffness > 0.0 and float(m.tendon_stiffness[s.tendon_id]) != s.stiffness:
            return True
    forces = engine.scenario.muscle_forces
    for name, act in b.muscles.items():
        goal = min(float(forces.get(name, 0.0)), b.strings[name].fmax)
        if abs(float(d.ctrl[act]) - goal) > 1.0e-9 * max(1.0, goal):
            return True
    for joint, deg in engine.scenario.locked_joints_deg.items():
        if abs(float(m.eq_data[b.lock_eq[joint], 0]) - math.radians(deg)) > 1.0e-12:
            return True
    return False


def settle(engine: Engine, max_time: float = 5.0, *, vel_tol: float = 2.0e-6, chunk: float = 0.02) -> dict[str, Any]:
    """静止するまで進める。判定は「過渡が終わっていて、全座標の速度が ``vel_tol`` 未満」。

    速度の単位は関節 rad/s・ノード m/s。壁時計は見ない（物理時間 ``max_time`` で打ち切る）。
    """
    n = max(1, int(round(chunk / engine.timestep)))
    t0 = engine.time
    settled = False
    while engine.time - t0 < max_time and not engine.halted:
        if engine.step(n) < n:
            break
        if float(np.max(np.abs(engine.data.qvel))) < vel_tol and not in_transition(engine):
            settled = True
            break
    return {"sim_time": engine.time - t0, "settled": settled, "halted": engine.halted,
            "max_vel": float(np.max(np.abs(engine.data.qvel)))}


def muscle_forces(engine: Engine) -> dict[str, float]:
    """いま実際に掛かっている能動張力 [N]。"""
    return {name: float(engine.data.ctrl[act]) for name, act in engine.built.muscles.items()}


def joint_deg(engine: Engine) -> np.ndarray:
    a = engine.joint_angles_deg()
    return np.array([a[j] for j in JOINTS])


def event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ev in events:
        out[ev["type"]] = out.get(ev["type"], 0) + 1
    return dict(sorted(out.items()))


def reference_residual(engine: Engine, ref: ReferenceModel | None = None) -> dict[str, Any]:
    """エンジンの現在の姿勢で、独立計算した一般化力の残差を返す（保持中の関節は除く）。"""
    ref = ref or ReferenceModel(engine.built)
    q = engine.data.qpos.copy()
    force = ref.generalized_force(q, None, muscle_forces(engine))
    locked = set(engine.scenario.locked_joints_deg)
    free = [n for n in ref.names if n not in locked]
    idx = [ref.index[n] for n in free]
    joint_idx = [ref.index[n] for n in free if n in JOINTS]
    node_idx = [ref.index[n] for n in free if n not in JOINTS]
    total = force["total"]
    return {
        "free": free,
        "max_joint_torque": float(np.max(np.abs(total[joint_idx]))) if joint_idx else 0.0,
        "max_node_force": float(np.max(np.abs(total[node_idx]))) if node_idx else 0.0,
        "total": total[idx],
        "force": force,
    }


#: 参照ソルバが返した姿勢を「釣り合い」と認める残差の上限（関節 [N m]、結節点 [N]）。ソルバ自身の収束判定
#: （関節 1e-10 N m・結節点 1e-8 N）の 100 倍。姿勢の誤差に直すと、最も柔らかい場合（関節包の弾性だけ、
#: 0.01 N m/rad）でも 6e-5°、索の網（5e4 N/m）では 2e-8 mm で、エンジンとの比較の基準（0.02〜0.05°、0.01 mm）
#: より 2 桁以上小さい
EQUILIBRIUM_TOL_JOINT = 1.0e-8
EQUILIBRIUM_TOL_NODE = 1.0e-6

#: ソルバの対照（solver_control）の出発点 [deg]。答え（ばねの中立角 30°, 35°, 15°）からもエンジンの姿勢（0°）からも遠い
SOLVER_CONTROL_START_DEG = (-20.0, 80.0, -10.0)


def solver_control() -> dict[str, Any]:
    """釣り合いソルバそのものの対照: 答えが設計値から閉形式で分かる問題を、答えから遠い点から解かせる。

    無重力で関節包の弾性だけを付けた指の釣り合いは、各関節のばねの中立角（params.joint_rest_deg）である。
    エンジンは作るだけで 1 ステップも進めない（姿勢は 0° のまま）。出発点は中立角から 25〜50° 離す。
    ソルバが出発点をそのまま返しても、エンジンの姿勢を写して返しても、答えは中立角から 15° 以上外れる
    （独立に解いていないソルバを、エンジンが正しい場合でも見分けるための対照）。
    """
    engine = make_engine(Scenario(tissues=["joint_elasticity"], options={"gravity": [0.0, 0.0, 0.0]}))
    ref = ReferenceModel(engine.built)
    idx = [ref.index[j] for j in JOINTS]
    expected = np.radians(engine.built.params.joint_rest_deg)
    engine_pose = engine.data.qpos[idx].copy()
    q0 = engine.data.qpos.copy()
    q0[idx] = np.radians(SOLVER_CONTROL_START_DEG)
    sol, info = ref.solve_equilibrium(q0, list(JOINTS), {})
    err = float(np.max(np.abs(np.asarray(sol, dtype=float)[idx] - expected)))
    apart = min(float(np.min(np.abs(q0[idx] - expected))), float(np.min(np.abs(engine_pose - expected))))
    return {
        "expected_deg": np.degrees(expected).tolist(), "start_deg": list(SOLVER_CONTROL_START_DEG),
        "engine_pose_deg": np.degrees(engine_pose).tolist(), "engine_steps": engine.step_count,
        "solution_deg": np.degrees(np.asarray(sol, dtype=float)[idx]).tolist(), "max_err_deg": math.degrees(err),
        "iterations": int(info["iterations"]), "start_and_engine_apart_deg": math.degrees(apart),
        # 前提: 出発点もエンジンの姿勢も答えから 10° 以上離れている。判定: 答えに 1e-6 rad（6e-5°）以内で着く。
        # ソルバは残差 1e-10 N m で打ち切るので、最も柔らかいばね（DIP 0.01 N m/rad）では 1e-8 rad まで残りうる。
        # その 100 倍を許容にする（実測 6e-10 rad）。答えから 10° 以上離れた点を返すソルバとは 5 桁の差がある
        "ok": bool(info["converged"]) and engine.step_count == 0 and apart > math.radians(10.0) and err < 1.0e-6,
    }


def independent_equilibrium(engine: Engine, ref: ReferenceModel | None = None, *, perturb_deg: float = 2.0,
                            perturb_mm: float = 0.2) -> dict[str, Any]:
    """エンジンの静止姿勢を少しずらした点から、参照モデルだけで釣り合いを解き直して比べる。

    ずらした点から同じ姿勢へ戻ってくること = エンジンの静止姿勢が、独立に計算したポテンシャルの
    極小（安定な釣り合い）であること。

    ``converged`` はソルバの自己申告だけでは真にしない。(1) 返ってきた姿勢で一般化力をここで評価し直し、残差が
    EQUILIBRIUM_TOL_JOINT / EQUILIBRIUM_TOL_NODE 未満であること（その姿勢が、どう求めたかによらず、参照モデルの
    釣り合いであることの確認）、(2) ソルバの対照（:func:`solver_control`）が通ること、の両方を要求する。
    """
    ref = ref or ReferenceModel(engine.built)
    q = engine.data.qpos.copy()
    locked = set(engine.scenario.locked_joints_deg)
    free = [n for n in ref.names if n not in locked]
    q0 = q.copy()
    for k, n in enumerate(free):
        sign = 1.0 if k % 2 == 0 else -1.0
        q0[ref.index[n]] += sign * (math.radians(perturb_deg) if n in JOINTS else perturb_mm * 1.0e-3)
    forces = muscle_forces(engine)
    sol, info = ref.solve_equilibrium(q0, free, forces)
    sol = np.asarray(sol, dtype=float)
    jidx = [ref.index[j] for j in JOINTS]
    nidx = [i for i in range(ref.nv) if i not in jidx]
    try:
        total = ref.generalized_force(sol, None, forces)["total"]
        res_joint = max((abs(float(total[ref.index[n]])) for n in free if n in JOINTS), default=0.0)
        res_node = max((abs(float(total[ref.index[n]])) for n in free if n not in JOINTS), default=0.0)
    except ValueError:  # 返ってきた姿勢で経路の前提が崩れている（PathError）: 釣り合いとは認めない
        res_joint = res_node = math.inf
    verified = res_joint < EQUILIBRIUM_TOL_JOINT and res_node < EQUILIBRIUM_TOL_NODE
    control = solver_control()
    return {
        "converged": bool(info["converged"]) and verified and control["ok"],
        "solver_reported_converged": bool(info["converged"]), "iterations": int(info["iterations"]),
        "residual": info["residual"], "verified_residual_joint_Nm": res_joint, "verified_residual_node_N": res_node,
        "residual_verified": bool(verified), "solver_control": control,
        "max_joint_diff_deg": float(np.max(np.abs(np.degrees(sol[jidx] - q[jidx])))),
        "max_node_diff_mm": float(np.max(np.abs(sol[nidx] - q[nidx])) * 1e3) if nidx else 0.0,
        "solution_deg": np.degrees(sol[jidx]).tolist(),
    }


def random_state(ref: ReferenceModel, rng: np.random.Generator, *, joint_range_deg: float = 110.0,
                 turns: int = 0, node_margin: float = 1.5e-3, velocity: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """乱数の姿勢と速度。ノードはレール端を少しはみ出す範囲まで振る（係留索も張らせる）。"""
    q, qd = np.zeros(ref.nv), np.zeros(ref.nv)
    for j in JOINTS:
        q[ref.index[j]] = math.radians(rng.uniform(-joint_range_deg, joint_range_deg))
        if turns:
            q[ref.index[j]] += 2.0 * math.pi * int(rng.integers(-turns, turns + 1))
        if velocity:
            qd[ref.index[j]] = rng.normal(0.0, 8.0)
    for n, info in ref.nodes.items():
        q[ref.node_slide[n]] = rng.uniform(info.lo - node_margin, info.hi + node_margin) - info.x0
        if velocity:
            qd[ref.node_slide[n]] = rng.normal(0.0, 0.15)
    return q, qd


def set_state(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray, qd: np.ndarray | None = None) -> None:
    data.qpos[:] = q
    data.qvel[:] = 0.0 if qd is None else qd
    mujoco.mj_forward(model, data)


def finite_tree(obj: Any) -> bool:
    """入れ子の dict / list の中の数値が全て有限か。"""
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(finite_tree(v) for v in obj)
    if isinstance(obj, (float, np.floating)):
        return math.isfinite(float(obj))
    return True
