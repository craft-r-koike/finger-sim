"""Engine（決定論的なシミュレーション本体）のテスト。

構成
    1. 生成と初期条件、ステップ、決定性
    2. コマンド: 不正な入力は CommandError で、状態は一切変わらないこと（前後比較）
    3. コマンドごとの正常系（筋力・組織の付け外し・調整値・オプション・リセット・姿勢・保持・外力）
    4. 物理まわりの配管（作り直し時の状態引き継ぎ、ソフトアタッチ、周回の畳み込み、発散停止、イベント上限）
    5. 観測（snapshot / scene）と、手計算できる静力学

期待値はできるだけ解析解（重力トルク、拘束の柔らかさの理論式、指数応答、smoothstep）から取る。
"""

from __future__ import annotations

import json
import math
from typing import Any

import mujoco
import numpy as np
import pytest

from fingersim.model.build import ModelBuildError, build_model
from fingersim.model.builder import JOINTS, LOCK_SOLIMP, LOCK_SOLREF
from fingersim.model.scenario import Scenario
from fingersim.model.tissues import CATALOG_BY_ID, PRESETS
from fingersim.scenarios import list_scenarios, load_scenario
from fingersim.sim.diagnostics import cable_tensions, tendon_jacobian
from fingersim.sim.engine import CommandError, Engine, EngineConfig

PRESET_NAMES = sorted(PRESETS)
BUILTIN_IDS = [s["id"] for s in list_scenarios()]
NAN, INF = float("nan"), float("inf")
G = 9.81
ZERO_G = {"gravity": [0.0, 0.0, 0.0]}
#: 能動張力の立ち上がりを 10 倍速くする（遅れの経路は通しつつ、整定待ちのステップ数を減らす）
FAST_MUSCLE = {"muscle_tau": 0.002}


# ---------------------------------------------------------------------------- 補助
def types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


def of_type(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == kind]


def named_state(engine: Engine) -> dict[str, tuple[float, float]]:
    """一般化座標の名前 -> (qpos, qvel)。モデルを作り直しても名前で突き合わせられる。"""
    names = engine.built.qpos_names()
    return {n: (float(engine.data.qpos[i]), float(engine.data.qvel[i])) for i, n in enumerate(names)}


def smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def muscle_tau(engine: Engine) -> float:
    """能動張力の 1 次遅れの時定数 [s]（遅れを持たない設定なら 0）。"""
    return float(getattr(engine.built.params, "muscle_tau", 0.0))


def settle_muscles(engine: Engine) -> None:
    """能動張力が指令値に届くまで進める（時定数の 16 倍 ≈ 誤差 1e-7 未満。届けば指令値に固定される）。"""
    tau = muscle_tau(engine)
    if tau > 0.0:
        engine.step(int(math.ceil(16.0 * tau / engine.timestep)))


@pytest.fixture
def busy_engine() -> Engine:
    """全組織・筋力あり・途中まで進めた、状態が自明でないエンジン（拒否時の前後比較用）。"""
    engine = Engine(Scenario.from_preset(
        "full", initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 15.0}, muscle_forces={"edc": 2.0, "fdp": 0.5}))
    engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 0.001})
    engine.apply({"type": "set_muscle_force", "muscle": "intrinsic", "force": 1.0})
    engine.step(40)
    engine.drain_events()
    return engine


@pytest.fixture
def assert_rejected(engine_fingerprint):
    """コマンドが CommandError で拒否され、エンジンの状態が一切変わらないことを確かめる関数。"""

    def check(engine: Engine, command: Any, match: str | None = None) -> None:
        before = engine_fingerprint(engine)
        frame = json.dumps(engine.snapshot(paths=False), sort_keys=True)
        with pytest.raises(CommandError, match=match):
            engine.apply(command)
        assert engine_fingerprint(engine) == before
        assert json.dumps(engine.snapshot(paths=False), sort_keys=True) == frame

    return check


# ============================================================================ 1. 生成・ステップ・決定性
class TestConstruction:
    def test_fresh_engine(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        assert (engine.time, engine.step_count, engine.epoch, engine.halted) == (0.0, 0, 0, None)
        assert engine.timestep == 2.0e-4
        events = engine.drain_events()
        assert types(events) == ["built"]
        built = events[0]
        assert built["epoch"] == 0 and built["step"] == 0 and built["time"] == 0.0
        assert built["model_hash"] == build_model(Scenario.from_preset("passive_joints")).model_hash
        assert built["tissues"] == list(PRESETS["passive_joints"])
        assert built["integrator"] == "RK4" and built["warnings"] == []
        assert engine.drain_events() == []

    def test_initial_pose_and_velocity(self):
        engine = Engine(Scenario(initial_pose_deg={"mcp": 20.0, "dip": -400.0}, initial_velocity_deg_s={"pip": 90.0}))
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 20.0, "pip": 0.0, "dip": -400.0})
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["pip"]["deg_s"] == pytest.approx(90.0)
        assert frame["joints"]["mcp"]["deg_s"] == 0.0

    def test_initial_muscle_forces_apply_immediately(self):
        fmax = build_model(Scenario.from_preset("full")).params.fmax_fdp
        engine = Engine(Scenario.from_preset("full", muscle_forces={"edc": 3.0, "fdp": fmax}))  # 上限ちょうどは通る
        muscles = engine.snapshot(paths=False)["muscles"]
        assert muscles == {"edc": 3.0, "intrinsic": 0.0, "fdp": fmax, "fds": 0.0}
        assert engine.data.ctrl[engine.built.muscles["fdp"]] == fmax  # 立ち上がりの遅れを待たずに掛かっている

    def test_initial_muscle_force_above_the_limit_is_rejected_not_clamped(self, assert_rejected):
        """上限を超える筋力は、黙って上限に丸めず、モデルを作る時点で断る（シナリオの記述と実際の筋力を食い違わせない）。"""
        fmax = build_model(Scenario.from_preset("full")).params.fmax_fdp
        over = math.nextafter(fmax, math.inf)
        with pytest.raises(ModelBuildError, match="fmax_fdp"):
            Engine(Scenario.from_preset("full", muscle_forces={"edc": 3.0, "fdp": over}))
        with pytest.raises(ModelBuildError, match="fmax_edc"):  # まだ付いていない筋の分も同じ
            Engine(Scenario.from_preset("passive_joints", muscle_forces={"edc": 1000.0}))
        # 上限そのものを上げてあれば通る
        raised = Engine(Scenario.from_preset("full", muscle_forces={"fdp": 100.0}, param_overrides={"fmax_fdp": 120.0}))
        assert raised.snapshot(paths=False)["muscles"]["fdp"] == 100.0
        # 動いているエンジンに読み込ませた場合はコマンドの拒否になり、状態は変わらない
        engine = Engine(Scenario.from_preset("full"))
        engine.step(5)
        bad = Scenario.from_preset("full", muscle_forces={"fdp": over}).model_dump(mode="json")
        assert_rejected(engine, {"type": "load_scenario", "scenario": bad}, match="fmax_fdp")

    def test_force_for_a_muscle_that_is_not_attached_is_kept_for_later(self):
        engine = Engine(Scenario.from_preset("passive_joints", muscle_forces={"edc": 4.0}, param_overrides=FAST_MUSCLE))
        assert engine.snapshot(paths=False)["muscles"] == {}
        engine.apply({"type": "attach", "tissue": "edc"})
        settle_muscles(engine)
        assert engine.snapshot(paths=False)["muscles"] == {"edc": 4.0}

    def test_locked_joint_starts_at_its_lock_angle(self):
        engine = Engine(Scenario(initial_pose_deg={"mcp": 50.0, "pip": 10.0}, initial_velocity_deg_s={"mcp": 300.0},
                                 locked_joints_deg={"mcp": 15.0}))
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(15.0)
        assert frame["joints"]["mcp"]["deg_s"] == 0.0
        assert frame["joints"]["mcp"]["locked"] is True and frame["joints"]["mcp"]["lock_deg"] == pytest.approx(15.0)
        assert frame["joints"]["pip"]["deg"] == pytest.approx(10.0)
        assert frame["joints"]["pip"]["locked"] is False and frame["joints"]["pip"]["lock_deg"] is None

    def test_unbuildable_scenario_raises_build_error(self):
        with pytest.raises(ModelBuildError):
            Engine(Scenario(preset="no_such_hand"))

    def test_nodes_start_in_equilibrium_with_the_given_pose(self):
        """姿勢だけを与えると結節点が取り残されて索が数 mm 伸びる。既定では釣り合い位置へ移してから始める。"""
        scenario = Scenario.from_preset("full", initial_pose_deg={"mcp": 40.0, "pip": 50.0, "dip": 30.0})
        relaxed = Engine(scenario)
        raw = Engine(scenario, EngineConfig(relax_nodes=False))
        node_dofs = sorted(relaxed.built.node_dof.values())
        node_qpos = sorted(relaxed.built.node_qpos.values())
        assert np.all(raw.data.qpos[node_qpos] == 0.0)  # 釣り合わせなければ基準位置のまま
        assert np.abs(raw.data.qfrc_smooth[node_dofs]).max() > 10.0  # そのままでは数十 N 以上の不釣り合い
        assert np.abs(relaxed.data.qfrc_smooth[node_dofs]).max() < 0.05  # 結節点の自重（0.005 N）程度まで
        assert max(relaxed.tensions().values()) < 0.1 * max(raw.tensions().values())
        # 関節角・時刻・速度は釣り合わせで変わらない
        assert relaxed.joint_angles_deg() == pytest.approx({"mcp": 40.0, "pip": 50.0, "dip": 30.0}, abs=1e-12)
        assert relaxed.time == 0.0 and not np.any(relaxed.data.qvel)
        info = of_type(relaxed.drain_events(), "built")[0]["relaxed"]
        assert info["converged"] is True and info["moved_mm"] > 1.0

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_builtin_scenarios_run(self, scenario_id, json_strict):
        """同梱シナリオはどれも 0.1 秒ぶん異常なく進む（停止・経路の跳び・チャタリングなし）。"""
        engine = Engine(load_scenario(scenario_id))
        assert engine.step(500) == 500
        assert engine.halted is None
        events = engine.drain_events()
        assert not of_type(events, "halted") and not of_type(events, "path_jump")
        assert not of_type(events, "tension_chatter") and not of_type(events, "overstretched")
        assert np.isfinite(engine.state_vector()).all()
        frame = json_strict(engine.snapshot())
        assert frame["diag"]["halted"] is None and frame["diag"]["path_jumps"] == 0


class TestStep:
    def test_step_counts_and_advances_time(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        assert engine.step(0) == 0 and engine.time == 0.0
        assert engine.step() == 1
        assert engine.step(249) == 249
        assert engine.step_count == 250
        assert engine.time == pytest.approx(250 * 2.0e-4, rel=1e-12)
        frame = engine.snapshot(paths=False)
        assert (frame["step"], frame["epoch"]) == (250, 0)
        assert frame["time"] == engine.time

    def test_same_commands_at_same_steps_give_bitwise_identical_states(self):
        def run(force: float) -> Engine:
            engine = Engine(Scenario.from_preset("extensor_mechanism", initial_pose_deg={"mcp": 30.0, "pip": 40.0}))
            engine.step(37)
            engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": force})
            engine.step(80)
            engine.apply({"type": "attach", "tissue": "fdp"})
            engine.apply({"type": "kick", "joint": "dip", "deg_s": -500.0})
            engine.step(60)
            engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 200.0})
            engine.apply({"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 1.5})
            engine.step(150)
            return engine

        a, b, c = run(4.0), run(4.0), run(4.000001)
        assert a.state_vector().tobytes() == b.state_vector().tobytes()
        assert a.snapshot() == b.snapshot()
        assert a.built.model_hash == b.built.model_hash
        assert a.state_vector().tobytes() != c.state_vector().tobytes()  # 入力が違えば結果も違う（比較が空でない）

    def test_bare_pendulum_conserves_energy(self):
        """組織なし = 摩擦の無い 3 重振り子。RK4 で 1 秒進めてもエネルギー収支の残差は桁落ち程度。"""
        engine = Engine(Scenario(initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0}))
        engine.step(5000)
        energy = engine.snapshot(paths=False)["energy"]
        assert abs(energy["residual_rel"]) < 1.0e-7
        assert energy["work_damper"] == 0.0 and energy["work_actuator"] == 0.0
        assert energy["kinetic"] > 0.0
        assert types(engine.drain_events()) == ["built"]

    def test_viscous_joints_only_dissipate(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0}))
        engine.step(3000)
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["work_damper"] < 0.0
        assert energy["delta"] == pytest.approx(energy["work_damper"], rel=1e-4)  # 失ったぶん = 粘性の仕事
        assert abs(energy["residual_rel"]) < 1.0e-6

    def test_free_rigid_rotation_is_exact_and_unlimited(self):
        """無重力・組織なしで MCP をはじくと、伸びたままの指が一定角速度で何周でも回り続ける。

        剛体回転は厳密解（PIP・DIP は 0° のまま）。関節に可動域制限が無いことの直接の確認でもある。
        """
        engine = Engine(Scenario(options=ZERO_G))
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 3000.0})
        engine.step(2000)  # 0.4 s
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(3000.0 * 0.4, rel=1e-10)  # 1200° = 3 周と 120°
        assert frame["joints"]["mcp"]["deg_s"] == pytest.approx(3000.0, rel=1e-10)
        assert abs(frame["joints"]["pip"]["deg"]) < 1e-9 and abs(frame["joints"]["dip"]["deg"]) < 1e-9
        p = engine.built.params
        inertia = (p.pp.inertia_flex + p.pp.mass * p.pp.com**2
                   + p.mp.inertia_flex + p.mp.mass * (p.pp.length + p.mp.com) ** 2
                   + p.dp.inertia_flex + p.dp.mass * (p.pp.length + p.mp.length + p.dp.com) ** 2)
        assert frame["energy"]["kinetic"] == pytest.approx(0.5 * inertia * math.radians(3000.0) ** 2, rel=1e-10)
        assert engine.halted is None


# ============================================================================ 2. 不正なコマンド
INVALID_COMMANDS: list[tuple[str, Any]] = [
    ("not-an-object", "reset"),
    ("none", None),
    ("list", [{"type": "reset"}]),
    ("no-type", {"tissue": "edc"}),
    ("unknown-type", {"type": "explode"}),
    ("type-not-a-string", {"type": 5}),
    ("type-is-private-name", {"type": "_rebuild"}),
    ("unexpected-argument", {"type": "reset", "hard": True}),
    # --- set_muscle_force
    ("muscle-missing-force", {"type": "set_muscle_force", "muscle": "edc"}),
    ("muscle-force-none", {"type": "set_muscle_force", "muscle": "edc", "force": None}),
    ("muscle-force-nan", {"type": "set_muscle_force", "muscle": "edc", "force": NAN}),
    ("muscle-force-inf", {"type": "set_muscle_force", "muscle": "edc", "force": INF}),
    ("muscle-force-negative", {"type": "set_muscle_force", "muscle": "edc", "force": -0.001}),
    ("muscle-force-above-fmax", {"type": "set_muscle_force", "muscle": "edc", "force": 30.001}),
    ("muscle-unknown", {"type": "set_muscle_force", "muscle": "biceps", "force": 1.0}),
    ("muscle-name-not-a-string", {"type": "set_muscle_force", "muscle": ["edc"], "force": 1.0}),
    # --- attach / detach / set_tissues
    ("attach-unknown", {"type": "attach", "tissue": "flexor_sheath"}),
    ("attach-not-a-string", {"type": "attach", "tissue": 5}),
    ("attach-missing-argument", {"type": "attach"}),
    ("detach-unknown", {"type": "detach", "tissue": "flexor_sheath"}),
    ("detach-list", {"type": "detach", "tissue": ["edc"]}),
    ("set-tissues-none", {"type": "set_tissues", "tissues": None}),
    ("set-tissues-string", {"type": "set_tissues", "tissues": "edc"}),
    ("set-tissues-unknown-member", {"type": "set_tissues", "tissues": ["edc", "flexor_sheath"]}),
    # --- set_tissue_setting
    ("setting-unknown-tissue", {"type": "set_tissue_setting", "tissue": "flexor_sheath", "slack_mm": 1.0}),
    ("setting-slack-too-long", {"type": "set_tissue_setting", "tissue": "orl", "slack_mm": 30.5}),
    ("setting-slack-too-short", {"type": "set_tissue_setting", "tissue": "orl", "slack_mm": -10.5}),
    ("setting-slack-nan", {"type": "set_tissue_setting", "tissue": "orl", "slack_mm": NAN}),
    ("setting-slack-text", {"type": "set_tissue_setting", "tissue": "orl", "slack_mm": "long"}),
    ("setting-scale-zero", {"type": "set_tissue_setting", "tissue": "orl", "stiffness_scale": 0.0}),
    ("setting-scale-negative", {"type": "set_tissue_setting", "tissue": "orl", "stiffness_scale": -2.0}),
    ("setting-scale-inf", {"type": "set_tissue_setting", "tissue": "orl", "stiffness_scale": INF}),
    ("setting-absurd-slack-unbuildable", {"type": "set_tissue_setting", "tissue": "lateral_slip", "slack_mm": -10.0}),
    # --- set_options
    ("options-integrator", {"type": "set_options", "integrator": "leapfrog"}),
    ("options-timestep-too-big", {"type": "set_options", "timestep": 1.0}),
    ("options-timestep-zero", {"type": "set_options", "timestep": 0.0}),
    ("options-timestep-nan", {"type": "set_options", "timestep": NAN}),
    ("options-timestep-text", {"type": "set_options", "timestep": "fast"}),
    ("options-gravity-two-values", {"type": "set_options", "gravity": [0.0, 0.0]}),
    ("options-gravity-scalar", {"type": "set_options", "gravity": 9.81}),
    ("options-gravity-text", {"type": "set_options", "gravity": "off"}),
    ("options-gravity-nan", {"type": "set_options", "gravity": [0.0, NAN, -9.81]}),
    ("options-gravity-inf", {"type": "set_options", "gravity": [0.0, 0.0, -INF]}),
    ("options-gravity-absurd", {"type": "set_options", "gravity": [0.0, 0.0, -1.0e4]}),
    # --- load_scenario
    ("load-unknown-tissue", {"type": "load_scenario", "scenario": {"tissues": ["flexor_sheath"]}}),
    ("load-not-an-object", {"type": "load_scenario", "scenario": "04_full_finger"}),
    ("load-unknown-param-preset", {"type": "load_scenario", "scenario": {"preset": "no_such_hand"}}),
    ("load-extra-field", {"type": "load_scenario", "scenario": {"tissue": ["edc"]}}),
    ("load-unbuildable", {"type": "load_scenario", "scenario": {
        "tissues": ["lateral_slip"], "tissue_settings": {"lateral_slip": {"slack_mm": -10.0}}}}),
    ("load-missing-argument", {"type": "load_scenario"}),
    # --- set_pose / kick
    ("pose-unknown-joint", {"type": "set_pose", "pose_deg": {"wrist": 10.0}}),
    ("pose-nan", {"type": "set_pose", "pose_deg": {"mcp": NAN}}),
    ("pose-inf", {"type": "set_pose", "pose_deg": {"mcp": -INF}}),
    ("pose-none-value", {"type": "set_pose", "pose_deg": {"mcp": None}}),
    ("pose-second-value-bad", {"type": "set_pose", "pose_deg": {"mcp": 10.0, "pip": INF}}),
    ("pose-second-joint-unknown", {"type": "set_pose", "pose_deg": {"mcp": 10.0, "wrist": 5.0}}),
    ("kick-unknown-joint", {"type": "kick", "joint": "wrist", "deg_s": 10.0}),
    ("kick-too-fast", {"type": "kick", "joint": "mcp", "deg_s": 20000.1}),
    ("kick-nan", {"type": "kick", "joint": "mcp", "deg_s": NAN}),
    ("kick-missing-speed", {"type": "kick", "joint": "mcp"}),
    ("kick-joint-list", {"type": "kick", "joint": ["mcp"], "deg_s": 10.0}),
    # --- lock_joint / unlock_joint
    ("lock-unknown-joint", {"type": "lock_joint", "joint": "wrist"}),
    ("lock-nan-angle", {"type": "lock_joint", "joint": "mcp", "deg": NAN}),
    ("lock-inf-angle", {"type": "lock_joint", "joint": "mcp", "deg": INF}),
    ("lock-absurd-angle", {"type": "lock_joint", "joint": "mcp", "deg": 1.0e6 + 1.0}),
    ("lock-zero-rate", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 0.0}),
    ("lock-negative-rate", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": -90.0}),
    ("lock-rate-too-fast", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 3600.1}),
    ("lock-rate-denormal", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 5e-324}),  # ラジアンにすると 0 になる
    ("lock-rate-below-minimum", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": 0.9e-3}),
    ("lock-nan-rate", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": NAN}),
    ("lock-bad-rate-without-target", {"type": "lock_joint", "joint": "mcp", "rate_deg_s": 0.0}),
    ("unlock-unknown-joint", {"type": "unlock_joint", "joint": "wrist"}),
    # --- set_joint_torque
    ("torque-unknown-joint", {"type": "set_joint_torque", "joint": "wrist", "torque": 0.01}),
    ("torque-too-big", {"type": "set_joint_torque", "joint": "mcp", "torque": 5.001}),
    ("torque-nan", {"type": "set_joint_torque", "joint": "mcp", "torque": NAN}),
    ("torque-inf", {"type": "set_joint_torque", "joint": "mcp", "torque": -INF}),
    ("torque-missing", {"type": "set_joint_torque", "joint": "mcp"}),
]

#: 数値の代わりに文字列・配列が来たとき、CommandError ではなく素の例外が漏れる入力（既知の欠陥）
LEAKING_COMMANDS: list[tuple[str, Any]] = [
    ("muscle-force-text", {"type": "set_muscle_force", "muscle": "edc", "force": "strong"}),
    ("pose-text", {"type": "set_pose", "pose_deg": {"mcp": "bent"}}),
    ("pose-list", {"type": "set_pose", "pose_deg": [10.0, 20.0, 30.0]}),
    ("pose-none", {"type": "set_pose", "pose_deg": None}),
    ("kick-text", {"type": "kick", "joint": "mcp", "deg_s": "fast"}),
    ("lock-angle-text", {"type": "lock_joint", "joint": "mcp", "deg": "straight"}),
    ("lock-rate-text", {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": "slow"}),
    ("torque-text", {"type": "set_joint_torque", "joint": "mcp", "torque": "light"}),
]


class TestInvalidCommands:
    @pytest.mark.parametrize("command", [c for _, c in INVALID_COMMANDS], ids=[i for i, _ in INVALID_COMMANDS])
    def test_invalid_command_is_rejected_without_side_effects(self, busy_engine, assert_rejected, command):
        assert_rejected(busy_engine, command)
        assert busy_engine.drain_events() == []  # 拒否されたコマンドはイベントも残さない
        assert busy_engine.step(5) == 5  # その後も普通に進められる

    @pytest.mark.parametrize("command", [c for _, c in LEAKING_COMMANDS], ids=[i for i, _ in LEAKING_COMMANDS])
    def test_malformed_numbers_are_reported_as_command_errors(self, busy_engine, assert_rejected, command):
        assert_rejected(busy_engine, command)

    @pytest.mark.parametrize("command", [c for _, c in LEAKING_COMMANDS], ids=[i for i, _ in LEAKING_COMMANDS])
    def test_malformed_numbers_leave_the_state_untouched(self, busy_engine, engine_fingerprint, command):
        before = engine_fingerprint(busy_engine)
        with pytest.raises(CommandError):
            busy_engine.apply(command)
        assert engine_fingerprint(busy_engine) == before

    def test_absurdly_large_pose_is_rejected(self, isolated_cwd, assert_rejected):
        engine = Engine(Scenario.from_preset("bare"))
        assert_rejected(engine, {"type": "set_pose", "pose_deg": {"mcp": 1.0e300}})

    def test_command_error_is_a_value_error(self):
        assert issubclass(CommandError, ValueError)

    @pytest.mark.parametrize("joint", ["mcp", "pip"])
    def test_pose_and_kick_are_refused_on_locked_joints(self, assert_rejected, joint):
        engine = Engine(load_scenario("07_coupling_test"))  # MCP と PIP を保持している
        engine.step(20)
        assert_rejected(engine, {"type": "set_pose", "pose_deg": {joint: 10.0}}, match="locked")
        assert_rejected(engine, {"type": "set_pose", "pose_deg": {"dip": 5.0, joint: 10.0}}, match="locked")
        assert_rejected(engine, {"type": "kick", "joint": joint, "deg_s": 100.0}, match="locked")

    def test_pose_and_kick_still_work_on_the_free_joint(self):
        engine = Engine(load_scenario("07_coupling_test"))
        engine.apply({"type": "set_pose", "pose_deg": {"dip": 25.0}})
        engine.apply({"type": "kick", "joint": "dip", "deg_s": 50.0})
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["dip"]["deg"] == pytest.approx(25.0)
        assert frame["joints"]["dip"]["deg_s"] == pytest.approx(50.0)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(0.0, abs=1e-9)


# ============================================================================ 3. コマンドの正常系
class TestMuscleForce:
    def test_command_is_remembered_and_force_follows_first_order_lag(self):
        """能動張力は指令値へ F(t) = F∞ + (F0 - F∞)·e^{-t/τ} で近づく（筋力は瞬時には変わらない）。"""
        engine = Engine(Scenario.from_preset("full", initial_pose_deg={"pip": 20.0}))
        tau, h = muscle_tau(engine), engine.timestep
        assert tau > 0.0
        result = engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 10.0})
        assert result == {"muscle": "edc", "force": 10.0}
        assert engine.scenario.muscle_forces == {"edc": 10.0}  # 指令値はすぐシナリオに残る
        act = engine.built.muscles["edc"]
        assert engine.data.ctrl[act] == 0.0
        edc = engine.snapshot(paths=False)["strings"]["edc"]
        assert (edc["active"], edc["target"]) == (0.0, 10.0)  # いま出ている力と、向かっている指令値
        for n in (1, 10, 100, 300):
            engine.step(n - engine.step_count)
            assert engine.data.ctrl[act] == pytest.approx(10.0 * (1.0 - math.exp(-n * h / tau)), rel=1e-9)
        settle_muscles(engine)
        assert engine.data.ctrl[act] == 10.0  # 最後は指令値ちょうどに固定される
        edc = engine.snapshot(paths=False)["strings"]["edc"]
        assert (edc["active"], edc["target"]) == (10.0, 10.0)
        # 下げるときも同じ時定数
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 2.0})
        engine.step(100)
        assert engine.data.ctrl[act] == pytest.approx(2.0 + 8.0 * math.exp(-100 * h / tau), rel=1e-9)

    def test_zero_time_constant_means_immediate(self):
        engine = Engine(Scenario.from_preset("full", param_overrides={"muscle_tau": 0.0}))
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 7.5})
        assert engine.snapshot(paths=False)["muscles"]["fdp"] == 7.5

    @pytest.mark.parametrize("muscle", ["edc", "intrinsic", "fdp", "fds"])
    def test_range_is_inclusive(self, muscle):
        engine = Engine(Scenario.from_preset("full", param_overrides=FAST_MUSCLE))
        fmax = getattr(engine.built.params, f"fmax_{muscle}")
        assert engine.apply({"type": "set_muscle_force", "muscle": muscle, "force": fmax})["force"] == fmax
        settle_muscles(engine)
        assert engine.snapshot(paths=False)["muscles"][muscle] == fmax
        assert engine.apply({"type": "set_muscle_force", "muscle": muscle, "force": 0})["force"] == 0.0
        assert engine.scenario.muscle_forces[muscle] == 0.0

    def test_reported_tension_is_active_plus_passive(self):
        engine = Engine(Scenario.from_preset("full", muscle_forces={"fdp": 5.0}))
        engine.step(200)
        frame = engine.snapshot(paths=False)
        fdp = frame["strings"]["fdp"]
        passive = float(cable_tensions(engine.model, engine.data)[engine.built.strings["fdp"].tendon_id])
        assert fdp["active"] == 5.0 == frame["muscles"]["fdp"]
        assert fdp["passive"] == pytest.approx(passive)
        assert fdp["tension"] == pytest.approx(5.0 + passive)
        assert engine.tensions()["fdp"] == pytest.approx(fdp["tension"])

    def test_force_survives_detach_and_reattach(self):
        engine = Engine(Scenario.from_preset("full", param_overrides=FAST_MUSCLE))
        engine.apply({"type": "set_muscle_force", "muscle": "fds", "force": 6.0})
        settle_muscles(engine)
        engine.apply({"type": "detach", "tissue": "fds"})
        assert "fds" not in engine.snapshot(paths=False)["muscles"]
        with pytest.raises(CommandError, match="not attached"):
            engine.apply({"type": "set_muscle_force", "muscle": "fds", "force": 1.0})
        engine.apply({"type": "attach", "tissue": "fds"})
        assert engine.snapshot(paths=False)["muscles"]["fds"] == 0.0  # 張り付けた直後は 0 から
        settle_muscles(engine)
        assert engine.snapshot(paths=False)["muscles"]["fds"] == 6.0  # 覚えていた指令値へ戻る


class TestAttachDetach:
    def test_attach(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 10.0}))
        engine.step(25)
        engine.drain_events()
        time_before, old_hash = engine.time, engine.built.model_hash
        result = engine.apply({"type": "attach", "tissue": "orl"})
        assert result == {"changed": True, "tissues": [*PRESETS["passive_joints"], "orl"]}
        assert engine.scenario.tissues == result["tissues"]
        assert engine.epoch == 1 and engine.step_count == 25 and engine.time == time_before
        assert "orl" in engine.built.strings and engine.built.model_hash != old_hash
        (event,) = engine.drain_events()
        assert event["type"] == "rebuilt"
        assert (event["added"], event["removed"], event["unwound_turns"]) == (["orl"], [], {})
        assert event["epoch"] == 1 and event["model_hash"] == engine.built.model_hash
        assert event["tissues"] == result["tissues"] and event["step"] == 25

    def test_attach_inserts_in_catalog_order(self):
        engine = Engine(Scenario(tissues=["orl", "fdp"]))
        result = engine.apply({"type": "attach", "tissue": "edc"})
        assert result["tissues"] == ["edc", "orl", "fdp"]
        assert engine.built.model_hash == build_model(Scenario(tissues=["fdp", "edc", "orl"])).model_hash

    def test_attach_is_idempotent(self, engine_fingerprint):
        engine = Engine(Scenario.from_preset("full"))
        engine.step(10)
        engine.drain_events()
        before = engine_fingerprint(engine)
        assert engine.apply({"type": "attach", "tissue": "edc"}) == {"changed": False}
        assert engine_fingerprint(engine) == before
        assert engine.drain_events() == []

    def test_detach(self):
        engine = Engine(Scenario.from_preset("full"))
        engine.drain_events()
        result = engine.apply({"type": "detach", "tissue": "central_slip"})
        assert result["changed"] is True and "central_slip" not in result["tissues"]
        assert "central_slip" not in engine.built.strings
        (event,) = engine.drain_events()
        assert (event["type"], event["added"], event["removed"]) == ("rebuilt", [], ["central_slip"])

    def test_detach_is_idempotent(self, engine_fingerprint):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.drain_events()
        before = engine_fingerprint(engine)
        assert engine.apply({"type": "detach", "tissue": "edc"}) == {"changed": False}  # 既知だが張り付けていない
        assert engine_fingerprint(engine) == before
        assert engine.drain_events() == []

    def test_set_tissues_replaces_the_whole_set(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.drain_events()
        result = engine.apply({"type": "set_tissues", "tissues": ["fdp", "joint_viscosity", "fdp", "edc"]})
        assert result == {"changed": True, "tissues": ["joint_viscosity", "edc", "fdp"]}
        (event,) = engine.drain_events()
        assert event["added"] == ["edc", "fdp"]
        assert event["removed"] == ["volar_plate_mcp", "volar_plate_pip", "volar_plate_dip"]
        # 同じ集合を別の順番で渡しても変更なし
        assert engine.apply({"type": "set_tissues", "tissues": ["edc", "fdp", "joint_viscosity"]}) == {"changed": False}
        assert engine.epoch == 1

    def test_attach_detach_round_trip_restores_the_same_model(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism"))
        original = engine.built.model_hash
        engine.apply({"type": "attach", "tissue": "fdp"})
        assert engine.built.model_hash != original
        engine.apply({"type": "detach", "tissue": "fdp"})
        assert engine.built.model_hash == original  # モデルは組織集合だけで決まり、操作の履歴に依らない
        assert engine.epoch == 2

    def test_attach_that_cannot_be_built_changes_nothing(self, assert_rejected):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.apply({"type": "set_tissue_setting", "tissue": "lateral_slip", "slack_mm": -10.0})  # 未張り付け: 記録のみ
        engine.step(10)
        assert_rejected(engine, {"type": "attach", "tissue": "lateral_slip"}, match="lateral_slip")
        assert engine.epoch == 0

    def test_every_tissue_can_be_attached_one_by_one_and_removed_again(self):
        """カタログ順に 1 つずつ張り付けて全組織にし、逆順に外して裸に戻す。途中で一度も止まらない。"""
        engine = Engine(Scenario(initial_pose_deg={"mcp": 15.0, "pip": 20.0, "dip": 10.0}), EngineConfig(ramp_time=0.01))
        for tissue in PRESETS["full"]:
            assert engine.apply({"type": "attach", "tissue": tissue})["changed"] is True
            assert engine.step(60) == 60
        assert engine.built.model_hash == build_model(Scenario.from_preset("full")).model_hash
        for tissue in reversed(PRESETS["full"]):
            assert engine.apply({"type": "detach", "tissue": tissue})["changed"] is True
            assert engine.step(20) == 20
        assert engine.scenario.tissues == [] and engine.halted is None
        events = engine.drain_events()
        assert len(of_type(events, "rebuilt")) == 2 * len(PRESETS["full"])
        assert not of_type(events, "halted") and not of_type(events, "path_jump")
        assert np.isfinite(engine.state_vector()).all()


class TestTissueSetting:
    def test_setting_on_attached_tissue_rebuilds_without_ramp(self):
        engine = Engine(Scenario.from_preset("full"))
        engine.step(10)
        engine.drain_events()
        orl = engine.built.strings["orl"]
        rest, stiffness, damping = orl.rest_length, orl.stiffness, orl.damping
        result = engine.apply({"type": "set_tissue_setting", "tissue": "orl", "slack_mm": 2.5, "stiffness_scale": 4.0})
        assert result == {"tissue": "orl", "slack_mm": 2.5, "stiffness_scale": 4.0}
        new = engine.built.strings["orl"]
        assert new.rest_length - rest == pytest.approx(2.5e-3, rel=1e-9)
        assert new.stiffness == pytest.approx(4.0 * stiffness)
        assert new.damping == pytest.approx(2.0 * damping)
        assert engine.epoch == 1
        # 調整はすぐ効く（張り付け直しではないので剛性の立ち上げはしない）
        assert engine.model.tendon_stiffness[new.tendon_id] == pytest.approx(4.0 * stiffness)
        assert engine.snapshot(paths=False)["diag"]["ramping"] == []
        (event,) = engine.drain_events()
        assert (event["type"], event["added"], event["removed"]) == ("rebuilt", [], [])
        assert engine.scenario.tissue_settings["orl"].slack_mm == 2.5

    def test_partial_update_keeps_the_other_value(self):
        engine = Engine(Scenario.from_preset("full", tissue_settings={"orl": {"slack_mm": 1.0, "stiffness_scale": 2.0}}))
        assert engine.apply({"type": "set_tissue_setting", "tissue": "orl", "slack_mm": -0.5}) == {
            "tissue": "orl", "slack_mm": -0.5, "stiffness_scale": 2.0}
        assert engine.apply({"type": "set_tissue_setting", "tissue": "orl", "stiffness_scale": 0.5}) == {
            "tissue": "orl", "slack_mm": -0.5, "stiffness_scale": 0.5}

    def test_setting_on_unattached_tissue_only_updates_the_scenario(self, engine_fingerprint):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 20.0}))
        engine.step(30)
        engine.drain_events()
        before = engine_fingerprint(engine)
        result = engine.apply({"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 3.0})
        assert result == {"tissue": "terminal_tendon", "slack_mm": 3.0, "stiffness_scale": 1.0}
        after = engine_fingerprint(engine)
        assert after.pop("scenario") != before.pop("scenario")
        assert after == before  # モデルも積分状態もエポックもそのまま
        assert engine.drain_events() == []
        assert engine.scenario.tissue_settings["terminal_tendon"].slack_mm == 3.0
        # 後で張り付けたときに効く
        engine.apply({"type": "attach", "tissue": "terminal_tendon"})
        plain = build_model(Scenario(tissues=["terminal_tendon"])).strings["terminal_tendon"].rest_length
        assert engine.built.strings["terminal_tendon"].rest_length - plain == pytest.approx(3.0e-3, rel=1e-9)

    @pytest.mark.parametrize(("tissue", "tunable"), [
        ("edc", ()), ("fdp", ()), ("joint_viscosity", ("stiffness_scale",)), ("orl", ("slack_mm", "stiffness_scale"))])
    def test_catalog_declares_which_settings_are_tunable(self, tissue, tunable):
        """筋（能動張力で操作する）には調整値が無く、関節の粘性・弾性には「たるみ」が無い。"""
        assert CATALOG_BY_ID[tissue].tunable == tunable

    @pytest.mark.parametrize(
        ("tissue", "setting"),
        [("edc", {"slack_mm": 5.0}), ("edc", {"stiffness_scale": 3.0}), ("fdp", {"slack_mm": 5.0}),
         ("joint_viscosity", {"slack_mm": 5.0})],
        ids=["edc-slack", "edc-scale", "fdp-slack", "viscosity-slack"],
    )
    def test_setting_that_is_not_tunable_is_rejected(self, busy_engine, assert_rejected, tissue, setting):
        assert_rejected(busy_engine, {"type": "set_tissue_setting", "tissue": tissue, **setting})

    def test_setting_keeps_the_dynamic_state(self):
        engine = Engine(Scenario.from_preset("full", initial_pose_deg={"mcp": 20.0, "pip": 30.0},
                                             muscle_forces={"edc": 3.0}))
        engine.step(50)
        state, time = named_state(engine), engine.time
        engine.apply({"type": "set_tissue_setting", "tissue": "central_slip", "stiffness_scale": 0.5})
        assert named_state(engine) == state
        assert engine.time == time and engine.step_count == 50


class TestOptions:
    def test_timestep_change_keeps_state(self):
        engine = Engine(Scenario.from_preset("full", initial_pose_deg={"mcp": 20.0, "pip": 30.0},
                                             muscle_forces={"edc": 3.0, "fdp": 1.0}))
        engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": 0.002})
        engine.step(50)
        engine.drain_events()
        state, time = named_state(engine), engine.time
        ctrl = dict(engine.snapshot(paths=False)["muscles"])
        result = engine.apply({"type": "set_options", "timestep": 1.0e-4})
        assert result == {
            "integrator": "auto", "timestep": 1.0e-4, "gravity": (0.0, 0.0, -9.81),
            "effective_integrator": "RK4", "effective_timestep": 1.0e-4,
        }
        assert engine.timestep == 1.0e-4 and engine.scenario.options.timestep == 1.0e-4
        assert named_state(engine) == state
        assert engine.time == time and engine.step_count == 50 and engine.epoch == 1
        frame = engine.snapshot(paths=False)
        assert frame["muscles"] == ctrl
        assert frame["joints"]["pip"]["torque_ext"] == 0.002
        assert frame["diag"]["ramping"] == []
        assert types(engine.drain_events()) == ["rebuilt"]
        engine.step(10)
        assert engine.time == pytest.approx(time + 10 * 1.0e-4, rel=1e-12)

    def test_gravity_change(self):
        engine = Engine(Scenario(initial_pose_deg={"mcp": 30.0}))
        engine.apply({"type": "set_options", "gravity": [0.0, 0.0, 0.0]})
        np.testing.assert_array_equal(engine.model.opt.gravity, [0.0, 0.0, 0.0])
        engine.step(200)
        assert engine.joint_angles_deg()["mcp"] == pytest.approx(30.0, abs=1e-12)  # 無重力・静止なら動かない
        engine.apply({"type": "set_options", "gravity": [0.0, 0.0, -9.81]})
        engine.step(200)
        assert engine.joint_angles_deg()["mcp"] > 30.0 + 1.0  # 重力を戻すと掌側（屈曲側）へ落ちる

    def test_auto_integrator_is_re_evaluated(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        assert (engine.built.integrator, engine.timestep) == ("RK4", 2.0e-4)
        engine.drain_events()
        result = engine.apply({"type": "set_options", "timestep": 1.0e-3})  # 最速モード |λ|·dt ≈ 7.4 → 刻みを 1/4 に
        assert (engine.built.integrator, engine.timestep) == ("RK4", 2.5e-4)
        assert engine.scenario.options.timestep == 1.0e-3  # 指定値はそのまま残る
        assert (result["integrator"], result["timestep"]) == ("auto", 1.0e-3)
        assert (result["effective_integrator"], result["effective_timestep"]) == ("RK4", 2.5e-4)
        (event,) = engine.drain_events()
        assert event["timestep"] == 2.5e-4
        scene = engine.scene()
        assert (scene["timestep"], scene["timestep_requested"]) == (2.5e-4, 1.0e-3)
        diag = engine.snapshot(paths=False)["diag"]
        assert (diag["integrator"], diag["timestep"], diag["explicit_limit"]) == ("RK4", 2.5e-4, 2.78)
        t0 = engine.time
        engine.step(10)
        assert engine.time == pytest.approx(t0 + 10 * 2.5e-4)

    def test_auto_integrator_keeps_rk4_for_a_very_coarse_timestep(self):
        """粗い刻みを指定されても、auto は RK4 が安定するまで刻みを細かくする（1 次精度の discrete に逃げない）。"""
        engine = Engine(Scenario.from_preset("full"))
        assert (engine.built.integrator, engine.timestep) == ("RK4", 1.0e-4)
        result = engine.apply({"type": "set_options", "timestep": 5.0e-3})
        assert (engine.built.integrator, engine.timestep) == ("RK4", 7.8125e-5)
        assert (result["timestep"], result["effective_timestep"]) == (5.0e-3, 7.8125e-5)
        assert engine.scene()["warnings"] == []
        assert engine.snapshot(paths=False)["diag"]["stable"] is True

    def test_auto_integrator_falls_back_to_discrete_only_for_extreme_damping(self):
        engine = Engine(Scenario.from_preset("full", param_overrides={"cable_damping_ratio": 50.0}))
        assert (engine.built.integrator, engine.timestep) == ("discrete", 1.0e-4)
        assert engine.snapshot(paths=False)["diag"]["explicit_limit"] is None
        assert any("discrete" in w for w in engine.scene()["warnings"])
        engine.step(2000)
        assert engine.halted is None

    def test_explicit_integrator_beyond_its_limit_is_reported_as_warning(self):
        engine = Engine(Scenario.from_preset("full"))
        engine.drain_events()
        result = engine.apply({"type": "set_options", "integrator": "RK4"})
        assert result["integrator"] == "RK4"
        (event,) = engine.drain_events()
        assert event["integrator"] == "RK4" and len(event["warnings"]) == 1 and "RK4" in event["warnings"][0]
        assert engine.scene()["warnings"] == event["warnings"]
        diag = engine.snapshot(paths=False)["diag"]
        assert diag["explicit_limit"] == 2.78

    def test_options_not_mentioned_are_kept(self):
        engine = Engine(Scenario(options={"integrator": "Euler", "timestep": 1.0e-4, "gravity": [0.0, 1.0, 0.0]}))
        engine.apply({"type": "set_options", "timestep": 5.0e-5})
        opts = engine.scenario.options
        assert (opts.integrator, opts.timestep, opts.gravity) == ("Euler", 5.0e-5, (0.0, 1.0, 0.0))


class TestResetAndLoad:
    def _disturb(self, engine: Engine) -> None:
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 6.0})
        engine.apply({"type": "attach", "tissue": "fdp"})
        engine.apply({"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 2.0})
        engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": 0.003})
        engine.apply({"type": "kick", "joint": "dip", "deg_s": 400.0})
        engine.step(120)

    def test_reset_restores_initial_pose_and_keeps_tissues_and_forces(self):
        scenario = Scenario.from_preset("extensor_mechanism", initial_pose_deg={"mcp": 40.0, "pip": 50.0, "dip": 30.0},
                                        muscle_forces={"edc": 3.0, "intrinsic": 1.0})
        engine = Engine(scenario)
        self._disturb(engine)
        engine.drain_events()
        tissues = list(engine.scenario.tissues)
        assert engine.apply({"type": "reset"}) == {}
        assert (engine.time, engine.step_count, engine.epoch, engine.halted) == (0.0, 0, 3, None)
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 40.0, "pip": 50.0, "dip": 30.0}, abs=1e-12)
        assert not np.any(engine.data.qvel)
        assert engine.scenario.tissues == tissues and "fdp" in tissues  # 張り付けた組織はそのまま
        assert engine.scenario.tissue_settings["terminal_tendon"].slack_mm == 2.0
        frame = engine.snapshot(paths=False)
        assert frame["muscles"] == {"edc": 6.0, "intrinsic": 1.0, "fdp": 0.0}  # 最後に指令した筋力から始まる
        assert frame["joints"]["pip"]["torque_ext"] == 0.0  # 外力トルクはシナリオに含まれないので消える
        assert frame["diag"]["ramping"] == []
        (event,) = engine.drain_events()
        assert event["type"] == "reset" and event["epoch"] == 3 and event["time"] == 0.0

    def test_reset_is_equivalent_to_a_fresh_engine_on_the_current_scenario(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism", initial_pose_deg={"mcp": 40.0, "pip": 50.0}))
        self._disturb(engine)
        engine.apply({"type": "reset"})
        fresh = Engine(engine.scenario)
        assert engine.state_vector().tobytes() == fresh.state_vector().tobytes()
        engine.step(100)
        fresh.step(100)
        assert engine.state_vector().tobytes() == fresh.state_vector().tobytes()

    def test_reset_twice_gives_the_same_state(self):
        engine = Engine(load_scenario("04_full_finger"))
        engine.step(50)
        engine.apply({"type": "reset"})
        first = engine.state_vector().tobytes()
        engine.step(50)
        engine.apply({"type": "reset"})
        assert engine.state_vector().tobytes() == first

    def test_load_scenario_replaces_everything(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism", locked_joints_deg={"mcp": 5.0}))
        self._disturb(engine)
        engine.drain_events()
        new = Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 25.0})
        result = engine.apply({"type": "load_scenario", "scenario": new.model_dump(mode="json")})
        assert result == {"name": "passive_joints"}
        assert engine.scenario == new
        assert (engine.time, engine.step_count, engine.epoch) == (0.0, 0, 3)
        (event,) = engine.drain_events()
        assert event["type"] == "built" and event["tissues"] == list(PRESETS["passive_joints"])
        frame = engine.snapshot(paths=False)
        assert frame["muscles"] == {} and frame["joints"]["mcp"]["locked"] is False
        assert frame["joints"]["pip"]["torque_ext"] == 0.0
        assert engine.state_vector().tobytes() == Engine(new).state_vector().tobytes()

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_load_each_builtin_scenario(self, scenario_id):
        engine = Engine(Scenario.from_preset("bare"))
        scenario = load_scenario(scenario_id)
        engine.apply({"type": "load_scenario", "scenario": scenario.model_dump(mode="json")})
        assert engine.scenario == scenario
        assert engine.step(50) == 50


class TestPoseAndKick:
    def test_set_pose_moves_only_the_named_joints_and_stops_motion(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 10.0, "pip": 20.0, "dip": 5.0}))
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 200.0})
        engine.step(20)
        mcp = engine.joint_angles_deg()["mcp"]
        engine.apply({"type": "set_pose", "pose_deg": {"pip": 45.0, "dip": -10.0}})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": mcp, "pip": 45.0, "dip": -10.0}, abs=1e-12)
        assert not np.any(engine.data.qvel)
        assert engine.step_count == 20 and engine.epoch == 0  # 姿勢の変更はモデルを作り直さない

    def test_set_pose_can_keep_velocity(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "kick", "joint": "pip", "deg_s": 150.0})
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 30.0}, "zero_velocity": False})
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(30.0)
        assert frame["joints"]["pip"]["deg_s"] == pytest.approx(150.0)

    def test_set_pose_accepts_multi_turn_angles(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 750.0, "dip": -1000.0}})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 750.0, "pip": 0.0, "dip": -1000.0})

    def test_set_pose_restarts_the_energy_account_and_is_not_a_path_jump(self):
        engine = Engine(Scenario.from_preset("full", muscle_forces={"edc": 2.0}))
        engine.step(100)
        engine.drain_events()
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 30.0, "pip": 60.0, "dip": 40.0}})
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["since"] == engine.time
        assert energy["residual"] == 0.0 and energy["delta"] == 0.0
        engine.step(50)
        events = engine.drain_events()
        assert not of_type(events, "path_jump")  # 外から姿勢を変えたのは「経路の跳び」ではない
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 0

    def test_set_pose_lets_nodes_follow_to_equilibrium(self):
        """姿勢を変えたら結節点も紐の釣り合い位置へ移る（取り残されて数百 N の張力を持ったりしない）。"""
        engine = Engine(Scenario.from_preset("full"))
        result = engine.apply({"type": "set_pose", "pose_deg": {"mcp": 40.0, "pip": 60.0, "dip": 30.0}})
        node_dofs = sorted(engine.built.node_dof.values())
        assert np.abs(engine.data.qfrc_smooth[node_dofs]).max() < 0.05
        assert max(engine.tensions().values()) < 50.0
        assert result["relaxed"]["converged"] is True
        raw = Engine(Scenario.from_preset("full"), EngineConfig(relax_nodes=False))
        result = raw.apply({"type": "set_pose", "pose_deg": {"mcp": 40.0, "pip": 60.0, "dip": 30.0}})
        assert not result.get("relaxed")  # 釣り合わせを切っていれば何もしない
        assert np.abs(raw.data.qfrc_smooth[node_dofs]).max() > 10.0

    def test_kick_adds_angular_velocity(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "kick", "joint": "pip", "deg_s": 300.0})
        engine.apply({"type": "kick", "joint": "pip", "deg_s": -120.0})
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["pip"]["deg_s"] == pytest.approx(180.0)
        assert frame["joints"]["mcp"]["deg_s"] == 0.0 and frame["joints"]["dip"]["deg_s"] == 0.0
        assert engine.joint_angles_deg() == {"mcp": 0.0, "pip": 0.0, "dip": 0.0}

    @pytest.mark.parametrize("deg_s", [20000.0, -20000.0])
    def test_kick_limit_is_inclusive_and_does_not_trip_the_health_monitor(self, deg_s):
        engine = Engine(Scenario.from_preset("bare", options=ZERO_G))
        for joint in JOINTS:
            engine.apply({"type": "kick", "joint": joint, "deg_s": deg_s})
        assert engine.step(200) == 200
        assert engine.halted is None

    def test_kick_restarts_the_energy_account(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.step(100)
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 500.0})
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["since"] == engine.time and energy["residual"] == 0.0
        engine.step(500)
        assert abs(engine.snapshot(paths=False)["energy"]["residual_rel"]) < 1.0e-7


class TestLockJoint:
    def test_lock_at_current_angle(self):
        engine = Engine(Scenario(initial_pose_deg={"mcp": 25.0, "pip": 10.0}))
        engine.drain_events()
        result = engine.apply({"type": "lock_joint", "joint": "mcp"})
        assert result == pytest.approx({"joint": "mcp", "deg": 25.0, "from_deg": 25.0})
        assert engine.scenario.locked_joints_deg == pytest.approx({"mcp": 25.0})
        assert engine.epoch == 1
        events = engine.drain_events()
        assert types(events) == ["rebuilt"]  # 目標 = 現在角なので「到達」イベントは出ない
        engine.step(1500)  # 0.3 s。保持していなければ重力で大きく屈曲する時間
        frame = engine.snapshot(paths=False)
        assert frame["joints"]["mcp"]["locked"] is True
        assert frame["joints"]["mcp"]["lock_deg"] == pytest.approx(25.0)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(25.0, abs=0.01)
        assert abs(frame["joints"]["pip"]["deg"] - 10.0) > 5.0  # 保持していない関節は振れている
        assert not of_type(engine.drain_events(), "lock_reached")

    def test_lock_torques_balance_gravity(self):
        """3 関節を水平に保持すると、保持トルクは重力トルク（質量 × g × 腕の長さ）とちょうど釣り合う。"""
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0, "pip": 0.0, "dip": 0.0}))
        engine.step(1500)
        p = engine.built.params
        dip = p.dp.mass * G * p.dp.com
        pip = p.mp.mass * G * p.mp.com + p.dp.mass * G * (p.mp.length + p.dp.com)
        mcp = (p.pp.mass * G * p.pp.com + p.mp.mass * G * (p.pp.length + p.mp.com)
               + p.dp.mass * G * (p.pp.length + p.mp.length + p.dp.com))
        joints = engine.snapshot(paths=False)["joints"]
        # 重力は屈曲方向（正）に回そうとするので、支えるトルクは負
        assert joints["mcp"]["lock_torque"] == pytest.approx(-mcp, rel=1e-6)
        assert joints["pip"]["lock_torque"] == pytest.approx(-pip, rel=1e-6)
        assert joints["dip"]["lock_torque"] == pytest.approx(-dip, rel=1e-6)
        for joint in JOINTS:
            assert abs(joints[joint]["deg"]) < 0.01
            assert abs(joints[joint]["deg_s"]) < 1e-6

    @pytest.mark.parametrize("locked", [("mcp",), ("mcp", "pip", "dip"), ("pip",), ("dip",), ("pip", "dip")], ids="+".join)
    def test_holding_accuracy_under_load_matches_soft_constraint_theory(self, locked):
        """0.05 N m の負荷で保持角がどれだけずれるかを、MuJoCo の柔らかい拘束の式から予測して比べる。

        釣り合いでは (A + R) f = a_ref - a0、R = (1-d)/d·diag(A)、a_ref = -k_ref·r、
        k_ref = d/(d_max²·T²·ζ²)。A は拘束空間の逆慣性、a0 は負荷による自由加速度。
        """
        load = 0.05
        engine = Engine(Scenario(locked_joints_deg=dict.fromkeys(locked, 0.0), options=ZERO_G))
        engine.apply({"type": "set_joint_torque", "joint": locked[0], "torque": load})
        engine.step(2000)  # 0.4 s = 拘束の時定数 2 ms の 200 倍
        frame = engine.snapshot(paths=False)

        mass = np.zeros((engine.model.nv, engine.model.nv))
        mujoco.mj_fullM(engine.model, engine.data, mass)
        minv = np.linalg.inv(mass)
        idx = [engine.built.joint_dof[j] for j in locked]
        a = minv[np.ix_(idx, idx)]
        d, timeconst, dampratio = LOCK_SOLIMP[0], LOCK_SOLREF[0], LOCK_SOLREF[1]
        k_ref = d / (LOCK_SOLIMP[1] ** 2 * timeconst**2 * dampratio**2)
        force = np.zeros(len(idx))
        force[0] = -load  # 釣り合いでは保持トルクが負荷を打ち消す
        a0 = minv[idx, engine.built.joint_dof[locked[0]]] * load
        predicted = -((a + (1.0 - d) / d * np.diag(np.diag(a))) @ force + a0) / k_ref

        deviation = math.radians(frame["joints"][locked[0]]["deg"])
        assert deviation == pytest.approx(predicted[0], rel=1e-3)
        assert frame["joints"][locked[0]]["lock_torque"] == pytest.approx(-load, rel=1e-6)
        assert frame["joints"][locked[0]]["torque_ext"] == load
        if "mcp" in locked:  # 設計値: MCP は 0.05 N m で 0.02° 以内
            assert abs(math.degrees(deviation)) < 0.02

    @pytest.mark.parametrize(
        "joint",
        [
            "mcp",
            "pip",
            "dip",
        ],
    )
    def test_single_locked_joint_holds_within_the_documented_accuracy(self, joint):
        """設計値（builder.LOCK_SOLREF の説明）: 0.05 N m の負荷に対する保持角のずれは、いちばん軽い DIP でも 0.013° 程度。

        余裕を見て 0.02° 以内であることを求める。
        """
        engine = Engine(Scenario(locked_joints_deg={joint: 0.0}, options=ZERO_G))
        engine.apply({"type": "set_joint_torque", "joint": joint, "torque": 0.05})
        engine.step(2000)
        assert abs(engine.joint_angles_deg()[joint]) < 0.02

    @pytest.mark.parametrize(("start", "goal", "rate"), [(0.0, 30.0, 300.0), (20.0, -25.0, 450.0)])
    def test_drive_to_target_at_constant_rate(self, start, goal, rate):
        engine = Engine(Scenario(tissues=["joint_viscosity"], initial_pose_deg={"mcp": start}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp"})
        engine.step(50)
        engine.drain_events()
        result = engine.apply({"type": "lock_joint", "joint": "mcp", "deg": goal, "rate_deg_s": rate})
        assert result == pytest.approx({"joint": "mcp", "deg": goal, "from_deg": start})
        assert engine.scenario.locked_joints_deg == {"mcp": goal}
        assert engine.epoch == 1  # 既に保持中なら目標だけ変える（モデルは作り直さない）
        h, sign = engine.timestep, math.copysign(1.0, goal - start)
        expected_steps = abs(goal - start) / (rate * h)
        reached_at, max_lag = None, 0.0
        for n in range(1, int(expected_steps) + 400):
            engine.step(1)
            joint = engine.snapshot(paths=False)["joints"]["mcp"]
            # 目標角は一定角速度で進み、目標で止まる
            ideal = start + sign * min(n * rate * h, abs(goal - start))
            assert joint["lock_deg"] == pytest.approx(ideal, abs=1e-9)
            max_lag = max(max_lag, abs(joint["deg"] - joint["lock_deg"]))
            for event in engine.drain_events():
                assert event["type"] == "lock_reached" and reached_at is None
                assert (event["joint"], event["deg"]) == ("mcp", goal)
                reached_at = n
        assert reached_at is not None and abs(reached_at - expected_steps) < 1.5  # 丸めで ±1 ステップ
        # 追従遅れ: 拘束は目標が動いていることを知らないので、定常で b·V/k = 2·T·ζ²·d_max·V だけ遅れる
        assert max_lag == pytest.approx(2.0 * LOCK_SOLREF[0] * LOCK_SOLIMP[1] * rate, rel=0.05)
        final = engine.snapshot(paths=False)["joints"]["mcp"]
        assert final["deg"] == pytest.approx(goal, abs=0.01)
        assert final["lock_deg"] == pytest.approx(goal, abs=1e-9)
        assert abs(final["deg_s"]) < 1.0

    def test_lock_with_target_on_a_free_joint_starts_from_the_current_angle(self):
        engine = Engine(Scenario(initial_pose_deg={"pip": 40.0}, options=ZERO_G))
        engine.drain_events()
        result = engine.apply({"type": "lock_joint", "joint": "pip", "deg": 10.0, "rate_deg_s": 100.0})
        assert result == pytest.approx({"joint": "pip", "deg": 10.0, "from_deg": 40.0})
        assert engine.snapshot(paths=False)["joints"]["pip"]["lock_deg"] == pytest.approx(40.0)  # まず現在角で掴む
        engine.step(int(30.0 / 100.0 / engine.timestep) + 300)
        events = engine.drain_events()
        assert [t for t in types(events) if t in ("rebuilt", "lock_reached")] == ["rebuilt", "lock_reached"]
        assert engine.joint_angles_deg()["pip"] == pytest.approx(10.0, abs=0.01)

    @pytest.mark.parametrize("integrator", ["auto", "RK4", "discrete", "implicitfast", "Euler"])
    def test_driving_a_lock_does_not_raise_a_false_energy_alarm(self, integrator):
        """保持角を動かす間、拘束力は刻みごとに鋸歯状に変わる。その仕事を積分器に合った形で数えないと、
        O(h) の誤差が「湧いたエネルギー」（energy_created）として誤報される（多段法と 1 段法で数え方が違う）。"""
        engine = Engine(Scenario(initial_pose_deg={"pip": 40.0}, options={**ZERO_G, "integrator": integrator}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 10.0, "rate_deg_s": 100.0})
        engine.step(1700)
        events = engine.drain_events()
        assert of_type(events, "lock_reached")  # 前提: 駆動は最後まで進んだ
        assert not of_type(events, "energy_created")
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["created"] < 1.0e-7  # 運動エネルギー（約 1e-8 J）と同じ桁に収まる。直す前は 1e-5 J

    def test_kinetic_energy_of_a_lock_drive_does_not_depend_on_the_step(self):
        """運動そのものは刻みに依らず収束している。"""
        kinetic = []
        for timestep in (2.0e-4, 1.0e-4):
            engine = Engine(Scenario(initial_pose_deg={"pip": 40.0},
                                     options={**ZERO_G, "timestep": timestep, "integrator": "RK4"}))
            engine.apply({"type": "lock_joint", "joint": "pip", "deg": 10.0, "rate_deg_s": 100.0})
            engine.step(round(0.15 / timestep))
            kinetic.append(engine.snapshot(paths=False)["energy"]["kinetic"])
        assert kinetic[0] == pytest.approx(kinetic[1], rel=5e-3)

    def test_default_rate_is_ninety_degrees_per_second(self):
        engine = Engine(Scenario(locked_joints_deg={"dip": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 9.0})
        engine.step(250)  # 0.05 s × 90°/s = 4.5°
        assert engine.snapshot(paths=False)["joints"]["dip"]["lock_deg"] == pytest.approx(4.5, abs=1e-9)

    def test_relock_without_target_freezes_a_drive_in_progress(self):
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 60.0, "rate_deg_s": 200.0})
        engine.step(500)  # 20° まで来たところ
        result = engine.apply({"type": "lock_joint", "joint": "mcp"})
        assert result["deg"] == pytest.approx(20.0) and result["from_deg"] == pytest.approx(20.0)
        assert engine.scenario.locked_joints_deg == pytest.approx({"mcp": 20.0})
        engine.drain_events()
        engine.step(1000)
        frame = engine.snapshot(paths=False)["joints"]["mcp"]
        assert frame["lock_deg"] == pytest.approx(20.0) and frame["deg"] == pytest.approx(20.0, abs=0.01)
        assert engine.drain_events() == []

    def test_drive_survives_a_rebuild(self):
        """保持角を動かしている途中で組織を張り付けても、駆動は同じ調子で続く。"""
        engine = Engine(Scenario(tissues=["joint_viscosity"], locked_joints_deg={"pip": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 30.0, "rate_deg_s": 300.0})
        engine.step(200)
        engine.apply({"type": "attach", "tissue": "fdp"})
        assert engine.snapshot(paths=False)["joints"]["pip"]["lock_deg"] == pytest.approx(12.0, abs=1e-9)
        engine.step(100)
        assert engine.snapshot(paths=False)["joints"]["pip"]["lock_deg"] == pytest.approx(18.0, abs=1e-9)
        engine.step(600)
        assert of_type(engine.drain_events(), "lock_reached")
        assert engine.joint_angles_deg()["pip"] == pytest.approx(30.0, abs=0.02)

    def test_model_hash_follows_a_lock_added_by_command(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 20.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "pip"})
        assert engine.built.model_hash == build_model(engine.scenario).model_hash
        assert engine.scene()["model_hash"] == engine.built.model_hash

    def test_model_hash_follows_a_lock_retarget(self):
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 30.0, "rate_deg_s": 3600.0})
        engine.step(100)
        assert of_type(engine.drain_events(), "lock_reached")
        fresh = build_model(engine.scenario)
        np.testing.assert_allclose(engine.model.eq_data, fresh.model.eq_data, atol=1e-12)  # モデルの中身は同じ
        assert engine.built.model_hash == fresh.model_hash

    def test_unlock(self):
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0}))
        engine.step(200)
        assert engine.joint_angles_deg()["mcp"] == pytest.approx(0.0, abs=0.01)
        engine.drain_events()
        assert engine.apply({"type": "unlock_joint", "joint": "mcp"}) == {"changed": True}
        assert engine.scenario.locked_joints_deg == {}
        assert types(engine.drain_events()) == ["rebuilt"]
        frame = engine.snapshot(paths=False)["joints"]["mcp"]
        assert frame["locked"] is False and frame["lock_deg"] is None and frame["lock_torque"] == 0.0
        engine.step(500)
        assert engine.joint_angles_deg()["mcp"] > 5.0  # 放すと重力で屈曲側へ落ちる
        assert engine.data.nefc == 0  # 拘束はもう計算に関与しない

    def test_unlock_of_a_free_joint_is_a_no_op(self, engine_fingerprint):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.step(10)
        before = engine_fingerprint(engine)
        assert engine.apply({"type": "unlock_joint", "joint": "pip"}) == {"changed": False}
        assert engine_fingerprint(engine) == before

    def test_unlock_during_a_drive_cancels_it(self):
        engine = Engine(Scenario(tissues=["joint_viscosity"], locked_joints_deg={"mcp": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 90.0, "rate_deg_s": 90.0})
        engine.step(100)
        engine.apply({"type": "unlock_joint", "joint": "mcp"})
        engine.drain_events()
        engine.step(3000)
        assert not of_type(engine.drain_events(), "lock_reached")
        assert engine.joint_angles_deg()["mcp"] < 45.0  # 駆動は止まり、粘性で減速していくだけ

    def test_reset_starts_a_locked_joint_at_its_goal(self):
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0}, options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 45.0, "rate_deg_s": 90.0})
        engine.step(100)
        engine.apply({"type": "reset"})
        frame = engine.snapshot(paths=False)["joints"]["mcp"]
        assert frame["deg"] == pytest.approx(45.0) and frame["lock_deg"] == pytest.approx(45.0)
        engine.drain_events()
        engine.step(100)
        assert engine.drain_events() == []  # 駆動は残っていない

    def test_lock_holds_against_muscle_tension_with_the_analytic_torque(self):
        """MCP を保持して EDC を引く: 保持トルク = 張力 × 伸筋腱のモーメントアーム（ドラム半径 9 mm）。"""
        force = 30.0
        engine = Engine(Scenario(tissues=["edc"], locked_joints_deg={"mcp": 0.0}, muscle_forces={"edc": force},
                                 options=ZERO_G))
        engine.step(3000)
        frame = engine.snapshot(paths=False)
        r_ext = engine.built.params.mcp.r_ext
        assert frame["strings"]["edc"]["active"] == force
        assert frame["joints"]["mcp"]["lock_torque"] == pytest.approx(force * r_ext, rel=0.01)  # 伸展を止める = 屈曲方向
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(0.0, abs=0.1)

    def test_flexor_tension_is_carried_by_all_three_locks(self):
        """3 関節を保持して FDP を引く: 各保持トルク = -張力 × その関節でのモーメントアーム。"""
        engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg=dict.fromkeys(JOINTS, 0.0),
                                 muscle_forces={"fdp": 8.0}, options=ZERO_G))
        engine.step(1500)
        frame = engine.snapshot(paths=False)
        tension = frame["strings"]["fdp"]["tension"]
        assert tension == pytest.approx(8.0 + engine.built.params.tone_fdp, rel=0.01)  # 能動 + 安静時トーン
        jac = tendon_jacobian(engine.model, engine.data)[engine.built.strings["fdp"].tendon_id]
        for joint in JOINTS:
            arm = jac[engine.built.joint_dof[joint]]
            assert arm < 0.0  # 屈曲で縮む = 屈曲モーメント
            assert frame["joints"][joint]["lock_torque"] == pytest.approx(tension * arm, rel=1e-5)


class TestExternalTorque:
    def test_torque_is_reported_and_persists_across_rebuilds(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        assert engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": -0.004}) == {}
        engine.step(10)
        engine.apply({"type": "attach", "tissue": "edc"})
        engine.apply({"type": "set_options", "timestep": 1.0e-4})
        joints = engine.snapshot(paths=False)["joints"]
        assert joints["pip"]["torque_ext"] == -0.004
        assert joints["mcp"]["torque_ext"] == 0.0 and joints["dip"]["torque_ext"] == 0.0

    @pytest.mark.parametrize("torque", [5.0, -5.0, 0.0])
    def test_range_is_inclusive(self, torque):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "set_joint_torque", "joint": "mcp", "torque": torque})
        assert engine.snapshot(paths=False)["joints"]["mcp"]["torque_ext"] == torque

    def test_torque_against_capsular_spring_gives_hookean_deflection(self):
        """関節包の弾性（k = 0.010 N m/rad）に 1 mN m を掛けると DIP は Δθ = τ/k = 0.1 rad だけ屈曲する。

        外力のした仕事 τ·Δθ のうち半分がばねに蓄えられ、半分が粘性で散逸する（準静的でない一定荷重）。
        """
        torque = 1.0e-3
        engine = Engine(Scenario(tissues=["joint_viscosity", "joint_elasticity"],
                                 initial_pose_deg={"mcp": 30.0, "pip": 35.0, "dip": 15.0}, options=ZERO_G))
        p = engine.built.params
        assert engine.joint_angles_deg() == pytest.approx(dict(zip(JOINTS, p.joint_rest_deg, strict=True)))
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": torque})
        engine.step(5000)
        frame = engine.snapshot(paths=False)
        deflection = torque / p.joint_stiffness[2]
        assert frame["joints"]["dip"]["deg"] == pytest.approx(15.0 + math.degrees(deflection), rel=1e-6)
        assert frame["joints"]["mcp"]["deg"] == pytest.approx(30.0, abs=1e-4)
        assert frame["joints"]["pip"]["deg"] == pytest.approx(35.0, abs=1e-4)
        energy = frame["energy"]
        assert energy["work_applied"] == pytest.approx(torque * deflection, rel=1e-6)
        assert energy["delta"] == pytest.approx(0.5 * torque * deflection, rel=1e-6)
        assert energy["work_damper"] == pytest.approx(-0.5 * torque * deflection, rel=1e-3)
        assert abs(energy["residual"]) < 1.0e-3 * torque * deflection


# ============================================================================ 4. 物理まわりの配管
class TestRebuildStateTransfer:
    def test_state_is_carried_over_by_name(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism", initial_pose_deg={"mcp": 30.0, "pip": 40.0, "dip": 20.0},
                                             muscle_forces={"edc": 3.0, "intrinsic": 1.0}))
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 0.002})
        engine.apply({"type": "kick", "joint": "pip", "deg_s": 250.0})
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 9.0})
        engine.step(60)  # 筋力は指令値へ向かう途中
        state, time, step_count = named_state(engine), engine.time, engine.step_count
        edc_now = engine.snapshot(paths=False)["muscles"]["edc"]
        assert 3.0 < edc_now < 9.0 and all(v != 0.0 for _, v in state.values())
        nq_before = engine.model.nq

        engine.apply({"type": "attach", "tissue": "fdp"})  # アクチュエータが 1 つ増える（自由度は同じ）
        assert engine.model.nq == nq_before and engine.model.nu == 3
        assert named_state(engine) == state
        assert engine.time == time and engine.step_count == step_count
        frame = engine.snapshot(paths=False)
        assert frame["muscles"] == {"edc": edc_now, "intrinsic": 1.0, "fdp": 0.0}
        assert frame["joints"]["dip"]["torque_ext"] == 0.002
        # 途中だった筋力の立ち上がりは、作り直した後も同じ指令値へ続く
        engine.step(40)
        tau, h = muscle_tau(engine), engine.timestep
        assert engine.snapshot(paths=False)["muscles"]["edc"] == pytest.approx(
            9.0 + (edc_now - 9.0) * math.exp(-40 * h / tau), rel=1e-9)

    def test_removed_nodes_disappear_and_new_nodes_start_at_reference(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism", initial_pose_deg={"mcp": 30.0, "pip": 40.0, "dip": 20.0}))
        engine.step(40)
        state = named_state(engine)
        assert state["rail_T"][0] != 0.0
        # 結節点 T を使う組織を全部外す
        for tissue in ("lateral_band", "terminal_tendon", "orl"):
            engine.apply({"type": "detach", "tissue": tissue})
        after = named_state(engine)
        assert set(after) == set(state) - {"rail_T"}
        assert after == {k: v for k, v in state.items() if k != "rail_T"}
        # 張り付け直すと T は基準位置・速度 0 で生まれる（他の座標はそのまま）
        engine.apply({"type": "attach", "tissue": "terminal_tendon"})
        again = named_state(engine)
        assert again["rail_T"] == (0.0, 0.0)
        assert {k: v for k, v in again.items() if k != "rail_T"} == after
        assert engine.snapshot(paths=False)["nodes"]["T"]["x_mm"] == pytest.approx(engine.built.nodes["T"].x0 * 1e3)

    def test_rebuild_restarts_the_energy_account(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 20.0}))
        engine.step(100)
        engine.apply({"type": "attach", "tissue": "joint_elasticity"})
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["since"] == engine.time
        assert energy["delta"] == 0.0 and energy["residual"] == 0.0


class TestSoftAttach:
    RAMP = 0.01  # s（刻み 0.1 ms で 100 ステップ）
    STEP = 1.0e-4  # 索を張り付けても自動の細分化（auto）が働かない刻み。ステップ数で数える試験なので固定する

    def _engine(self, **kw) -> Engine:
        scenario = Scenario.from_preset(
            "passive_joints", initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0}, options={"timestep": self.STEP}, **kw)
        engine = Engine(scenario, EngineConfig(ramp_time=self.RAMP))
        assert engine.timestep == self.STEP
        engine.step(50)
        engine.drain_events()
        return engine

    def test_ramp_follows_time_when_the_attach_refines_the_timestep(self):
        """既定の刻み（0.2 ms）で硬い索を張り付けると、auto は刻みを 0.1 ms に細かくする。立ち上げは時間で進む。"""
        scenario = Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 20.0, "pip": 30.0, "dip": 20.0})
        engine = Engine(scenario, EngineConfig(ramp_time=self.RAMP))
        assert engine.timestep == 2.0e-4
        engine.step(50)
        t0 = engine.time
        engine.apply({"type": "attach", "tissue": "central_slip"})
        assert engine.timestep == 1.0e-4 and engine.scenario.options.timestep == 2.0e-4
        assert engine.time == t0  # 作り直しても時刻は進まない
        string = engine.built.strings["central_slip"]
        engine.step(51)  # 51 回目のステップは t0 + 50·h = t0 + RAMP/2 の値で積分される
        assert engine.model.tendon_stiffness[string.tendon_id] == pytest.approx(string.stiffness * smoothstep(0.5), rel=1e-6)
        engine.step(60)
        assert engine.model.tendon_stiffness[string.tendon_id] == string.stiffness
        assert engine.time == pytest.approx(t0 + 111 * 1.0e-4)
        engine.apply({"type": "detach", "tissue": "central_slip"})
        assert engine.timestep == 2.0e-4  # 外せば元の刻みに戻る

    @pytest.mark.parametrize(
        ("start", "tissue"),
        [("passive_joints", "central_slip"), ("passive_joints", "edc"), ("bare", "volar_plate_dip"), ("extensor_mechanism", "fdp")],
    )
    def test_ramp_work_is_booked_as_external_work_not_as_created_energy(self, start, tissue):
        """伸びた索の剛性を立ち上げると、ばねの位置エネルギーが ½·Δk·(伸び)² ずつ増える。

        これは張り付けという操作がした仕事なので外からの仕事として数え、「エネルギーが湧いた」とは報告しない。
        """
        engine = Engine(Scenario.from_preset(start, initial_pose_deg={"mcp": 20.0, "pip": 60.0, "dip": 40.0}))
        engine.step(round(0.3 / engine.timestep))
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": tissue})
        engine.step(round(0.19 / engine.timestep))  # 既定の立ち上げ時間 0.2 s の終わり近く
        assert engine.snapshot(paths=False)["diag"]["ramping"]
        energy = engine.snapshot(paths=False)["energy"]
        assert energy["work_applied"] > 0.0  # 立ち上げの仕事が入っている（外力は掛けていない）
        assert energy["created_rel"] < 1.0e-6
        engine.step(round(0.05 / engine.timestep))
        events = engine.drain_events()
        assert of_type(events, "ramp_done") and not of_type(events, "energy_created")

    def test_stiffness_rises_from_zero_along_smoothstep(self):
        """張り付けた索の剛性は k·s(u), u = (t - t0)/ramp, s = 3u² - 2u³。減衰は c·√s（減衰比を一定に保つ）。"""
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "central_slip"})
        string = engine.built.strings["central_slip"]
        tid, k, c, h = string.tendon_id, string.stiffness, string.damping, engine.timestep
        assert engine.model.tendon_stiffness[tid] == 0.0 and engine.model.tendon_damping[tid] == 0.0
        frame = engine.snapshot(paths=False)
        assert frame["strings"]["central_slip"]["ramp"] is True and frame["diag"]["ramping"] == ["central_slip"]
        assert frame["strings"]["central_slip"]["tension"] == 0.0
        previous = 0.0
        ramp_done = []
        for n in range(1, 111):
            engine.step(1)
            # n 回目のステップは、開始時刻 t0 + (n-1)·h での値を使って積分される。自動（auto）がそのステップを
            # k 回に分けたときは小刻みごとに値を進めるので、モデルに残るのは最後の小刻みの開始時刻での値
            sub = engine.substeps
            assert sub in (1, 2)  # 張っていく索が速く伸びる 1〜2 ステップだけ、半分に分けることがある
            s = smoothstep((n - 1 + (sub - 1) / sub) * h / self.RAMP)
            assert engine.model.tendon_stiffness[tid] == pytest.approx(k * s, rel=1e-6, abs=1e-9 * k), n
            assert engine.model.tendon_damping[tid] == pytest.approx(c * math.sqrt(s), rel=1e-6, abs=1e-9 * c), n
            assert engine.model.tendon_stiffness[tid] >= previous  # 単調に立ち上がる
            previous = float(engine.model.tendon_stiffness[tid])
            ramp_done += [(n, e) for e in engine.drain_events() if e["type"] == "ramp_done"]
        assert engine.model.tendon_stiffness[tid] == k and engine.model.tendon_damping[tid] == c  # 最後は公称値ちょうど
        assert len(ramp_done) == 1
        n_done, event = ramp_done[0]
        assert abs(n_done - (self.RAMP / h + 1)) <= 1
        assert event["strings"] == ["central_slip"]
        frame = engine.snapshot(paths=False)
        assert frame["strings"]["central_slip"]["ramp"] is False and frame["diag"]["ramping"] == []

    def test_rail_end_reins_of_a_new_node_are_not_ramped(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "central_slip"})  # 結節点 H とその係留索も新しく生まれる
        for name in ("rein_H_lo", "rein_H_hi"):
            string = engine.built.strings[name]
            assert engine.model.tendon_stiffness[string.tendon_id] == string.stiffness
        assert engine.snapshot(paths=False)["diag"]["ramping"] == ["central_slip"]

    def test_already_attached_tissues_keep_full_stiffness(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "orl"})
        for joint in JOINTS:
            string = engine.built.strings[f"volar_plate_{joint}"]
            assert engine.model.tendon_stiffness[string.tendon_id] == string.stiffness

    def test_attach_in_a_strained_pose_produces_no_tension_shock(self):
        """PIP 60° 屈曲位で中央索を張り付けると 5·(π/3) = 5.24 mm 伸びた状態で生まれる。

        いきなり公称剛性なら 5e4 × 5.24e-3 = 262 N の衝撃になるが、ソフトアタッチでは 0 N から始まる。
        """
        stretch = 5.0e-3 * math.radians(60.0)
        soft = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 60.0}), EngineConfig(ramp_time=0.2))
        soft.apply({"type": "attach", "tissue": "central_slip"})
        info = soft.snapshot(paths=False)["strings"]["central_slip"]
        assert info["stretch_mm"] == pytest.approx(stretch * 1e3, rel=1e-9)
        assert info["taut"] is True and info["tension"] == 0.0

        hard = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 60.0}), EngineConfig(ramp_time=0.0))
        hard.apply({"type": "attach", "tissue": "central_slip"})
        info = hard.snapshot(paths=False)["strings"]["central_slip"]
        assert info["ramp"] is False
        assert info["tension"] == pytest.approx(5.0e4 * stretch, rel=1e-9)
        assert not of_type(hard.drain_events(), "ramp_done")

    def test_tension_grows_gradually_during_the_ramp(self):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"pip": 60.0}),
                        EngineConfig(ramp_time=0.2))
        engine.apply({"type": "lock_joint", "joint": "pip"})
        engine.apply({"type": "attach", "tissue": "central_slip"})
        peak = 0.0
        for _ in range(20):
            engine.step(10)
            peak = max(peak, engine.snapshot(paths=False)["strings"]["central_slip"]["tension"])
        # 0.04 s（立ち上げの 20%）では s = 0.104。結節点が動いて張力を逃がすので 262 N の 1 割にも届かない
        assert 0.0 < peak < 0.104 * 262.0

    def test_muscle_passive_spring_is_ramped_too(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "edc"})
        string = engine.built.strings["edc"]
        assert engine.model.tendon_stiffness[string.tendon_id] == 0.0
        assert engine.snapshot(paths=False)["strings"]["edc"]["ramp"] is True
        engine.step(110)
        assert engine.model.tendon_stiffness[string.tendon_id] == string.stiffness
        assert of_type(engine.drain_events(), "ramp_done")[0]["strings"] == ["edc"]

    def test_detach_during_ramp_cancels_it(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "orl"})
        engine.step(30)
        engine.drain_events()
        engine.apply({"type": "detach", "tissue": "orl"})
        assert engine.snapshot(paths=False)["diag"]["ramping"] == []
        engine.step(200)
        events = engine.drain_events()
        assert not of_type(events, "ramp_done")  # 立ち上げ中だった索はもう無い
        assert "orl" not in engine.built.strings and engine.halted is None

    def test_overlapping_ramps_keep_their_own_start_times(self):
        engine = self._engine()
        h = engine.timestep
        engine.apply({"type": "attach", "tissue": "orl"})
        engine.step(40)
        engine.apply({"type": "attach", "tissue": "terminal_tendon"})  # orl の立ち上げ途中でもう 1 本
        assert engine.snapshot(paths=False)["diag"]["ramping"] == ["orl", "terminal_tendon"]
        orl, tt = engine.built.strings["orl"], engine.built.strings["terminal_tendon"]
        # 作り直した直後も orl は 40 ステップぶん進んだ値のまま（0 からやり直さない）
        assert engine.model.tendon_stiffness[orl.tendon_id] == pytest.approx(orl.stiffness * smoothstep(40 * h / self.RAMP), rel=1e-6)
        assert engine.model.tendon_stiffness[tt.tendon_id] == 0.0
        engine.drain_events()
        engine.step(30)
        assert engine.model.tendon_stiffness[orl.tendon_id] == pytest.approx(
            orl.stiffness * smoothstep(69 * h / self.RAMP), rel=1e-6)
        assert engine.model.tendon_stiffness[tt.tendon_id] == pytest.approx(
            tt.stiffness * smoothstep(29 * h / self.RAMP), rel=1e-6)
        engine.step(40)  # orl は完了、終止腱はまだ途中
        assert engine.snapshot(paths=False)["diag"]["ramping"] == ["terminal_tendon"]
        assert engine.model.tendon_stiffness[orl.tendon_id] == orl.stiffness
        assert not of_type(engine.drain_events(), "ramp_done")  # 全部終わるまで完了イベントは出ない
        engine.step(40)
        (done,) = of_type(engine.drain_events(), "ramp_done")
        assert done["strings"] == ["terminal_tendon"]
        assert engine.model.tendon_stiffness[tt.tendon_id] == tt.stiffness

    def test_setting_change_during_ramp_continues_towards_the_new_stiffness(self):
        engine = self._engine()
        h = engine.timestep
        engine.apply({"type": "attach", "tissue": "orl"})
        engine.step(50)
        engine.apply({"type": "set_tissue_setting", "tissue": "orl", "stiffness_scale": 2.0})
        orl = engine.built.strings["orl"]
        assert orl.stiffness == pytest.approx(2.0 * engine.built.params.k_orl)
        assert engine.model.tendon_stiffness[orl.tendon_id] == pytest.approx(orl.stiffness * smoothstep(50 * h / self.RAMP), rel=1e-6)
        engine.step(60)
        assert engine.model.tendon_stiffness[orl.tendon_id] == orl.stiffness

    def test_energy_account_restarts_when_the_ramp_completes(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "orl"})
        engine.step(130)
        (done,) = of_type(engine.drain_events(), "ramp_done")
        assert engine.snapshot(paths=False)["energy"]["since"] == pytest.approx(done["time"])

    def test_reset_cancels_ramps(self):
        engine = self._engine()
        engine.apply({"type": "attach", "tissue": "orl"})
        engine.step(10)
        engine.apply({"type": "reset"})
        orl = engine.built.strings["orl"]
        assert engine.model.tendon_stiffness[orl.tendon_id] == orl.stiffness
        assert engine.snapshot(paths=False)["diag"]["ramping"] == []


def principal_deg(deg: float) -> float:
    """角度の主値（-180°, 180°]。"""
    return math.degrees(math.remainder(math.radians(deg), 2.0 * math.pi))


class TestTurnUnwinding:
    """何周も回った関節の扱い。

    周回を「覚えている」要素（ドラムに巻く索・線形の関節ばね）が無い関節では、角度の周回数に物理的な意味が無い。
    そういう関節は、組織を張り付ける（モデルを作り直す）ときに主値へ畳む。覚えている要素がある関節は畳まない。
    逆に、覚えている要素がある関節へ外から多周回の角度を与えること（set_pose・初期姿勢）はできず、主値に直される。
    """

    def _spin_mcp_past_one_turn(self, engine: Engine) -> None:
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 20000.0})
        while engine.joint_angles_deg()["mcp"] < 400.0:
            assert engine.step(25) == 25
            assert engine.step_count < 2000, "MCP が 1 周を超えなかった"

    def test_joints_without_turn_holding_elements_are_folded(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 750.0, "pip": -400.0, "dip": 170.0}})
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 33.0})
        body_pos = engine.snapshot(paths=False)["body_pos"]
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "volar_plate_pip"})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 30.0, "pip": -40.0, "dip": 170.0}, abs=1e-9)
        (event,) = engine.drain_events()
        assert event["unwound_turns"] == {"mcp": 2, "pip": -1}  # 主値の範囲内だった DIP は載らない
        # 畳んでも見た目（各骨の位置）と速度は変わらない
        frame = engine.snapshot(paths=False)
        np.testing.assert_allclose(frame["body_pos"], body_pos, atol=2e-6)
        assert frame["joints"]["mcp"]["deg_s"] == pytest.approx(33.0)

    def test_joint_wound_around_a_drum_keeps_its_turns(self):
        """伸筋腱（EDC）は MCP 背側のドラムに巻き付く。MCP を 1 周以上屈曲させた（腱を巻き取った）状態で

        モデルを作り直しても MCP は畳まれない。何も付いていない PIP・DIP だけが主値に畳まれる。
        """
        engine = Engine(Scenario(tissues=["edc"], options=ZERO_G))
        assert engine.built.turn_holding == {"mcp"}
        engine.apply({"type": "set_pose", "pose_deg": {"pip": 750.0, "dip": -400.0}})
        self._spin_mcp_past_one_turn(engine)
        assert engine.halted is None
        before, state = engine.joint_angles_deg(), named_state(engine)
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "joint_viscosity"})
        after = engine.joint_angles_deg()
        assert after["mcp"] == before["mcp"] and after["mcp"] > 400.0
        expected_turns = {}
        for joint in ("pip", "dip"):
            assert after[joint] == pytest.approx(principal_deg(before[joint]), abs=1e-9)
            expected_turns[joint] = round((before[joint] - after[joint]) / 360.0)
        assert expected_turns["pip"] != 0 and expected_turns["dip"] != 0  # 前提: 実際に畳まれた
        (event,) = engine.drain_events()
        assert event["unwound_turns"] == expected_turns
        # 速度と結節点は元のまま
        now = named_state(engine)
        assert {k: v[1] for k, v in now.items()} == {k: v[1] for k, v in state.items()}
        assert now["rail_H"] == state["rail_H"]

    def test_joint_with_a_capsular_spring_keeps_its_turns(self):
        """線形の関節ばねは何周ぶん巻かれたかを覚えている（1 周ごとに復元トルクが増える）ので畳めない。"""
        engine = Engine(Scenario(tissues=["joint_elasticity"], options=ZERO_G,
                                 initial_pose_deg={"mcp": 30.0, "pip": 35.0, "dip": 15.0}))
        assert engine.built.turn_holding == set(JOINTS)
        self._spin_mcp_past_one_turn(engine)
        state = named_state(engine)
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "joint_viscosity"})
        assert named_state(engine) == state
        assert engine.drain_events()[0]["unwound_turns"] == {}
        # ばねは巻かれた分だけ強く戻そうとしている: τ = -k·(θ - θ_rest)
        p = engine.built.params
        wound = math.radians(engine.joint_angles_deg()["mcp"] - p.joint_rest_deg[0])
        assert wound > 2.0 * math.pi
        dof = engine.built.joint_dof["mcp"]
        assert float(engine.data.qfrc_spring[dof]) == pytest.approx(-p.joint_stiffness[0] * wound, rel=1e-9)

    def test_imposed_pose_is_folded_on_turn_holding_joints(self):
        """ドラムに索が巻いてある関節を「400° 屈曲」に置くことは、索を 1 周ぶん巻き取ることを意味し取り得ない。"""
        engine = Engine(Scenario(tissues=["volar_plate_pip"]))
        assert engine.built.turn_holding == {"pip"}
        result = engine.apply({"type": "set_pose", "pose_deg": {"mcp": 750.0, "pip": 400.0, "dip": -540.0}})
        assert result["unwound_turns"] == {"pip": 1}
        # 何も付いていない MCP・DIP は与えた値のまま
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 750.0, "pip": 40.0, "dip": -540.0}, abs=1e-9)
        # 主値の範囲内なら何も畳まない
        result = engine.apply({"type": "set_pose", "pose_deg": {"pip": -170.0}})
        assert result["unwound_turns"] == {}
        assert engine.joint_angles_deg()["pip"] == pytest.approx(-170.0)

    def test_initial_pose_is_folded_on_turn_holding_joints(self):
        scenario = Scenario(tissues=["joint_elasticity"], initial_pose_deg={"mcp": 750.0, "pip": -400.0, "dip": 1000.0})
        engine = Engine(scenario)
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 30.0, "pip": -40.0, "dip": -80.0}, abs=1e-9)
        (built,) = engine.drain_events()
        assert built["unwound_turns"] == {"mcp": 2, "pip": -1, "dip": 3}
        assert engine.scenario.initial_pose_deg == scenario.initial_pose_deg  # シナリオ自体は書き換えない
        engine.step(20)
        engine.apply({"type": "reset"})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 30.0, "pip": -40.0, "dip": -80.0}, abs=1e-9)
        assert of_type(engine.drain_events(), "reset")[0]["unwound_turns"] == {"mcp": 2, "pip": -1, "dip": 3}

    def test_chord_only_tissues_do_not_hold_turns(self):
        engine = Engine(Scenario(tissues=["fdp", "fds", "lateral_band"]))
        assert engine.built.turn_holding == set()
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 365.0, "pip": 725.0, "dip": -355.0}})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 365.0, "pip": 725.0, "dip": -355.0})
        lengths = {n: v["length_mm"] for n, v in engine.snapshot(paths=False)["strings"].items()}
        engine.apply({"type": "attach", "tissue": "joint_viscosity"})
        assert engine.joint_angles_deg() == pytest.approx({"mcp": 5.0, "pip": 5.0, "dip": 5.0}, abs=1e-9)
        # 弦は 2π 周期なので、畳んでも腱長は変わらない（だから畳んでよい）
        after = {n: v["length_mm"] for n, v in engine.snapshot(paths=False)["strings"].items()}
        assert after == pytest.approx(lengths, abs=1e-9)

    def test_lock_does_not_hold_turns_on_a_tissue_free_joint(self):
        """関節の保持は周回を保持しない: 組織の無い関節を 750° で保持しても、それは 30° と同じ姿勢。

        保持角も関節角と一緒に畳む（畳まないと、そこへ張り付けた索が 2 周ぶん巻き付いた状態で生まれる）。
        """
        engine = Engine(Scenario.from_preset("bare", options=ZERO_G))
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 750.0, "pip": 750.0}})
        result = engine.apply({"type": "lock_joint", "joint": "mcp"})
        events = engine.drain_events()
        assert of_type(events, "rebuilt")[0]["unwound_turns"] == {"mcp": 2, "pip": 2}
        assert result["deg"] == pytest.approx(30.0, abs=1e-9) and result["from_deg"] == pytest.approx(30.0, abs=1e-9)
        frame = engine.snapshot(paths=False)["joints"]
        assert frame["mcp"]["deg"] == pytest.approx(30.0, abs=1e-9)
        assert frame["mcp"]["lock_deg"] == pytest.approx(30.0, abs=1e-9)
        assert frame["mcp"]["lock_goal_deg"] == pytest.approx(30.0, abs=1e-9)
        assert engine.scenario.locked_joints_deg == {"mcp": pytest.approx(30.0, abs=1e-9)}
        assert frame["pip"]["deg"] == pytest.approx(30.0, abs=1e-9)
        engine.step(300)
        assert engine.joint_angles_deg()["mcp"] == pytest.approx(30.0, abs=0.01)
        # 保持角はモデルの一部: 畳んだ後のモデルは、いまのシナリオから作り直したものと同じ
        assert engine.built.model_hash == build_model(engine.scenario).model_hash

    def test_attaching_a_tendon_to_a_joint_held_many_turns_away_gives_no_shock(self):
        """何周も回って止まった関節を「いまの角度で保持」してから索を張り付けても、巻き付いた状態では生まれない。

        以前は保持した関節を畳まなかったので、21 周回った PIP を保持して中央索を張ると 13 kN の張力が出て停止した。
        """
        engine = Engine(Scenario.from_preset("bare", options=ZERO_G))
        engine.apply({"type": "set_pose", "pose_deg": {"pip": -7580.9}})
        engine.apply({"type": "lock_joint", "joint": "pip"})
        engine.apply({"type": "attach", "tissue": "central_slip"})
        peak = 0.0
        for _ in range(60):
            engine.step(50)
            peak = max(peak, engine.tensions()["central_slip"])
        assert engine.halted is None
        assert peak < 5.0
        assert abs(engine.joint_angles_deg()["pip"]) < 180.0
        assert not of_type(engine.drain_events(), "path_jump")

    def test_fold_keeps_the_remaining_distance_of_a_lock_drive(self):
        """駆動途中の保持角を畳んでも、目標までの残りの角度は変わらない（保持角と目標を同じ周回数だけずらす）。"""
        engine = Engine(Scenario.from_preset("bare", options=ZERO_G))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 900.0, "rate_deg_s": 900.0})
        engine.step(round(0.5 / engine.timestep))  # 450° まで来たところ
        before = engine.snapshot(paths=False)["joints"]["mcp"]
        assert before["lock_deg"] == pytest.approx(450.0, abs=0.5) and before["lock_goal_deg"] == 900.0
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "joint_viscosity"})  # 周回を保持しない組織
        # 見るのは駆動している MCP だけ。自由な PIP・DIP は駆動の反動で振り回されて何周もするので、一緒に畳まれる
        assert engine.drain_events()[0]["unwound_turns"]["mcp"] == 1
        after = engine.snapshot(paths=False)["joints"]["mcp"]
        assert after["lock_deg"] == pytest.approx(before["lock_deg"] - 360.0, abs=1e-9)
        assert after["lock_goal_deg"] == pytest.approx(540.0)
        assert after["lock_goal_deg"] - after["lock_deg"] == pytest.approx(before["lock_goal_deg"] - before["lock_deg"], abs=1e-9)
        engine.step(round(0.6 / engine.timestep))
        (reached,) = of_type(engine.drain_events(), "lock_reached")
        assert reached["deg"] == pytest.approx(540.0)

    def test_locked_joint_with_a_turn_holding_tissue_keeps_its_turns(self):
        """関節ばね（線形で周期性が無い）が付いた関節は、保持していてもいなくても畳まない。

        ばねの付いた関節へ set_pose で多周回の角度を与えると、その時点で主値に直される（上のテスト）。
        ここでは実際に 1 周を超えるまで回してから、その角度で保持する。
        """
        engine = Engine(Scenario(tissues=["joint_elasticity"], options=ZERO_G,
                                 initial_pose_deg={"mcp": 30.0, "pip": 35.0, "dip": 15.0}))
        self._spin_mcp_past_one_turn(engine)
        spun = engine.joint_angles_deg()["mcp"]
        assert spun > 400.0
        engine.drain_events()
        result = engine.apply({"type": "lock_joint", "joint": "mcp"})
        assert of_type(engine.drain_events(), "rebuilt")[0]["unwound_turns"] == {}
        assert result["deg"] == spun and result["from_deg"] == spun
        frame = engine.snapshot(paths=False)["joints"]["mcp"]
        assert frame["deg"] == spun and frame["lock_deg"] == spun and frame["lock_goal_deg"] == spun
        assert engine.scenario.locked_joints_deg == {"mcp": spun}
        engine.step(300)
        assert engine.halted is None
        assert engine.joint_angles_deg()["mcp"] == pytest.approx(spun, abs=0.01)  # 1 周を超えた角度のまま止まっている
        # 保持を外しても畳まれず、ばねは巻かれた分だけ強く戻そうとしている: τ = -k·(θ - θ_rest)
        engine.apply({"type": "unlock_joint", "joint": "mcp"})
        assert of_type(engine.drain_events(), "rebuilt")[0]["unwound_turns"] == {}
        p = engine.built.params
        wound = math.radians(engine.joint_angles_deg()["mcp"] - p.joint_rest_deg[0])
        assert wound > 2.0 * math.pi
        dof = engine.built.joint_dof["mcp"]
        assert float(engine.data.qfrc_spring[dof]) == pytest.approx(-p.joint_stiffness[0] * wound, rel=1e-9)

    def test_hold_at_the_current_angle_works_however_far_the_joint_has_spun(self):
        """組織の無い関節は際限なく回る。10 万度を超えていても「いまの角度で保持」は受け付ける。"""
        engine = Engine(Scenario.from_preset("bare", options=ZERO_G))
        engine.apply({"type": "set_pose", "pose_deg": {"dip": 128866.0}})
        result = engine.apply({"type": "lock_joint", "joint": "dip"})
        assert abs(result["deg"]) <= 180.0 and result["deg"] == pytest.approx(math.remainder(128866.0, 360.0), abs=1e-6)

    def test_angles_inside_the_principal_range_are_untouched(self):
        engine = Engine(Scenario.from_preset("bare"))
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 179.0, "pip": -179.0, "dip": 0.0}})
        before = named_state(engine)
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "joint_viscosity"})
        assert named_state(engine) == before
        assert engine.drain_events()[0]["unwound_turns"] == {}


class TestHalt:
    def _inject(self, engine: Engine, value: float) -> None:
        engine.data.qvel[engine.built.joint_dof["mcp"]] = value

    @pytest.mark.parametrize(
        ("value", "reason"), [(NAN, "non_finite_state"), (INF, "non_finite_state"), (3.0e4, "runaway_velocity")],
        ids=["nan", "inf", "runaway"],
    )
    def test_divergence_halts_and_rolls_back_to_the_last_good_state(self, isolated_cwd, json_strict, value, reason):
        engine = Engine(Scenario.from_preset("full", initial_pose_deg={"pip": 20.0}, muscle_forces={"edc": 2.0}))
        engine.step(100)
        engine.drain_events()
        good_qpos, good_qvel, good_time = engine.data.qpos.copy(), engine.data.qvel.copy(), engine.time
        self._inject(engine, value)

        assert engine.step(50) == 0  # 発散したステップは数えない
        assert engine.halted == reason
        np.testing.assert_array_equal(engine.data.qpos, good_qpos)
        np.testing.assert_array_equal(engine.data.qvel, good_qvel)
        assert engine.time == good_time and engine.step_count == 100
        (event,) = engine.drain_events()
        assert event["type"] == "halted" and event["reason"] == reason
        assert event["step"] == 100 and event["time"] == good_time
        # 発散した積分の時刻。速さが大きいと auto は 1 ステップを細分するので、ステップの途中になることがある
        assert good_time < event["at_time"] <= good_time + engine.timestep * (1.0 + 1.0e-9)
        # 配信するフレームに非有限値は出ない
        frame = json_strict(engine.snapshot())
        assert frame["diag"]["halted"] == reason
        assert frame["joints"]["pip"]["deg"] == pytest.approx(math.degrees(good_qpos[engine.built.joint_qpos["pip"]]))

    def test_halted_engine_refuses_to_step_until_reset(self, isolated_cwd):
        engine = Engine(Scenario.from_preset("passive_joints", initial_pose_deg={"mcp": 20.0}))
        engine.step(30)
        self._inject(engine, NAN)
        engine.step(1)
        engine.drain_events()
        state = engine.state_vector().tobytes()
        for _ in range(3):
            assert engine.step(100) == 0
        assert engine.state_vector().tobytes() == state and engine.step_count == 30
        assert engine.drain_events() == []  # 止まっている間はイベントも増えない
        # 状態を変えるコマンドを受けても、停止は解けない（自動で再開しない）
        engine.apply({"type": "set_pose", "pose_deg": {"mcp": 0.0}})
        engine.apply({"type": "attach", "tissue": "edc"})
        assert engine.halted == "non_finite_state" and engine.step(10) == 0
        engine.drain_events()

        engine.apply({"type": "reset"})
        assert engine.halted is None
        assert types(engine.drain_events()) == ["reset"]
        assert engine.step(100) == 100
        assert np.isfinite(engine.state_vector()).all()
        assert engine.snapshot(paths=False)["diag"]["halted"] is None

    def test_load_scenario_also_clears_the_halt(self, isolated_cwd):
        engine = Engine(Scenario.from_preset("bare"))
        self._inject(engine, 3.0e4)
        engine.step(1)
        assert engine.halted == "runaway_velocity"
        engine.apply({"type": "load_scenario", "scenario": Scenario.from_preset("bare").model_dump(mode="json")})
        assert engine.halted is None and engine.step(10) == 10

    def test_halt_with_a_locked_joint_keeps_the_frame_finite(self, isolated_cwd, json_strict):
        engine = Engine(load_scenario("07_coupling_test"))
        engine.step(100)
        engine.data.qvel[engine.built.joint_dof["dip"]] = NAN
        assert engine.step(10) == 0
        frame = json_strict(engine.snapshot())
        assert frame["diag"]["halted"] == "non_finite_state"
        assert all(math.isfinite(frame["joints"][j]["lock_torque"]) for j in JOINTS)

    @pytest.mark.parametrize(("integrator", "timestep"), [("Euler", 2.0e-3), ("RK4", 1.0e-3), ("implicitfast", 2.0e-3)])
    def test_unstable_explicit_integration_is_caught_instead_of_streamed(self, isolated_cwd, integrator, timestep):
        """安定限界を大きく超えた陽解法を明示指定すると本当に発散する。警告つきで組み上がり、検出して止まる。"""
        engine = Engine(Scenario.from_preset(
            "full", initial_pose_deg={"mcp": 40.0, "pip": 60.0, "dip": 40.0}, muscle_forces={"edc": 20.0, "fdp": 20.0},
            options={"integrator": integrator, "timestep": timestep}))
        assert of_type(engine.drain_events(), "built")[0]["warnings"]  # 事前に警告は出ている
        done = engine.step(3000)
        assert done < 3000
        assert engine.halted in {"runaway_velocity", "non_finite_state"} or str(engine.halted).startswith("mujoco_")
        assert engine.step_count == done
        assert np.isfinite(engine.data.qpos).all() and np.isfinite(engine.data.qvel).all()
        (halted,) = of_type(engine.drain_events(), "halted")
        assert halted["reason"] == engine.halted
        json.dumps(engine.snapshot(), allow_nan=False)

    def test_same_scenario_with_auto_integrator_does_not_diverge(self):
        engine = Engine(Scenario.from_preset(
            "full", initial_pose_deg={"mcp": 40.0, "pip": 60.0, "dip": 40.0}, muscle_forces={"edc": 20.0, "fdp": 20.0}))
        assert engine.step(3000) == 3000 and engine.halted is None

    @pytest.mark.parametrize("value", [NAN, 3.0e4], ids=["nan", "runaway"])
    def test_full_integration_state_is_restored_after_a_halt(self, isolated_cwd, value):
        engine = Engine(Scenario.from_preset("full", initial_pose_deg={"pip": 20.0}))
        engine.step(100)
        good = engine.state_vector().copy()
        self._inject(engine, value)
        engine.step(1)
        assert engine.halted
        state = engine.state_vector()
        assert np.isfinite(state).all()
        np.testing.assert_array_equal(state, good)


class TestEventBuffer:
    def test_events_carry_type_step_and_time(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.step(15)
        engine.apply({"type": "attach", "tissue": "orl"})
        events = engine.drain_events()
        assert types(events) == ["built", "rebuilt"]
        assert (events[0]["step"], events[0]["time"]) == (0, 0.0)
        assert events[1]["step"] == 15 and events[1]["time"] == pytest.approx(15 * 2.0e-4)
        json.dumps(events, allow_nan=False)

    def test_buffer_is_capped_and_overflow_is_counted(self):
        engine = Engine(Scenario.from_preset("bare"), EngineConfig(max_events=5))
        for i in range(10):  # 作り直し 10 回 = イベント 10 個（+ 生成時の built）
            engine.apply({"type": "set_options", "timestep": 1.0e-4 if i % 2 == 0 else 2.0e-4})
        assert len(engine.events) == 5 and engine.dropped_events == 6
        events = engine.drain_events()
        assert types(events) == ["built", "rebuilt", "rebuilt", "rebuilt", "rebuilt", "events_dropped"]
        assert events[-1]["count"] == 6
        assert events[-1]["step"] == 0 and events[-1]["time"] == 0.0
        # 取り出せば空になり、また溜められる
        assert engine.drain_events() == []
        assert engine.dropped_events == 0
        engine.apply({"type": "set_options", "timestep": 5.0e-5})
        assert types(engine.drain_events()) == ["rebuilt"]

    def test_default_cap_is_generous(self):
        assert EngineConfig().max_events >= 1000

    def test_node_parked_at_a_rail_end_reports_node_stop(self):
        """DIP を 150° 屈曲位で保持すると、終止腱に必要な滑走 r·θ = 10.5 mm がレールの余裕 8.5 mm を超える。

        結節点 T は遠位端で係留索に受け止められ、端から δ = k_tt·(r·θ - 余裕)/(k_rein + k_tt) だけ先で釣り合う。
        """
        engine = Engine(Scenario(tissues=["terminal_tendon"], locked_joints_deg={"dip": 150.0}, options=ZERO_G))
        p, info = engine.built.params, engine.built.nodes["T"]
        excess = p.dip.r_ext * math.radians(150.0) - (info.hi - info.x0)
        assert excess > 1.0e-3
        delta = p.k_terminal_tendon * excess / (p.k_rein + p.k_terminal_tendon)
        frame = engine.snapshot(paths=False)
        assert frame["nodes"]["T"]["x_mm"] == pytest.approx((info.hi + delta) * 1e3, abs=0.005)
        assert frame["strings"]["rein_T_hi"]["tension"] == pytest.approx(p.k_rein * delta, rel=0.01)
        assert frame["strings"]["terminal_tendon"]["tension"] == pytest.approx(p.k_rein * delta, rel=0.01)
        assert frame["strings"]["rein_T_lo"]["tension"] == 0.0
        engine.drain_events()
        engine.step(1)
        (stop,) = of_type(engine.drain_events(), "node_stop")
        assert stop["string"] == "rein_T_hi"
        assert engine.snapshot(paths=False)["nodes"]["T"]["at_stop"] is True
        engine.step(2000)
        assert not of_type(engine.drain_events(), "node_stop")  # 端に居続ける間は繰り返し知らせない
        frame = engine.snapshot(paths=False)
        assert frame["nodes"]["T"]["at_stop"] is True
        # 保持トルク = 終止腱の張力 × DIP 背側のモーメントアーム（伸展させようとする腱を屈曲方向に支える）
        tension = frame["strings"]["terminal_tendon"]["tension"]
        assert frame["joints"]["dip"]["lock_torque"] == pytest.approx(tension * p.dip.r_ext, rel=1e-4)

    def test_node_bouncing_on_a_rail_end_is_reported_once_per_contact(self):
        """たるんだ結節点は、指が振れるたびにレール端で跳ね返る。跳ねている間は 1 回の接触として知らせる。

        以前は跳ね返りのたびに node_stop が出て（毎秒 10〜40 件）、ほかのイベントが埋もれた。
        """
        engine = Engine(Scenario(tissues=["volar_plate_mcp", "volar_plate_pip", "volar_plate_dip"]))
        engine.step(round(2.0 / engine.timestep))
        engine.drain_events()
        engine.apply({"type": "attach", "tissue": "terminal_tendon"})
        engine.step(round(3.0 / engine.timestep))
        events = engine.drain_events()
        assert 1 <= len(of_type(events, "node_stop")) <= 3
        assert engine.halted is None

    def test_node_that_leaves_a_rail_end_and_returns_is_reported_again(self):
        """端を離れて十分たってから戻ったら新しい接触。すぐ戻った場合（跳ね返り）は同じ接触の続き。"""
        engine = Engine(Scenario(tissues=["terminal_tendon"], locked_joints_deg={"dip": 150.0}, options=ZERO_G))
        steps = lambda seconds: round(seconds / engine.timestep)  # noqa: E731
        engine.step(steps(0.3))
        assert [e["string"] for e in of_type(engine.drain_events(), "node_stop")] == ["rein_T_hi"]
        # DIP を伸ばすと終止腱がたるみ、結節点 T は端を離れる。0.5 s 後に曲げ直すと、また端に当たる
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 0.0, "rate_deg_s": 3600.0})
        engine.step(steps(0.5))
        assert not of_type(engine.drain_events(), "node_stop")
        assert engine.snapshot(paths=False)["nodes"]["T"]["at_stop"] is False
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 150.0, "rate_deg_s": 3600.0})
        engine.step(steps(0.5))
        assert [e["string"] for e in of_type(engine.drain_events(), "node_stop")] == ["rein_T_hi"]
        # 0.1 s だけ緩めてすぐ戻す: 離れていた時間が短いので、同じ接触の続きとして扱う
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 100.0, "rate_deg_s": 3600.0})
        engine.step(steps(0.1))
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 150.0, "rate_deg_s": 3600.0})
        engine.step(steps(0.3))
        assert not of_type(engine.drain_events(), "node_stop")
        assert engine.snapshot(paths=False)["nodes"]["T"]["at_stop"] is True

    def test_model_hash_matches_the_scenario_after_a_lock_drive_is_stopped_midway(self):
        """保持角の駆動を途中で止めても（「いまの角度で保持」）、モデルの識別子はいまのシナリオのものになる。"""
        engine = Engine(load_scenario("04_full_finger"))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 20.0})
        engine.step(2000)
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 80.0, "rate_deg_s": 90.0})
        engine.step(1500)
        result = engine.apply({"type": "lock_joint", "joint": "pip"})
        assert 20.0 < result["deg"] < 80.0
        engine.step(2500)  # 張り付けの立ち上げも済ませる
        assert engine.snapshot(paths=False)["joints"]["pip"]["lock_deg"] == result["deg"]
        assert engine.built.model_hash == build_model(engine.scenario).model_hash

    def test_node_inside_its_rail_is_not_at_a_stop(self):
        engine = Engine(load_scenario("04_full_finger"))
        engine.step(200)
        assert not of_type(engine.drain_events(), "node_stop")
        assert not any(node["at_stop"] for node in engine.snapshot(paths=False)["nodes"].values())

    def test_rotation_too_fast_for_the_step_is_reported_once_and_not_as_path_jumps(self):
        """1 ステップで関節が 0.2 rad 以上回ると、腱経路の連続性を判定できない。

        そういうステップは「経路の跳び」に数えず、刻みが粗すぎることを 1 回だけ知らせる（連続する間は繰り返さない）。
        """
        # auto は刻みを自動で細かくするので、粗い刻みのまま計算させるには積分器を明示する
        coarse = Engine(Scenario.from_preset("passive_joints", options={"timestep": 1.0e-3, "integrator": "discrete", **ZERO_G}))
        coarse.drain_events()
        coarse.apply({"type": "kick", "joint": "mcp", "deg_s": 20000.0})  # 1 ms で 20° = 0.35 rad
        coarse.step(3)
        events = coarse.drain_events()
        assert types(events) == ["unresolved_step"]
        assert math.degrees(0.2) < events[0]["deg_per_step"] <= 20.0
        diag = coarse.snapshot(paths=False)["diag"]
        assert (diag["unresolved_steps"], diag["path_jumps"]) == (3, 0)
        coarse.step(400)  # 粘性で減速し、分解できる速さに戻る
        assert coarse.drain_events() == []
        assert 3 < coarse.snapshot(paths=False)["diag"]["unresolved_steps"] < 100
        # 既定の刻み（0.2 ms）なら同じ速さでも 4°/ステップで、問題なく分解できる
        fine = Engine(Scenario.from_preset("passive_joints", options=ZERO_G))
        fine.drain_events()
        fine.apply({"type": "kick", "joint": "mcp", "deg_s": 20000.0})
        fine.step(50)
        assert fine.drain_events() == []
        assert fine.snapshot(paths=False)["diag"]["unresolved_steps"] == 0

    def test_halted_event_survives_a_full_buffer(self, isolated_cwd):
        engine = Engine(Scenario.from_preset("bare"), EngineConfig(max_events=3))
        for i in range(6):
            engine.apply({"type": "set_options", "timestep": 1.0e-4 if i % 2 == 0 else 2.0e-4})
        engine.data.qvel[0] = NAN
        engine.step(1)
        assert engine.halted == "non_finite_state"
        assert "halted" in types(engine.drain_events())


# ============================================================================ 5. 観測
SNAPSHOT_SCENARIOS = {
    **{name: Scenario.from_preset(name, initial_pose_deg={"mcp": 25.0, "pip": 35.0, "dip": 15.0}) for name in PRESET_NAMES},
    "full_locked_loaded": Scenario.from_preset(
        "full", locked_joints_deg={"mcp": 10.0}, muscle_forces={"edc": 5.0, "fdp": 2.0},
        tissue_settings={"terminal_tendon": {"slack_mm": 3.0}}),
}


class TestSnapshot:
    @pytest.mark.parametrize("key", sorted(SNAPSHOT_SCENARIOS))
    @pytest.mark.parametrize("steps", [0, 60])
    def test_snapshot_is_strict_json(self, key, steps, json_strict):
        engine = Engine(SNAPSHOT_SCENARIOS[key])
        engine.step(steps)
        for paths in (True, False):
            frame = engine.snapshot(paths=paths)
            assert json_strict(frame) == json.loads(json.dumps(frame))
            assert ("paths" in frame) is paths
        assert {"epoch", "step", "time", "joints", "nodes", "strings", "muscles", "energy", "diag",
                "body_pos", "body_quat"} <= set(frame)

    def test_snapshot_does_not_change_the_state(self, engine_fingerprint):
        engine = Engine(SNAPSHOT_SCENARIOS["full_locked_loaded"])
        engine.step(40)
        before = engine_fingerprint(engine)
        engine.snapshot()
        engine.snapshot(paths=False)
        engine.scene()
        engine.tensions()
        engine.joint_angles_deg()
        assert engine_fingerprint(engine) == before
        # 観測を挟んでも挟まなくても、その後の軌道はビット単位で同じ
        twin = Engine(SNAPSHOT_SCENARIOS["full_locked_loaded"])
        twin.step(40)
        for _ in range(20):
            engine.step(1)
            engine.snapshot()
            twin.step(1)
        assert engine.state_vector().tobytes() == twin.state_vector().tobytes()

    def test_snapshot_reflects_the_mujoco_state(self):
        engine = Engine(SNAPSHOT_SCENARIOS["full_locked_loaded"])
        engine.step(80)
        frame = engine.snapshot()
        m, d, b = engine.model, engine.data, engine.built
        assert (frame["epoch"], frame["step"], frame["time"]) == (0, 80, engine.time)
        for joint in JOINTS:
            info = frame["joints"][joint]
            assert info["deg"] == pytest.approx(math.degrees(d.qpos[b.joint_qpos[joint]]))
            assert info["deg_s"] == pytest.approx(math.degrees(d.qvel[b.joint_dof[joint]]))
            assert info["locked"] is (joint == "mcp")
        assert frame["joints"]["mcp"]["lock_torque"] == pytest.approx(float(d.qfrc_constraint[b.joint_dof["mcp"]]))
        assert frame["joints"]["pip"]["lock_torque"] == 0.0
        for node, info in b.nodes.items():
            assert frame["nodes"][node]["x_mm"] == pytest.approx((info.x0 + d.qpos[b.node_qpos[node]]) * 1e3)
            assert info.lo * 1e3 - 2.0 < frame["nodes"][node]["x_mm"] < info.hi * 1e3 + 2.0
        tension = cable_tensions(m, d)
        assert set(frame["strings"]) == set(b.strings)
        for name, s in b.strings.items():
            info = frame["strings"][name]
            assert info["length_mm"] == pytest.approx(d.ten_length[s.tendon_id] * 1e3)
            assert info["tension"] >= 0.0
            if s.kind == "cable":
                assert info["tension"] == pytest.approx(float(tension[s.tendon_id]))
                assert info["stretch_mm"] == pytest.approx((d.ten_length[s.tendon_id] - s.rest_length) * 1e3)
                assert info["taut"] is (info["stretch_mm"] > 0.0)
                assert (info["tension"] > 0.0) <= info["taut"]  # 張力があるのは張っているときだけ
            else:
                assert info["active"] == frame["muscles"][name] == float(d.ctrl[s.actuator_id])
                assert info["tension"] == pytest.approx(info["active"] + info["passive"])
        assert engine.tensions() == pytest.approx({n: v["tension"] for n, v in frame["strings"].items()})
        assert frame["muscles"] == {"edc": 5.0, "intrinsic": 0.0, "fdp": 2.0, "fds": 0.0}
        energy = frame["energy"]
        assert energy["potential"] == float(d.energy[0]) and energy["kinetic"] == float(d.energy[1])
        assert energy["energy"] == pytest.approx(energy["potential"] + energy["kinetic"])
        diag = frame["diag"]
        assert diag["integrator"] == b.integrator == "RK4" and diag["timestep"] == engine.timestep == 1.0e-4
        assert diag["explicit_limit"] == 2.78 and diag["halted"] is None
        assert diag["omega_dt"] == pytest.approx(diag["omega_max"] * engine.timestep)
        assert (diag["path_jumps"], diag["chatter_events"], diag["chattering"], diag["ramping"]) == (0, 0, [], [])
        assert len(frame["body_pos"]) == 3 * m.nbody and len(frame["body_quat"]) == 4 * m.nbody
        np.testing.assert_allclose(frame["body_pos"], d.xpos.ravel(), atol=1e-6)

    @pytest.mark.parametrize("key", ["extensor_mechanism", "full", "full_locked_loaded"])
    def test_paths_follow_the_tendons(self, key):
        """描画用の経路: 補助索を除く全ての索について、端点が腱の両端のサイトに一致し、折れ線がつながっている。"""
        engine = Engine(SNAPSHOT_SCENARIOS[key])
        engine.step(300)
        frame = engine.snapshot()
        m, d, b = engine.model, engine.data, engine.built
        expected = {name for name, s in b.strings.items() if not s.structural}
        assert set(frame["paths"]) == expected
        for name in expected:
            s = b.strings[name]
            pts = np.array(frame["paths"][name]).reshape(-1, 2, 3)
            assert len(pts) >= 1 and np.isfinite(pts).all()
            if len(pts) > 1:
                np.testing.assert_allclose(pts[1:, 0], pts[:-1, 1], atol=2.5e-6)  # 線分は端から端へつながっている（µm 丸め）
            np.testing.assert_allclose(pts[..., 1], 0.0, atol=1e-6)  # 矢状面（y = 0）の中にある
            ends = [d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s.path[i][1])] for i in (0, -1)]
            flat = pts.reshape(-1, 3)
            for end in ends:
                assert np.linalg.norm(flat - end, axis=1).min() < 3e-6, name
            drawn = float(np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1).sum())
            length = float(d.ten_length[s.tendon_id])
            straight_two_point = len(s.path) == 2 and s.kind == "cable"
            if straight_two_point and length < s.rest_length:
                # たるんだ 2 点間の索は、自然長ぶんの懸垂線として描かれる（MuJoCo の仕様）
                assert length - 1e-5 <= drawn <= s.rest_length * 1.005 + 1e-5, name
            else:
                assert drawn == pytest.approx(length, rel=5e-3, abs=2e-5), name  # 円弧は折れ線近似

    def test_paths_are_keyed_by_current_strings_after_rebuild(self):
        engine = Engine(Scenario.from_preset("extensor_mechanism"))
        engine.apply({"type": "detach", "tissue": "orl"})
        engine.apply({"type": "attach", "tissue": "fds"})
        paths = engine.snapshot()["paths"]
        assert "orl" not in paths and "fds" in paths
        assert set(paths) == {n for n, s in engine.built.strings.items() if not s.structural}


class TestScene:
    @pytest.mark.parametrize("key", sorted(SNAPSHOT_SCENARIOS))
    def test_scene_is_strict_json_and_matches_the_model(self, key, json_strict):
        engine = Engine(SNAPSHOT_SCENARIOS[key])
        scene = json_strict(engine.scene())
        m, b = engine.model, engine.built
        assert scene["epoch"] == 0 and scene["model_hash"] == b.model_hash
        assert scene["tissues"] == b.tissue_ids and scene["integrator"] == b.integrator
        assert scene["timestep"] == engine.timestep and scene["warnings"] == []
        assert Scenario.model_validate(scene["scenario"]) == engine.scenario
        assert scene["joints"] == list(JOINTS)
        assert scene["bodies"] == [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        # 幾何: モデルの全ジオメトリが、種類・寸法・所属ボディつきで載っている
        assert len(scene["geoms"]) == m.ngeom
        kinds = {int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
                 int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder"}
        for g, geom in enumerate(scene["geoms"]):
            assert geom["name"] == mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            assert geom["type"] == kinds[int(m.geom_type[g])]
            assert geom["body"] == int(m.geom_bodyid[g]) and 0 <= geom["body"] < m.nbody
            assert geom["size"] == pytest.approx(m.geom_size[g].tolist())
            assert len(geom["pos"]) == 3 and len(geom["quat"]) == 4 and len(geom["rgba"]) == 4
        assert len(scene["sites"]) == m.nsite
        for s, site in enumerate(scene["sites"]):
            assert site["name"] == mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s)
            assert site["body"] == int(m.site_bodyid[s])
            assert site["pos"] == pytest.approx(m.site_pos[s].tolist())
        # 索
        assert [s["name"] for s in scene["strings"]] == list(b.strings)
        for entry in scene["strings"]:
            s = b.strings[entry["name"]]
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, entry["id"]) == entry["name"]
            assert (entry["tissue"], entry["kind"], entry["structural"]) == (s.tissue, s.kind, s.structural)
            assert entry["stiffness"] == pytest.approx(float(m.tendon_stiffness[entry["id"]]))
            assert entry["damping"] == pytest.approx(float(m.tendon_damping[entry["id"]]))
            assert entry["rest_length_mm"] == pytest.approx(float(m.tendon_lengthspring[entry["id"], 1]) * 1e3)
            assert entry["fmax"] == (getattr(b.params, f"fmax_{s.name}") if s.kind == "muscle" else 0.0)
        # 結節点と筋
        assert [n["name"] for n in scene["nodes"]] == list(b.nodes)
        for entry in scene["nodes"]:
            info = b.nodes[entry["name"]]
            assert entry["bone"] == info.bone
            assert (entry["x0_mm"], entry["lo_mm"], entry["hi_mm"], entry["z_mm"]) == pytest.approx(
                (info.x0 * 1e3, info.lo * 1e3, info.hi * 1e3, info.z * 1e3))
            assert entry["lo_mm"] < entry["x0_mm"] < entry["hi_mm"]
        assert [mu["name"] for mu in scene["muscles"]] == list(b.muscles)
        for entry in scene["muscles"]:
            assert entry["fmax"] == getattr(b.params, f"fmax_{entry['name']}")
            assert entry["tissue"] in b.tissue_ids

    def test_scene_follows_the_epoch(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        first = engine.scene()
        engine.apply({"type": "attach", "tissue": "edc"})
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 2.0})
        second = engine.scene()
        assert (first["epoch"], second["epoch"]) == (0, 1)
        assert second["model_hash"] != first["model_hash"]
        assert [mu["name"] for mu in second["muscles"]] == ["edc"] and first["muscles"] == []
        assert second["scenario"]["muscle_forces"] == {"edc": 2.0}  # 指令した筋力はシナリオに反映されている
        assert {n["name"] for n in second["nodes"]} == {"H"}

    def test_scene_reports_the_final_stiffness_while_ramping(self):
        engine = Engine(Scenario.from_preset("passive_joints"))
        engine.apply({"type": "attach", "tissue": "orl"})
        entry = next(s for s in engine.scene()["strings"] if s["name"] == "orl")
        assert entry["stiffness"] == engine.built.params.k_orl  # 立ち上げ中でも公称値を示す
        assert engine.model.tendon_stiffness[entry["id"]] == 0.0


# ============================================================================ 6. 報告の経路（保持角の指令値・作り直しの原因・件数・経路の跳び）
class TestReporting:
    def test_snapshot_reports_the_goal_and_the_moving_target_of_a_driven_lock(self):
        """lock_goal_deg は指令した保持角、lock_deg はそこへ一定角速度で向かっている途中の値。"""
        engine = Engine(Scenario(locked_joints_deg={"mcp": 0.0}, options=ZERO_G))
        joints = engine.snapshot(paths=False)["joints"]
        assert (joints["mcp"]["lock_deg"], joints["mcp"]["lock_goal_deg"]) == (0.0, 0.0)
        assert all(joints[j]["lock_deg"] is None and joints[j]["lock_goal_deg"] is None for j in ("pip", "dip"))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 60.0, "rate_deg_s": 200.0})
        mcp = engine.snapshot(paths=False)["joints"]["mcp"]
        assert (mcp["lock_deg"], mcp["lock_goal_deg"]) == (0.0, 60.0)  # 指令した直後: 変わるのは指令値だけ
        engine.step(round(0.1 / engine.timestep))  # 0.1 s × 200°/s = 20°
        mcp = engine.snapshot(paths=False)["joints"]["mcp"]
        assert mcp["lock_goal_deg"] == 60.0 and mcp["lock_deg"] == pytest.approx(20.0, abs=1e-9)
        engine.step(round(0.25 / engine.timestep))  # 0.3 s で着く
        mcp = engine.snapshot(paths=False)["joints"]["mcp"]
        assert mcp["lock_goal_deg"] == 60.0 and mcp["lock_deg"] == pytest.approx(60.0, abs=1e-9)
        assert mcp["deg"] == pytest.approx(60.0, abs=0.01)
        engine.apply({"type": "unlock_joint", "joint": "mcp"})
        mcp = engine.snapshot(paths=False)["joints"]["mcp"]
        assert mcp["locked"] is False and mcp["lock_deg"] is None and mcp["lock_goal_deg"] is None

    @pytest.mark.parametrize(
        ("command", "cause"),
        [
            ({"type": "attach", "tissue": "fdp"}, "attach"),
            ({"type": "detach", "tissue": "orl"}, "detach"),
            ({"type": "set_tissues", "tissues": ["edc"]}, "set_tissues"),
            ({"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 1.0}, "set_tissue_setting"),
            ({"type": "set_options", "timestep": 1.0e-4}, "set_options"),
            ({"type": "lock_joint", "joint": "pip"}, "lock_joint"),
            ({"type": "unlock_joint", "joint": "mcp"}, "unlock_joint"),
        ],
    )
    def test_rebuilt_event_names_the_command_that_caused_it(self, command, cause):
        engine = Engine(Scenario.from_preset("extensor_mechanism", locked_joints_deg={"mcp": 0.0}))
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 1.0})  # 作り直さないコマンドを挟んでも混ざらない
        engine.drain_events()
        engine.apply(command)
        (event,) = engine.drain_events()
        assert (event["type"], event["cause"]) == ("rebuilt", cause)

    def test_diagnostic_counters_survive_rebuilds_and_restart_on_reset(self):
        """異常の件数は、組織の付け外しや設定の変更（モデルの作り直し）では消えない。時刻 0 からやり直すときだけ 0 に戻る。"""

        def troubled() -> Engine:
            options = {"timestep": 1.0e-3, "integrator": "discrete", **ZERO_G}
            engine = Engine(Scenario.from_preset("passive_joints", options=options))
            engine.apply({"type": "kick", "joint": "mcp", "deg_s": 20000.0})  # 1 ms で 20°: この刻みでは分解できない
            engine.step(3)
            assert engine.snapshot(paths=False)["diag"]["unresolved_steps"] == 3
            return engine

        engine = troubled()
        for command in (
            {"type": "attach", "tissue": "edc"},
            {"type": "set_options", "gravity": [0.0, 0.0, -1.0]},
            {"type": "set_pose", "pose_deg": {"mcp": 0.0}},
            {"type": "lock_joint", "joint": "pip"},
        ):
            engine.apply(command)
            assert engine.snapshot(paths=False)["diag"]["unresolved_steps"] == 3, command["type"]
        engine.apply({"type": "reset"})
        assert engine.snapshot(paths=False)["diag"]["unresolved_steps"] == 0

        engine = troubled()
        engine.apply({"type": "load_scenario", "scenario": Scenario.from_preset("bare").model_dump(mode="json")})
        assert engine.snapshot(paths=False)["diag"]["unresolved_steps"] == 0

    # --- 経路の跳び（path_jump）の報告 ---
    # 指モデルの経路は連続に作ってあるので、本物の跳びはエンジンの中では起こせない（計器そのものの検出力は
    # test_diagnostics の巻き付きモデルで確かめてある）。ここでは、エンジンに知らせずに姿勢を書き換えて一次判定
    # （JumpDetector）の候補を作り、その候補が確認役（path_discontinuity）にどう渡り、どう報告されるかを見る。

    @staticmethod
    def _engine_with_a_silent_pose_edit() -> tuple[Engine, np.ndarray]:
        engine = Engine(Scenario.from_preset("extensor_mechanism", options=ZERO_G))
        engine.step(20)
        engine.drain_events()
        seen = engine.data.qpos.copy()  # エンジンが最後に観測した姿勢
        # PIP を 5° 動かす: PIP をまたぐ索の長さが r·Δθ ≈ 0.4 mm、速度で説明できない変わり方をする
        engine.data.qpos[engine.built.joint_qpos["pip"]] += math.radians(5.0)
        return engine, seen

    def test_candidates_on_a_continuous_path_are_checked_and_not_reported(self, monkeypatch):
        import fingersim.sim.engine as engine_module

        real = engine_module.path_discontinuity
        checked: list[tuple[list[int], np.ndarray]] = []

        def spy(model, scratch, q0, q1, tendon_ids, n=64):
            sizes = real(model, scratch, q0, q1, tendon_ids, n)
            checked.append((list(tendon_ids), np.array(sizes)))
            return sizes

        monkeypatch.setattr(engine_module, "path_discontinuity", spy)
        engine, _ = self._engine_with_a_silent_pose_edit()
        engine.step(1)
        assert len(checked) == 1  # 前提: 一次判定が候補を挙げ、確認に回った
        ids, sizes = checked[0]
        names = {s.tendon_id: name for name, s in engine.built.strings.items()}
        assert "central_slip" in [names[i] for i in ids]
        assert np.abs(sizes).max() < 1.0e-6  # 経路そのものは連続（細分しても段差が無い）
        events = engine.drain_events()
        assert not of_type(events, "path_jump")
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 0
        # 黙って姿勢を書き換えたこと自体は、エネルギー収支の側で「湧いた」と報告される
        assert of_type(events, "energy_created")

    def test_confirmed_path_jump_is_reported_with_tendon_size_and_length(self, monkeypatch):
        import fingersim.sim.engine as engine_module

        real = engine_module.path_discontinuity
        calls: list[tuple[np.ndarray, np.ndarray, list[int]]] = []

        def confirm(model, scratch, q0, q1, tendon_ids, n=64):
            ids = list(tendon_ids)
            calls.append((np.array(q0), np.array(q1), ids))
            sizes = np.full(len(ids), 5.0e-6)  # しきい値（10 µm）未満: 報告されない
            sizes[0], sizes[-1] = 1.0e-3, -2.0e-5  # 1 mm の跳びと、逆向き 20 µm の跳び
            return sizes

        monkeypatch.setattr(engine_module, "path_discontinuity", confirm)
        engine, seen = self._engine_with_a_silent_pose_edit()
        engine.step(1)
        ((q0, q1, ids),) = calls
        np.testing.assert_array_equal(q0, seen)  # 直前に観測した姿勢から
        np.testing.assert_array_equal(q1, engine.data.qpos)  # いまの姿勢までを確かめさせている
        assert len(ids) >= 3
        names = {s.tendon_id: name for name, s in engine.built.strings.items()}
        jumps = of_type(engine.drain_events(), "path_jump")
        assert [j["tendon"] for j in jumps] == [names[ids[0]], names[ids[-1]]]  # しきい値を超えたものだけ
        assert [j["size_mm"] for j in jumps] == pytest.approx([1.0, -0.02])
        assert [j["length_mm"] for j in jumps] == pytest.approx(
            [float(engine.data.ten_length[ids[0]]) * 1e3, float(engine.data.ten_length[ids[-1]]) * 1e3])
        json.dumps(jumps, allow_nan=False)
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 2
        assert engine.halted is None  # 跳びは報告するだけで、計算は止めない

        monkeypatch.setattr(engine_module, "path_discontinuity", real)
        engine.step(5)
        assert not of_type(engine.drain_events(), "path_jump")
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 2  # 件数は積み上がったまま
        engine.apply({"type": "reset"})
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 0


# ============================================================================ 7. 本物の経路の跳び（動いているエンジンの中で起こす）
class TestRealPathJump:
    """本物の経路の不連続を動いているエンジンの中で起こし、その報告を、独立に測った跳びと突き合わせる。

    作り方: 終止腱だけを張った指で 3 関節を 0° に保持し、重力を遠位向き（+x）にして、結節点 T をレールに沿って
    滑らせる。組み立てが済んだ後で、コンパイル済みモデルの DIP 背側ドラムの半径だけを、レールの途中が円筒の内側に
    入る大きさに書き換える。MuJoCo は経由点が巻き付けの円筒の内側にあると巻き付けをやめて直線で結ぶので、T が
    円筒の面を横切る瞬間に、終止腱の長さが姿勢の関数として不連続になる。半径の書き換えそのものは、同じ姿勢での
    長さを変えるだけで、跳びではない（下の 2 つ目のテスト）。終止腱には 25 mm のたるみを与えてあり、張力は終始 0
    なので、跳びは力を生まず、T はそのまま滑り続ける。

    TestReporting の path_jump のテストは確認役（path_discontinuity）を差し替えて配線を見ている。ここでは何も
    差し替えず、一次判定 → 確認役 → イベントと件数、の全体を本物の不連続で通す。
    """

    CROSSING_SLIDE = 2.0e-3  # T が基準位置からこれだけ遠位へ滑ったところで、円筒の面を横切る [m]
    STEPS = 600  # 横切るのは 200 ステップ目あたり。その後レールの端で止まるところまで進める

    @classmethod
    def _engine(cls, *, rebaseline: bool = True) -> Engine:
        scenario = Scenario(
            tissues=["terminal_tendon"], tissue_settings={"terminal_tendon": {"slack_mm": 25.0}},
            locked_joints_deg={"mcp": 0.0, "pip": 0.0, "dip": 0.0}, options={"gravity": [G, 0.0, 0.0]})
        # 結節点の初期の釣り合わせはしない（T を基準位置から滑り出させる）
        engine = Engine(scenario, EngineConfig(relax_nodes=False))
        built, model = engine.built, engine.model
        node, drum = built.nodes["T"], built.drums["dip_ext"]
        assert built.strings["terminal_tendon"].path[-1] == ("site", node.site)  # 前提: T が終止腱のドラム側の経由点
        # ドラムの軸（DIP の軸）は中節骨の座標で x = 中節骨の長さ、z = 0。レール上の点 (x0 + s, z) までの距離を半径にする
        radius = math.hypot(built.params.mp.length - (node.x0 + cls.CROSSING_SLIDE), node.z)
        assert radius > drum.radius and node.lo < node.x0 + cls.CROSSING_SLIDE < node.hi
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, drum.geom)
        model.geom_size[gid, 0] = radius
        if rebaseline:  # 姿勢も速度も変えない set_pose: 監視の基準だけを、書き換えた後のモデルで取り直させる
            engine.apply({"type": "set_pose", "pose_deg": {}, "zero_velocity": False})
        engine.drain_events()
        return engine

    @staticmethod
    def _true_jump(model: mujoco.MjModel, q0: np.ndarray, q1: np.ndarray, tendon: int) -> tuple[float, np.ndarray]:
        """q0 → q1 の線分の上で腱長が不連続になる点を二分法で挟み、両側の長さの差 [m] とその点の姿勢を返す。

        エンジンの計器（JumpDetector / path_discontinuity）は使わない。モデルの写しに姿勢を入れて mj_forward を
        呼ぶだけである。連続な部分の変化は区間の幅とともに 0 に近づくので、幅 2⁻⁵⁰ の区間に残る差が、不連続
        そのものの大きさになる。
        """
        import copy

        twin = copy.copy(model)
        data = mujoco.MjData(twin)

        def length(t: float) -> float:
            data.qpos[:] = q0 + t * (q1 - q0)
            mujoco.mj_forward(twin, data)
            return float(data.ten_length[tendon])

        lo, hi = 0.0, 1.0
        l_lo, l_hi = length(lo), length(hi)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            l_mid = length(mid)
            if abs(l_mid - l_lo) > abs(l_hi - l_mid):  # 跳びは、長さが大きく変わった側の半分にある
                hi, l_hi = mid, l_mid
            else:
                lo, l_lo = mid, l_mid
        return l_hi - l_lo, q0 + lo * (q1 - q0)

    def test_real_discontinuity_is_reported_with_its_tendon_and_true_size(self):
        engine = self._engine()
        built = engine.built
        tid = built.strings["terminal_tendon"].tendon_id
        slide = built.node_qpos["T"]
        reported: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
        crossed_at: list[int] = []
        deepest = 0.0
        for _ in range(self.STEPS):
            before = engine.data.qpos.copy()
            assert engine.step(1) == 1
            after = engine.data.qpos.copy()
            inside = (before[slide] >= self.CROSSING_SLIDE, after[slide] >= self.CROSSING_SLIDE)
            if inside[0] != inside[1]:  # 幾何から言える「円筒の面を横切ったステップ」
                crossed_at.append(engine.step_count)
            deepest = max(deepest, float(after[slide]))
            assert engine.tensions()["terminal_tendon"] == 0.0  # たるんだまま（跳びは力を生まない）
            reported += [(before, after, ev) for ev in of_type(engine.drain_events(), "path_jump")]
        # 前提: T は円筒の面を 1 回だけ横切り、滑り続けてレールの端まで行った（端で跳ね返っても、面までは戻らない）
        assert len(crossed_at) == 1 and deepest > built.nodes["T"].hi - built.nodes["T"].x0

        assert len(reported) == 1  # 跳びは 1 回。その前後の、経路が連続な 599 ステップでは何も報告しない
        before, after, event = reported[0]
        assert event["tendon"] == "terminal_tendon" and event["step"] == crossed_at[0]
        jump, at = self._true_jump(engine.model, before, after, tid)
        assert jump < -1.0e-3  # 巻き付けが外れて直線になるので、mm 単位で短くなる（実測 -21.4 mm）
        # 跳ぶ場所は幾何で決まる: T の円筒の軸からの距離が半径に等しくなる点 = 設定した滑り量
        assert at[slide] == pytest.approx(self.CROSSING_SLIDE, abs=1e-9)
        # 報告された大きさ（符号付き）は本当の跳びに等しい。許容 1 µm の根拠: この 1 ステップでの連続な変化は
        # 約 6 µm で、確認役はステップを 64 分割して跳びのある区間だけを取り出すので、混ざるのは 0.1 µm 程度。
        # 一次判定の候補の大きさ（1 ステップ全体の変化）をそのまま報告すれば 6 µm ずれて、ここで落ちる
        assert event["size_mm"] == pytest.approx(jump * 1e3, abs=1e-3)
        data = mujoco.MjData(engine.model)
        data.qpos[:] = after
        mujoco.mj_forward(engine.model, data)
        assert event["length_mm"] == pytest.approx(float(data.ten_length[tid]) * 1e3, abs=1e-9)
        json.dumps(event, allow_nan=False)

        diag = engine.snapshot(paths=False)["diag"]
        assert diag["path_jumps"] == 1  # 件数に数える
        assert engine.halted is None and diag["halted"] is None  # 報告するだけで、計算は止めない
        assert engine.step_count == self.STEPS

    def test_changing_a_radius_at_a_fixed_pose_is_not_reported_as_a_jump(self):
        """半径を書き換えると同じ姿勢での腱長が 20 mm 変わるが、姿勢の関数としては連続なので、跳びではない。

        監視の基準を取り直さずに 1 ステップ進めると、一次判定は長さの急変を候補に挙げる（同じ計器を横に並べて
        確かめる）。確認役がそれを退けるので、path_jump は出ない。上のテストで報告された 1 件が、モデルを
        書き換えたことの後遺症ではないことの確認でもある。
        """
        from fingersim.sim.diagnostics import JumpDetector

        engine = self._engine(rebaseline=False)
        shadow = JumpDetector()
        shadow.reset(engine.model, engine.data)  # engine.data の腱長は、まだ書き換える前の半径でのもの
        assert engine.step(1) == 1
        candidates = shadow.update(engine.model, engine.data, 1)
        assert [c.tendon for c in candidates] == ["terminal_tendon"]
        assert abs(candidates[0].size) > 1.0e-2  # 20 mm の急変
        assert not of_type(engine.drain_events(), "path_jump")
        assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 0
