"""integrator="auto" が実行中に行う、刻みの細分。

組み立て時の積分器の選択（:mod:`fingersim.model.build`）は、静止状態のまわりで線形化した系が安定になる刻みを
選ぶ。それでは決められないものが 3 つある。

* 関節の速さ。減衰の無い指を筋力だけで回すと数千 rad/s に達し、1 ステップの回転が大きくなって RK4 でも
  誤差でエネルギーが増える。auto は 1 回の積分の回転が AUTO_MAX_ROTATION を超えないよう、その間だけ
  1 ステップを 2, 4, 8, ... 回に分けて積分する。
* 張っていく索。MuJoCo のケーブル則は、張った直後の索が速く伸びている間だけ、接線剛性が静止時の最大 3 倍になる
  （減衰はほとんど効かなくなる）。auto はその 1〜2 ステップを半分に分けて積分する（AUTO_TANGENT_RATIO）。
* それでも残る、線形化の想定を外れた状態。数値誤差でエネルギーが湧いたら、以後の刻みを半分にする（step_refined）。

積分器や刻みを明示した場合は、指定どおりに積分する（細分しない）。
"""

from __future__ import annotations

import inspect
import math
import sys

import mujoco
import pytest

from fingersim.model import Scenario, build_model
from fingersim.model.builder import LOCK_SOLREF
from fingersim.scenarios import load_scenario
from fingersim.sim.engine import (
    AUTO_MAX_REFINE,
    AUTO_MAX_ROTATION,
    AUTO_REFINE_ABS,
    AUTO_REFINE_REL,
    AUTO_TANGENT_RATIO,
    LOCK_SETTLE_TIME,
    Engine,
    EngineConfig,
)

# 減衰の無い指を屈筋 1 本で回す: 止めるものが無いので、1 秒で 3000 rad/s（毎秒 500 回転）に達する
SPIN = {"tissues": ["fdp"], "muscle_forces": {"fdp": 30.0}}
FORCED = {"integrator": "RK4", "timestep": 2.0e-4}  # auto が選ぶのと同じ積分器と刻みを、明示して使う


def _kinds(events: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ev in events:
        out[ev["type"]] = out.get(ev["type"], 0) + 1
    return out


def _speed(engine: Engine) -> float:
    return max(abs(float(engine.data.qvel[i])) for i in engine.built.joint_dof.values())


def _spin_up(engine: Engine, minimum: int = 4, limit: int = 5000) -> None:
    """細分が ``minimum`` 回以上になるまで進める。"""
    for _ in range(limit):
        engine.step(1)
        if engine.substeps >= minimum:
            return
    raise AssertionError("the finger never became fast enough")


class TestRotationLimit:
    def test_fast_rotation_is_integrated_in_substeps_and_the_energy_balance_holds(self):
        engine = Engine(Scenario(**SPIN))
        assert (engine.built.integrator, engine.timestep) == ("RK4", 2.0e-4)  # 組み立て時の選択は変わらない
        steps, most, worst = 5000, 1, 0.0
        for _ in range(steps):
            engine.step(1)
            most = max(most, engine.substeps)
            worst = max(worst, _speed(engine) * engine.timestep / engine.substeps)
        assert most >= 8  # 前提: 細分が必要な速さに達している
        assert _speed(engine) > 1000.0
        assert worst < 1.5 * AUTO_MAX_ROTATION  # 1 回の積分の回転は上限の付近に収まっている
        assert engine.halted is None
        assert _kinds(engine.drain_events()) == {"built": 1}  # unresolved_step も energy_created も出ない
        frame = engine.snapshot(paths=False)
        assert frame["energy"]["created_rel"] < 1.0e-4
        assert frame["diag"]["unresolved_steps"] == 0
        # ステップの数え方と時刻の進み方は変わらない
        assert engine.step_count == steps
        assert engine.time == pytest.approx(steps * 2.0e-4, rel=1e-9)
        assert engine.model.opt.timestep == 2.0e-4

    def test_explicit_integrator_is_never_subdivided(self):
        """同じ積分器と刻みを明示すると細分しない。その場合の誤差が、細分で取り除いているもの。"""
        engine = Engine(Scenario(**SPIN, options=FORCED))
        for _ in range(5000):
            engine.step(1)
            assert engine.substeps == 1
        kinds = _kinds(engine.drain_events())
        assert kinds.get("unresolved_step", 0) > 0 and kinds.get("energy_created", 0) == 1
        assert "step_refined" not in kinds
        frame = engine.snapshot(paths=False)
        assert frame["energy"]["created_rel"] > 1.0e-2
        assert (frame["diag"]["substeps"], frame["diag"]["refine"]) == (1, 1)

    def test_ordinary_motion_is_hardly_subdivided(self):
        """全組織の指を、筋力の急変と弾き（400°/s）で揺さぶる。通常の速さでは、回転の速さによる細分は起きない。

        索が張る瞬間の 1〜2 ステップだけは半分に分ける（TestCableGoingTaut）。計算量はほとんど増えない。
        """
        engine = Engine(Scenario.from_preset("full"))
        stimuli = [
            {"type": "set_muscle_force", "muscle": "fdp", "force": 30.0},
            {"type": "kick", "joint": "pip", "deg_s": 400.0},
            {"type": "set_muscle_force", "muscle": "edc", "force": 30.0},
            {"type": "kick", "joint": "dip", "deg_s": -400.0},
            {"type": "set_muscle_force", "muscle": "fdp", "force": 0.0},
            {"type": "kick", "joint": "mcp", "deg_s": 400.0},
        ]
        halved = 0
        for command in stimuli:
            engine.apply(command)
            for _ in range(1000):
                engine.step(1)
                assert engine.substeps in (1, 2)
                halved += engine.substeps == 2
        assert 0 < halved < 0.05 * 6000  # 筋力を 30 N ずつ切り替え続けるこの揺さぶりでも、6000 ステップのうち 5 % 未満（実測 2.6 %）
        assert engine.snapshot(paths=False)["diag"]["refine"] == 1
        assert "step_refined" not in _kinds(engine.drain_events())

    @pytest.mark.parametrize("timestep", [1.0e-3, 5.0e-3])
    def test_strong_force_from_rest_with_a_coarse_step_is_subdivided_from_the_first_step(self, timestep):
        """静止から強い力で動き出す最初のステップ: いまの速さ（0）ではなく、加速度から見積もった速さで決める。"""
        engine = Engine(Scenario(**SPIN, options={"timestep": timestep}))
        assert (engine.built.integrator, engine.timestep) == ("RK4", timestep)  # 線形化した系は、この刻みで安定
        assert _speed(engine) == 0.0
        engine.step(1)
        assert engine.substeps >= 16
        engine.step(round(0.25 / timestep) - 1)
        assert engine.halted is None
        assert engine.time == pytest.approx(0.25, rel=1e-9)
        kinds = _kinds(engine.drain_events())
        assert "halted" not in kinds and "energy_created" not in kinds and "unresolved_step" not in kinds
        assert engine.snapshot(paths=False)["energy"]["created_rel"] < 1.0e-4

    def test_subdivision_stops_at_256_however_hard_the_start(self):
        """細分には上限（256 回）がある。際限なく細かくして計算が進まなくなるより、足りない速さは別に知らせる設計。"""
        engine = Engine(Scenario(**SPIN, options={"timestep": 5.0e-3}))
        dt = engine.timestep
        acceleration = max(abs(float(engine.data.qacc[i])) for i in engine.built.joint_dof.values())
        assert acceleration * dt * dt > 2 * 256 * AUTO_MAX_ROTATION  # 前提: 上限が無ければ 512 回以上に分ける強さ
        for _ in range(5):
            engine.step(1)
            assert engine.substeps == 256
        assert engine.snapshot(paths=False)["diag"]["substeps"] == 256
        assert engine.halted is None and engine.time == pytest.approx(5 * dt, rel=1e-9)

    def test_result_does_not_depend_on_how_steps_are_chunked(self):
        def run(chunks: list[int]):
            engine = Engine(Scenario(**SPIN))
            for n in chunks:
                engine.step(n)
            return engine.state_vector().tobytes(), engine.time, engine.drain_events()

        one_by_one = run([1] * 1200)
        assert run([1200]) == one_by_one
        assert run([7] * 171 + [3]) == one_by_one


class TestWhatRunsInsideASubdividedStep:
    def test_muscle_activation_follows_the_same_time_course(self):
        """筋の張力は時定数 20 ms の 1 次遅れで指令に近づく。細分していても、1 ステップあたりの進み方は同じ。"""
        engine = Engine(Scenario(**SPIN))
        _spin_up(engine)
        act = engine.built.muscles["fdp"]
        dt, tau = engine.timestep, engine.built.params.muscle_tau
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 10.0})
        subdivided = 0
        for n in range(1, 201):
            engine.step(1)
            subdivided += engine.substeps > 1
            expected = 10.0 + (30.0 - 10.0) * math.exp(-n * dt / tau)
            assert float(engine.data.ctrl[act]) == pytest.approx(expected, rel=1e-9)
        assert subdivided > 150  # 前提: この間ほとんどのステップを細分している

    def test_lock_drive_keeps_its_rate_and_the_model_hash_is_taken_at_the_nominal_step(self):
        engine = Engine(Scenario(**SPIN))
        _spin_up(engine)
        engine.drain_events()
        start = engine.apply({"type": "lock_joint", "joint": "mcp"})["deg"]  # いまの角度で保持してから、一定角速度で動かす
        t0 = engine.time
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": start + 90.0, "rate_deg_s": 900.0})
        subdivided = 0
        reached = None
        for _ in range(1000):
            engine.step(1)
            subdivided += engine.substeps > 1
            reached = next((ev for ev in engine.drain_events() if ev["type"] == "lock_reached"), None)
            if reached:
                break
        assert reached is not None and subdivided > 100  # 前提: 駆動の間も細分している
        assert reached["time"] - t0 == pytest.approx(90.0 / 900.0, abs=1.5 * engine.timestep)
        goal = math.radians(start + 90.0)
        assert float(engine.model.eq_data[engine.built.lock_eq["mcp"], 0]) == goal  # 保持角は目標の値そのもの
        # 到着した瞬間（細分の途中）に取り直すモデルの識別子は、1 ステップの刻みのモデルのもの
        assert engine.model.opt.timestep == engine.timestep
        assert engine.built.model_hash == build_model(engine.scenario).model_hash

    def test_halt_in_the_middle_of_a_subdivided_step_restores_the_step_boundary(self, monkeypatch):
        engine = Engine(Scenario(**SPIN))
        _spin_up(engine)
        engine.drain_events()
        state, time, count = engine.state_vector().tobytes(), engine.time, engine.step_count
        calls = {"n": 0}

        def check(data):
            calls["n"] += 1
            return "runaway_velocity" if calls["n"] == 3 else None  # 細分の 3 回目で発散したことにする

        monkeypatch.setattr(engine._health, "check", check)
        assert engine.step(5) == 0
        assert engine.halted == "runaway_velocity"
        # ステップの切れ目の状態に戻っている（細分の途中の状態を残さない）
        assert engine.state_vector().tobytes() == state
        assert (engine.time, engine.step_count) == (time, count)
        assert engine.model.opt.timestep == engine.timestep == 2.0e-4
        (event,) = [ev for ev in engine.drain_events() if ev["type"] == "halted"]
        assert (event["step"], event["time"]) == (count, time)
        assert time < event["at_time"] < time + engine.timestep
        assert engine.step(5) == 0  # 停止したまま

    @pytest.mark.parametrize("failing_call", [2, "last"])
    def test_exception_in_the_middle_of_a_subdivided_step_leaves_the_engine_on_the_time_grid(self, failing_call):
        """細分の途中で例外が出ても（監視の不具合、割り込み）、時刻はステップの切れ目に戻る。戻さないと、
        以後の全ステップが切れ目からずれたまま進む（時刻が刻みの整数倍でなくなる）。"""
        engine = Engine(Scenario(**SPIN))
        _spin_up(engine)
        k = engine._substep_count()
        assert k >= 4
        time, count = engine.time, engine.step_count
        observe, calls = engine._observe, {"n": 0}
        target = k if failing_call == "last" else failing_call

        def broken(last=True):
            calls["n"] += 1
            if calls["n"] == target:
                if last:
                    observe(last)  # 最後の積分の監視が終わってから失敗した場合: このステップは完了している
                raise RuntimeError("monitor bug")
            return observe(last)

        engine._observe = broken
        with pytest.raises(RuntimeError, match="monitor bug"):
            engine.step(3)
        done = 1 if failing_call == "last" else 0
        assert engine.step_count == count + done
        assert engine.time == pytest.approx(time + done * engine.timestep, abs=1e-15)
        assert engine.model.opt.timestep == engine.timestep
        engine._observe = observe
        assert engine.step(2) == 2 and engine.halted is None
        assert engine.time == pytest.approx(time + (done + 2) * engine.timestep, abs=1e-15)

    @pytest.mark.parametrize("failing_call", [1, 2, 3])
    def test_exception_in_a_subdivided_step_also_puts_back_the_lock_drive_and_the_muscle_command(self, failing_call):
        """巻き戻すのは状態だけではない。保持角の駆動と筋力の指令は状態の外に持っているので、一緒に戻さないと、
        時間が進まないのに保持角だけが進み（細分 1 回につき 1/k ステップぶん）、続きが元の実行と一致しなくなる。"""
        def prepared() -> Engine:
            engine = Engine(Scenario(tissues=["fdp", "edc"], muscle_forces={"fdp": 30.0}))
            _spin_up(engine, minimum=16)
            engine.apply({"type": "lock_joint", "joint": "dip", "rate_deg_s": 3600.0,
                          "deg": math.degrees(float(engine.data.qpos[engine.built.joint_qpos["dip"]])) + 300.0})
            engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 5.0})
            engine.step(3)
            return engine

        broken, plain = prepared(), prepared()
        assert broken._substep_count() >= 4 and broken._lock_rate and broken._act_goal
        lock, row = dict(broken._lock_now), broken.model.eq_data[broken.built.lock_eq["dip"], 0]
        goal, count = dict(broken._act_goal), broken.step_count
        observe, calls = broken._observe, {"n": 0}

        def failing(last=True):
            calls["n"] += 1
            if calls["n"] == failing_call:
                raise RuntimeError("monitor bug")
            return observe(last)

        broken._observe = failing
        with pytest.raises(RuntimeError, match="monitor bug"):
            broken.step(1)
        broken._observe = observe
        assert broken.step_count == count
        assert broken._lock_now == lock and broken.model.eq_data[broken.built.lock_eq["dip"], 0] == row
        assert broken._act_goal == goal
        assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
        broken.step(300)
        plain.step(300)
        assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
        assert broken._lock_now == plain._lock_now

    def test_force_applied_without_lag_is_subdivided_from_the_first_step(self):
        """遅れなし（muscle_tau = 0）で筋力を指令すると、力は次のステップから丸ごと掛かる。細分の判定が古い加速度
        （力を掛ける前の 0）を見ていると、最初の 1 ステップだけ粗いまま積分する。シナリオで与えた場合と同じになる。"""
        spec = {"tissues": ["fdp"], "options": {"timestep": 1.0e-3}, "param_overrides": {"muscle_tau": 0.0}}
        commanded = Engine(Scenario(**spec))
        commanded.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
        given = Engine(Scenario(**spec, muscle_forces={"fdp": 30.0}))
        assert commanded._substep_count() == given._substep_count() >= 16
        commanded.step(50)
        given.step(50)
        assert commanded.state_vector().tobytes() == given.state_vector().tobytes()


class TestCableGoingTaut:
    """張った直後の索が速く伸びているステップを、半分に分けて積分する。"""

    # 検証で見つかった例（既定の減衰、関節の粘性つき、関節の速さは 40 rad/s 未満）。側索を硬く（7.6 倍）・長く
    # （+11.6 mm）した指を弾くと、たるんでいた側索とレール端の索が勢いよく張る。指定の刻み 0.59 ms に対して自動で
    # 選ばれる 0.074 ms は、静止時の剛性で見ると安定の範囲にぎりぎり入っている（安全率 1.2 を使い切る値）。
    SAMPLE = {
        "tissues": ["joint_viscosity", "volar_plate_mcp", "intrinsic", "lateral_band"],
        "tissue_settings": {"lateral_band": {"slack_mm": 11.593672117795922, "stiffness_scale": 7.619082354829639}},
        "initial_pose_deg": {"mcp": 18.918778076084415, "pip": 37.31320982211105, "dip": 4.4749329553090345},
        "options": {"integrator": "auto", "timestep": 0.0005895320284972859},
    }

    def _run(self, *, rule: bool) -> tuple[Engine, int]:
        engine = Engine(Scenario.model_validate(self.SAMPLE))
        if not rule:
            engine._cab_idx = []  # 張っていく索の判定を止める（この実行ではモデルを作り直さないので、止まったままになる）
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": -339.3385341475191})
        engine.apply({"type": "kick", "joint": "pip", "deg_s": 69.41671178331785})
        engine.apply({"type": "set_muscle_force", "muscle": "intrinsic", "force": 6.848971573823912})
        steps = round(0.32 / engine.timestep)
        halved = 0
        for i in range(steps):
            if i == steps // 2:
                engine.apply({"type": "set_muscle_force", "muscle": "intrinsic", "force": 18.949390342539754})
            engine.step(1)
            halved += engine.substeps == 2
            assert engine.substeps in (1, 2)  # 関節は遅いので、回転の速さによる細分は起きない
        return engine, halved

    def test_energy_is_not_created_when_a_cable_is_caught_while_lengthening_fast(self):
        engine, halved = self._run(rule=True)
        assert engine.timestep == pytest.approx(0.0005895320284972859 / 8)
        frame = engine.snapshot(paths=False)
        assert frame["energy"]["created_rel"] < 1.0e-5  # 実測 0
        kinds = _kinds(engine.drain_events())
        assert "step_refined" not in kinds and "energy_created" not in kinds
        assert frame["diag"]["refine"] == 1
        assert 10 <= halved <= 0.03 * round(0.32 / engine.timestep)  # 半分に分けたのは全体の 3 % 未満（実測 1 %）

    def test_without_the_rule_the_same_run_creates_energy(self):
        """対照: 判定を止めると、同じ実行で収支の 1 % のエネルギーが湧く（湧いた後で刻みが半分になり、警告が出る）。"""
        engine, halved = self._run(rule=False)
        events = engine.drain_events()
        kinds = _kinds(events)
        assert kinds["step_refined"] == 1 and kinds["energy_created"] == 1
        (warned,) = [ev for ev in events if ev["type"] == "energy_created"]
        assert warned["relative"] > 1.0e-2 and warned["time"] < 0.02  # 開始から 8 ms で、収支の 1.2 %
        assert halved > 0  # 湧いた後は、刻みを半分にして進んでいる

    @staticmethod
    def _resting_engine():
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc", "central_slip"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.step(3000)
        assert _speed(engine) < 10.0  # ゆっくり動いているだけ（回転の速さによる細分は 500 rad/s を超えてから）
        m, d = engine.model, engine.data
        d.ten_length[:] = m.tendon_lengthspring[:, 1] - 1.0e-3  # すべての索を 1 mm たるませ、止める
        d.ten_velocity[:] = 0.0
        return engine

    def _set(self, engine, x: float, v: float) -> None:
        tid = engine.built.strings["central_slip"].tendon_id
        engine.data.ten_length[tid] = engine.model.tendon_lengthspring[tid, 1] + x
        engine.data.ten_velocity[tid] = v

    def test_criterion_is_the_ratio_of_damping_force_to_spring_force(self):
        engine = self._resting_engine()
        assert engine._substep_count() == 1
        string = engine.built.strings["central_slip"]
        x = 1.0e-4
        threshold = AUTO_TANGENT_RATIO * string.stiffness * x / string.damping  # c·v = 比 × k·x となる速さ
        assert 0.1 < threshold < 10.0  # 前提: 現実的な速さ [m/s]
        for factor, expected in [(1.01, 2), (0.99, 1), (-1.01, 1), (10.0, 2)]:
            self._set(engine, x, factor * threshold)
            assert engine._substep_count() == expected, factor

    def test_cable_that_becomes_taut_within_the_step_counts(self):
        engine = self._resting_engine()
        dt, v = engine.timestep, 0.5
        for slack, expected in [(0.5 * v * dt, 2), (0.99 * v * dt, 2), (1.01 * v * dt, 1), (5.0 * v * dt, 1)]:
            self._set(engine, -slack, v)
            assert engine._substep_count() == expected, slack
        self._set(engine, -0.5 * v * dt, -v)  # 縮んでいく索は張らない
        assert engine._substep_count() == 1

    def test_undamped_cable_does_not_count(self):
        """減衰が 0 の索は、張力則がただのばねになる（接線剛性は k のまま）。張る瞬間も、速く伸びていても数えない。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc", "central_slip"], options={"gravity": [0.0, 0.0, 0.0]},
                                 param_overrides={"cable_damping_ratio": 0.0}))
        engine.step(1000)
        m, d = engine.model, engine.data
        assert engine.built.strings["central_slip"].damping == 0.0
        d.ten_length[:] = m.tendon_lengthspring[:, 1] - 1.0e-3
        d.ten_velocity[:] = 0.0
        dt = engine.timestep
        for x, v in [(-0.5 * 0.5 * dt, 0.5), (1.0e-6, 5.0), (1.0e-4, 50.0)]:
            self._set(engine, x, v)
            assert engine._substep_count() == 1, (x, v)

    def test_only_one_halving_and_it_follows_the_refine_factor(self):
        engine = self._resting_engine()
        tids = [s.tendon_id for s in engine.built.strings.values()]
        for tid in tids:  # 全部の索が当てはまっても、分けるのは 1 回（半分）だけ
            engine.data.ten_length[tid] = engine.model.tendon_lengthspring[tid, 1] + 1.0e-6
            engine.data.ten_velocity[tid] = 5.0
        assert engine._substep_count() == 2
        engine._refine = 4  # 湧いたエネルギーで刻みを細かくした後は、その刻みをさらに半分にする
        assert engine._substep_count() == 8

    def test_ramped_cable_is_judged_with_its_current_stiffness(self):
        """張り付けの立ち上げ中は、剛性も減衰もモデルの中で変わる。判定はいまの値で行う。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.step(2000)
        engine.apply({"type": "attach", "tissue": "central_slip"})
        tid = engine.built.strings["central_slip"].tendon_id
        assert engine.model.tendon_stiffness[tid] == 0.0  # 立ち上げの最初は剛性 0（力を出さない）
        engine.data.ten_length[:] = engine.model.tendon_lengthspring[:, 1] - 1.0e-3
        engine.data.ten_velocity[:] = 0.0
        self._set(engine, 1.0e-4, 5.0)
        assert engine._substep_count() == 1  # 剛性も減衰も 0 の索は数えない
        engine.step(500)  # 立ち上げの途中（0.05 s）
        k, c = float(engine.model.tendon_stiffness[tid]), float(engine.model.tendon_damping[tid])
        string = engine.built.strings["central_slip"]
        assert 0.0 < k < string.stiffness and 0.0 < c < string.damping
        engine.data.ten_length[:] = engine.model.tendon_lengthspring[:, 1] - 1.0e-3
        engine.data.ten_velocity[:] = 0.0
        threshold = AUTO_TANGENT_RATIO * k * 1.0e-4 / c
        self._set(engine, 1.0e-4, 1.01 * threshold)
        assert engine._substep_count() == 2
        self._set(engine, 1.0e-4, 0.99 * threshold)
        assert engine._substep_count() == 1


class TestRefinementOnCreatedEnergy:
    # 減衰をすべて 0 にして屈筋で強く引くと、結節点 T がレール端を越えて DIP のドラムに入り、腱長が跳ぶ
    # （tests/test_node_overrun.py）。跳びのたびに力学的エネルギーが不連続に増えるので、細分の引き金になる。
    SCENARIO = {
        "tissues": ["lateral_slip", "intrinsic", "medial_slip", "terminal_tendon", "fdp", "fds"],
        "muscle_forces": {"intrinsic": 11.37, "fdp": 23.92, "fds": 11.44},
        "param_overrides": {"cable_damping_ratio": 0.0, "rein_damping_ratio": 0.0, "muscle_damping": 0.0},
    }

    def test_created_energy_halves_the_step_and_the_factor_persists(self):
        engine = Engine(Scenario(**self.SCENARIO))
        engine.step(400)
        refined = [ev for ev in engine.drain_events() if ev["type"] == "step_refined"]
        assert refined
        assert [ev["factor"] for ev in refined] == [2**i for i in range(1, len(refined) + 1)]
        assert refined[-1]["factor"] <= AUTO_MAX_REFINE
        relative = [ev["relative"] for ev in refined]
        assert relative[0] > AUTO_REFINE_REL
        assert all(b - a > AUTO_REFINE_REL * 0.5 for a, b in zip(relative, relative[1:], strict=False))  # 増えた分で判定
        for ev in refined:
            assert ev["timestep"] == pytest.approx(engine.timestep / ev["factor"])
        factor = refined[-1]["factor"]
        assert engine.snapshot(paths=False)["diag"]["refine"] == factor
        engine.step(1)
        assert engine.substeps >= factor
        # 組織を張り付け直しても（モデルの作り直し）、細かくした倍率は保つ
        engine.apply({"type": "attach", "tissue": "volar_plate_dip"})
        assert engine.snapshot(paths=False)["diag"]["refine"] == factor
        engine.step(1)
        assert engine.substeps >= factor
        assert engine.timestep == 1.0e-4  # 1 ステップの時間は変わらない

    @pytest.mark.parametrize("command", [{"type": "reset"}, {"type": "set_options", "timestep": 2.0e-4}])
    def test_reset_and_new_options_start_over(self, command):
        engine = Engine(Scenario(**self.SCENARIO))
        engine.step(400)
        assert engine.snapshot(paths=False)["diag"]["refine"] > 1
        engine.apply(command)
        assert engine.snapshot(paths=False)["diag"]["refine"] == 1

    def test_explicit_integrator_is_not_refined(self):
        engine = Engine(Scenario(**self.SCENARIO, options={"integrator": "RK4", "timestep": 1.0e-4}))
        engine.step(400)
        kinds = _kinds(engine.drain_events())
        assert "step_refined" not in kinds and kinds.get("energy_created") == 1
        assert engine.snapshot(paths=False)["diag"]["refine"] == 1

    def test_refinement_stops_at_sixteen_and_the_rest_is_only_reported(self):
        """倍率は 16 で頭打ち。その先は、湧き続けても刻みを細かくし続けない（倍々に遅くなって計算が進まなくなる）。"""
        engine = Engine(Scenario(tissues=[], options={"gravity": [0.0, 0.0, 0.0]}))
        dof = engine.built.joint_dof["pip"]
        created = []
        for _ in range(8):
            engine.data.qvel[dof] += 5.0  # 収支に載らない速さを外から書き足す（毎回 0.05 mJ 以上が湧いたことになる）
            engine.step(1)
            created.append(engine.snapshot(paths=False)["energy"]["created"])
        assert all(b > 1.2 * a for a, b in zip(created, created[1:], strict=False))  # 前提: 最後まで湧き続けている
        events = engine.drain_events()
        assert [ev["factor"] for ev in events if ev["type"] == "step_refined"] == [2, 4, 8, 16]
        assert _kinds(events)["energy_created"] == 1  # 湧いたこと自体は、別のイベントで 1 度知らせてある
        diag = engine.snapshot(paths=False)["diag"]
        assert (diag["refine"], diag["substeps"]) == (16, 16)

    def test_tiny_amounts_of_created_energy_do_not_refine_the_step(self):
        """湧いた量が収支の規模の 0.1 % を超えていても、1 µJ に満たなければ細かくしない（ほとんど動いていない指の
        わずかな誤差で、計算を倍々に遅くしない）。減衰の無い掌側板に PIP を 50°/s で当てる（運動エネルギー 1.5 µJ）。"""
        engine = Engine(Scenario(tissues=["volar_plate_pip"], param_overrides={"cable_damping_ratio": 0.0},
                                 options={"gravity": [0.0, 0.0, 0.0], "timestep": 1.0e-3},
                                 initial_velocity_deg_s={"pip": -50.0}))
        assert engine.scenario.options.integrator == "auto" and engine.timestep == 1.0e-3
        engine.step(200)
        assert "step_refined" not in _kinds(engine.drain_events())
        frame = engine.snapshot(paths=False)
        assert (frame["diag"]["refine"], frame["diag"]["substeps"]) == (1, 1)
        created, scale = frame["energy"]["created"], frame["energy"]["scale"]
        assert AUTO_REFINE_REL * scale < created < AUTO_REFINE_ABS  # 前提: 割合では超え（実測 0.46 %）、量では届かない（7 nJ）

    def test_after_a_ramp_ends_refinement_is_judged_on_the_new_balance(self):
        """立ち上げが済むと収支を取り直す（湧いた量を 0 から数え直す）。細分の判定も、取り直した後の量で行う
        （取り直す前の量を基準に残すと、それを超えるまで、湧いても細かくならない）。"""
        engine = Engine(Scenario(**self.SCENARIO), EngineConfig(ramp_time=0.05))
        engine.apply({"type": "attach", "tissue": "volar_plate_dip"})  # 0.05 s（500 ステップ）の立ち上げを始める
        engine.step(1000)  # 実測: 316 ステップ目に細分、500 で立ち上げ終了、765 で次の細分
        kinds = [ev["type"] for ev in engine.drain_events() if ev["type"] in ("step_refined", "ramp_done")]
        assert kinds.count("ramp_done") == 1
        done = kinds.index("ramp_done")
        assert "step_refined" in kinds[:done]  # 前提: 立ち上げの途中で 1 度細かくしている（基準が 0 でなくなる）
        assert "step_refined" in kinds[done + 1:]  # 取り直した後に湧いた分で、もう 1 度細かくする

    def test_every_frame_shows_at_least_the_fixed_factor(self):
        """倍率を上げたステップの直後のフレームでも、「いまの分割数」は「固定した倍率」以上
        （画面に「いま 1/2 に細分（うち 1/4 は固定）」と出ない）。安定性の余裕も、実際に使っている刻みで出す。"""
        engine = Engine(Scenario(**self.SCENARIO))
        raised = 0
        for _ in range(400):
            before = engine.snapshot(paths=False)["diag"]["refine"]
            engine.step(1)
            diag = engine.snapshot(paths=False)["diag"]
            assert diag["substeps"] >= diag["refine"]
            raised += diag["refine"] > before
        assert raised >= 1  # 前提: この間に倍率が上がっている
        assert diag["rate_dt"] == pytest.approx(diag["rate_max"] * engine.timestep / diag["refine"], rel=1e-12)
        assert diag["omega_dt"] == pytest.approx(diag["omega_max"] * engine.timestep / diag["refine"], rel=1e-12)
        assert diag["timestep"] == engine.timestep  # 1 ステップの時間そのものは変わらない


class TestForceThatIsStillBuildingUp:
    """筋力は 1 次遅れ（既定 20 ms）で掛かる。指令した直後は、力も、それによる加速度も、まだ指令の前のままである。"""

    @pytest.mark.parametrize(("timestep", "needed"), [(5.0e-3, 256), (2.0e-3, 16)])
    def test_first_step_after_a_lagged_muscle_command_is_subdivided_for_the_force_it_applies(self, timestep, needed):
        """いまの加速度だけ見ていると、粗い刻みでは最初のステップ（その間に指令値の 1〜2 割が掛かる）を粗いまま積分して、
        DIP の角度が 5° ずれた。このステップで増える力ぶんの加速度を足して見積もる。"""
        engine = Engine(Scenario(tissues=["fdp"], options={"timestep": timestep}))
        assert (engine.built.integrator, engine.timestep) == ("RK4", timestep)
        before = engine._substep_count()
        force = float(engine.data.actuator_force.max())
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
        assert float(engine.data.actuator_force.max()) == force == 0.0  # 前提: 指令した時点では、まだ力は掛かっていない
        assert before < needed  # 前提: 指令の前の加速度（重力だけ）で決めると、足りない
        engine.step(1)
        assert engine.substeps == needed
        assert "unresolved_step" not in _kinds(engine.drain_events())
        # 分けた 1 回あたりの回転は、規則の上限（AUTO_MAX_ROTATION）に収まる。指令の前の加速度で決めていたときは、
        # 5 ms の刻みで 1 回あたり 0.09 rad 回っていた（DIP は 86.3°。いまは 81.4°）
        turned = abs(float(engine.data.qpos[engine.built.joint_qpos["dip"]]))
        assert turned > math.radians(5.0) and turned / engine.substeps < AUTO_MAX_ROTATION

    def test_estimate_of_the_added_muscle_acceleration_matches_a_full_recomputation(self):
        """増える筋力ぶんの加速度（質量行列で割るだけの見積もり）は、筋力を実際に増やして計算し直した値と一致する。"""
        import mujoco  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        engine = Engine(Scenario.from_preset("full"))
        engine.step(50)
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 25.0})
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 12.0})
        m, d = engine.model, engine.data
        predicted = d.qacc + engine._muscle_step_acceleration()
        before = d.qacc.copy()
        for act, goal in engine._act_goal.items():
            d.ctrl[act] += (goal - d.ctrl[act]) * engine._act_alpha
        mujoco.mj_forward(m, d)
        assert float(np.abs(d.qacc - before).max()) > 100.0  # 前提: 見積もる量は小さくない
        assert np.allclose(predicted, d.qacc, rtol=1e-9, atol=1e-6)

    def test_new_options_show_one_substep_until_a_step_is_taken(self):
        """計算の設定を変えた直後のフレームに、前の設定での細分の回数を残さない（リセット直後と同じ 1 にする）。"""
        engine = Engine(Scenario(**SPIN, options={"timestep": 5.0e-3}))
        engine.step(2)
        assert engine.snapshot(paths=False)["diag"]["substeps"] == 256
        engine.apply({"type": "set_options", "gravity": [0.0, 0.0, 0.0]})
        diag = engine.snapshot(paths=False)["diag"]
        assert (diag["substeps"], diag["refine"]) == (1, 1)


class TestLockIsNotMistakenForCreatedEnergy:
    """動いている関節を保持すると、拘束が関節の運動エネルギーを 2 ms ほどで吸い取る。この仕事を刻み両端の仕事率の
    台形則で数えると (h/τ)²/12 ほど（0.2 ms で 0.1〜0.3 %）ずれ、減衰の無い指では、そのずれがそのまま「湧いた
    エネルギー」に見えた（本当の力学的エネルギーは 1e-6 の相対誤差で合っている）。細分が誤って働き、リセットするまで
    2〜4 倍遅くなっていた。保持を掛けた直後の LOCK_SETTLE_TIME の間は、拘束の仕事を収支から逆算する。"""

    def test_settling_time_is_ten_time_constants_of_the_lock(self):
        assert pytest.approx(10.0 * LOCK_SOLREF[0]) == LOCK_SETTLE_TIME == 0.02

    def test_locking_a_moving_joint_of_a_frictionless_finger_does_not_refine_the_step(self):
        engine = Engine(load_scenario("01_bare"))
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 400.0})
        engine.step(200)
        engine.apply({"type": "lock_joint", "joint": "mcp"})
        engine.step(2000)
        kinds = _kinds(engine.drain_events())
        assert "step_refined" not in kinds and "energy_created" not in kinds
        frame = engine.snapshot(paths=False)
        assert frame["diag"]["refine"] == 1
        assert frame["energy"]["work_constraint"] < -1.0e-3  # 前提: 保持は 1 mJ を超えるエネルギーを吸い取っている
        assert frame["energy"]["created_rel"] < 1.0e-6
        assert abs(frame["energy"]["residual_rel"]) < 1.0e-6

    def test_repeated_locking_and_releasing_keeps_the_full_step(self):
        engine = Engine(Scenario(tissues=[]))
        for _ in range(8):
            engine.apply({"type": "lock_joint", "joint": "mcp"})
            engine.step(round(0.1 / engine.timestep))
            engine.apply({"type": "unlock_joint", "joint": "mcp"})
            engine.step(round(0.1 / engine.timestep))
        assert "step_refined" not in _kinds(engine.drain_events())
        assert engine.snapshot(paths=False)["diag"]["refine"] == 1
        engine.step(1)
        assert engine.substeps == 1

    def test_constraint_work_is_inferred_only_while_the_lock_settles(self, monkeypatch):
        """逆算している間は、その刻みの誤差を検査できない。だから保持を掛けた直後の短い間だけにする。"""
        engine = Engine(load_scenario("01_bare"))
        seen: list[tuple[float, bool]] = []
        update = engine._ledger.update

        def spy(model, data, infer_constraint=False):
            seen.append((float(data.time), bool(infer_constraint)))
            return update(model, data, infer_constraint=infer_constraint)

        def only_until(end: float) -> bool:
            """end までの刻みだけ逆算しているか（ちょうど境目の刻みは、時刻の丸めでどちらにもなる）。"""
            return all(inferred == (time < end) for time, inferred in seen if abs(time - end) > 1.0e-9)

        monkeypatch.setattr(engine._ledger, "update", spy)
        engine.step(50)
        assert seen and not any(inferred for _, inferred in seen)  # 保持していない間は逆算しない
        seen.clear()
        engine.apply({"type": "lock_joint", "joint": "mcp"})
        start = engine.time
        engine.step(round(3 * LOCK_SETTLE_TIME / engine.timestep))
        assert only_until(start + LOCK_SETTLE_TIME)
        settling = sum(inferred for _, inferred in seen)
        assert abs(settling - LOCK_SETTLE_TIME / engine.timestep) <= 1 and settling < len(seen)
        # 保持角を動かしている間と、着いた直後も逆算する
        seen.clear()
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 30.0, "rate_deg_s": 300.0})
        engine.step(round(0.3 / engine.timestep))
        (reached,) = [ev for ev in engine.drain_events() if ev["type"] == "lock_reached"]
        assert only_until(reached["time"] + LOCK_SETTLE_TIME)
        assert seen[0][1] and not seen[-1][1]

    def test_stopping_a_drive_half_way_starts_the_settling_time_again(self, monkeypatch):
        """駆動の途中で「いまの角度で保持」すると、保持角は急に止まる。拘束はそこでも関節の勢いを吸い取る。"""
        engine = Engine(load_scenario("01_bare"))
        engine.apply({"type": "lock_joint", "joint": "mcp"})
        engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 90.0, "rate_deg_s": 3600.0})
        engine.step(50)  # 駆動の途中（25 ms の駆動のうち 10 ms）
        seen: list[bool] = []
        update = engine._ledger.update

        def spy(model, data, infer_constraint=False):
            seen.append(bool(infer_constraint))
            return update(model, data, infer_constraint=infer_constraint)

        monkeypatch.setattr(engine._ledger, "update", spy)
        engine.apply({"type": "lock_joint", "joint": "mcp"})  # その場で止める（もう駆動していない）
        steps = round(LOCK_SETTLE_TIME / engine.timestep)
        engine.step(3 * steps)
        assert abs(sum(seen) - steps) <= 1 and all(seen[: steps - 1]) and not any(seen[steps + 1:])
        kinds = _kinds(engine.drain_events())
        assert "step_refined" not in kinds and "lock_reached" not in kinds
        assert engine.snapshot(paths=False)["energy"]["created_rel"] < 1.0e-6

    def test_rebuilding_the_model_does_not_cut_the_settling_time_short(self):
        """保持を掛けた直後に組織を張り付けても（モデルの作り直し）、落ち着くまでの扱いは続く。"""
        engine = Engine(load_scenario("01_bare"))
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 400.0})
        engine.step(200)
        engine.apply({"type": "lock_joint", "joint": "mcp"})
        until = engine._lock_settle
        engine.step(5)  # 1 ms 後。拘束はまだ運動エネルギーを吸い取っている最中
        engine.apply({"type": "attach", "tissue": "volar_plate_dip"})
        assert engine._lock_settle == until
        engine.step(2000)
        kinds = _kinds(engine.drain_events())
        assert "step_refined" not in kinds and "energy_created" not in kinds
        assert engine.snapshot(paths=False)["energy"]["created_rel"] < 1.0e-6

    def test_repeating_a_hold_that_changes_nothing_does_not_keep_the_energy_check_off(self):
        """既に止まって保持されている関節に「そのまま保持」を送り直しても、逆算の時間は延びない。延びると、同じ命令を
        20 ms より短い間隔で送り続けるだけで、エネルギーの検査（energy_created、刻みの細分）を止めておけてしまう
        （検証での実測: 3.2 % 湧いている実行が、送り直すだけで「残差 1e-18」と表示された）。"""
        spec = Scenario(tissues=["fdp"], muscle_forces={"fdp": 30.0}, locked_joints_deg={"mcp": 0.0},
                        options={"integrator": "RK4", "timestep": 2.0e-4})
        plain, resent = Engine(spec), Engine(spec)
        plain.step(450)
        for _ in range(6):
            resent.apply({"type": "lock_joint", "joint": "mcp"})  # 15 ms ごとに、何も変えない保持を送り直す
            resent.step(75)
        assert resent.state_vector().tobytes() == plain.state_vector().tobytes()
        told, same = _kinds(plain.drain_events()), _kinds(resent.drain_events())
        assert told.get("energy_created") == 1 == same.get("energy_created")  # 前提: この設定では実際に湧く
        energy = resent.snapshot(paths=False)["energy"]
        assert energy["check_paused"] is False
        assert energy["created_rel"] > 1.0e-2
        assert energy["created_rel"] == pytest.approx(plain.snapshot(paths=False)["energy"]["created_rel"], rel=1e-12)

    def test_frame_says_when_the_energy_check_is_paused(self):
        """保持角を動かしている間とその直後（RK4）は、残差と「湧いたエネルギー」は定義上 0 のままになる。その間の値を
        「異常なし」と読まれないよう、フレームに印を付ける。"""
        engine = Engine(Scenario(tissues=[]))
        assert engine.built.integrator == "RK4"
        engine.step(10)
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is False
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 9.0, "rate_deg_s": 90.0})  # 0.1 秒かけて動かす
        engine.step(round(0.05 / engine.timestep))
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is True  # 動かしている途中
        engine.step(round(0.05 / engine.timestep) + round(0.5 * LOCK_SETTLE_TIME / engine.timestep))
        assert "lock_reached" in _kinds(engine.drain_events())
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is True  # 着いた直後
        engine.step(round(LOCK_SETTLE_TIME / engine.timestep))
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is False
        engine.apply({"type": "reset"})
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is False

    def test_one_step_integrators_never_pause_the_energy_check(self):
        """1 段の積分器は、保持の仕事をその刻みに掛かった拘束力から数えられるので、検査を休ませない。"""
        engine = Engine(Scenario(tissues=[], options={"integrator": "discrete", "timestep": 2.0e-4}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 9.0, "rate_deg_s": 90.0})
        for _ in range(20):
            engine.step(25)
            assert engine.snapshot(paths=False)["energy"]["check_paused"] is False

    @pytest.mark.parametrize("command", [{"type": "reset"}, {"type": "load_scenario", "scenario": {"tissues": []}}])
    def test_starting_over_does_not_carry_the_settling_time_into_the_new_run(self, command):
        """時刻が 0 に戻るとき、前の実行の「この時刻まで」を持ち越すと、新しい実行でずっと逆算し続ける
        （保持している間、エネルギーの検査が効かなくなる）。"""
        engine = Engine(Scenario(tissues=[], locked_joints_deg={"pip": 0.0}))
        engine.step(round(0.5 / engine.timestep))
        engine.apply({"type": "lock_joint", "joint": "mcp"})  # 時刻 0.5 s で保持: 0.52 s まで逆算する
        assert engine._lock_settle > 0.5
        engine.apply(command)
        assert engine.time == 0.0 and engine._lock_settle == -math.inf

# --------------------------------------------------------------------------- 変異テストで見つかった、検査の抜け
# （コードを 1 か所ずつわざと壊しても全テストが通った箇所。壊すと落ちるテストを足した）
def test_starting_to_move_a_held_joint_starts_the_settling_time_again():
    """止まって保持されている関節の保持角を動かし始めるのは、拘束が実際に変わる操作のひとつ。逆算の時間は、
    その時点から数え直す（「そのまま保持」の送り直しとは違う）。"""
    engine = Engine(Scenario(tissues=[]))
    engine.apply({"type": "lock_joint", "joint": "pip"})
    engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
    before = engine._lock_settle
    assert before < engine.time and engine.snapshot(paths=False)["energy"]["check_paused"] is False  # 前提: 落ち着いている
    engine.apply({"type": "lock_joint", "joint": "pip", "deg": 90.0, "rate_deg_s": 90.0})
    assert engine._lock_settle == engine.time + LOCK_SETTLE_TIME

def test_reset_while_the_energy_check_is_paused_clears_the_mark_at_once():
    """保持角を動かしている最中（検査が休んでいる間）にリセットしたら、リセット直後のフレームに印を残さない。"""
    engine = Engine(Scenario(tissues=[]))
    engine.apply({"type": "lock_joint", "joint": "pip", "deg": 9.0, "rate_deg_s": 90.0})  # 0.1 秒かけて動かす
    engine.step(round(0.05 / engine.timestep))
    assert engine.snapshot(paths=False)["energy"]["check_paused"] is True  # 前提: 動かしている途中
    engine.apply({"type": "reset"})
    frame = engine.snapshot(paths=False)
    assert frame["time"] == 0.0 and frame["energy"]["check_paused"] is False

def test_command_that_lowers_the_muscle_force_does_not_coarsen_the_first_step():
    """筋力を下げる指令の直後は、このステップで減る力ぶんの加速度を足すと、見積もりが小さくなる。いまの加速度
    （まだ前の筋力のもの）より小さく見積もらない: 細分の回数は、指令の前より減らない。"""
    engine = Engine(Scenario(tissues=["fdp"], muscle_forces={"fdp": 6.0}, options={"timestep": 5.0e-3}))
    assert (engine.built.integrator, engine.timestep) == ("RK4", 5.0e-3)
    before = engine._substep_count()
    assert before == 256
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 0.0})
    assert engine._act_goal and float(engine.data.ctrl[engine.built.muscles["fdp"]]) == 6.0  # 前提: 力はまだ下がっていない
    more = engine._muscle_step_acceleration()
    dof = max(engine._joint_v_list, key=lambda i: abs(engine.data.qacc[i]))
    assert abs(engine.data.qacc[dof] + more[dof]) < 0.85 * abs(engine.data.qacc[dof])  # 前提: 足すと 15 % 以上小さくなる
    assert engine._substep_count() == before
    engine.step(1)
    assert engine.substeps == before

def _driven_and_commanded() -> Engine:
    engine = Engine(Scenario(tissues=["fdp", "edc"], muscle_forces={"fdp": 30.0}))
    _spin_up(engine, minimum=16)
    engine.apply({"type": "lock_joint", "joint": "dip", "rate_deg_s": 3600.0,
                  "deg": math.degrees(float(engine.data.qpos[engine.built.joint_qpos["dip"]])) + 300.0})
    engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 5.0})
    engine.step(3)
    return engine

def test_exception_after_the_last_integration_of_a_subdivided_step_keeps_what_the_step_advanced():
    """最後の積分の監視が終わってから例外が出た場合、このステップは完了している。保持角の駆動と筋力の指令を
    ステップの始めの値に戻してはいけない（戻すと、時間は 1 ステップ進んだのに保持角だけが 1 ステップ遅れる）。"""
    broken, plain = _driven_and_commanded(), _driven_and_commanded()
    assert broken._substep_count() >= 4 and broken._lock_rate and broken._act_goal
    count = broken.step_count
    observe = broken._observe

    def failing(last=True):
        observe(last)
        if last:
            raise RuntimeError("monitor bug")

    broken._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        broken.step(1)
    broken._observe = observe
    plain.step(1)
    assert broken.step_count == plain.step_count == count + 1
    assert broken._lock_now == plain._lock_now and broken._lock_rate == plain._lock_rate
    row = broken.built.lock_eq["dip"]
    assert broken.model.eq_data[row, 0] == plain.model.eq_data[row, 0]
    assert broken._act_goal == plain._act_goal
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    broken.step(300)
    plain.step(300)
    assert broken._lock_now == plain._lock_now
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()

def test_exception_after_the_drive_arrives_inside_a_subdivided_step_puts_the_drive_back():
    """細分の途中で保持角が目標に着き（駆動の記録が消え、逆算の時間が延びる）、そのあとの積分で例外が出た場合。
    ステップごと巻き戻すので、駆動（角速度）と「落ち着くまで」の時刻も、ステップの始めの値に戻す。戻さないと、
    保持角が目標の手前で止まったままになる（駆動が消えているので、二度と着かない）。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=["fdp", "edc"], muscle_forces={"fdp": 30.0}))
        _spin_up(engine, minimum=16)
        now = math.degrees(float(engine.data.qpos[engine.built.joint_qpos["dip"]]))
        # 3600°/s で 3.5 ステップぶん先: 4 ステップ目の途中で着く
        engine.apply({"type": "lock_joint", "joint": "dip", "rate_deg_s": 3600.0, "deg": now + 3600.0 * 3.5 * engine.timestep})
        engine.step(3)
        return engine

    broken, plain = prepared(), prepared()
    k = broken._substep_count()
    assert k >= 4 and "dip" in broken._lock_rate
    lock, rate, settle, count = dict(broken._lock_now), dict(broken._lock_rate), broken._lock_settle, broken.step_count
    row = broken.built.lock_eq["dip"]
    angle = broken.model.eq_data[row, 0]
    observe, calls = broken._observe, {"n": 0}

    def failing(last=True):
        calls["n"] += 1
        if "dip" not in broken._lock_rate:  # 着いた直後の監視で失敗したことにする
            raise RuntimeError("monitor bug")
        return observe(last)

    broken._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        broken.step(1)
    broken._observe = observe
    assert 1 < calls["n"] < k  # 前提: 着いたのは細分の途中（最初でも最後でもない）
    assert broken.step_count == count
    assert broken._lock_now == lock and broken.model.eq_data[row, 0] == angle
    assert broken._lock_rate == rate
    assert broken._lock_settle == settle
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    broken.step(300)
    plain.step(300)
    assert not broken._lock_rate and broken._lock_now == plain._lock_now
    assert broken.model.eq_data[row, 0] == plain.model.eq_data[row, 0] == math.radians(broken.scenario.locked_joints_deg["dip"])
    assert broken._lock_settle == plain._lock_settle
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    # 巻き戻したステップが出した「着いた」の知らせは、やり直したステップの分と合わせて 2 回にならない
    kinds = [[ev["type"] for ev in engine.drain_events()].count("lock_reached") for engine in (broken, plain)]
    assert kinds == [1, 1]

def test_exception_after_the_muscle_command_is_reached_inside_a_subdivided_step_puts_the_command_back():
    """細分の途中で筋力が指令値に着き（指令の残りが消える）、そのあとの積分で例外が出た場合。指令の残りも
    ステップの始めの値に戻す。戻さないと、筋力は指令値のわずか手前で止まったままになり、元の実行と一致しない。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=["fdp", "edc"], muscle_forces={"fdp": 30.0}))
        _spin_up(engine, minimum=16)
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 1.0e-4})
        return engine

    pilot, steps = prepared(), 0
    while pilot._act_goal:  # 何ステップ目で指令値に着くか
        pilot.step(1)
        steps += 1
        assert steps < 5000
    broken, plain = prepared(), prepared()
    broken.step(steps - 1)
    plain.step(steps - 1)
    k = broken._substep_count()
    act = broken.built.muscles["edc"]
    goal, count = dict(broken._act_goal), broken.step_count
    assert k >= 4 and goal == {act: 1.0e-4}
    observe, calls = broken._observe, {"n": 0}

    def failing(last=True):
        calls["n"] += 1
        if not broken._act_goal:  # 着いた直後の監視で失敗したことにする
            raise RuntimeError("monitor bug")
        return observe(last)

    broken._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        broken.step(1)
    broken._observe = observe
    assert calls["n"] < k  # 前提: 着いたのは細分の途中（最後の積分ではない）
    assert broken.step_count == count
    assert broken._act_goal == goal
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    broken.step(50)
    plain.step(50)
    assert float(broken.data.ctrl[act]) == 1.0e-4 and not broken._act_goal
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()

def test_exception_in_a_subdivided_step_restarts_the_energy_balance_at_the_step_boundary():
    """細分の途中で例外が出てステップごと巻き戻したとき、監視（収支・経路）の基準も、戻した状態から取り直す。
    取り直さないと、巻き戻した直後のフレームに、積分しかけた途中までの仕事と残差が残る。"""
    engine = Engine(Scenario(tissues=["fdp", "edc"], muscle_forces={"fdp": 30.0}))
    _spin_up(engine, minimum=8)
    assert engine._substep_count() >= 4
    before = engine.snapshot(paths=False)["energy"]
    assert before["since"] == 0.0 and before["scale"] > 0.0
    observe, calls = engine._observe, {"n": 0}

    def failing(last=True):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("monitor bug")
        return observe(last)

    engine._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        engine.step(1)
    engine._observe = observe
    energy = engine.snapshot(paths=False)["energy"]
    assert energy["since"] == engine.time > 0.0
    assert energy["residual"] == 0.0 and energy["created"] == 0.0


# --------------------------------------------------------------------------- 独立検証で見つかった欠陥の再発防止
@pytest.mark.parametrize("deg", [30.0, 60.0, 15.0, 57.0, -20.0])
def test_resending_the_same_hold_angle_changes_nothing_whatever_the_angle(deg):
    """以前: 30° で保持している関節に 30° を送り直すと「動かす」命令として扱われた（保持角をラジアンで持ち、度に
    戻した 29.999999999999996° と比べていたため）。逆算の時間が延び、偽の lock_reached が出ていた（0° では起きない）。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=[], locked_joints_deg={"mcp": deg}))
        engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
        engine.drain_events()
        return engine

    resent, plain = prepared(), prepared()
    settle, digest = resent._lock_settle, resent.built.model_hash
    for _ in range(3):
        for command in ({"type": "lock_joint", "joint": "mcp", "deg": deg}, {"type": "lock_joint", "joint": "mcp"},
                        {"type": "lock_joint", "joint": "mcp", "deg": deg, "rate_deg_s": 45.0}):
            assert resent.apply(command)["deg"] == deg
            assert resent._lock_settle == settle and not resent._lock_rate
            assert resent.snapshot(paths=False)["energy"]["check_paused"] is False
        resent.step(40)
        plain.step(40)
    assert resent.scenario.locked_joints_deg == {"mcp": deg} and resent.built.model_hash == digest
    assert _kinds(resent.drain_events()) == {}
    assert resent.state_vector().tobytes() == plain.state_vector().tobytes()


_ALL_HELD = {"mcp": 0.0, "pip": 0.0, "dip": 0.0}


def test_muscle_command_on_a_fully_held_finger_is_not_subdivided():
    """以前: 筋力の増え方の見積もりが保持（拘束）を見ていなかった。3 関節とも保持した指に粗い刻み（5 ms）で筋力を
    指令すると、回らない関節のために細分が働き、偽の energy_created と step_refined が出ていた。"""
    engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, options={"timestep": 5.0e-3}))
    assert (engine.built.integrator, engine.timestep) == ("RK4", 5.0e-3)
    engine.step(5)
    engine.drain_events()
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    assert engine._act_goal
    seen = set()
    for _ in range(100):
        engine.step(1)
        seen.add(engine.substeps)
    assert seen == {1}
    assert _kinds(engine.drain_events()) == {}
    frame = engine.snapshot(paths=False)
    assert frame["diag"]["refine"] == 1 and abs(frame["energy"]["created_rel"]) < 1e-6
    assert all(abs(joint["deg"]) < 2.0 for joint in frame["joints"].values())


def test_muscle_estimate_still_counts_the_joints_that_are_not_held():
    """保持していない関節は、これまでどおり見積もりに入る（MCP と PIP を保持して、DIP を屈筋で曲げる）。"""
    engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg={"mcp": 0.0, "pip": 0.0}, options={"timestep": 5.0e-3, "gravity": [0.0, 0.0, 0.0]}))
    before = engine._substep_count()
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    assert engine._act_goal and engine._substep_count() > before
    held = Engine(Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, options={"timestep": 5.0e-3, "gravity": [0.0, 0.0, 0.0]}))
    held.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    assert held._act_goal and held._substep_count() == 1


def test_muscle_estimate_is_skipped_when_one_step_cannot_turn_the_finger_much(monkeypatch):
    """既定の刻みでは、筋力を上限まで一度に掛けても 1 ステップの回転は上限の 1/10 に届かない。見積もり（質量行列を
    解く計算。指令のたびに 0.3 秒ほど、毎ステップ行っていた）はしない。粗い刻みでは行う。"""
    calls = []
    original = Engine._muscle_step_acceleration
    monkeypatch.setattr(Engine, "_muscle_step_acceleration", lambda self: calls.append(self.timestep) or original(self))
    fine = Engine(load_scenario("04_full_finger"))
    fine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 10.0})
    fine.step(50)
    assert fine._act_goal and calls == []
    coarse = Engine(Scenario(tissues=["fdp"], options={"timestep": 5.0e-3}))
    coarse.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    coarse.step(1)
    assert calls and set(calls) == {5.0e-3}
    assert fine._muscle_cap > 0.0 and Engine(Scenario(tissues=[]))._muscle_cap == 0.0


@pytest.mark.parametrize(("dt", "expected"), [(1.0e-4, 0.002), (1.0e-3, 0.002), (2.0e-3, 0.004), (5.0e-3, 0.010)])
def test_hold_time_constant_is_never_below_two_steps(dt, expected):
    """MuJoCo は拘束の時定数を刻みの 2 倍未満にはしない。刻みが 1 ms を超えるときは、その値をモデルに書いておく
    （書かないと、auto が細分している間だけ保持が硬くなる）。書き出す XML も同じ値を持つ。"""
    built = build_model(Scenario(tissues=["fdp"], locked_joints_deg={"dip": 0.0}, options={"integrator": "RK4", "timestep": dt}))
    assert built.timestep == dt
    rows = list(built.lock_eq.values())
    assert built.model.eq_solref[rows, 0].tolist() == pytest.approx([expected] * 3, rel=1e-12)
    assert built.model.eq_solref[rows, 1].tolist() == [LOCK_SOLREF[1]] * 3
    again = mujoco.MjModel.from_xml_string(built.xml)
    assert again.eq_solref[:, 0].tolist() == pytest.approx([expected] * 3, rel=1e-12)


def test_hold_gives_way_by_the_same_amount_whether_or_not_the_step_is_subdivided():
    """粗い刻み（5 ms）で保持した指に屈筋 30 N を掛けたときの DIP の逃げは、細分の回数に依らない。
    以前は、細分したステップだけ保持が硬くなった（時定数が刻みの 2 倍に切り上げられるため）。"""
    def deflection(forced: int) -> float:
        engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, options={"timestep": 5.0e-3}))
        if forced:
            engine._substep_count = lambda: forced
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
        engine.step(100)
        assert engine.substeps == (forced or 1)
        return engine.joint_angles_deg()["dip"]

    plain = deflection(0)
    assert 0.5 < plain < 2.0
    assert deflection(16) == pytest.approx(plain, rel=1e-3) and deflection(256) == pytest.approx(plain, rel=1e-3)


def test_energy_check_is_not_paused_when_no_joint_is_held():
    """検査を休むのは、保持の拘束がした仕事を逆算している間だけ。保持を解いて拘束が 1 つも無くなったら、逆算する
    ものが無いので休まない（保持して、すぐ解く操作を繰り返しても、検査が止まったままにならない）。"""
    engine = Engine(Scenario(tissues=[]))
    engine.apply({"type": "lock_joint", "joint": "pip"})
    engine.step(3)
    assert engine.snapshot(paths=False)["energy"]["check_paused"] is True
    engine.apply({"type": "unlock_joint", "joint": "pip"})
    engine.step(1)
    assert engine.time < LOCK_SETTLE_TIME and not engine._lock_now
    assert engine.snapshot(paths=False)["energy"]["check_paused"] is False
    # 別の関節がまだ保持されていれば、これまでどおり休む
    both = Engine(Scenario(tissues=[], locked_joints_deg={"mcp": 0.0}))
    both.apply({"type": "lock_joint", "joint": "pip"})
    both.apply({"type": "unlock_joint", "joint": "pip"})
    both.step(1)
    assert both.snapshot(paths=False)["energy"]["check_paused"] is True


def test_changing_the_load_on_a_held_finger_does_not_pause_the_energy_check():
    """保持している指の荷重（外部トルク、遅れなしの筋力）を変えても、エネルギーの検査は休まない。一時、荷重を変える
    たびに 0.02 秒休ませていたが、そうすると 20 ms より短い間隔で変わる荷重（ゆっくり増やすトルクなど）の下では検査が
    働かないままになる（1e-9 N m の変化を 10 ms ごとに送るだけで、実行の全体が検査から外れた）。"""
    engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg={"mcp": 0.0}, param_overrides={"muscle_tau": 0.0}))
    engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
    settle = engine._lock_settle
    paused = 0
    for i in range(40):
        engine.apply({"type": "set_joint_torque", "joint": "mcp", "torque": 1.0e-9 * (i % 2)})
        engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": 1.0e-3 * i})
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 0.1 * i})
        assert engine._lock_settle == settle
        for _ in range(round(0.005 / engine.timestep)):
            engine.step(1)
            paused += engine.snapshot(paths=False)["energy"]["check_paused"]
    assert paused == 0


def test_strong_load_step_on_a_held_joint_makes_the_steps_finer_instead_of_pausing_the_check():
    """保持した関節に上限の外部トルク（5 N m）を階段状に掛けると、保持の仕事の見積もり（刻み両端の台形則）がずれて
    step_refined が 1 回出る（安全側: 以後の刻みが細かくなるだけ）。生理的な大きさの荷重では出ない。"""
    def events_after(torque: float) -> dict:
        engine = Engine(Scenario(tissues=[], locked_joints_deg={"dip": 0.0}))
        engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
        engine.drain_events()
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": torque})
        engine.step(round(0.2 / engine.timestep))
        assert engine.snapshot(paths=False)["energy"]["check_paused"] is False
        return _kinds(engine.drain_events())

    assert events_after(0.5) == {}
    assert events_after(5.0) == {"step_refined": 1}


@pytest.mark.parametrize("dt", [2.0e-3, 5.0e-3])
def test_discrete_keeps_the_hold_time_constant_at_coarse_steps(dt):
    """discrete では MuJoCo は拘束の時定数に「刻みの 2 倍」の下限を掛けない。2 ms のまま書かずにおく（書くと、
    保持が 2〜5 倍柔らかくなる: 5 ms で DIP の逃げが 0.34° → 1.54°）。"""
    spec = Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, muscle_forces={"fdp": 30.0},
                    options={"integrator": "discrete", "timestep": dt})
    built = build_model(spec)
    assert built.integrator == "discrete" and built.timestep == dt
    assert built.model.eq_solref[list(built.lock_eq.values()), 0].tolist() == [LOCK_SOLREF[0]] * 3
    assert mujoco.MjModel.from_xml_string(built.xml).eq_solref[:, 0].tolist() == [LOCK_SOLREF[0]] * 3
    engine = Engine(spec)
    engine.step(round(1.0 / dt))
    assert abs(engine.joint_angles_deg()["dip"]) < 0.4


def test_muscle_estimate_on_a_partly_held_finger_does_not_cancel_the_present_acceleration():
    """一部の関節だけ保持した指では、保持していない関節の「増える筋力ぶんの加速度」の見積もりは、向きまで外れる
    ことがある（FDP だけの指で DIP を保持すると、PIP は見積もりと逆向きに回る）。いまの加速度と打ち消し合わせると
    細分が足りなくなるので、大きさを足して使う。"""
    engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg={"dip": 0.0}, options={"timestep": 2.0e-3, "gravity": [0, 0, 0]}))
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    pip = engine.built.joint_dof["pip"]
    more = engine._muscle_step_acceleration()[pip]
    now = float(engine.data.qacc[pip])
    assert now * more < 0.0  # 前提: 向きが逆で、足すと打ち消し合う
    dt = engine.timestep
    alone = (abs(float(engine.data.qvel[pip])) + abs(now + more) * dt) * dt
    added = (abs(float(engine.data.qvel[pip])) + (abs(now) + abs(more)) * dt) * dt
    assert alone < AUTO_MAX_ROTATION < added  # 前提: 打ち消し合わせると「分けなくてよい」ことになる
    assert engine._substep_count() >= 2


def test_exception_in_an_ordinary_step_also_leaves_the_engine_on_the_time_grid(monkeypatch):
    """細分していないステップ（ほとんどのステップ）の途中で止められた場合も、ステップの切れ目に戻す。以前は細分した
    ステップだけを巻き戻していたので、保持角の駆動だけが 1 ステップ進んだまま残った。"""
    def prepared() -> Engine:
        engine = Engine(load_scenario("04_full_finger"))
        now = engine.joint_angles_deg()["dip"]
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": now + 20.0, "rate_deg_s": 90.0})
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 8.0})
        engine.step(50)
        engine.drain_events()
        return engine

    broken, plain = prepared(), prepared()
    assert broken._substep_count() == 1 and broken._lock_rate and broken._act_goal
    count, clock, lock, goal = broken.step_count, broken.time, dict(broken._lock_now), dict(broken._act_goal)
    row = broken.built.lock_eq["dip"]
    angle = broken.model.eq_data[row, 0]
    integrate = mujoco.mj_step

    def interrupted(model, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(mujoco, "mj_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        broken.step(1)
    monkeypatch.setattr(mujoco, "mj_step", integrate)
    assert (broken.step_count, broken.time) == (count, clock)
    assert broken._lock_now == lock and broken.model.eq_data[row, 0] == angle and broken._act_goal == goal
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    broken.step(300)
    plain.step(300)
    assert broken.step_count == plain.step_count and broken._lock_now == plain._lock_now
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    assert broken.drain_events() == plain.drain_events()


def test_exception_in_the_step_that_finishes_a_ramp_puts_the_ramp_back():
    """張り付けた組織の立ち上げ（剛性を 0 から上げていく）が終わるステップの途中で例外が出た場合。立ち上げの記録と
    索の剛性も、ステップの始めの値に戻す。戻さないと、やり直したステップが「立ち上げ済み」の剛性で始まる。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=["fdp"], muscle_forces={"fdp": 30.0}, locked_joints_deg={"pip": -60.0},
                                 options={"timestep": 3.0e-3}), EngineConfig(ramp_time=0.0503))
        engine.step(17)
        engine.apply({"type": "attach", "tissue": "volar_plate_pip"})
        end = engine._ramps["volar_plate_pip"][0] + engine.config.ramp_time
        while engine.time + engine.timestep <= end:
            engine.step(1)
        assert engine._ramps and engine.time < end < engine.time + engine.timestep  # 次のステップの途中で終わる
        engine.drain_events()
        return engine

    broken, plain = prepared(), prepared()
    k = broken._substep_count()
    assert k >= 4
    ramps, count, digest = dict(broken._ramps), broken.step_count, broken.built.model_hash
    stiffness, damping = broken.model.tendon_stiffness.copy(), broken.model.tendon_damping.copy()
    observe = broken._observe

    def failing(last=True):
        if not broken._ramps and not last:  # 立ち上げが済んだ後の、最後でない積分で失敗したことにする
            raise RuntimeError("monitor bug")
        return observe(last)

    broken._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        broken.step(1)
    broken._observe = observe
    assert broken.step_count == count and broken._ramps == ramps and broken.built.model_hash == digest
    assert broken.model.tendon_stiffness.tolist() == stiffness.tolist()
    assert broken.model.tendon_damping.tolist() == damping.tolist()
    assert broken.drain_events() == []
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    broken.step(40)
    plain.step(40)
    assert not broken._ramps and broken.built.model_hash == plain.built.model_hash
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    assert [ev["type"] for ev in broken.drain_events()].count("ramp_done") == 1


@pytest.mark.parametrize("how", ["interrupted", "halted"])
def test_force_commands_survive_going_back_to_the_last_good_state(monkeypatch, how):
    """以前: 外部トルクと、遅れなしの筋力（muscle_tau = 0）は、命令の直後のステップが中断されるか発散で止まると、
    命令の前の値に戻っていた（この 2 つは MuJoCo の積分状態の一部で、「最後の健全な状態」に写していなかった）。"""
    engine = Engine(Scenario(tissues=["fdp"], param_overrides={"muscle_tau": 0.0}))
    engine.step(20)
    engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": 0.02})
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 12.0})
    count = engine.step_count
    if how == "interrupted":
        def interrupted(model, data):
            raise KeyboardInterrupt

        integrate = mujoco.mj_step
        monkeypatch.setattr(mujoco, "mj_step", interrupted)
        with pytest.raises(KeyboardInterrupt):
            engine.step(1)
        monkeypatch.setattr(mujoco, "mj_step", integrate)
    else:
        monkeypatch.setattr(type(engine._health), "check", lambda self, data: "runaway_velocity")
        assert engine.step(1) == 0 and engine.halted == "runaway_velocity"
    assert engine.step_count == count
    frame = engine.snapshot(paths=False)
    assert frame["joints"]["pip"]["torque_ext"] == 0.02 and frame["muscles"]["fdp"] == 12.0



# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_exception_in_the_step_that_finishes_a_ramp_leaves_the_cable_lists_of_the_step_boundary():
    """立ち上げが終わるステップを巻き戻したら、_substep_count が読む索の減衰と剛性の写し（_cab_c / _cab_rk）も、
    戻した剛性・減衰に合わせる。合わせないと、やり直すステップの細分の判定だけが「立ち上げ済み」の値を使う。"""
    engine = Engine(Scenario(tissues=["fdp"], muscle_forces={"fdp": 30.0}, locked_joints_deg={"pip": -60.0},
                             options={"timestep": 3.0e-3}), EngineConfig(ramp_time=0.0503))
    engine.step(17)
    engine.apply({"type": "attach", "tissue": "volar_plate_pip"})
    end = engine._ramps["volar_plate_pip"][0] + engine.config.ramp_time
    while engine.time + engine.timestep <= end:
        engine.step(1)
    assert engine._ramps and engine._substep_count() >= 4  # 前提: 次のステップ（細分される）の途中で立ち上げが終わる
    damping, scaled = list(engine._cab_c), list(engine._cab_rk)
    assert damping == engine.model.tendon_damping.tolist()
    observe = engine._observe

    def failing(last=True):
        if not engine._ramps and not last:
            raise RuntimeError("monitor bug")
        return observe(last)

    engine._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        engine.step(1)
    engine._observe = observe
    assert engine._ramps
    assert engine._cab_c == engine.model.tendon_damping.tolist() == damping
    assert engine._cab_rk == (AUTO_TANGENT_RATIO * engine.model.tendon_stiffness).tolist() == scaled


def test_exception_in_a_step_keeps_the_events_that_were_waiting_before_it(monkeypatch):
    """巻き戻しで消すのは、そのステップが出したイベントだけ。まだ取り出されていない、前のイベントは残す。"""
    engine = Engine(Scenario(tissues=[]))
    engine.apply({"type": "lock_joint", "joint": "dip", "deg": 0.1, "rate_deg_s": 3600.0})  # 最初のステップで着く
    waiting = [dict(ev) for ev in engine.events]
    assert [ev["type"] for ev in waiting] == ["built", "rebuilt"]  # 前提: まだ取り出していないイベントがある
    integrate = mujoco.mj_step

    def interrupted(model, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(mujoco, "mj_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        engine.step(1)
    monkeypatch.setattr(mujoco, "mj_step", integrate)
    assert engine.events == waiting  # このステップの lock_reached だけが消え、前の 2 件は残る
    engine.step(1)
    assert [ev["type"] for ev in engine.drain_events()] == ["built", "rebuilt", "lock_reached"]


def test_exception_in_a_step_does_not_count_the_events_it_could_not_store(monkeypatch):
    """イベントの置き場が満杯のとき、巻き戻したステップが出そうとしたイベントは「捨てた数」からも除く
    （やり直したステップがもう一度数えるので、残すと 2 回数える）。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=[]), EngineConfig(max_events=1))  # built の 1 件で満杯
        engine.apply({"type": "lock_joint", "joint": "dip", "deg": 0.1, "rate_deg_s": 3600.0})  # 最初のステップで着く
        return engine

    broken, plain = prepared(), prepared()
    assert broken.dropped_events == 1 and "dip" in broken._lock_rate  # 前提: rebuilt は置けずに捨てられた
    integrate = mujoco.mj_step

    def interrupted(model, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(mujoco, "mj_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        broken.step(1)
    monkeypatch.setattr(mujoco, "mj_step", integrate)
    assert broken.dropped_events == 1
    broken.step(1)
    plain.step(1)
    assert not broken._lock_rate and broken.dropped_events == plain.dropped_events == 2
    assert broken.drain_events() == plain.drain_events()


def test_exception_in_the_step_where_a_held_joint_arrives_puts_the_model_hash_back(monkeypatch):
    """保持している関節を別の角度へ動かしている間、モデルの識別子は動かす前のまま（着いたときに取り直す）。
    着いたステップを巻き戻したら、取り直した識別子も元に戻す（保持角は着く前の値に戻っているので）。"""
    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=[], locked_joints_deg={"dip": 0.0}))
        # 3600°/s で 2.5 ステップぶん先: 3 ステップ目で着く
        engine.apply({"type": "lock_joint", "joint": "dip", "rate_deg_s": 3600.0, "deg": 3600.0 * 2.5 * engine.timestep})
        engine.step(2)
        return engine

    broken, plain = prepared(), prepared()
    digest = broken.built.model_hash
    assert "dip" in broken._lock_rate
    integrate = mujoco.mj_step

    def interrupted(model, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(mujoco, "mj_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        broken.step(1)
    monkeypatch.setattr(mujoco, "mj_step", integrate)
    assert "dip" in broken._lock_rate and broken.built.model_hash == digest
    assert broken.snapshot(paths=False)["diag"]["model_hash"] == plain.snapshot(paths=False)["diag"]["model_hash"]
    broken.step(1)
    plain.step(1)
    assert not broken._lock_rate and broken.built.model_hash == plain.built.model_hash != digest


def test_resending_the_hold_angle_that_the_engine_reported_changes_nothing():
    """いまの角度で保持（deg を省略）したときの保持角は、17 桁の端数を持つ値になる。返ってきた値をそのまま送り直しても
    何も変わらない（丸い角度に限らない）。"""
    def prepared() -> tuple[Engine, float]:
        engine = Engine(Scenario(tissues=[], initial_pose_deg={"pip": 12.3}, initial_velocity_deg_s={"pip": 37.0}))
        engine.step(123)
        held = engine.apply({"type": "lock_joint", "joint": "pip"})["deg"]
        engine.step(round(5 * LOCK_SETTLE_TIME / engine.timestep))
        engine.drain_events()
        return engine, held

    (resent, held), (plain, _) = prepared(), prepared()
    assert float(f"{held:.15g}") != held  # 前提: 15 桁では書き切れない角度
    settle, digest = resent._lock_settle, resent.built.model_hash
    for _ in range(3):
        for command in ({"type": "lock_joint", "joint": "pip", "deg": held}, {"type": "lock_joint", "joint": "pip"},
                        {"type": "lock_joint", "joint": "pip", "deg": held, "rate_deg_s": 45.0}):
            assert resent.apply(command)["deg"] == held
            assert resent._lock_settle == settle and not resent._lock_rate
        resent.step(40)
        plain.step(40)
    assert resent.scenario.locked_joints_deg == {"pip": held} and resent.built.model_hash == digest
    assert _kinds(resent.drain_events()) == {}
    assert resent.state_vector().tobytes() == plain.state_vector().tobytes()


def test_muscle_estimate_gate_is_measured_per_integration(monkeypatch):
    """見積もりを行うかどうかは、1 回の積分で回りうる角度で決める。湧いたエネルギーで細分の倍率を固定した後
    （step_refined）は、1 回の積分がその分短いので、同じ刻みでも見積もらなくなる。"""
    from fingersim.sim.engine import AUTO_MUSCLE_ESTIMATE_MIN

    calls = []
    original = Engine._muscle_step_acceleration
    monkeypatch.setattr(Engine, "_muscle_step_acceleration", lambda self: calls.append(self._refine) or original(self))
    engine = Engine(Scenario(tissues=["fdp"], options={"timestep": 5.0e-4}))
    reach = engine._act_alpha * engine._muscle_cap * engine.timestep ** 2  # 1 ステップで回りうる角度の目安 [rad]
    assert 8 * AUTO_MUSCLE_ESTIMATE_MIN < reach < 16 * AUTO_MUSCLE_ESTIMATE_MIN  # 前提（実測 15.8 倍）
    engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 30.0})
    engine._substep_count()
    assert calls == [1]
    engine._refine = 16
    engine._substep_count()
    assert calls == [1], "16 分割なら 1 回の積分で回りうる角度は目安の 1/16: 見積もらない"
    engine._refine = 8
    engine._substep_count()
    assert calls == [1, 8]


def test_muscle_cap_is_ten_times_the_acceleration_all_muscles_give_at_full_force():
    """_muscle_cap の定義どおりの値: 基準姿勢で、全部の筋を上限の力で引いたときの関節の角加速度（筋ごとの絶対値の和の、
    関節についての最大）の 10 倍。エンジンとは別の手順（筋力を掛けた順動力学の差）で求めて比べる。"""
    import numpy as np

    engine = Engine(Scenario.from_preset("full"))
    model, built = engine.model, engine.built
    assert len(built.muscles) >= 3
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rest = data.qacc_smooth.copy()
    total = np.zeros(model.nv)
    for muscle, act in built.muscles.items():
        data.ctrl[:] = 0.0
        data.ctrl[act] = built.strings[muscle].fmax
        mujoco.mj_forward(model, data)
        total += np.abs(data.qacc_smooth - rest)
    joints = [built.joint_dof[j] for j in ("mcp", "pip", "dip")]
    assert engine._muscle_cap == pytest.approx(10.0 * max(total[i] for i in joints), rel=1e-6)
    assert max(total[i] for i in joints) > 1.2 * min(total[i] for i in joints)  # 前提: 関節によって違う（最大を取ることに意味がある）


def test_work_of_the_hold_is_not_inferred_once_nothing_is_held():
    """保持を解いた直後（逆算の時間の内側）でも、保持が 1 つも無ければ、収支の残差を「拘束の仕事」に付け替えない
    （画面の印 check_paused だけでなく、収支そのものが逆算をやめている）。"""
    engine = Engine(Scenario(tissues=["joint_viscosity"], initial_velocity_deg_s={"mcp": 300.0, "pip": -200.0}))
    engine.apply({"type": "lock_joint", "joint": "pip"})
    engine.step(3)
    engine.apply({"type": "unlock_joint", "joint": "pip"})
    engine.step(30)
    energy = engine.snapshot(paths=False)["energy"]
    assert engine.time < LOCK_SETTLE_TIME and not engine._lock_now and energy["check_paused"] is False
    assert energy["work_damper"] < 0.0  # 前提: 指は動いていて、収支に数えるものがある
    assert energy["work_constraint"] == 0.0, "拘束が無いのに、拘束の仕事が数えられている"


@pytest.mark.parametrize("how", ["interrupted", "halted"])
def test_torque_command_alone_survives_going_back_to_the_last_good_state(monkeypatch, how):
    """外部トルクだけを命令した直後のステップが中断・発散しても、トルクは残る（上の検査は、続けて送る筋力の命令が
    「戻り先の状態」を取り直すので、トルクの命令が自分で取り直しているかを確かめていない）。"""
    engine = Engine(Scenario(tissues=["fdp"]))
    engine.step(20)
    engine.apply({"type": "set_joint_torque", "joint": "pip", "torque": 0.02})
    count = engine.step_count
    if how == "interrupted":
        def interrupted(model, data):
            raise KeyboardInterrupt

        integrate = mujoco.mj_step
        monkeypatch.setattr(mujoco, "mj_step", interrupted)
        with pytest.raises(KeyboardInterrupt):
            engine.step(1)
        monkeypatch.setattr(mujoco, "mj_step", integrate)
    else:
        monkeypatch.setattr(type(engine._health), "check", lambda self, data: "runaway_velocity")
        assert engine.step(1) == 0 and engine.halted == "runaway_velocity"
    assert engine.step_count == count
    assert engine.snapshot(paths=False)["joints"]["pip"]["torque_ext"] == 0.02


def test_muscle_step_without_lag_on_a_free_finger_does_not_start_the_settling_time():
    """遅れなしの筋力の命令も、外部トルクと同じく、保持が無ければ逆算の時間を始めない。"""
    free = Engine(Scenario(tissues=["fdp"], param_overrides={"muscle_tau": 0.0}))
    free.step(5)
    free.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 20.0})
    assert float(free.data.ctrl[free.built.muscles["fdp"]]) == 20.0 and free._lock_settle == -math.inf


def test_hold_time_constant_follows_the_step_that_auto_actually_uses():
    """auto は粗い指定（5 ms）を 0.1 ms 前後まで細かくする。保持の時定数は、実際に使う刻みの 2 倍と 2 ms の大きいほう
    （指定の刻みの 2 倍 = 10 ms ではない）。"""
    built = build_model(Scenario.from_preset("full", locked_joints_deg={"dip": 0.0}, options={"timestep": 5.0e-3}))
    assert built.integrator == "RK4" and built.timestep < 1.0e-3
    rows = list(built.lock_eq.values())
    assert built.model.eq_solref[rows, 0].tolist() == [LOCK_SOLREF[0]] * 3
    assert mujoco.MjModel.from_xml_string(built.xml).eq_solref[:, 0].tolist() == [LOCK_SOLREF[0]] * 3


def test_pending_muscle_command_does_not_hide_the_load_on_a_held_joint():
    """保持している関節は、筋力の増分の見積もりからは除くが、関節そのものの加速度（保持が外力に負けて動く分）は、
    筋力の指令が残っている間も数える: 指令が残っていないときと同じ回数に分ける。"""
    def split(command: bool) -> int:
        engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, options={"timestep": 5.0e-3}))
        if command:
            engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 1.0})
        assert bool(engine._act_goal) is command
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 5.0})  # 保持した DIP に上限の外部トルク
        engine.step(1)
        return engine.substeps

    assert split(False) > 1  # 前提: 保持が負けて動く分だけで、細分が要る
    assert split(True) == split(False)


# ---------------------------------------------------------------- 最終の独立検証で見つかった欠陥と、検査の抜け


@pytest.mark.parametrize(("joint", "torque", "half_period_steps"), [("dip", 0.5, 25), ("dip", 0.2, 25), ("dip", 0.5, 5), ("pip", 0.5, 5)])
def test_alternating_load_on_a_held_joint_is_not_reported_as_created_energy(joint, torque, half_period_steps):
    """保持した関節の荷重を向きを変えながら繰り返し切り替えても（生理的な大きさ、既定の刻み）、エネルギーの検査は休まず、
    湧いたエネルギーとしても数えない（256 回に細分した参照と角度が 1e-8° で一致する計算である）。"""
    engine = Engine(load_scenario("04_full_finger"))
    engine.step(1000)
    engine.apply({"type": "lock_joint", "joint": joint})
    engine.step(1000)
    engine.drain_events()
    for i in range(2000):
        if i % half_period_steps == 0:
            engine.apply({"type": "set_joint_torque", "joint": joint, "torque": torque if (i // half_period_steps) % 2 == 0 else -torque})
        engine.step(1)
        assert not engine.snapshot(paths=False)["energy"]["check_paused"]
    kinds = [event["type"] for event in engine.drain_events()]
    assert "energy_created" not in kinds
    assert "step_refined" not in kinds
    assert engine.snapshot(paths=False)["diag"]["refine"] == 1
    assert engine.snapshot(paths=False)["energy"]["created_rel"] < 1.0e-3


def test_interrupt_on_any_line_before_the_integration_of_a_subdivided_step_leaves_the_step_size_alone():
    """細分するステップの、積分を呼ぶ前のどの行で割り込まれても（刻みと筋の追従係数を書き換えた直後を含む）、
    モデルの刻みと追従係数は 1 ステップの値に戻っていて、ステップはやり直せる。"""
    source, first = inspect.getsourcelines(Engine.step)
    start = next(i for i, text in enumerate(source) if "self._mark_step()" in text)
    stop = next(i for i, text in enumerate(source) if "self._advance(" in text)
    code = Engine.step.__code__

    def prepared() -> Engine:
        engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg=_ALL_HELD, options={"timestep": 5.0e-3}))
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 1.0})
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 5.0})
        return engine

    plain = prepared()
    assert plain._substep_count() > 1 and plain._act_goal  # 前提: このステップは細分され、筋力の指令が残っている
    before = plain.state_vector().tobytes()
    plain.step(30)
    reached = []
    for line in range(first + start, first + stop + 1):
        engine = prepared()
        fired = []

        def local(frame, event, arg, line=line, fired=fired):
            if event == "line" and frame.f_lineno == line and not fired:
                fired.append(line)
                raise KeyboardInterrupt
            return local

        previous = sys.gettrace()
        sys.settrace(lambda frame, event, arg, local=local: local if frame.f_code is code else None)
        try:
            engine.step(1)
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(previous)
        if not fired:
            continue  # 実行されない行（コメントなど）
        reached.append(line)
        assert (engine.step_count, engine.time) == (0, 0.0), line
        assert engine.model.opt.timestep == engine.timestep == 5.0e-3, source[line - first]
        assert engine._act_alpha_now == engine._act_alpha, source[line - first]
        assert engine.state_vector().tobytes() == before
        engine.step(30)
        assert engine.state_vector().tobytes() == plain.state_vector().tobytes(), source[line - first]
    assert len(reached) >= 5  # mark / try / if k > 1 / 刻み / 追従係数 / 積分の行


def test_exception_in_a_subdivided_discrete_step_recomputes_the_derived_quantities_with_the_full_step():
    """auto が discrete に切り替えたモデルでは、派生量（保持トルクなど）が刻みに依る。細分したステップの途中で例外が
    出たら、刻みを 1 ステップの値に戻してから派生量を計算し直す（戻す前に計算すると、細分の刻みでの値が残る）。"""
    def prepared() -> Engine:
        engine = Engine(Scenario.from_preset("full", param_overrides={"cable_damping_ratio": 50.0}, locked_joints_deg={"dip": 10.0},
                                             muscle_forces={"fdp": 8.0, "edc": 3.0}))
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 0.3})
        engine.step(25)
        engine._refine = 8  # 湧いたエネルギーで細分が固定された後、と同じ状態
        return engine

    broken, plain = prepared(), prepared()
    assert broken.built.integrator == "discrete" and broken._substep_count() == 8
    observe, calls = broken._observe, []

    def failing(last=True):
        calls.append(last)
        if len(calls) == 4:
            raise RuntimeError("monitor bug")
        return observe(last)

    broken._observe = failing
    with pytest.raises(RuntimeError, match="monitor bug"):
        broken.step(1)
    broken._observe = observe
    assert broken.model.opt.timestep == broken.timestep
    assert broken.state_vector().tobytes() == plain.state_vector().tobytes()
    assert broken.data.qacc.tobytes() == plain.data.qacc.tobytes()
    assert broken.snapshot(paths=False)["joints"]["dip"]["lock_torque"] == plain.snapshot(paths=False)["joints"]["dip"]["lock_torque"]


@pytest.mark.parametrize("integrator", ["RK4", "Euler", "implicitfast"])
@pytest.mark.parametrize(("dt", "expected"), [(1.0e-3, 0.002), (2.0e-3, 0.004), (5.0e-3, 0.010)])
def test_hold_time_constant_is_written_for_every_integrator_but_discrete(integrator, dt, expected):
    """保持の時定数を書かないのは discrete だけ。RK4・Euler・implicitfast では、MuJoCo が実際に使う値（刻みの 2 倍と
    2 ms の大きいほう）がモデルと書き出す XML に入る。"""
    built = build_model(Scenario(tissues=[], locked_joints_deg={"dip": 0.0}, options={"integrator": integrator, "timestep": dt}))
    assert (built.integrator, built.timestep) == (integrator, dt)
    rows = list(built.lock_eq.values())
    assert built.model.eq_solref[rows, 0].tolist() == pytest.approx([expected] * 3, rel=1e-12)
    assert built.model.eq_solref[rows, 1].tolist() == [LOCK_SOLREF[1]] * 3
    assert mujoco.MjModel.from_xml_string(built.xml).eq_solref[:, 0].tolist() == pytest.approx([expected] * 3, rel=1e-12)


def test_lowering_a_force_on_a_free_finger_does_not_make_the_first_step_finer_either():
    """保持が 1 つも無い指では、見積もりは「いまの加速度」と「増分を足した加速度」の大きいほう（大きさを足すのは、一部を
    保持した指だけ）。筋力を下げる指令では増分が逆向きなので、細分の回数は指令の前と同じになる。"""
    engine = Engine(Scenario(tissues=["fds"], muscle_forces={"fds": 2.0}, options={"timestep": 2.0e-3, "gravity": [0, 0, 0]}))
    assert (engine.built.integrator, engine.timestep) == ("RK4", 2.0e-3) and not engine._lock_now
    before = engine._substep_count()
    assert 1 < before < 128  # 前提: 上限に張り付いていない（張り付いていると、増えても分からない）
    engine.apply({"type": "set_muscle_force", "muscle": "fds", "force": 0.0})
    assert engine._act_goal
    more, qvel, qacc, dt = engine._muscle_step_acceleration(), engine.data.qvel, engine.data.qacc, engine.timestep
    larger = max(abs(qvel[i]) + max(abs(qacc[i]), abs(qacc[i] + more[i])) * dt for i in engine._joint_v_list) * dt
    added = max(abs(qvel[i]) + (abs(qacc[i]) + abs(more[i])) * dt for i in engine._joint_v_list) * dt
    assert larger <= before * AUTO_MAX_ROTATION < added  # 前提: 大きさを足すと、もう 1 段細かく分けることになる
    assert engine._substep_count() == before
    engine.step(1)
    assert engine.substeps == before


def test_pending_muscle_command_does_not_hide_the_load_on_a_free_joint_of_a_partly_held_finger():
    """一部を保持した指で筋力の指令が残っている間も、保持していない関節の「いまの加速度」（外部トルクなど）は数える:
    指令が残っていないときより粗く分けない。"""
    def split(command: bool) -> int:
        engine = Engine(Scenario(tissues=["fdp"], locked_joints_deg={"mcp": 0.0, "pip": 0.0},
                                 options={"timestep": 5.0e-3, "gravity": [0, 0, 0]}))
        if command:
            engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": 0.01})
        assert bool(engine._act_goal) is command
        engine.apply({"type": "set_joint_torque", "joint": "dip", "torque": 1.0e-4})  # 保持していない DIP に外部トルク
        engine.step(1)
        return engine.substeps

    assert split(False) >= 8  # 前提: 外部トルクだけで細分が要る
    assert split(True) >= split(False)
