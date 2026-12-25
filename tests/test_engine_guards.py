"""エンジンの見張りのうち、時刻で決めるもの・物理的に取り得ない操作を知らせるもの。

* node_stop の「当たっている最中」の窓は、シミュレーションの時刻で測る（刻みを変えても長さが変わらない）
* 実行中に索の張力が桁違いになったら overstretched で知らせる
* 周回を覚える組織の付いた関節を、保持角の駆動で 1 周より遠くへ回す指定は受け付けない
"""

from __future__ import annotations

import math

import pytest

from fingersim.model import Scenario
from fingersim.sim.engine import (
    ERROR_TEXT_LIMIT,
    STOP_REARM_TIME,
    STRAIN_CHECK_TIME,
    STRAIN_RUN_N,
    STRAIN_WARN_N,
    CommandError,
    Engine,
    EngineConfig,
)


def _check_steps(engine: Engine) -> int:
    """張力の点検の間隔 [ステップ]（間隔はシミュレーションの時間で決まっている）。"""
    return round(STRAIN_CHECK_TIME / engine.timestep)


def _of_type(events: list[dict], kind: str) -> list[dict]:
    return [ev for ev in events if ev["type"] == kind]


class TestNodeStopWindowIsMeasuredInTime:
    """係留索の張り / たるみを外から台本どおりに切り替え、node_stop が出るかだけを見る。

    係留索は「腱長 > 自然長」で張っていると判定される。その自然長（エンジンが持つ写し）を ±inf に書き換えると、
    物理とは無関係に、張っている / たるんでいる状態を作れる。
    """

    @staticmethod
    def _engine(timestep: float) -> Engine:
        # 陰解法（discrete）を指定する: 刻みを 1 ms まで粗くしても発散せず、指定の刻みがそのまま使われる
        engine = Engine(Scenario(tissues=["terminal_tendon"], options={"integrator": "discrete", "timestep": timestep}))
        assert engine._stop_names == ["rein_T_hi", "rein_T_lo"]
        return engine

    @staticmethod
    def _script(engine: Engine, taut: bool) -> None:
        engine._stop_rest[:] = math.inf  # どちらもたるんでいる
        if taut:
            engine._stop_rest[0] = -math.inf  # rein_T_hi だけ張っている

    def _run(self, engine: Engine, taut: bool, seconds: float) -> list[dict]:
        self._script(engine, taut)
        engine.step(round(seconds / engine.timestep))
        return _of_type(engine.drain_events(), "node_stop")

    @pytest.mark.parametrize(("slack", "expected"), [(0.126, 0), (0.240, 0), (0.260, 1), (0.286, 1)])
    def test_a_stop_rearms_after_a_quarter_second_of_slack(self, slack, expected):
        assert STOP_REARM_TIME == 0.25
        engine = self._engine(1.0e-4)
        assert [ev["string"] for ev in self._run(engine, True, 0.01)] == ["rein_T_hi"]
        assert self._run(engine, True, 0.5) == []  # 当たったままの間は繰り返さない
        assert self._run(engine, False, slack) == []
        assert len(self._run(engine, True, 0.01)) == expected

    @pytest.mark.parametrize(
        ("first", "second", "before", "after", "expected"),
        [
            # 刻みを細かくする（1e-4 → 2.5e-5）: たるんでいた時間の合計が 0.25 s を超えていれば、また知らせる。
            # ステップ数で測っていたときは、窓が 4 倍のステップ数に延びて、この接触を取りこぼしていた
            (1.0e-4, 2.5e-5, 0.20, 0.086, 1),
            (1.0e-4, 2.5e-5, 0.20, 0.186, 1),
            (1.0e-4, 2.5e-5, 0.10, 0.100, 0),
            # 刻みを粗くする（1e-4 → 1e-3）: 合計 0.127 s の短い跳ね返りは、新しい接触に数えない。
            # ステップ数で測っていたときは、窓が 1/10 のステップ数に縮んで、余計に知らせていた
            (1.0e-4, 1.0e-3, 0.08, 0.047, 0),
            (1.0e-4, 1.0e-3, 0.08, 0.180, 1),
        ],
    )
    def test_the_window_does_not_change_when_the_timestep_changes(self, first, second, before, after, expected):
        engine = self._engine(first)
        assert len(self._run(engine, True, 0.01)) == 1
        assert self._run(engine, False, before) == []
        engine.apply({"type": "set_options", "timestep": second})  # モデルを作り直す（係留索の記録は引き継ぐ）
        assert engine.timestep == second
        assert self._run(engine, False, after) == []
        assert len(self._run(engine, True, 10 * second)) == expected

    def test_one_stop_resting_does_not_keep_the_other_from_rearming(self):
        engine = self._engine(1.0e-4)
        engine._stop_rest[:] = -math.inf  # 両方張る
        engine.step(10)
        assert [ev["string"] for ev in _of_type(engine.drain_events(), "node_stop")] == ["rein_T_hi", "rein_T_lo"]
        engine._stop_rest[1] = math.inf  # rein_T_lo だけたるむ。rein_T_hi は当たったまま
        engine.step(3000)
        assert _of_type(engine.drain_events(), "node_stop") == []
        engine._stop_rest[1] = -math.inf  # 0.3 s 後に、また当たる
        engine.step(10)
        assert [ev["string"] for ev in _of_type(engine.drain_events(), "node_stop")] == ["rein_T_lo"]

    def test_reset_starts_over(self):
        engine = self._engine(1.0e-4)
        assert len(self._run(engine, True, 0.01)) == 1
        engine.apply({"type": "reset"})
        engine.drain_events()
        assert len(self._run(engine, True, 0.01)) == 1


class TestStrainWatch:
    def _wound_spring_joint(self, sign: float) -> Engine:
        """関節ばねだけの PIP を 2 周あまり回して保持する（ばねは周回を覚えるので、角度は畳まれない）。"""
        engine = Engine(Scenario(tissues=["joint_elasticity"], options={"gravity": [0.0, 0.0, 0.0]},
                                 locked_joints_deg={"mcp": 0.0, "dip": 0.0}))
        for _ in range(4):
            engine.apply({"type": "kick", "joint": "pip", "deg_s": sign * 20000.0})
        while abs(engine.joint_angles_deg()["pip"]) < 800.0:
            engine.step(1)
            assert engine.step_count < 5000
        held = engine.apply({"type": "lock_joint", "joint": "pip"})
        assert abs(held["deg"]) > 720.0
        engine.step(200)
        engine.drain_events()
        return engine

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    @pytest.mark.parametrize("tissue", ["central_slip", "volar_plate_pip"])
    def test_tendon_attached_to_a_joint_standing_turns_away_is_reported(self, tissue, sign):
        """何周も回った関節に索を張り付けると、索はその周回数ぶん巻き取られた状態で生まれる（張力は kN 台）。"""
        engine = self._wound_spring_joint(sign)
        engine.apply({"type": "attach", "tissue": tissue})
        engine.step(round(0.6 / engine.timestep))
        events = engine.drain_events()
        strained = _of_type(events, "overstretched")
        forces = [ev["max_tension_N"] for ev in strained]
        # 張力が残っている間は繰り返さない。倍になったときだけ知らせ直す（立ち上げの途中の値のまま黙らない）
        assert 1 <= len(strained) <= 6
        assert all(later >= 2.0 * earlier for earlier, later in zip(forces, forces[1:], strict=False))
        assert all(ev["phase"] == "run" and ev["string"] in engine.built.strings for ev in strained)
        assert forces[0] > STRAIN_RUN_N
        assert strained[0]["time"] < 0.25 + engine.time - 0.6  # 立ち上げ（0.2 s）の途中で、警告値を超えた時点
        final = max(engine.tensions().values())
        assert final > 1000.0  # 前提: 実際に桁違いの張力が残っている
        assert final < 2.0 * forces[-1]  # 最後に知らせた値は、いまの張力の半分より大きい
        assert engine.halted is None

    def test_removing_the_cause_rearms_the_warning(self):
        engine = self._wound_spring_joint(1.0)
        engine.apply({"type": "attach", "tissue": "central_slip"})
        engine.step(round(0.6 / engine.timestep))
        first = _of_type(engine.drain_events(), "overstretched")
        assert first
        engine.apply({"type": "detach", "tissue": "central_slip"})
        engine.step(2 * _check_steps(engine))
        assert _of_type(engine.drain_events(), "overstretched") == []
        engine.apply({"type": "attach", "tissue": "central_slip"})
        engine.step(round(0.6 / engine.timestep))
        again = _of_type(engine.drain_events(), "overstretched")
        # 外した時点で数え直す: 2 回目も、上限を超えたところから（前回の最後の値の倍からではなく）知らせる
        assert again and again[0]["max_tension_N"] < 2.0 * first[0]["max_tension_N"]

    @pytest.mark.parametrize("offset", [0, 96, 200, 248])
    def test_a_passing_spike_is_not_reported_whatever_the_sampling_phase(self, offset):
        """掌側板に勢いよく当たった瞬間の張力（0.2 ms × 80 ステップほど）は、点検がたまたま重なったときだけ
        知らせることになる（始める時刻を 8 ステップずつずらすと 32 通り中 10 通りで出ていた）。続いているものだけ知らせる。"""
        engine = Engine(Scenario.from_preset("full"))
        engine.step(2000 + offset)
        engine.drain_events()
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": -20000.0})
        peak, above = 0.0, 0
        for _ in range(600):
            engine.step(1)
            worst = max(engine.tensions().values())
            peak, above = max(peak, worst), above + (worst > STRAIN_RUN_N)
        assert peak > STRAIN_RUN_N and 0 < above * engine.timestep < STRAIN_CHECK_TIME  # 前提: 上限を超えるが、点検の間隔より短い
        assert _of_type(engine.drain_events(), "overstretched") == []

    def test_overstretch_held_with_a_coarse_step_is_reported_in_the_same_time(self):
        """点検の間隔はシミュレーションの時間で決める。ステップ数で数えていたときは、5 ms の刻みでは 1.28 秒に 1 回の
        点検になり、777 N が 2 秒続いても知らせなかった。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "volar_plate_pip"],
                                 options={"integrator": "discrete", "timestep": 5.0e-3, "gravity": [0.0, 0.0, 0.0]}))
        assert _check_steps(engine) == 5
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": -300.0, "rate_deg_s": 3600.0})
        onset = None
        for _ in range(round(0.5 / engine.timestep)):
            engine.step(1)
            if onset is None and max(engine.tensions().values()) > STRAIN_RUN_N:
                onset = engine.time
        (told,) = _of_type(engine.drain_events(), "overstretched")
        assert told["phase"] == "run" and told["max_tension_N"] > STRAIN_RUN_N
        assert onset is not None and told["time"] - onset <= 3 * STRAIN_CHECK_TIME

    def test_passing_spike_is_not_reported_with_a_fine_step_either(self):
        """同じ理由で、細かい刻み（20 µs）では点検が 5 ms おきになり、8 ms だけ上限を超える張力を「続けて 2 回」と数えていた。"""
        engine = Engine(Scenario.from_preset("full", options={"timestep": 2.0e-5}))
        assert engine.timestep == 2.0e-5 and _check_steps(engine) == 1280
        engine.step(round(0.15 / engine.timestep))
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": -20000.0})
        peak, above = 0.0, 0
        for _ in range(round(0.08 / engine.timestep) // 10):
            engine.step(10)
            worst = max(engine.tensions().values())
            peak, above = max(peak, worst), above + 10 * (worst > STRAIN_RUN_N)
        assert peak > STRAIN_RUN_N and 0.002 < above * engine.timestep < STRAIN_CHECK_TIME  # 前提: 数 ms だけ超える
        assert _of_type(engine.drain_events(), "overstretched") == []

    @pytest.mark.parametrize("tissues", [["volar_plate_pip"], ["joint_elasticity", "volar_plate_pip", "fdp"]])
    def test_pose_is_checked_in_a_model_without_sliding_nodes_too(self, tissues):
        """姿勢の点検は、結節点の釣り合わせの後ろに書かれていたので、結節点の無いモデル（関節の受動組織だけ、など）では
        行われていなかった。"""
        engine = Engine(Scenario(tissues=tissues, options={"gravity": [0.0, 0.0, 0.0]}, locked_joints_deg={"pip": -300.0}))
        assert not engine.built.nodes
        (told,) = _of_type(engine.drain_events(), "overstretched")
        assert (told["phase"], told["string"]) == ("pose", "volar_plate_pip") and told["max_tension_N"] > STRAIN_RUN_N
        free = Engine(Scenario(tissues=tissues, options={"gravity": [0.0, 0.0, 0.0]}))
        free.drain_events()
        free.apply({"type": "set_pose", "pose_deg": {"pip": -170.0}})
        (told,) = _of_type(free.drain_events(), "overstretched")
        assert told["phase"] == "pose"

    def test_putting_the_pose_back_rearms_the_watch_at_once(self):
        """姿勢を戻して張力が消えたら、次に上限を超えたときはすぐ知らせる。前の姿勢で知らせた値（437 N）を覚えたままだと、
        その倍に届かない過大な張力（646 N）が続いても黙っていた。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "volar_plate_pip", "edc"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.drain_events()
        engine.apply({"type": "set_pose", "pose_deg": {"pip": -170.0}})
        (posed,) = _of_type(engine.drain_events(), "overstretched")
        engine.apply({"type": "set_pose", "pose_deg": {"pip": 0.0}})
        assert _of_type(engine.drain_events(), "overstretched") == []
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": -250.0, "rate_deg_s": 3600.0})
        engine.step(round(0.3 / engine.timestep))
        told = _of_type(engine.drain_events(), "overstretched")
        assert told and told[0]["phase"] == "run"
        assert STRAIN_RUN_N < max(engine.tensions().values()) < 2.0 * posed["max_tension_N"]  # 前提: 前の値の倍には届かない

    def test_initial_pose_report_is_marked_as_such(self):
        """初期姿勢の時点で桁違いの張力（組織が付いたままでは取り得ない姿勢）は、実行中のものと区別して知らせる。"""
        engine = Engine(Scenario(tissues=["central_slip"], options={"gravity": [0.0, 0.0, 0.0]},
                                 locked_joints_deg={"pip": 400.0}))
        (told,) = _of_type(engine.drain_events(), "overstretched")
        assert told["phase"] == "pose" and told["max_tension_N"] > STRAIN_RUN_N
        engine.step(4 * _check_steps(engine))
        assert _of_type(engine.drain_events(), "overstretched") == []  # 同じ張力を実行中の点検で繰り返さない

    def test_pose_warning_below_the_run_limit_does_not_silence_the_run_time_watch(self):
        """初期姿勢の警告（100 N 超）が実行中の上限（200 N）に届いていなければ、実行中の点検は上限を超えた時点で知らせる
        （姿勢の値の倍になるまで待たない）。どちらの知らせも、名指しするのはいちばん張っている索。"""
        engine = Engine(Scenario(tissues=["central_slip"], options={"gravity": [0.0, 0.0, 0.0]},
                                 locked_joints_deg={"mcp": 0.0, "pip": 290.0, "dip": 0.0}))
        (posed,) = _of_type(engine.drain_events(), "overstretched")
        tensions = engine.tensions()
        assert posed["phase"] == "pose" and STRAIN_WARN_N < posed["max_tension_N"] < STRAIN_RUN_N  # 前提（実測 133 N）
        assert min(tensions.values()) == 0.0  # 前提: たるんだ索（近位の端止め）もある
        assert posed["string"] == max(tensions, key=tensions.get)
        assert posed["max_tension_N"] == pytest.approx(tensions[posed["string"]], rel=1e-9)
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 355.0, "rate_deg_s": 3600.0})  # 保持角を動かして巻き取る
        engine.step(3 * _check_steps(engine))
        (told,) = _of_type(engine.drain_events(), "overstretched")
        assert told["phase"] == "run"
        assert STRAIN_RUN_N < told["max_tension_N"] < 2.0 * posed["max_tension_N"]  # 上限は超えたが、姿勢の値の倍には届かない
        assert engine.tensions()[told["string"]] == pytest.approx(told["max_tension_N"], rel=0.01)  # 張っている索を名指ししている

    def test_falling_below_the_limit_but_not_below_half_of_it_does_not_rearm(self):
        """知らせた後は、張力が上限の半分を切るまで同じ出来事とみなす。上限をわずかに下回っただけで数え直すと、
        上限の前後で揺れる張力を、点検のたびに知らせ直してしまう。"""
        engine = Engine(Scenario(tissues=["volar_plate_pip"], options={"gravity": [0.0, 0.0, 0.0]},
                                 locked_joints_deg={"mcp": 0.0, "pip": 0.0, "dip": 0.0}))
        plate, pip = engine.built.strings["volar_plate_pip"], engine.built.params.pip
        engine.drain_events()

        def hold(tension: float) -> list[dict]:
            """PIP の保持角を動かして掌側板の張力を tension [N] にし、点検 3 回ぶん保つ。"""
            deg = pip.vol_engage_deg - math.degrees(tension / (plate.stiffness * pip.r_vol))
            engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg, "rate_deg_s": 3600.0})
            engine.step(3 * _check_steps(engine))
            assert engine.tensions()["volar_plate_pip"] == pytest.approx(tension, rel=0.01)
            return _of_type(engine.drain_events(), "overstretched")

        (first,) = hold(1.25 * STRAIN_RUN_N)
        assert first["phase"] == "run" and first["max_tension_N"] == pytest.approx(1.25 * STRAIN_RUN_N, rel=0.01)
        assert hold(0.75 * STRAIN_RUN_N) == []  # 上限は下回ったが、半分は切っていない
        assert hold(1.5 * STRAIN_RUN_N) == []  # 同じ出来事の続き（知らせた値の倍にもなっていない）
        assert hold(0.3 * STRAIN_RUN_N) == []  # 半分を切った: ここで数え直す
        (again,) = hold(1.25 * STRAIN_RUN_N)
        assert again["max_tension_N"] == pytest.approx(first["max_tension_N"], rel=0.01)

    def test_ordinary_loads_are_not_reported(self):
        engine = Engine(Scenario.from_preset("full", muscle_forces={"edc": 30.0, "intrinsic": 20.0, "fdp": 30.0, "fds": 30.0}))
        engine.step(round(1.0 / engine.timestep))
        events = engine.drain_events()
        assert _of_type(events, "overstretched") == []
        assert 30.0 < max(engine.tensions().values()) < STRAIN_RUN_N


class TestLockTargetOnAJointThatHoldsTurns:
    def test_far_target_is_refused_when_tissue_winds_with_the_joint(self):
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc", "central_slip"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.step(100)
        engine.apply({"type": "lock_joint", "joint": "pip"})
        before = engine.state_vector().tobytes()
        scenario = engine.scenario
        for deg in (720.0, -1.0e6, 400.0, 360.5, -360.5):
            with pytest.raises(CommandError, match="within one turn"):
                engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg, "rate_deg_s": 3600.0})
        assert engine.state_vector().tobytes() == before and engine.scenario == scenario  # 何も変えていない
        result = engine.apply({"type": "lock_joint", "joint": "pip", "deg": 120.0, "rate_deg_s": 3600.0})
        assert result["deg"] == 120.0  # 1 周以内なら受け付ける
        for deg in (360.0, -360.0):  # 境界ちょうどは受け付ける
            assert engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg, "rate_deg_s": 3600.0})["deg"] == deg

    def test_far_target_is_refused_for_a_joint_that_is_not_held_yet(self):
        """保持していない関節にいきなり遠い目標を指定しても、同じ規則で断る（保持中かどうかで抜け道を作らない）。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc", "central_slip"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.step(100)
        before = engine.state_vector().tobytes()
        for deg in (720.0, 360.5, -360.5):
            with pytest.raises(CommandError, match="within one turn"):
                engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg, "rate_deg_s": 3600.0})
        assert engine.state_vector().tobytes() == before
        assert engine.snapshot(paths=False)["joints"]["pip"]["locked"] is False
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 359.0, "rate_deg_s": 3600.0})  # 1 周以内なら受け付ける
        assert engine.snapshot(paths=False)["joints"]["pip"]["locked"] is True

    def test_the_limit_is_counted_from_the_reference_pose_not_from_the_current_angle(self):
        """「いまの角度から 1 周以内」で数えると、350°、700°、1050°… と小刻みに送れば何周でも巻き取れてしまう
        （索の張力が 5.9 kN になった）。基準姿勢から数える。"""
        engine = Engine(Scenario(tissues=["joint_viscosity", "edc", "central_slip"], options={"gravity": [0.0, 0.0, 0.0]}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 350.0, "rate_deg_s": 3600.0})
        engine.step(round(0.3 / engine.timestep))
        assert engine.joint_angles_deg()["pip"] == pytest.approx(350.0, abs=1.0)
        before = engine.state_vector().tobytes()
        with pytest.raises(CommandError, match="within one turn"):
            engine.apply({"type": "lock_joint", "joint": "pip", "deg": 700.0, "rate_deg_s": 3600.0})
        assert engine.state_vector().tobytes() == before
        assert engine.apply({"type": "lock_joint", "joint": "pip", "deg": -350.0, "rate_deg_s": 3600.0})["deg"] == -350.0

    def test_a_joint_already_turns_away_can_be_held_and_brought_back(self):
        """関節ばねだけの関節は何周でも回る（ばねは周回を覚える）。そこでの保持と、範囲の内側へ戻す目標は受け付ける。"""
        engine = TestStrainWatch()._wound_spring_joint(1.0)  # 800° あまりで保持中
        now = engine.joint_angles_deg()["pip"]
        assert now > 720.0
        before = engine.state_vector().tobytes()
        for deg in (now + 5.0, 3600.0, -400.0):  # いまより巻き取る向き・反対側の 1 周より外
            with pytest.raises(CommandError, match="within one turn") as refused:
                engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg})
            assert f"current angle ({now:.1f}°)" in str(refused.value)
        assert engine.state_vector().tobytes() == before
        # いまの角度より基準姿勢に近い目標は、1 周より外でも受け付ける（画面のスライダで少しずつ戻せる）
        assert engine.apply({"type": "lock_joint", "joint": "pip", "deg": now - 5.0})["deg"] == now - 5.0
        assert engine.apply({"type": "lock_joint", "joint": "pip", "deg": 500.0, "rate_deg_s": 3600.0})["deg"] == 500.0
        assert engine.apply({"type": "lock_joint", "joint": "pip", "deg": 0.0, "rate_deg_s": 3600.0})["deg"] == 0.0
        engine.step(round(0.5 / engine.timestep))
        assert engine.joint_angles_deg()["pip"] == pytest.approx(0.0, abs=1.0)
        # 戻した後は、範囲は 1 周に戻る
        with pytest.raises(CommandError, match="within one turn") as refused:
            engine.apply({"type": "lock_joint", "joint": "pip", "deg": 500.0})
        assert "current angle" not in str(refused.value)

    def test_free_joint_can_still_be_driven_any_number_of_turns(self):
        """組織の付いていない関節は際限なく回せる（周回数に意味が無い）。"""
        engine = Engine(Scenario(options={"gravity": [0.0, 0.0, 0.0]}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 3600.0, "rate_deg_s": 3600.0})
        engine.step(round(1.0 / engine.timestep) + 5)
        assert [ev["deg"] for ev in _of_type(engine.drain_events(), "lock_reached")] == [3600.0]
        engine.step(round(0.2 / engine.timestep))  # 保持の拘束は柔らかいので、関節は少し遅れて追いつく
        assert engine.joint_angles_deg()["pip"] == pytest.approx(3600.0, abs=0.05)
        assert engine.halted is None

    def test_winding_tissue_cannot_be_attached_while_the_joint_is_driven_turns_away(self):
        """何周も先へ駆動している最中の関節に索を張り付けると、駆動が索を巻き取り続ける（1 秒で 14 kN になった）。

        目標を 1 周より遠くに置けないのと同じ理由で、張り付けのほうも受け付けない。保持し直せば張り付けられる。
        """
        engine = Engine(Scenario(options={"gravity": [0.0, 0.0, 0.0]}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 1.0e6, "rate_deg_s": 3600.0})
        engine.step(round(0.5 / engine.timestep))
        engine.drain_events()
        before, scenario, epoch = engine.state_vector().tobytes(), engine.scenario, engine.epoch
        for command in (
            {"type": "attach", "tissue": "central_slip"},  # PIP のドラムに巻く
            {"type": "attach", "tissue": "joint_elasticity"},  # 関節ばねも周回を覚える
            {"type": "set_tissues", "tissues": ["edc", "central_slip"]},
        ):
            with pytest.raises(CommandError, match="is being driven to a goal more than one turn"):
                engine.apply(command)
            assert engine.state_vector().tobytes() == before and engine.scenario is scenario and engine.epoch == epoch
        assert engine.drain_events() == []
        # PIP を通らない組織は張り付けられる（MCP の掌側板）
        engine.apply({"type": "attach", "tissue": "volar_plate_mcp"})
        # いまの角度で保持し直せば（駆動をやめれば）、PIP の組織も張り付けられる
        engine.apply({"type": "lock_joint", "joint": "pip"})
        engine.apply({"type": "attach", "tissue": "central_slip"})
        engine.step(round(0.5 / engine.timestep))
        events = engine.drain_events()
        assert _of_type(events, "overstretched") == [] and engine.halted is None
        assert max(engine.tensions().values()) < 50.0

    def test_attaching_is_judged_by_the_goal_after_folding(self):
        """組織の無い関節を 3 周先（1080° → 畳むと 0°）へ駆動している最中は、畳んだ目標が 1 周以内なら張り付けられる。"""
        engine = Engine(Scenario(options={"gravity": [0.0, 0.0, 0.0]}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 1080.0, "rate_deg_s": 3600.0})
        engine.step(round(0.28 / engine.timestep))  # 1008° まで来ている（残り 72°）
        engine.apply({"type": "attach", "tissue": "central_slip"})
        assert abs(engine.scenario.locked_joints_deg["pip"]) <= 360.0
        engine.step(round(0.5 / engine.timestep))
        events = engine.drain_events()
        assert _of_type(events, "overstretched") == [] and engine.halted is None

    def test_drive_within_one_turn_does_not_block_attaching(self):
        engine = Engine(Scenario(options={"gravity": [0.0, 0.0, 0.0]}))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": 300.0, "rate_deg_s": 90.0})
        engine.step(100)
        engine.apply({"type": "attach", "tissue": "volar_plate_pip"})
        assert "volar_plate_pip" in engine.scenario.tissues


_SECRET = "s3cr3t-" + "x" * 5000


class TestErrorTextsDoNotEchoTheInput:
    """検査で弾いたコマンドのエラー文に、入力された値を写さない（長い文字列がそのままログやイベントに載らないように）。"""

    SECRET = _SECRET

    @pytest.mark.parametrize(
        ("command", "field"),
        [
            ({"type": "load_scenario", "scenario": {"tissues": ["edc"], "bogus": SECRET}}, "bogus"),
            ({"type": "load_scenario", "scenario": {"tissues": ["edc"], "options": {"timestep": SECRET}}}, "options.timestep"),
            ({"type": "load_scenario", "scenario": {"tissues": ["edc"], "muscle_forces": {"edc": SECRET}}}, "muscle_forces.edc"),
            ({"type": "set_options", "timestep": 99.0}, "timestep"),
            ({"type": "set_options", "gravity": [0.0, SECRET, 0.0]}, "gravity"),
            # 組織の調整値も同じ扱い（範囲外の値 99.0 を文面に写さない）
            ({"type": "set_tissue_setting", "tissue": "central_slip", "slack_mm": 99.0}, "slack_mm"),
        ],
    )
    def test_validation_errors_name_the_field_only(self, command, field):
        engine = Engine(Scenario(tissues=["edc"]))
        before = engine.state_vector().tobytes()
        with pytest.raises(CommandError) as caught:
            engine.apply(command)
        text = str(caught.value)
        assert field in text
        assert "s3cr3t" not in text and "99.0" not in text
        assert len(text) < 400
        assert "errors.pydantic.dev" not in text  # 説明ページの URL も付けない
        assert engine.state_vector().tobytes() == before

    def test_many_errors_are_cut_at_twenty(self):
        engine = Engine(Scenario())
        scenario = {f"unknown_{i:02d}": i for i in range(30)}
        with pytest.raises(CommandError) as caught:
            engine.apply({"type": "load_scenario", "scenario": scenario})
        text = str(caught.value)
        assert text.count("Extra inputs are not permitted") == 20
        assert text.endswith("... (10 more)")

    @pytest.mark.parametrize(
        "command",
        [
            {"type": "load_scenario", "scenario": {"tissues": [SECRET]}},
            {"type": "load_scenario", "scenario": {"tissues": [f"{_SECRET}{i}" for i in range(50)]}},
            {"type": "load_scenario", "scenario": {"tissue_settings": {SECRET: {}}}},
            {"type": "load_scenario", "scenario": {"muscle_forces": {SECRET: 1.0}}},
            {"type": "load_scenario", "scenario": {"param_overrides": {SECRET: 1.0}}},
            {"type": "load_scenario", "scenario": {"initial_pose_deg": {"mcp": 1.0}, SECRET: 1}},
            {"type": "set_tissues", "tissues": [SECRET]},
            {"type": "attach", "tissue": SECRET},
            {"type": "detach", "tissue": SECRET},
            {"type": "set_tissue_setting", "tissue": SECRET, "slack_mm": 1.0},
            {"type": "set_muscle_force", "muscle": SECRET, "force": 1.0},
            {"type": "kick", "joint": SECRET, "deg_s": 1.0},
            {"type": "lock_joint", "joint": SECRET},
            {"type": SECRET},
            {"type": "kick", SECRET: 1.0},
            {"type": "kick", "joint": "mcp", "deg_s": 1.0, SECRET: 2.0},
        ],
    )
    def test_names_sent_by_the_client_are_cut_short(self, command):
        """未知の名前（組織・筋・関節・コマンド・引数）は、先頭の 40 文字までしかエラー文に載せない。"""
        engine = Engine(Scenario(tissues=["edc"]))
        before = engine.state_vector().tobytes()
        with pytest.raises(CommandError) as caught:
            engine.apply(command)
        text = str(caught.value)
        assert "x" * 60 not in text and len(text) < 700
        assert engine.state_vector().tobytes() == before

    def test_python_internals_do_not_leak_into_the_text(self):
        """引数の名前や数が違うときの文面に、内部の関数名（Engine._cmd_kick()）を出さない。"""
        engine = Engine(Scenario())
        for command in ({"type": "kick"}, {"type": "kick", "joint": "mcp", "deg_s": 1.0, "extra": 2}, {"type": "reset", "now": True}):
            with pytest.raises(CommandError) as caught:
                engine.apply(command)
            text = str(caught.value)
            assert text.startswith(f"bad arguments for {command['type']}: ")
            assert "_cmd_" not in text and "Engine" not in text

    def test_any_error_text_is_bounded_and_encodable(self):
        engine = Engine(Scenario())
        scenario = {f"unknown_{'k' * 500}_{i:02d}": i for i in range(30)}
        with pytest.raises(CommandError) as caught:
            engine.apply({"type": "load_scenario", "scenario": scenario})
        assert len(str(caught.value)) <= ERROR_TEXT_LIMIT
        with pytest.raises(CommandError) as caught:
            engine.apply({"type": "attach", "tissue": "bad\udcff-name"})  # 対になっていないサロゲート
        str(caught.value).encode("utf-8")


class TestErrorTextsCanBeShownAnywhere:
    """エラー文は、ログ・端末・JSON のどこへ出しても崩れない文にする（エンジンを直接使う場合も含めて）。"""

    @pytest.mark.parametrize("command", [
        {"type": "\ud800"},
        {"type": "reset", "\ud800": 1},
        {"type": "reset\x00"},
        {"type": "kick", "joint": "pip\n\x1b[31m", "deg_s": 1.0},
        {"type": "detach", "tissue": "\u202eabc"},
        {"type": "set_muscle_force", "muscle": None, "force": 1.0},
        {"type": "kick", "joint": {"a": 1}, "deg_s": 1.0},
    ], ids=["surrogate-type", "surrogate-argument", "nul", "newline-escape", "direction-mark", "null-name", "object-name"])
    def test_names_are_written_without_control_characters_or_python_type_names(self, command):
        engine = Engine(Scenario(tissues=["edc"]))
        with pytest.raises(CommandError) as caught:
            engine.apply(command)
        text = str(caught.value)
        text.encode("utf-8")  # 対になっていないサロゲートが残っていれば、ここで例外になる
        assert text.isprintable(), repr(text)
        assert "NoneType" not in text and "dict" not in text

    def test_lowest_drive_rate_is_accepted_and_moves_the_joint(self):
        """保持角を動かす角速度には下限（0.001°/s）がある。0 に丸まる値を受け付けると、動かない駆動が終わらずに残る。"""
        engine = Engine(Scenario(tissues=[]))
        engine.apply({"type": "lock_joint", "joint": "mcp", "deg": 1.0e-6, "rate_deg_s": 1.0e-3})
        engine.step(round(0.002 / engine.timestep))
        assert "lock_reached" in {ev["type"] for ev in engine.drain_events()}


class TestCommandArgumentsAreCheckedStrictly:
    """コマンドの引数は、型の合うものだけ受け付ける。真偽値や数字の文字列を数として読まない
    （``timestep: true`` が 1 秒、``gravity: "123"`` が (1, 2, 3) になっていた）。断ったときは何も変えない。"""

    @pytest.mark.parametrize(
        "command",
        [
            {"type": "set_options", "gravity": {"0": 1.0, "1": 2.0, "2": 3.0}},
            {"type": "set_options", "gravity": "123"},
            {"type": "set_options", "gravity": [0.0, True, 0.0]},
            {"type": "set_options", "gravity": [0.0, "1.0", 0.0]},
            {"type": "set_options", "gravity": [0.0, 0.0]},
            {"type": "set_options", "gravity": 9.81},
            {"type": "set_options", "timestep": "0.0002"},
            {"type": "set_options", "timestep": True},
            {"type": "set_options", "integrator": 5},
            {"type": "set_options", "integrator": ["RK4"]},
            {"type": "set_muscle_force", "muscle": "edc", "force": "5"},
            {"type": "set_muscle_force", "muscle": "edc", "force": True},
            {"type": "set_muscle_force", "muscle": "edc", "force": None},
            {"type": "set_muscle_force", "muscle": ["edc"], "force": 1.0},
            {"type": "set_tissue_setting", "tissue": "central_slip", "slack_mm": "1"},
            {"type": "set_tissue_setting", "tissue": "central_slip", "stiffness_scale": True},
            {"type": "set_tissue_setting", "tissue": ["central_slip"], "slack_mm": 1.0},
            {"type": "attach", "tissue": ["fdp"]},
            {"type": "attach", "tissue": 3},
            {"type": "detach", "tissue": {"id": "edc"}},
            {"type": "kick", "joint": "mcp", "deg_s": "100"},
            {"type": "kick", "joint": "mcp", "deg_s": False},
            {"type": "kick", "joint": ["mcp"], "deg_s": 1.0},
            {"type": "kick", "joint": 0, "deg_s": 1.0},
            {"type": "lock_joint", "joint": "mcp", "deg": "10"},
            {"type": "lock_joint", "joint": "mcp", "deg": True},
            {"type": "lock_joint", "joint": "mcp", "rate_deg_s": "90"},
            {"type": "lock_joint", "joint": "mcp", "deg": 10.0, "rate_deg_s": None},
            {"type": "set_pose", "pose_deg": {"mcp": "10"}},
            {"type": "set_pose", "pose_deg": {"mcp": True}},
            {"type": "set_pose", "pose_deg": [["mcp", 10.0]]},
            {"type": "set_pose", "pose_deg": "mcp"},
            {"type": "set_pose", "pose_deg": {"mcp": 10.0}, "zero_velocity": "no"},
            {"type": "set_pose", "pose_deg": {"mcp": 10.0}, "zero_velocity": 0},
            {"type": "set_joint_torque", "joint": "mcp", "torque": "0.1"},
            {"type": "set_joint_torque", "joint": "mcp", "torque": True},
            {"type": "load_scenario", "scenario": [["tissues", []]]},
            {"type": "load_scenario", "scenario": "01_bare"},
            {"type": ["reset"]},
            {"type": 5},
            {"type": None},
            {"type": "apply"},
            {"type": "_cmd_reset"},
            {"type": "reset()"},
            {"type": "step"},
            {"type": ""},
            {"type": "kick", 5: 1.0},
        ],
    )
    def test_wrong_types_are_refused_and_change_nothing(self, command):
        engine = Engine(Scenario(tissues=["edc", "central_slip"], muscle_forces={"edc": 3.0}))
        engine.step(20)
        engine.drain_events()
        before, scenario, epoch = engine.state_vector().tobytes(), engine.scenario, engine.epoch
        with pytest.raises(CommandError):
            engine.apply(command)
        assert engine.state_vector().tobytes() == before
        assert engine.scenario == scenario and engine.epoch == epoch
        assert engine.drain_events() == []
        assert engine.step(5) == 5 and engine.halted is None

    def test_integers_are_numbers(self):
        engine = Engine(Scenario(tissues=["edc"]))
        engine.apply({"type": "set_muscle_force", "muscle": "edc", "force": 5})
        engine.apply({"type": "kick", "joint": "mcp", "deg_s": 100})
        engine.apply({"type": "set_options", "gravity": [0, 0, -1]})
        assert engine.scenario.options.gravity == (0.0, 0.0, -1.0)
        assert engine.scenario.muscle_forces["edc"] == 5.0

    def test_values_nested_too_deeply_are_refused_not_raised(self, monkeypatch):
        """入れ子が数千段の値を文字列にしたり検査したりすると、Python の再帰の上限に当たる。コマンドの誤りとして
        断る（RecursionError を外へ漏らさない。以前は、深い入れ子の値をエラー文に写そうとして漏れていた）。"""
        deep: object = 1.0
        for _ in range(100_000):
            deep = [deep]
        engine = Engine(Scenario(tissues=["edc"]))
        before = engine.state_vector().tobytes()
        for command in (
            {"type": "load_scenario", "scenario": {"param_overrides": {"node_mass": deep}}},
            {"type": "load_scenario", "scenario": {"tissues": deep}},
            {"type": "set_tissues", "tissues": deep},
            {"type": "kick", "joint": deep, "deg_s": 1.0},
            {"type": "unlock_joint", "joint": deep},
            {"type": "detach", "tissue": deep},
            {"type": "set_muscle_force", "muscle": deep, "force": 1.0},
            {"type": deep},
        ):
            with pytest.raises(CommandError) as caught:
                engine.apply(command)
            assert len(str(caught.value)) < 400
        assert engine.state_vector().tobytes() == before

        def overflowing(self):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(Engine, "_cmd_reset", overflowing)
        with pytest.raises(CommandError, match="bad arguments for reset: values are nested too deeply"):
            engine.apply({"type": "reset"})

# --------------------------------------------------------------------------- 変異テストで見つかった、検査の抜け
# （コードを 1 か所ずつわざと壊しても全テストが通った箇所。壊すと落ちるテストを足した）
def test_a_new_pose_starts_the_count_of_consecutive_checks_again():
    """実行中の点検は「続けて 2 回」超えていたら知らせる。姿勢を与えたら、その姿勢から数え直す: 姿勢を与える前に
    1 回、与えた後に 1 回超えただけでは知らせない。"""
    engine = Engine(Scenario(tissues=["volar_plate_pip"], options={"gravity": [0.0, 0.0, 0.0]},
                             locked_joints_deg={"pip": 0.0, "dip": 0.0}))
    plate, pip = engine.built.strings["volar_plate_pip"], engine.built.params.pip
    every = _check_steps(engine)
    assert every == 128
    engine.drain_events()

    def drive(tension: float, until_step: int) -> float:
        """PIP の保持角を動かして掌側板の張力を tension [N] へ向け、until_step まで進めて、そのときの張力を返す。"""
        deg = pip.vol_engage_deg - math.degrees(tension / (plate.stiffness * pip.r_vol))
        engine.apply({"type": "lock_joint", "joint": "pip", "deg": deg, "rate_deg_s": 3600.0})
        engine.step(until_step - engine.step_count)
        return engine.tensions()["volar_plate_pip"]

    low, high = 0.9 * STRAIN_RUN_N, 1.15 * STRAIN_RUN_N
    assert STRAIN_WARN_N < drive(low, every + 7) < STRAIN_RUN_N  # 1 回目の点検（128 ステップ目）: 上限未満
    assert drive(high, 2 * every + 2) > STRAIN_RUN_N  # 2 回目の点検: 上限を超えている（続けて 1 回目）
    assert STRAIN_WARN_N < drive(low, 2 * every + 62) < STRAIN_RUN_N  # 上限を下回ったところで、姿勢を与える
    assert _of_type(engine.drain_events(), "overstretched") == []
    engine.apply({"type": "set_pose", "pose_deg": {"mcp": 0.0}})
    assert drive(high, 3 * every + 2) > STRAIN_RUN_N  # 3 回目の点検: また超えている（数え直して 1 回目）
    assert [ev["phase"] for ev in _of_type(engine.drain_events(), "overstretched")] == ["pose"]

@pytest.mark.parametrize("command", ["reset", "load_scenario"])
def test_starting_over_reports_a_lasting_overstretch_again_even_without_relaxing_the_pose(command):
    """時刻 0 からやり直したら、張力の点検も数え直す。結節点の釣り合わせを切っている（relax_nodes=False）ときは、
    姿勢の点検が数え直してくれないので、やり直しの処理そのものが数え直さなければならない。"""
    spec = Scenario(tissues=["central_slip"], options={"gravity": [0.0, 0.0, 0.0]}, locked_joints_deg={"pip": 400.0})
    engine = Engine(spec, EngineConfig(relax_nodes=False))
    assert _of_type(engine.drain_events(), "overstretched") == []  # 前提: 釣り合わせを切ると、姿勢の点検は行われない
    engine.step(3 * _check_steps(engine))
    (first,) = _of_type(engine.drain_events(), "overstretched")
    assert first["phase"] == "run" and first["max_tension_N"] > STRAIN_RUN_N
    if command == "reset":
        engine.apply({"type": "reset"})
    else:
        engine.apply({"type": "load_scenario", "scenario": spec.model_dump(mode="json")})
    engine.drain_events()
    engine.step(3 * _check_steps(engine))
    (again,) = _of_type(engine.drain_events(), "overstretched")
    assert (again["phase"], again["step"]) == ("run", first["step"])
    assert again["max_tension_N"] == pytest.approx(first["max_tension_N"], rel=1e-9)

def test_pose_given_in_the_middle_of_a_run_is_checked_too():
    """姿勢の点検は、開始時だけでなく、実行の途中で与えた姿勢（set_pose）にも働く。"""
    engine = Engine(Scenario(tissues=["joint_viscosity", "volar_plate_pip", "edc"], options={"gravity": [0.0, 0.0, 0.0]}))
    engine.step(100)
    engine.drain_events()
    engine.apply({"type": "set_pose", "pose_deg": {"pip": -170.0}})
    (posed,) = _of_type(engine.drain_events(), "overstretched")
    assert (posed["phase"], posed["step"], posed["string"]) == ("pose", 100, "volar_plate_pip")
    assert posed["max_tension_N"] > STRAIN_RUN_N

@pytest.mark.parametrize("command", [
    {"type": "detach", "tissue": ["x" * 5000]},
    {"type": "kick", "joint": {"s3cr3t": "x" * 5000}, "deg_s": 1.0},
    {"type": "set_muscle_force", "muscle": 123456789012345678901234567890, "force": 1.0},
    {"type": "set_tissue_setting", "tissue": ("s3cr3t",), "slack_mm": 1.0},
    {"type": "kick", 987654321: 1.0},
], ids=["list", "object", "number", "tuple", "number-argument"])
def test_names_that_are_not_text_are_not_written_back(command):
    """名前の欄に文字列でない値（配列・辞書・数）が来たとき、その値をエラー文に写さない（「a non-text value」とだけ書く）。"""
    engine = Engine(Scenario(tissues=["edc"]))
    with pytest.raises(CommandError) as caught:
        engine.apply(command)
    text = str(caught.value)
    assert text.endswith("a non-text value") and len(text) < 100
    assert "x" * 40 not in text and "s3cr3t" not in text and "1234567890" not in text and "987654321" not in text

def test_error_text_longer_than_the_limit_is_cut_at_the_limit():
    """理由 20 件が上限（2000 文字）を超える場合（長い項目名 60 文字 + 理由 37 文字が 20 件で 2033 文字）は、
    上限ちょうどで切る。既存の検査（項目名 + 「Extra inputs are not permitted」）は 1900 文字ほどで、上限に届いていない。"""
    engine = Engine(Scenario())
    scenario = {"initial_pose_deg": {f"{'k' * 500}_{i:02d}": 1.0 for i in range(30)}}
    with pytest.raises(CommandError) as caught:
        engine.apply({"type": "load_scenario", "scenario": scenario})
    text = str(caught.value)
    assert text.count("Input should be 'mcp', 'pip' or 'dip'") >= 19  # 前提: 切る前は上限を超える長さ
    assert len(text) == ERROR_TEXT_LIMIT and text.endswith("…")

def test_clip_returns_text_that_can_be_encoded_and_is_within_the_limit():
    from fingersim.model.text import clip

    assert clip("a\ud800b") == "a\\ud800b"
    assert clip("x" * 10, 10) == "x" * 10 and clip("x" * 11, 10) == "x" * 9 + "…"
    assert len(clip("\udcff" * 5000)) == 2000
    clip("\udcff" * 5000).encode("utf-8")

def test_each_reason_is_cut_at_200_characters():
    """理由 1 件の長さにも上限（200 文字）がある。自前の検査の文面は、長い名前を 5 つ並べると 200 文字を超える
    （「unknown muscle(s) in muscle_forces: 名前 40 文字 × 5 (+1 more) (known: …)」で 300 文字あまり）。"""
    engine = Engine(Scenario())
    with pytest.raises(CommandError) as caught:
        engine.apply({"type": "load_scenario", "scenario": {"muscle_forces": {f"{'q' * 60}{i}": 1.0 for i in range(6)}}})
    field, _, reason = str(caught.value).partition(": ")
    assert field == "muscle_forces" and reason.startswith("Value error, unknown muscle(s) in muscle_forces: qqqq")
    assert len(reason) == 200 and reason.endswith("…")


def test_changing_the_step_size_starts_the_count_of_consecutive_checks_again():
    """張力の点検は時間で数える。刻みを変えると点検の時刻もずれて、前の刻みでの点検のすぐ後に次の点検が来ることが
    ある。「続けて 2 回」は、刻みを変えたところから数え直す。"""
    engine = Engine(Scenario(tissues=["fdp"], options={"timestep": 1.0e-3}))
    every = _check_steps(engine)
    engine._strain_seen = 1  # 前の刻みで、1 回超えていたことにする
    engine.apply({"type": "set_options", "timestep": 2.0e-4})
    assert _check_steps(engine) > every and engine._strain_seen == 0


# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_coarser_step_size_also_starts_the_count_of_consecutive_checks_again():
    """刻みを粗くした場合（点検の間隔がステップ数で短くなる）も、「続けて 2 回」は数え直す。"""
    engine = Engine(Scenario(tissues=["fdp"], options={"timestep": 2.0e-4}))
    every = _check_steps(engine)
    engine._strain_seen = 1  # 前の刻みで、1 回超えていたことにする
    engine.apply({"type": "set_options", "timestep": 1.0e-3})
    assert _check_steps(engine) < every and engine._strain_seen == 0


def test_rebuilding_without_changing_the_step_keeps_the_count_of_consecutive_checks():
    """数え直すのは、点検の間隔（ステップ数）が変わったときだけ。刻みの変わらない作り直し（関節の保持、組織の設定）
    では数え続ける: 張力が上限を超えたまま操作を続けても、2 回目の点検で知らせる。"""
    spec = Scenario(tissues=["central_slip"], options={"gravity": [0.0, 0.0, 0.0]}, locked_joints_deg={"pip": 400.0})

    def reported_at(disturb: bool) -> int:
        engine = Engine(spec, EngineConfig(relax_nodes=False))
        every = _check_steps(engine)
        engine.step(every + 5)  # 1 回目の点検は済んだ（続けて 1 回目）
        assert engine._strain_seen == 1 and _of_type(engine.drain_events(), "overstretched") == []
        if disturb:
            step = engine.timestep
            engine.apply({"type": "lock_joint", "joint": "mcp"})  # モデルを作り直すが、刻みは変わらない
            assert engine.timestep == step
        engine.step(2 * every)
        (event,) = _of_type(engine.drain_events(), "overstretched")
        return event["step"]

    assert reported_at(True) == reported_at(False) == 2 * _check_steps(Engine(spec, EngineConfig(relax_nodes=False)))


def test_strain_check_interval_follows_a_step_size_changed_while_running():
    """点検の間隔 [ステップ] は、実行中に刻みを変えたら、新しい刻みで決め直す（時間では同じ間隔のまま）:
    張力が上限を超え続けていれば、変えた後の刻みで数えた 2 回目の点検で知らせる。"""
    spec = Scenario(tissues=["central_slip"], options={"gravity": [0.0, 0.0, 0.0], "timestep": 1.0e-3},
                    locked_joints_deg={"pip": 400.0})
    engine = Engine(spec, EngineConfig(relax_nodes=False))
    before = _check_steps(engine)
    engine.apply({"type": "set_options", "timestep": 2.0e-4})
    every = _check_steps(engine)
    assert every != before and engine.step_count == 0
    engine.step(4 * every)
    (event,) = _of_type(engine.drain_events(), "overstretched")
    assert event["step"] == 2 * every and event["time"] == pytest.approx(2 * STRAIN_CHECK_TIME, rel=0.01)
