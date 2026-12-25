"""診断計器（sim/diagnostics.py）のテスト。

指モデルは使わず、解析解の分かっている小さな MuJoCo モデル（質点 + ばね・索・モータ）で
計器そのものの正しさを確かめる。期待値はすべて手計算（式をコメントに書いてある）。
最後に、実際の指モデル上でも索の張力則が MuJoCo の出す一般化力と一致することを確かめる。
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from fingersim.model.build import build_model
from fingersim.model.scenario import Scenario
from fingersim.sim.diagnostics import (
    EXPLICIT_LIMIT,
    ChatterDetector,
    EnergyLedger,
    HealthMonitor,
    JumpDetector,
    JumpEvent,
    RangeMonitor,
    cable_tensions,
    path_discontinuity,
    stiffness_margin,
    tendon_jacobian,
)

# ---------------------------------------------------------------------------- 小さな解析モデル
_OPTION = (
    '<option timestep="{dt}" integrator="{integrator}" gravity="{gravity}">'
    '<flag energy="enable" contact="disable" autoreset="disable"/></option>'
)

#: x 軸上を滑る質点。原点のアンカーと質点を索（springlength="0 0.1"）で結ぶ。qpos = 伸び [m]。
SLIDER_CABLE = (
    "<mujoco>" + _OPTION + """
  <worldbody>
    <site name="anchor" pos="0 0 0"/>
    <body name="mass" pos="0.1 0 0">
      <joint name="slide" type="slide" axis="1 0 0" stiffness="{joint_stiffness}"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="1e-6 1e-6 1e-6"/>
      <site name="tip" pos="0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="cable" springlength="{springlength}" stiffness="{k}" damping="{c}">
      <site site="anchor"/><site site="tip"/>
    </spatial>
  </tendon>
</mujoco>"""
)

#: x 軸上を滑る質点にモータ（力源）・粘性・ばねを付けたもの。
MOTOR_SLIDER = (
    "<mujoco>" + _OPTION + """
  <worldbody>
    <body name="mass">
      <joint name="slide" type="slide" axis="1 0 0" damping="{c}" stiffness="{k}"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="1e-6 1e-6 1e-6"/>
    </body>
  </worldbody>
  <actuator><motor name="force" joint="slide"/></actuator>
  <equality><joint name="hold" joint1="slide" active="{hold}" solref="0.002 1" solimp="0.99 0.99 0.001 0.5 2"/></equality>
</mujoco>"""
)

#: y 軸まわりの振り子（長さ L の先に質点）。世界側の点と振り子上の点を結ぶ弦（直線の腱）を持つ。
PENDULUM = (
    "<mujoco>" + _OPTION + """
  <worldbody>
    <site name="fixed" pos="-0.03 0 0.01"/>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 1 0" stiffness="{joint_stiffness}"/>
      <inertial pos="{length} 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
      <site name="moving" pos="0.02 0 0.005"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="chord"><site site="fixed"/><site site="moving"/></spatial>
  </tendon>
</mujoco>"""
)

#: 壁 -[索 a]- 質点 1 -[索 b]- 質点 2 の直列。qpos = 各質点の変位。
TWO_MASS_CHAIN = (
    "<mujoco>" + _OPTION + """
  <worldbody>
    <site name="wall" pos="0 0 0"/>
    <body name="m1" pos="0.1 0 0">
      <joint name="x1" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="1e-6 1e-6 1e-6"/>
      <site name="s1" pos="0 0 0"/>
    </body>
    <body name="m2" pos="0.2 0 0">
      <joint name="x2" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="1e-6 1e-6 1e-6"/>
      <site name="s2" pos="0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="a" springlength="0 0.1" stiffness="{k}"><site site="wall"/><site site="s1"/></spatial>
    <spatial name="b" springlength="0 0.1" stiffness="{k}"><site site="s1"/><site site="s2"/></spatial>
  </tendon>
</mujoco>"""
)


#: 半径 10 mm の円柱に巻き付く腱（a -> 円柱 -> b）と、同じ 2 点を直線で結ぶ腱。b は x 軸方向に滑る。
#: b が円柱の中に入ると MuJoCo は巻き付けをやめて直線で結ぶので、「wrapped」の長さだけが不連続に縮む。
WRAP_SLIDER = (
    "<mujoco>" + _OPTION + """
  <worldbody>
    <site name="a" pos="-0.03 0 0"/>
    <geom name="drum" type="cylinder" size="0.01 0.005" euler="90 0 0" contype="0" conaffinity="0"/>
    <body name="slider" pos="0.03 0 0.004">
      <joint name="x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
      <site name="b" pos="0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="wrapped"><site site="a"/><geom geom="drum"/><site site="b"/></spatial>
    <spatial name="straight"><site site="a"/><site site="b"/></spatial>
  </tendon>
</mujoco>"""
)
WRAP_RADIUS, WRAP_A_X, WRAP_B_X0, WRAP_B_Z = 0.01, -0.03, 0.03, 0.004


def wrap_slider(**kw):
    return _compile(WRAP_SLIDER, **kw)


def wrap_snap() -> tuple[float, float]:
    """b が円柱の表面を通過する位置 x と、そのとき「wrapped」の長さに生じる不連続の大きさ（負 = 縮む）。

    表面の直前: a からの接線 √(d² - r²) + 接点から b までの円弧。直後: a と b を結ぶ直線。
    """
    x_surface = math.sqrt(WRAP_RADIUS**2 - WRAP_B_Z**2)
    d = abs(WRAP_A_X)
    tangent = math.sqrt(d * d - WRAP_RADIUS**2)
    arc = WRAP_RADIUS * ((math.pi - math.acos(WRAP_RADIUS / d)) - math.atan2(WRAP_B_Z, x_surface))
    straight = math.hypot(x_surface - WRAP_A_X, WRAP_B_Z)
    return x_surface, straight - (tangent + arc)


def _compile(template: str, **kw) -> tuple[mujoco.MjModel, mujoco.MjData]:
    params = {"dt": 1.0e-4, "integrator": "RK4", "gravity": "0 0 0"}
    params.update(kw)
    model = mujoco.MjModel.from_xml_string(template.format(**params))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def slider_cable(**kw):
    params = {"mass": 0.5, "k": 1000.0, "c": 10.0, "springlength": "0 0.1", "joint_stiffness": 0.0}
    params.update(kw)
    return _compile(SLIDER_CABLE, **params)


def motor_slider(**kw):
    params = {"mass": 0.5, "c": 0.0, "k": 0.0, "hold": "false"}
    params.update(kw)
    return _compile(MOTOR_SLIDER, **params)


def pendulum(**kw):
    params = {"mass": 0.2, "length": 0.05, "inertia": 1.0e-5, "joint_stiffness": 0.0}
    params.update(kw)
    return _compile(PENDULUM, **params)


def _advance(model, data, ledger: EnergyLedger | None, steps: int) -> None:
    """エンジンと同じ手順（1 ステップ -> 派生量を揃える -> 計器を更新）で進める。"""
    for _ in range(steps):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if ledger is not None:
            ledger.update(model, data)


# ============================================================================ 腱ヤコビアン
class TestTendonJacobian:
    def test_slider_cable_has_unit_jacobian(self):
        model, data = slider_cable()
        np.testing.assert_allclose(tendon_jacobian(model, data), [[1.0]])

    def test_chain_jacobian(self):
        """索 a は質点 1 だけ、索 b は質点 2 - 質点 1 の差に依存する。"""
        model, data = _compile(TWO_MASS_CHAIN, mass=0.1, k=100.0)
        np.testing.assert_allclose(tendon_jacobian(model, data), [[1.0, 0.0], [-1.0, 1.0]], atol=1e-12)

    def test_chord_jacobian_matches_finite_difference(self):
        model, data = pendulum()
        for angle in (-2.0, -0.3, 0.0, 0.7, 2.5, 7.0):
            data.qpos[0] = angle
            mujoco.mj_forward(model, data)
            arm = tendon_jacobian(model, data)[0, 0]
            eps = 1.0e-6
            lengths = []
            for q in (angle - eps, angle + eps):
                data.qpos[0] = q
                mujoco.mj_forward(model, data)
                lengths.append(float(data.ten_length[0]))
            assert arm == pytest.approx((lengths[1] - lengths[0]) / (2 * eps), abs=1e-8)

    def test_shape_without_tendons(self):
        model, data = motor_slider()
        assert tendon_jacobian(model, data).shape == (0, 1)


# ============================================================================ 索の張力則
class TestCableTensions:
    """k = 1000 N/m, c = 10 N s/m, 伸び 2 mm（S = 2 N）での手計算。"""

    @pytest.mark.parametrize(
        ("stretch", "velocity", "expected"),
        [
            (0.002, 0.0, 2.0),  # D = 0: T = S
            (0.002, 0.3, 4.4),  # D = +3: T = S(1 + 2D/√(4S²+D²)) = 2(1 + 6/5)
            (0.002, -0.15, 0.8),  # D = -1.5: T = S(1 + D/√(S²+D²)) = 2(1 - 1.5/2.5)
            (0.002, 0.15, 2.0 * (1.0 + 3.0 / math.sqrt(16.0 + 2.25))),  # D = +1.5
            (0.002, -0.3, 2.0 * (1.0 - 3.0 / math.sqrt(4.0 + 9.0))),  # D = -3
            (0.004, 0.0, 4.0),
            (0.0, 0.5, 0.0),  # ちょうど自然長: 力なし
            (-0.001, 0.0, 0.0),  # たるみ
            (-0.001, 0.5, 0.0),  # たるんでいる間は減衰も働かない
            (-0.001, -0.5, 0.0),
        ],
    )
    def test_cable_law(self, stretch, velocity, expected):
        model, data = slider_cable()
        data.qpos[0], data.qvel[0] = stretch, velocity
        mujoco.mj_forward(model, data)
        tension = cable_tensions(model, data)
        assert tension.shape == (1,)
        assert tension[0] == pytest.approx(expected, rel=1e-12, abs=1e-15)
        # MuJoCo が実際に掛けている力（ばね + 減衰）と一致する
        assert float(data.qfrc_spring[0] + data.qfrc_damper[0]) == pytest.approx(-expected, rel=1e-12, abs=1e-15)

    def test_small_damping_force_adds_linearly(self):
        """|D| ≪ S では通常のばね + ダンパ（T ≈ S + D）と同じ。"""
        model, data = slider_cable()
        for velocity in (1.0e-4, -1.0e-4):
            data.qpos[0], data.qvel[0] = 0.002, velocity
            mujoco.mj_forward(model, data)
            assert cable_tensions(model, data)[0] == pytest.approx(2.0 + 10.0 * velocity, rel=1e-6)

    def test_tension_is_bounded_between_zero_and_three_times_spring_force(self):
        model, data = slider_cable()
        data.qpos[0] = 0.002
        for velocity, bound in ((1.0e4, 6.0), (-1.0e4, 0.0)):
            data.qvel[0] = velocity
            mujoco.mj_forward(model, data)
            tension = cable_tensions(model, data)[0]
            assert 0.0 <= tension <= 6.0
            assert tension == pytest.approx(bound, abs=1e-6)

    def test_tension_is_monotonic_and_smooth_across_zero_velocity(self):
        model, data = slider_cable()
        data.qpos[0] = 0.002
        velocities = np.linspace(-0.5, 0.5, 201)
        tensions = []
        for velocity in velocities:
            data.qvel[0] = velocity
            mujoco.mj_forward(model, data)
            tensions.append(cable_tensions(model, data)[0])
        tensions = np.array(tensions)
        assert np.all(np.diff(tensions) > 0.0)
        slopes = np.diff(tensions) / np.diff(velocities)
        assert np.abs(np.diff(slopes)).max() < 0.05 * 10.0  # 折れ（傾きの段差）が無い。D=0 での傾きは c = 10

    def test_no_damping(self):
        model, data = slider_cable(c=0.0)
        data.qpos[0], data.qvel[0] = 0.003, -2.0
        mujoco.mj_forward(model, data)
        assert cable_tensions(model, data)[0] == pytest.approx(3.0)

    def test_zero_stiffness_cable_applies_no_force(self, isolated_cwd):
        """剛性 0 の索は減衰も働かない（MuJoCo はコンパイル時にその旨を警告し、ログファイルに書く）。"""
        model, data = slider_cable(k=0.0, c=10.0)
        data.qpos[0], data.qvel[0] = 0.002, 0.3
        mujoco.mj_forward(model, data)
        assert cable_tensions(model, data)[0] == 0.0
        assert float(data.qfrc_spring[0] + data.qfrc_damper[0]) == 0.0

    @pytest.mark.parametrize("springlength", ["0.1", "0.05 0.1", "-1"])
    def test_two_sided_springs_are_not_cables(self, springlength):
        """springlength が [0, L] でない腱はケーブルではない。張力は報告しない（0）。"""
        model, data = slider_cable(springlength=springlength)
        data.qpos[0] = 0.002
        mujoco.mj_forward(model, data)
        assert cable_tensions(model, data)[0] == 0.0

    def test_model_without_tendons(self):
        model, data = motor_slider()
        assert cable_tensions(model, data).shape == (0,)

    def test_matches_mujoco_generalised_forces_on_the_finger_model(self, rng):
        """全組織モデルの乱数状態で、-JᵀT + 関節のばね・粘性 = qfrc_spring + qfrc_damper。"""
        built = build_model(Scenario.from_preset("full"))
        model = built.model
        data = mujoco.MjData(model)
        joint_dofs = np.array(sorted(built.joint_dof.values()))
        taut_seen, branches = 0, [0, 0]
        for _ in range(60):
            for adr in built.joint_qpos.values():
                data.qpos[adr] = rng.uniform(-1.0, 2.0)
            for adr in built.node_qpos.values():
                data.qpos[adr] = rng.uniform(-0.009, 0.009)
            data.qvel[:] = rng.normal(size=model.nv) * 0.5
            data.qvel[joint_dofs] = rng.normal(size=3) * 20.0
            mujoco.mj_forward(model, data)
            tension = cable_tensions(model, data)
            assert np.all(tension >= 0.0)
            jac = tendon_jacobian(model, data)
            joint_spring = -model.jnt_stiffness[model.dof_jntid] * (data.qpos - model.qpos_spring)
            joint_damper = -model.dof_damping * data.qvel
            expected = -jac.T @ tension + joint_spring + joint_damper
            actual = data.qfrc_spring + data.qfrc_damper
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
            damper = model.tendon_damping * data.ten_velocity
            taut_seen += int((tension > 0).sum())
            branches[0] += int(((tension > 0) & (damper <= 0)).sum())
            branches[1] += int(((tension > 0) & (damper > 0)).sum())
        assert taut_seen > 100 and min(branches) > 20  # 張った索・両方の減衰分岐を実際に通っている


# ============================================================================ エネルギー収支
class TestEnergyLedger:
    def test_motor_against_viscous_damper(self):
        """m v' = F - c v。v(t) = (F/c)(1 - e^{-t/τ}), τ = m/c。仕事はすべて閉じた式で書ける。"""
        mass, c, force, dt, steps = 0.5, 2.0, 3.0, 1.0e-3, 1000
        model, data = motor_slider(mass=mass, c=c, dt=dt)
        data.ctrl[0] = force
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, steps)

        t, tau = steps * dt, mass / c
        decay = 1.0 - math.exp(-t / tau)
        v = force / c * decay
        x = force / c * (t - tau * decay)
        work_motor = force * x
        work_damper = -(force**2 / c) * (t - 2.0 * tau * decay + 0.5 * tau * (1.0 - math.exp(-2.0 * t / tau)))
        kinetic = 0.5 * mass * v * v

        assert float(data.qpos[0]) == pytest.approx(x, rel=1e-9)  # 前提: 積分そのものが解析解に乗っている
        assert ledger.work_actuator == pytest.approx(work_motor, rel=1e-8)
        assert ledger.work_damper == pytest.approx(work_damper, rel=1e-5)  # 台形則ぶんの誤差
        assert ledger.energy - ledger.e0 == pytest.approx(kinetic, rel=1e-8)
        assert ledger.work_applied == 0.0 and ledger.work_constraint == 0.0
        assert work_motor + work_damper == pytest.approx(kinetic, rel=1e-9)  # 手計算の検算
        assert abs(ledger.residual) < 1.0e-5 * work_motor
        # 相対値の分母は「エネルギーの大きさ」と「収支を通った仕事の総量」の大きい方
        assert ledger.throughput == pytest.approx(abs(ledger.work_actuator) + abs(ledger.work_damper), rel=1e-9)
        assert ledger.throughput > ledger.scale
        assert ledger.residual_rel == pytest.approx(ledger.residual / ledger.throughput)
        assert ledger.scale == pytest.approx(kinetic, rel=1e-8)

    def test_dissipation_is_work_in_minus_energy_stored(self):
        mass, c, force, dt, steps = 0.5, 2.0, 3.0, 1.0e-3, 600
        model, data = motor_slider(mass=mass, c=c, dt=dt)
        data.ctrl[0] = force
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, steps)
        t, tau = steps * dt, mass / c
        decay = 1.0 - math.exp(-t / tau)
        lost = (force**2 / c) * (t - 2.0 * tau * decay + 0.5 * tau * (1.0 - math.exp(-2.0 * t / tau)))
        assert ledger.dissipated == pytest.approx(lost, rel=1e-8)
        assert ledger.created <= 1.0e-12 * lost  # 散逸は単調に増えるだけ。湧き出しは無い

    def test_external_force_on_a_free_mass(self):
        """自由な質点に一定力: x = F t²/2m。外力の仕事 F·x がそのまま運動エネルギーになる。"""
        mass, force, dt, steps = 0.25, 0.8, 1.0e-3, 400
        model, data = motor_slider(mass=mass, dt=dt)
        data.qfrc_applied[0] = force
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, steps)
        t = steps * dt
        x = 0.5 * force / mass * t * t
        assert ledger.work_applied == pytest.approx(force * x, rel=1e-10)
        assert ledger.energy - ledger.e0 == pytest.approx(force * x, rel=1e-10)
        assert ledger.work_actuator == 0.0 and ledger.work_damper == 0.0
        assert abs(ledger.residual) < 1.0e-10 * force * x
        assert abs(ledger.dissipated) < 1.0e-10 * force * x

    def test_conservative_pendulum_has_no_residual(self):
        """摩擦の無い振り子（RK4）: 仕事はどれも 0 で、エネルギーは積分誤差の範囲で保存する。"""
        model, data = pendulum(gravity="0 0 -9.81", dt=1.0e-3)
        data.qpos[0] = 1.2
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        e0 = ledger.e0
        _advance(model, data, ledger, 3000)  # 約 6 周期
        assert ledger.work_actuator == ledger.work_damper == ledger.work_constraint == ledger.work_applied == 0.0
        assert abs(ledger.residual_rel) < 1.0e-7
        assert ledger.residual == pytest.approx(ledger.energy - e0)
        assert ledger.created / ledger.scale < 1.0e-7
        # scale は位置・運動エネルギーの大きさ（m g L 程度）
        assert ledger.scale == pytest.approx(0.2 * 9.81 * 0.05, rel=0.2)

    def test_undamped_spring_exchanges_energy_without_residual(self):
        mass, k, x0 = 0.5, 200.0, 0.01
        model, data = motor_slider(mass=mass, k=k, dt=1.0e-4)
        data.qpos[0] = x0
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        assert ledger.e0 == pytest.approx(0.5 * k * x0 * x0)
        quarter_period = int(round(0.5 * math.pi * math.sqrt(mass / k) / 1.0e-4))
        _advance(model, data, ledger, quarter_period)
        assert float(data.energy[1]) == pytest.approx(0.5 * k * x0 * x0, rel=1e-4)  # ほぼ全部が運動エネルギー
        assert abs(ledger.residual_rel) < 1.0e-9

    def test_unexplained_energy_shows_up_as_residual_and_creation(self):
        """状態を黙って書き換える（= 腱経路が跳ぶのと同じ効果）と、その分が残差と「湧き出し」に出る。"""
        k, x1 = 200.0, 0.01
        model, data = motor_slider(k=k)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        data.qpos[0] = x1  # ばねを 1 cm 引き伸ばした状態へ瞬間移動
        mujoco.mj_forward(model, data)
        ledger.update(model, data)
        injected = 0.5 * k * x1 * x1
        assert ledger.residual == pytest.approx(injected, rel=1e-12)
        assert ledger.created == pytest.approx(injected, rel=1e-12)
        assert ledger.dissipated == pytest.approx(-injected, rel=1e-12)
        assert ledger.residual_rel == pytest.approx(1.0)

    def test_rebase_starts_a_fresh_account(self):
        model, data = motor_slider(c=2.0, dt=1.0e-3)
        data.ctrl[0] = 3.0
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, 100)
        assert ledger.work_actuator > 0.0 and ledger.work_damper < 0.0
        ledger.rebase(model, data)
        energy_now = float(data.energy[0] + data.energy[1])
        assert ledger.e0 == ledger.energy == energy_now
        assert ledger.work_actuator == ledger.work_damper == ledger.work_applied == ledger.work_constraint == 0.0
        assert ledger.residual == 0.0 and ledger.created == 0.0 and ledger.dissipated == 0.0
        # 取り直した後の区間だけで収支が閉じる
        _advance(model, data, ledger, 100)
        assert abs(ledger.residual) < 1.0e-4 * ledger.work_actuator

    def test_holding_constraint_absorbs_external_work(self):
        """等式拘束で保持した質点を外力で押す: 外力の仕事は拘束（ばね・ダンパ相当）に吸われ、何も残らない。"""
        mass, force, dt = 0.5, 4.0, 1.0e-4
        model, data = motor_slider(mass=mass, hold="true", dt=dt)
        data.qfrc_applied[0] = force
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, 1000)  # 0.1 s = 時定数 2 ms の 50 倍
        # 拘束の柔らかさによる釣り合い変位: r = a0 (1-d)/(d k_ref), k_ref = d/(d_max² T² ζ²), a0 = F/m
        d, timeconst = 0.99, 0.002
        expected_r = (force / mass) * (1.0 - d) / (d * (d / (d * d * timeconst * timeconst)))
        assert float(data.qpos[0]) == pytest.approx(expected_r, rel=1e-3)
        assert abs(float(data.qvel[0])) < 1.0e-9
        assert ledger.work_applied == pytest.approx(force * expected_r, rel=1e-3)
        assert ledger.work_constraint == pytest.approx(-force * expected_r, rel=0.05)  # 台形則（O(h)）の精度
        assert abs(ledger.energy - ledger.e0) < 1.0e-12

    # --- 保持の目標を動かしている間の拘束仕事（エンジンが関節の保持角を駆動するときと同じ状況） ---
    #
    # 静止した質点 m を、等式拘束の目標位置を一定速度 V で動かして引きずる。ほかに力は無いので、
    # 拘束がした仕事はそのまま運動エネルギーになる:  W_constraint = ½ m v²（過渡が済めば v = V）。
    # 目標を 1 刻みぶん進めるたびに拘束力は鋸歯状に跳ねるので、刻みの始点の仕事率を「進める前」に取ると
    # O(h) の誤差が出る。計器はそのための入口を 2 つ持つ: 1 段法は capture_step_force（実際に掛かった力から厳密に
    # 数える）、多段法（RK4）は update(infer_constraint=True)（その刻みの拘束の仕事を収支から逆算する）。
    DRIVE_SPEED, DRIVE_MASS = 0.05, 0.5

    def _drag_by_moving_hold(self, integrator: str, dt: float, hook: str | None):
        model, data = motor_slider(mass=self.DRIVE_MASS, hold="true", dt=dt, integrator=integrator)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        target = 0.0
        for _ in range(round(0.1 / dt)):  # 0.1 s = 拘束の時定数 2 ms の 50 倍
            target += self.DRIVE_SPEED * dt
            model.eq_data[0, 0] = target  # 関節の等式拘束: q = eq_data[0]
            mujoco.mj_step(model, data)
            if hook == "capture":
                ledger.capture_step_force(data)
            mujoco.mj_forward(model, data)
            ledger.update(model, data, infer_constraint=hook == "infer")
        kinetic = 0.5 * self.DRIVE_MASS * float(data.qvel[0]) ** 2
        return ledger, kinetic

    @pytest.mark.parametrize("integrator", ["Euler", "implicitfast"])
    @pytest.mark.parametrize("dt", [2.0e-4, 1.0e-4])
    def test_moving_hold_work_is_exact_for_single_stage_integrators(self, integrator, dt):
        """1 段法では ΔKE = h·f·(v₀+v₁)/2 が厳密に成り立つ（M(v₁-v₀) = h·f）。捕まえた力でそのとおり数える。"""
        ledger, kinetic = self._drag_by_moving_hold(integrator, dt, "capture")
        ideal = 0.5 * self.DRIVE_MASS * self.DRIVE_SPEED**2  # ½ m V² = 6.25e-4 J
        assert kinetic == pytest.approx(ideal, rel=1e-6)  # 前提: 過渡が済んで質点は V で動いている
        assert ledger.work_constraint == pytest.approx(ideal, rel=1e-6)
        assert ledger.energy - ledger.e0 == pytest.approx(kinetic, rel=1e-12)
        assert abs(ledger.residual) < 1.0e-7 * ideal
        assert ledger.created < 1.0e-7 * ideal
        assert ledger.work_damper == 0.0 and ledger.work_applied == 0.0 and ledger.work_actuator == 0.0

    @pytest.mark.parametrize("dt", [2.0e-4, 1.0e-4])
    def test_moving_hold_work_is_inferred_from_the_balance_for_rk4(self, dt):
        """多段法（RK4）は刻みの中の拘束力の変化を外から追えない（両端の仕事率の台形則は 0.2 ms で 16 % ずれる）。
        駆動中の刻みは拘束の仕事を収支から逆算するので、仕事は力学的エネルギーの変化に一致し、残差も湧き出しも出ない。"""
        ledger, kinetic = self._drag_by_moving_hold("RK4", dt, "infer")
        assert kinetic == pytest.approx(0.5 * self.DRIVE_MASS * self.DRIVE_SPEED**2, rel=5e-3)
        assert ledger.work_constraint == pytest.approx(kinetic, rel=1e-9)
        assert abs(ledger.residual) < 1.0e-9 * kinetic and ledger.created < 1.0e-9 * kinetic
        assert ledger.throughput == pytest.approx(kinetic, rel=0.2)  # 通した仕事として数えている

    def test_inferring_applies_only_to_the_flagged_steps(self):
        """逆算するのは指定した刻みだけ。ほかの刻みで起きた説明のつかないエネルギー変化は、そのまま残差に出る。"""
        k, x1 = 200.0, 0.01
        model, data = motor_slider(k=k)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        ledger.update(model, data, infer_constraint=True)
        assert ledger.residual == pytest.approx(0.0, abs=1e-15)
        data.qpos[0] = x1  # ばねを 1 cm 引き伸ばした状態へ瞬間移動（説明のつかないエネルギー）
        mujoco.mj_forward(model, data)
        ledger.update(model, data)
        assert ledger.residual == pytest.approx(0.5 * k * x1 * x1, rel=1e-9)
        assert ledger.created == pytest.approx(0.5 * k * x1 * x1, rel=1e-9)

    @pytest.mark.parametrize(("integrator", "hook"), [("Euler", "capture"), ("implicitfast", "capture"), ("RK4", "infer")])
    def test_moving_hold_without_the_hook_looks_like_created_energy(self, integrator, hook):
        """対照: 入口を呼ばない素の台形則は、目標を進める前の力を使うので O(h) ずれ、それが「湧いた量」に見える。

        エンジンが保持角を駆動している間に入口を呼び忘れると、誤報（energy_created）になることを示す。
        """
        dt = 1.0e-4
        plain, kinetic = self._drag_by_moving_hold(integrator, dt, None)
        hooked, _ = self._drag_by_moving_hold(integrator, dt, hook)
        assert plain.created > kinetic  # 運動エネルギーそのものより大きい「湧き出し」（実測 約 2.4 倍）
        assert hooked.created < 1.0e-3 * plain.created
        coarse, _ = self._drag_by_moving_hold(integrator, 2.0 * dt, None)
        assert coarse.created / plain.created == pytest.approx(2.0, rel=0.05)  # 刻みに比例する（1 次の誤差）

    def test_single_stage_hook_does_not_fit_rk4(self):
        """「刻みの終わりの拘束力 × 両端の速度の平均」が厳密なのは 1 段法だけ。RK4 に使うと O(h) の誤差が残る。"""
        bad, kinetic = self._drag_by_moving_hold("RK4", 1.0e-4, "capture")
        good, _ = self._drag_by_moving_hold("RK4", 1.0e-4, "infer")
        assert bad.created > kinetic
        assert good.created < 1.0e-9 * kinetic

    def test_external_work_entry_books_a_stiffness_change(self):
        """伸びたばねの剛性を k → 2k に上げると、位置エネルギーは ½·k·x² だけ増える。

        これは「モデルを書き換える操作」がした仕事。収支に入れれば残差は 0、入れなければ同じ量が「湧いた」ことになる。
        """
        k, x0, mass = 200.0, 0.01, 0.5
        gain = 0.5 * k * x0 * x0  # ½·(2k - k)·x0² = 0.01 J

        def stiffen(book: bool) -> tuple[EnergyLedger, mujoco.MjModel, mujoco.MjData]:
            model, data = motor_slider(mass=mass, k=k, dt=1.0e-4)
            data.qpos[0] = x0
            mujoco.mj_forward(model, data)
            ledger = EnergyLedger()
            ledger.reset(model, data)
            model.jnt_stiffness[0] = 2.0 * k
            if book:
                ledger.add_external_work(gain)
            mujoco.mj_forward(model, data)
            ledger.update(model, data)
            return ledger, model, data

        ledger, model, data = stiffen(book=True)
        assert ledger.energy - ledger.e0 == pytest.approx(gain, rel=1e-12)
        assert ledger.work_applied == pytest.approx(gain, rel=1e-12)
        assert abs(ledger.residual) < 1.0e-12 * gain and ledger.created < 1.0e-12 * gain
        # その後は 2k のばねとして振動し、収支は閉じたまま（1/4 周期後、全部が運動エネルギー ½·2k·x0²）
        _advance(model, data, ledger, int(round(0.5 * math.pi * math.sqrt(mass / (2.0 * k)) / 1.0e-4)))
        assert float(data.energy[1]) == pytest.approx(k * x0 * x0, rel=1e-4)
        assert abs(ledger.residual_rel) < 1.0e-9 and ledger.created < 1.0e-9 * gain

        unbooked, _, _ = stiffen(book=False)
        assert unbooked.residual == pytest.approx(gain, rel=1e-12)
        assert unbooked.created == pytest.approx(gain, rel=1e-12)

    def test_as_dict_is_json_ready(self, json_strict):
        model, data = motor_slider(c=2.0, dt=1.0e-3)
        data.ctrl[0] = 3.0
        mujoco.mj_forward(model, data)
        ledger = EnergyLedger()
        ledger.reset(model, data)
        _advance(model, data, ledger, 50)
        out = json_strict(ledger.as_dict())
        assert {"energy", "delta", "work_actuator", "work_damper", "work_constraint", "work_applied",
                "residual", "residual_rel", "scale"} <= set(out)
        assert out["delta"] == pytest.approx(ledger.energy - ledger.e0)
        assert out["residual"] == pytest.approx(ledger.residual)
        assert out["delta"] == pytest.approx(
            out["work_actuator"] + out["work_damper"] + out["work_constraint"] + out["work_applied"] + out["residual"]
        )


# ============================================================================ 腱経路の不連続
class TestJumpDetector:
    def test_first_update_only_initialises(self):
        model, data = slider_cable()
        detector = JumpDetector()
        assert detector.update(model, data, step=0) == []
        assert detector.count == 0

    def test_no_tendons(self):
        model, data = motor_slider()
        detector = JumpDetector()
        detector.reset(model, data)
        assert detector.update(model, data, step=1) == []

    def test_smooth_fast_spin_of_a_chord_is_not_a_jump(self):
        """振り子を 60 rad/s で 10 回転近く回す。弦の長さは激しく変わるが連続なので検出しない。"""
        model, data = pendulum(dt=1.0e-3)
        data.qvel[0] = 60.0
        mujoco.mj_forward(model, data)
        detector = JumpDetector()
        detector.reset(model, data)
        swing = []
        for step in range(1, 1001):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            assert detector.update(model, data, step) == []
            swing.append(float(data.ten_length[0]))
        assert detector.count == 0
        assert float(data.qpos[0]) > 9 * 2 * math.pi
        assert max(swing) - min(swing) > 0.03  # 長さは 3 cm 以上振れている

    @pytest.mark.parametrize("omega", [5.0, 150.0])
    def test_prescribed_multi_turn_motion_of_the_finger_model(self, omega):
        """全組織モデルの 3 関節を一定角速度で 3 回転させる（運動学のみ）。どの腱も跳ばない。"""
        built = build_model(Scenario.from_preset("full"))
        model = built.model
        data = mujoco.MjData(model)
        h = model.opt.timestep
        joints_q = list(built.joint_qpos.values())
        joints_v = list(built.joint_dof.values())
        data.qvel[joints_v] = omega
        mujoco.mj_forward(model, data)
        detector = JumpDetector()
        detector.reset(model, data)
        stride = max(1, int(round(math.radians(1.0) / (omega * h))))  # 1 回の更新で約 1° 進める
        updates = int(3 * 360)
        for i in range(1, updates + 1):
            data.qpos[joints_q] = omega * h * stride * i
            mujoco.mj_forward(model, data)
            assert detector.update(model, data, i, interval=stride) == []
        assert detector.count == 0

    def test_injected_jump_is_detected_with_its_size_and_name(self):
        model, data = slider_cable()
        detector = JumpDetector()
        detector.reset(model, data)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        assert detector.update(model, data, step=1) == []
        data.qpos[0] += 1.0e-3  # 速度 0 のまま 1 mm 瞬間移動
        mujoco.mj_forward(model, data)
        events = detector.update(model, data, step=2)
        assert len(events) == 1
        event = events[0]
        assert isinstance(event, JumpEvent)
        assert event.tendon == "cable" and event.step == 2
        assert event.size == pytest.approx(1.0e-3, rel=1e-9)
        assert event.length == pytest.approx(0.101, rel=1e-9)
        assert event.time == pytest.approx(data.time)
        assert event.as_dict() == {"time": event.time, "step": 2, "tendon": "cable", "size": event.size,
                                   "length": event.length}
        assert detector.count == 1
        # 跳んだ後の長さが新しい基準になる（同じ跳びを二重に数えない）
        assert detector.update(model, data, step=3) == []

    def test_negative_jump_has_negative_size(self):
        model, data = slider_cable()
        detector = JumpDetector()
        detector.reset(model, data)
        data.qpos[0] -= 5.0e-4
        mujoco.mj_forward(model, data)
        (event,) = detector.update(model, data, step=1)
        assert event.size == pytest.approx(-5.0e-4, rel=1e-9)

    def test_jump_on_the_finger_model_names_only_the_affected_tendons(self):
        """結節点 T を 1 mm 瞬間移動させると、T を通る索だけが報告される。"""
        built = build_model(Scenario.from_preset("full"))
        model = built.model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        detector = JumpDetector()
        detector.reset(model, data)
        data.qpos[built.node_qpos["T"]] += 1.0e-3
        mujoco.mj_forward(model, data)
        events = detector.update(model, data, step=1)
        assert {e.tendon for e in events} == {"lateral_band", "terminal_tendon", "orl", "rein_T_lo", "rein_T_hi"}
        sizes = {e.tendon: e.size for e in events}
        assert sizes["terminal_tendon"] == pytest.approx(-1.0e-3, rel=1e-3)  # T が遠位へ動くと終止腱は縮む
        assert sizes["rein_T_hi"] == pytest.approx(1.0e-3, rel=1e-9)
        assert sizes["rein_T_lo"] == pytest.approx(-1.0e-3, rel=1e-9)

    @pytest.mark.parametrize(("v_old", "v_new"), [(0.0, 0.0), (0.4, 0.4), (0.4, -0.1), (-2.0, -3.0)])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_threshold_is_abs_tol_plus_rel_tol_times_speed(self, v_old, v_new, sign):
        """閾値 tol = abs_tol + rel_tol·(|v_old|+|v_new|)·h の少し内側は見逃し、少し外側は検出する。"""
        model, data = slider_cable(dt=2.0e-4)
        h = model.opt.timestep
        detector = JumpDetector(abs_tol=2.0e-5, rel_tol=1.0)
        tol = 2.0e-5 + 1.0 * (abs(v_old) + abs(v_new)) * h
        explained = 0.5 * (v_old + v_new) * h
        for excess, expect in ((0.98, False), (1.02, True)):
            data.ten_length[0], data.ten_velocity[0] = 0.1, v_old
            detector.reset(model, data)
            data.ten_length[0] = 0.1 + explained + sign * excess * tol
            data.ten_velocity[0] = v_new
            events = detector.update(model, data, step=1)
            assert bool(events) is expect, (excess, events)
            if expect:
                assert events[0].size == pytest.approx(sign * excess * tol, rel=1e-6)

    def test_interval_scales_the_explained_change(self):
        """interval ステップぶんまとめて呼ぶときは、速度 × (interval·h) の変化を「説明済み」とみなす。"""
        model, data = slider_cable(dt=2.0e-4)
        h = model.opt.timestep
        detector = JumpDetector(abs_tol=1.0e-7, rel_tol=0.01)
        data.ten_length[0], data.ten_velocity[0] = 0.1, 0.5
        detector.reset(model, data)
        data.ten_length[0] = 0.1 + 0.5 * 10 * h  # 等速で 10 ステップ進んだ長さ
        assert detector.update(model, data, step=10, interval=10) == []
        data.ten_length[0] += 0.5 * 10 * h
        assert len(detector.update(model, data, step=11, interval=1)) == 1  # 1 ステップでは説明できない

    def test_model_change_resets_instead_of_comparing(self):
        model_a, data_a = slider_cable()
        model_b, data_b = _compile(TWO_MASS_CHAIN, mass=0.1, k=100.0)
        detector = JumpDetector()
        detector.reset(model_a, data_a)
        assert detector.update(model_b, data_b, step=1) == []  # 腱の本数が変わった: 基準を取り直すだけ
        data_b.qpos[0] += 1.0e-3
        mujoco.mj_forward(model_b, data_b)
        assert {e.tendon for e in detector.update(model_b, data_b, step=2)} == {"a", "b"}


# ============================================================================ 経路の不連続の確認
class TestPathDiscontinuity:
    """2 つの姿勢の間を細分して、腱長に本当の不連続があるかを確かめる関数。"""

    @staticmethod
    def _q(x: float) -> np.ndarray:
        return np.array([x - WRAP_B_X0])

    def test_site_entering_a_wrap_geom_is_a_real_discontinuity(self):
        """端点が巻き付き面の内側へ入ると経路が巻き付きから直線へ切り替わり、長さが 3.9 mm 飛ぶ（手計算と比べる）。"""
        model, data = wrap_slider()
        x_surface, snap = wrap_snap()
        assert snap == pytest.approx(-3.9066e-3, rel=1e-4)
        # 前提: MuJoCo の腱長そのものが表面の前後で手計算どおりに飛んでいる
        lengths = []
        for x in (x_surface + 1.0e-7, x_surface - 1.0e-7):
            data.qpos[:] = self._q(x)
            mujoco.mj_forward(model, data)
            lengths.append(data.ten_length.copy())
        assert lengths[1][0] - lengths[0][0] == pytest.approx(snap, rel=1e-4)
        assert lengths[1][1] - lengths[0][1] == pytest.approx(0.0, abs=1e-6)

        scratch = mujoco.MjData(model)
        size = path_discontinuity(model, scratch, self._q(0.012), self._q(0.008), [0, 1])
        assert size.shape == (2,)
        assert size[0] == pytest.approx(snap, rel=0.01)  # 巻き付く腱: 飛びの大きさと向きが出る
        assert abs(size[1]) < 1.0e-7  # 直線の腱: 連続
        # 逆向きに動かせば符号が逆になる
        back = path_discontinuity(model, scratch, self._q(0.008), self._q(0.012), [0, 1])
        assert back[0] == pytest.approx(-snap, rel=0.01) and abs(back[1]) < 1.0e-7

    @pytest.mark.parametrize(("n", "tolerance"), [(64, 0.02), (8, 0.05), (3, 0.10)])
    def test_size_and_direction_do_not_depend_on_where_the_jump_falls(self, n, tolerance):
        """飛びが細分のどの区間（両端とその隣を含む）に落ちても、同じ大きさと向きが出る。

        端の区間を隣の 1 区間だけと比べていたときは、飛びが端から 2 番目の区間にあると端の区間が選ばれ、
        符号が逆になっていた（実行中のエンジンで、結節点がドラムに入る跳びの向きが逆に報告された）。
        許容差は細分の粗さによる（実測の誤差は n = 64 で 0.5 %、8 で 3 %、3 で 7 %）。
        """
        model, _ = wrap_slider()
        scratch = mujoco.MjData(model)
        x_surface, snap = wrap_snap()
        span = 4.0e-3
        for interval in range(n):
            fraction = (interval + 0.5) / n  # 面を横切る位置が、区間 interval の中央に来るようにする
            outside, inside = x_surface + fraction * span, x_surface - (1.0 - fraction) * span
            size = path_discontinuity(model, scratch, self._q(outside), self._q(inside), [0, 1], n=n)
            assert size[0] == pytest.approx(snap, rel=tolerance), interval
            assert abs(size[1]) < 1.0e-6, interval  # 直線の腱は連続（残るのは曲率 × 区間幅²）
            # 逆向き（内側から外側へ）: 面を横切るのは区間 n-1-interval で、符号が逆になる
            back = path_discontinuity(model, scratch, self._q(inside), self._q(outside), [0, 1], n=n)
            assert back[0] == pytest.approx(-snap, rel=tolerance), interval
            assert abs(back[1]) < 1.0e-6, interval

    def test_too_few_subdivisions_are_rejected(self):
        model, _ = wrap_slider()
        with pytest.raises(ValueError, match="at least 3"):
            path_discontinuity(model, mujoco.MjData(model), self._q(0.012), self._q(0.008), [0], n=2)

    @pytest.mark.parametrize(("x0", "x1"), [(0.03, 0.02), (0.02, 0.012), (0.012, 0.0095), (0.009, 0.0), (0.0, -0.008)])
    def test_smooth_motion_has_no_discontinuity(self, x0, x1):
        """巻き付きが連続に変わる区間（面の外側どうし・内側どうし）では、長さが大きく変わっても不連続は無い。"""
        model, data = wrap_slider()
        scratch = mujoco.MjData(model)
        size = path_discontinuity(model, scratch, self._q(x0), self._q(x1), [0, 1])
        assert np.abs(size).max() < 1.0e-6  # 残るのは曲率 × 区間幅² 程度

    def test_selected_tendons_and_order(self):
        model, _ = wrap_slider()
        scratch = mujoco.MjData(model)
        _, snap = wrap_snap()
        only_straight = path_discontinuity(model, scratch, self._q(0.012), self._q(0.008), [1])
        assert only_straight.shape == (1,) and abs(only_straight[0]) < 1.0e-7
        swapped = path_discontinuity(model, scratch, self._q(0.012), self._q(0.008), [1, 0])
        assert abs(swapped[0]) < 1.0e-7 and swapped[1] == pytest.approx(snap, rel=0.01)

    def test_only_the_scratch_data_is_touched(self):
        model, data = wrap_slider()
        data.qpos[:] = self._q(0.02)
        mujoco.mj_forward(model, data)
        qpos, lengths = data.qpos.copy(), data.ten_length.copy()
        path_discontinuity(model, mujoco.MjData(model), self._q(0.012), self._q(0.008), [0, 1])
        np.testing.assert_array_equal(data.qpos, qpos)
        np.testing.assert_array_equal(data.ten_length, lengths)

    def test_jump_detector_flags_the_same_event_in_a_running_simulation(self):
        """自由に滑る端点が 0.5 m/s で円柱へ入っていく。跳ぶステップでだけ、巻き付く腱だけが検出される。"""
        model, data = wrap_slider(dt=1.0e-3, integrator="Euler")
        x_surface, snap = wrap_snap()
        data.qpos[:] = self._q(0.012)
        data.qvel[0] = -0.5
        mujoco.mj_forward(model, data)
        detector = JumpDetector()
        detector.reset(model, data)
        scratch = mujoco.MjData(model)
        found = []
        for step in range(1, 11):
            before = data.qpos.copy()
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            for event in detector.update(model, data, step):
                found.append((step, event.tendon, event.size))
                # 一次判定の候補を細分して確かめると、同じ大きさの不連続が出る
                tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, event.tendon)
                confirmed = path_discontinuity(model, scratch, before, data.qpos, [tid])[0]
                assert confirmed == pytest.approx(snap, rel=0.01)
        crossing_step = math.ceil((0.012 - x_surface) / (0.5 * 1.0e-3))
        assert [(step, name) for step, name, _ in found] == [(crossing_step, "wrapped")]
        assert found[0][2] == pytest.approx(snap, rel=0.05)

    def test_finger_model_paths_are_continuous_for_one_step_sized_moves(self, rng):
        """指モデルの経路要素（ドラム・弦）は全周で連続。乱数姿勢から 1°・0.1 mm 動かしても不連続は 0.1 µm 未満。"""
        built = build_model(Scenario.from_preset("full"))
        model = built.model
        scratch = mujoco.MjData(model)
        joint_q, node_q = sorted(built.joint_qpos.values()), sorted(built.node_qpos.values())
        tendons = range(model.ntendon)
        worst = 0.0
        for _ in range(40):
            q0 = np.zeros(model.nq)
            q0[joint_q] = rng.uniform(-4.0 * math.pi, 4.0 * math.pi, size=3)  # ±2 周
            q0[node_q] = rng.uniform(-0.004, 0.004, size=len(node_q))
            q1 = q0.copy()
            q1[joint_q] += rng.uniform(-1.0, 1.0, size=3) * math.radians(1.0)
            q1[node_q] += rng.uniform(-1.0, 1.0, size=len(node_q)) * 1.0e-4
            worst = max(worst, float(np.abs(path_discontinuity(model, scratch, q0, q1, tendons)).max()))
        assert worst < 1.0e-7


# ============================================================================ 張力チャタリング
class TestChatterDetector:
    REST = 0.1

    def _feed(self, detector, model, data, taut: bool) -> list[int]:
        data.ten_length[0] = self.REST + (1.0e-4 if taut else -1.0e-4)
        return detector.update(model, data)

    def _fresh(self, dt: float = 2.0e-4, **kw):
        model, data = slider_cable(dt=dt)
        data.ten_length[0] = self.REST - 1.0e-4  # たるんだ状態から始める
        detector = ChatterDetector(**kw)
        detector.reset(model, data)
        return detector, model, data

    def test_alternating_every_step_fires_once_after_more_than_max_toggles(self):
        detector, model, data = self._fresh()  # 既定: 直近 32 ステップに 8 回まで
        fired_at = []
        for step in range(1, 41):
            if self._feed(detector, model, data, taut=bool(step % 2)):
                fired_at.append(step)
        assert fired_at == [9]  # 9 回目の切り替えで初めて「8 回を超えた」
        assert detector.count == 1
        assert detector.active.tolist() == [True]

    def test_slow_alternation_never_fires(self):
        """25 ステップごとの切り替えは 32 ステップの窓に高々 2 回。チャタリングではない。"""
        detector, model, data = self._fresh()
        taut = False
        for step in range(1, 2001):
            if step % 25 == 0:
                taut = not taut
            assert self._feed(detector, model, data, taut) == []
        assert detector.count == 0
        assert detector.active.tolist() == [False]

    def test_steady_states_never_fire(self):
        for taut in (False, True):
            detector, model, data = self._fresh()
            for _ in range(300):
                assert self._feed(detector, model, data, taut) == []
            assert detector.count == 0

    def test_exactly_max_toggles_in_the_window_does_not_fire(self):
        detector, model, data = self._fresh()
        for step in range(1, 9):  # 8 回切り替えて止める
            assert self._feed(detector, model, data, taut=bool(step % 2)) == []
        for _ in range(300):
            assert self._feed(detector, model, data, taut=False) == []
        assert detector.count == 0

    def test_chatter_expires_after_the_window_and_can_fire_again(self):
        detector, model, data = self._fresh()
        for step in range(1, 21):
            self._feed(detector, model, data, taut=bool(step % 2))
        assert detector.active.tolist() == [True] and detector.count == 1
        for _ in range(40):  # 窓（32 ステップ）より長く静かにする
            assert self._feed(detector, model, data, taut=False) == []
        assert detector.active.tolist() == [False]
        fired = [step for step in range(1, 21) if self._feed(detector, model, data, taut=bool(step % 2))]
        assert len(fired) == 1
        assert detector.count == 2

    @pytest.mark.parametrize("dt", [2.0e-5, 2.0e-4, 2.5e-3, 5.0e-3])
    def test_window_is_measured_in_steps_not_time(self, dt):
        """判定は「何ステップに 1 回切り替わるか」で決まり、刻み幅には依らない。

        2 ステップごとの切り替え（刻みで分解できていないリミットサイクル）は、刻みが 5 ms と粗くても検出する
        （時間で窓を取ると、窓に入るステップ数が足りずに見逃す）。8 ステップごとの切り替え（1 周期 16 ステップの、
        分解できている振動）は、刻みが 0.02 ms と細かくても数えない。
        """
        for every, expected in ((2, 1), (3, 1), (8, 0), (16, 0)):
            detector, model, data = self._fresh(dt=dt)
            taut, fired = False, 0
            for step in range(1, 400):
                if step % every == 0:
                    taut = not taut
                fired += len(self._feed(detector, model, data, taut))
            assert fired == expected, (dt, every)

    def test_threshold_must_fit_in_the_window(self):
        for window_steps, max_toggles in ((8, 8), (8, 0), (4, 9)):
            with pytest.raises(ValueError):
                ChatterDetector(window_steps=window_steps, max_toggles=max_toggles)

    def test_custom_threshold(self):
        detector, model, data = self._fresh(window_steps=50, max_toggles=2)
        fired_at = [step for step in range(1, 11) if self._feed(detector, model, data, taut=bool(step % 2))]
        assert fired_at == [3]

    def test_two_sided_spring_is_never_counted(self):
        model, data = slider_cable(springlength="0.1")
        detector = ChatterDetector()
        detector.reset(model, data)
        for step in range(1, 101):
            data.ten_length[0] = 0.1 + (1.0e-4 if step % 2 else -1.0e-4)
            assert detector.update(model, data) == []
        assert detector.count == 0

    def test_reports_the_right_tendon_among_several(self):
        model, data = _compile(TWO_MASS_CHAIN, mass=0.1, k=100.0, dt=2.0e-4)
        detector = ChatterDetector()
        data.ten_length[:] = [0.0999, 0.0999]
        detector.reset(model, data)
        reported = []
        for step in range(1, 31):
            data.ten_length[1] = 0.1 + (1.0e-4 if step % 2 else -1.0e-4)  # 索 b だけが振動
            reported += detector.update(model, data)
        assert reported == [1]
        assert detector.active.tolist() == [False, True]

    def test_first_update_after_model_change_only_initialises(self):
        model, data = slider_cable()
        detector = ChatterDetector()
        assert detector.update(model, data) == []
        assert detector.active.shape == (1,)

    def test_no_tendons(self):
        model, data = motor_slider()
        detector = ChatterDetector()
        detector.reset(model, data)
        assert detector.update(model, data) == []


# ============================================================================ 剛性余裕
class TestStiffnessMargin:
    @pytest.mark.parametrize(("mass", "k"), [(0.5, 1000.0), (5.0e-4, 5.0e4), (2.0, 80.0)])
    def test_taut_cable_is_a_one_dof_oscillator(self, mass, k):
        """質点 m を剛性 k の索が引く: ω = √(k/m)。"""
        model, data = slider_cable(mass=mass, k=k)
        data.qpos[0] = 1.0e-3
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        assert out["omega_max"] == pytest.approx(math.sqrt(k / mass), rel=1e-12)
        assert out["dt"] == model.opt.timestep
        assert out["omega_dt"] == pytest.approx(math.sqrt(k / mass) * model.opt.timestep, rel=1e-12)

    def test_slack_cable_contributes_no_stiffness(self):
        model, data = slider_cable()
        data.qpos[0] = -1.0e-3
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        assert out["omega_max"] == 0.0 and out["omega_dt"] == 0.0 and out["ratio"] == 0.0

    def test_joint_spring_adds_to_cable_stiffness(self):
        mass, k, kj = 0.5, 1000.0, 600.0
        model, data = slider_cable(mass=mass, k=k, joint_stiffness=kj)
        data.qpos[0] = 1.0e-3
        mujoco.mj_forward(model, data)
        assert stiffness_margin(model, data)["omega_max"] == pytest.approx(math.sqrt((k + kj) / mass), rel=1e-12)
        data.qpos[0] = -1.0e-3
        mujoco.mj_forward(model, data)
        assert stiffness_margin(model, data)["omega_max"] == pytest.approx(math.sqrt(kj / mass), rel=1e-12)

    def test_two_sided_tendon_spring_is_always_engaged(self):
        model, data = slider_cable(springlength="0.1")
        data.qpos[0] = -1.0e-3  # 縮んでいても両方向ばねは効く
        mujoco.mj_forward(model, data)
        assert stiffness_margin(model, data)["omega_max"] == pytest.approx(math.sqrt(1000.0 / 0.5), rel=1e-12)

    def test_torsional_pendulum(self):
        """回転ばね k_θ と慣性 I = I_cm + m L²（平行軸の定理）: ω = √(k_θ / I)。重力の幾何剛性は数えない。"""
        mass, length, inertia, kj = 0.2, 0.05, 1.0e-5, 0.3
        model, data = pendulum(mass=mass, length=length, inertia=inertia, joint_stiffness=kj, gravity="0 0 -9.81")
        expected = math.sqrt(kj / (inertia + mass * length * length))
        assert stiffness_margin(model, data)["omega_max"] == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(
        ("stretch", "factor"),
        [
            ((1.0e-3, 2.0e-3), (3.0 + math.sqrt(5.0)) / 2.0),  # 両方の索が張っている: 2 質点直列の高い方のモード
            ((1.0e-3, 0.5e-3), 1.0),  # 壁側だけ張っている: 質点 1 の単振動
            ((-1.0e-3, 1.0e-3), 2.0),  # 質点間だけ張っている: 相対運動（換算質量 m/2）
            ((-1.0e-3, -2.0e-3), 0.0),  # どちらもたるみ
        ],
        ids=["both-taut", "wall-only", "link-only", "all-slack"],
    )
    def test_two_mass_chain_modes(self, stretch, factor):
        mass, k = 0.1, 400.0
        model, data = _compile(TWO_MASS_CHAIN, mass=mass, k=k)
        data.qpos[:] = stretch
        mujoco.mj_forward(model, data)
        assert stiffness_margin(model, data)["omega_max"] == pytest.approx(math.sqrt(factor * k / mass), rel=1e-12)

    @pytest.mark.parametrize(
        ("integrator", "limit"),
        [("RK4", 2.78), ("Euler", 2.0), ("implicitfast", 2.0), ("implicit", 2.0), ("discrete", None)],
    )
    def test_limit_and_ratio_depend_on_the_integrator(self, integrator, limit):
        mass, k, dt = 5.0e-4, 5.0e4, 2.0e-4  # ω = 10⁴ rad/s, ω·dt = 2
        model, data = slider_cable(mass=mass, k=k, dt=dt, integrator=integrator)
        data.qpos[0] = 1.0e-3
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        assert out["omega_dt"] == pytest.approx(2.0, rel=1e-12)
        assert out["limit"] == limit
        assert out["ratio"] == pytest.approx(2.0 / limit if limit else 0.0, rel=1e-12)
        assert EXPLICIT_LIMIT.get(mujoco.mjtIntegrator(model.opt.integrator)) == limit

    def test_damped_rate_of_an_overdamped_cable(self):
        """質量 m を剛性 k・減衰 c の索が引く系: λ² + (c/m) λ + k/m = 0。過減衰なら速い方の実固有値が刻みを決める。"""
        mass, k, c, dt = 5.0e-4, 2.0e4, 20.0, 1.0e-4  # ω = 6325 rad/s, ζ = c / (2 √(k m)) = 3.16
        model, data = slider_cable(mass=mass, k=k, c=c, dt=dt, integrator="RK4")
        data.qpos[0] = 1.0e-3
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        fast = (c / mass + math.sqrt((c / mass) ** 2 - 4.0 * k / mass)) / 2.0
        assert out["rate_max"] == pytest.approx(fast, rel=1e-9)
        assert out["rate_dt"] == pytest.approx(fast * dt, rel=1e-9)
        assert out["omega_dt"] == pytest.approx(math.sqrt(k / mass) * dt, rel=1e-12)  # 無減衰の値は別に残る
        assert out["omega_dt"] < 2.78 < out["rate_dt"]  # 振動数だけ見ると安定に見えるが、
        assert out["stable"] is False  # 減衰モードが RK4 の安定領域の外にある
        assert out["rate_limit"] == 2.6

    @pytest.mark.parametrize(
        ("integrator", "dt", "stable", "rate_limit"),
        [("RK4", 6.0e-5, True, 2.6), ("RK4", 8.0e-5, False, 2.6), ("Euler", 2.5e-5, True, 1.2),
         ("Euler", 4.0e-5, False, 1.2), ("implicitfast", 4.0e-5, False, 1.2), ("discrete", 1.0e-3, None, None)],
    )
    def test_stable_flag_depends_on_the_integrator(self, integrator, dt, stable, rate_limit):
        """同じ系（最速モード |λ| = 38970 /s）でも、安定に進められる刻みは積分器で違う。陰解法は限界なし。"""
        model, data = slider_cable(mass=5.0e-4, k=2.0e4, c=20.0, dt=dt, integrator=integrator)
        data.qpos[0] = 1.0e-3
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        assert out["stable"] is stable and out["rate_limit"] == rate_limit
        if stable is None:
            assert out["rate_max"] == 0.0 and out["rate_dt"] == 0.0

    def test_slack_cable_adds_neither_stiffness_nor_damping(self):
        model, data = slider_cable(mass=5.0e-4, k=2.0e4, c=20.0, dt=1.0e-4, integrator="RK4")
        data.qpos[0] = -1.0e-3  # たるんでいる
        mujoco.mj_forward(model, data)
        out = stiffness_margin(model, data)
        assert out["omega_max"] == 0.0 and out["rate_max"] == 0.0 and out["stable"] is True

    def test_one_step_integrators_ignore_joint_damping(self):
        """Euler / implicitfast は関節の粘性を陰的に積分するので、粘性だけの系は刻みによらず「安定」。RK4 は違う。"""
        results = {}
        for integrator in ("RK4", "Euler", "implicitfast"):
            model, data = pendulum(integrator=integrator, dt=1.0e-3)
            model.dof_damping[:] = 5.0  # λ = -c/I。振り子の慣性は 1e-5 + m l² = 5.1e-4 kg m² なので 9800 /s
            mujoco.mj_forward(model, data)
            results[integrator] = stiffness_margin(model, data)
        inertia = 1.0e-5 + 0.2 * 0.05 ** 2
        assert results["RK4"]["rate_max"] == pytest.approx(5.0 / inertia, rel=1e-6)
        assert results["RK4"]["rate_dt"] > 2.785 and results["RK4"]["stable"] is False  # 1 ms では RK4 は発散する
        for integrator in ("Euler", "implicitfast"):
            assert results[integrator]["rate_max"] == 0.0 and results[integrator]["stable"] is True

    def test_rk4_limit_is_below_the_theoretical_bound(self):
        """RK4 の虚軸上の安定限界は 2√2 ≈ 2.83。採用値はその少し内側。"""
        assert 2.5 < EXPLICIT_LIMIT[mujoco.mjtIntegrator.mjINT_RK4] <= 2.0 * math.sqrt(2.0)

    def test_does_not_modify_the_state(self):
        model, data = slider_cable()
        data.qpos[0], data.qvel[0] = 1.0e-3, 0.2
        mujoco.mj_forward(model, data)
        size = mujoco.mj_stateSize(model, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        before, after = np.empty(size), np.empty(size)
        mujoco.mj_getState(model, data, before, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        stiffness_margin(model, data)
        cable_tensions(model, data)
        tendon_jacobian(model, data)
        mujoco.mj_getState(model, data, after, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        np.testing.assert_array_equal(before, after)

    def test_engaged_finger_model_is_stiffer_than_slack(self):
        """指モデル: 基準姿勢（腱膜はちょうど自然長でたるみ扱い）より、索を張らせた姿勢の方が ω_max が高い。"""
        built = build_model(Scenario.from_preset("full"))
        model = built.model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        slack = stiffness_margin(model, data)["omega_max"]
        data.qpos[built.joint_qpos["pip"]] = math.radians(20.0)  # 中央索を PIP 屈曲で引き伸ばす
        mujoco.mj_forward(model, data)
        taut = stiffness_margin(model, data)["omega_max"]
        assert taut > slack
        # 中央索だけが張ったときの下界: ノード H（質量 m）を剛性 k が引く
        p = built.params
        assert taut >= math.sqrt(p.k_central_slip / p.node_mass) * (1.0 - 1e-9)


# ============================================================================ 健全性監視
class TestHealthMonitor:
    def test_healthy_state(self):
        model, data = slider_cable()
        data.qpos[0], data.qvel[0] = 0.01, -3.0
        monitor = HealthMonitor()
        monitor.reset(data)
        assert all(monitor.check(data) is None for _ in range(100))
        assert monitor.warnings(data) == {}

    @pytest.mark.parametrize("field", ["qpos", "qvel"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"])
    def test_non_finite_state(self, field, value):
        model, data = _compile(TWO_MASS_CHAIN, mass=0.1, k=100.0)
        monitor = HealthMonitor()
        monitor.reset(data)
        getattr(data, field)[1] = value
        assert monitor.check(data) == "non_finite_state"

    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_overflowing_state_is_non_finite(self):
        model, data = slider_cable()
        monitor = HealthMonitor()
        monitor.reset(data)
        data.qpos[0] = 1.0e200  # 二乗がオーバーフローする大きさ
        assert monitor.check(data) == "non_finite_state"

    def test_runaway_velocity(self):
        model, data = _compile(TWO_MASS_CHAIN, mass=0.1, k=100.0)
        monitor = HealthMonitor(max_speed=100.0)
        monitor.reset(data)
        data.qvel[:] = [60.0, 79.0]  # ノルム 99.2
        assert monitor.check(data) is None
        data.qvel[:] = [60.0, 81.0]  # ノルム 100.8
        assert monitor.check(data) == "runaway_velocity"
        data.qvel[:] = [-60.0, -81.0]
        assert monitor.check(data) == "runaway_velocity"

    def test_default_speed_limit_is_far_above_any_real_finger_motion(self):
        """既定の上限 2×10⁴ rad/s。指をはじく操作の上限（2×10⁴ °/s ≈ 349 rad/s）では誤検出しない。"""
        model, data = slider_cable()
        monitor = HealthMonitor()
        monitor.reset(data)
        data.qvel[0] = math.radians(20000.0)
        assert monitor.check(data) is None
        assert monitor.max_speed >= 10.0 * math.radians(20000.0)

    def test_mujoco_warnings_are_reported_on_the_polling_interval(self, isolated_cwd):
        """MuJoCo 自身が出す異常警告（BADQVEL など）は ``warning_interval`` 回に 1 回だけ調べる。"""
        model, data = slider_cable()
        monitor = HealthMonitor(warning_interval=4)
        monitor.reset(data)
        data.qvel[0] = float("nan")
        mujoco.mj_step(model, data)  # 自動リセットは無効: 警告カウンタだけが増える
        assert data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number >= 1
        mujoco.mj_resetData(model, data)  # 状態は有限に戻すが…
        data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number = 1  # …警告の履歴は残っているとする
        assert monitor.check_warnings(data) == "mujoco_mjwarn_badqvel"
        assert monitor.warnings(data) == {"mjWARN_BADQVEL": 1}
        results = [monitor.check(data) for _ in range(8)]
        assert results == [None, None, None, "mujoco_mjwarn_badqvel", None, None, None, "mujoco_mjwarn_badqvel"]

    @pytest.mark.parametrize(
        ("warning", "reason"),
        [
            (mujoco.mjtWarning.mjWARN_BADQPOS, "mujoco_mjwarn_badqpos"),
            (mujoco.mjtWarning.mjWARN_BADQVEL, "mujoco_mjwarn_badqvel"),
            (mujoco.mjtWarning.mjWARN_BADQACC, "mujoco_mjwarn_badqacc"),
        ],
    )
    def test_each_instability_warning_is_recognised(self, warning, reason):
        model, data = slider_cable()
        monitor = HealthMonitor()
        monitor.reset(data)
        data.warning[warning].number += 1
        assert monitor.check_warnings(data) == reason

    def test_reset_takes_existing_warnings_as_the_baseline(self):
        model, data = slider_cable()
        data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 3
        monitor = HealthMonitor(warning_interval=1)
        monitor.reset(data)
        assert monitor.check(data) is None
        assert monitor.warnings(data) == {}
        data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 5
        assert monitor.check(data) == "mujoco_mjwarn_badqacc"
        assert monitor.warnings(data) == {"mjWARN_BADQACC": 2}

    def test_unrelated_warnings_do_not_halt(self):
        """発散以外の警告（慣性行列の条件数など）は停止理由にしない。数だけ報告する。"""
        model, data = slider_cable()
        monitor = HealthMonitor(warning_interval=1)
        monitor.reset(data)
        data.warning[mujoco.mjtWarning.mjWARN_INERTIA].number += 2
        assert monitor.check(data) is None
        assert monitor.warnings(data) == {"mjWARN_INERTIA": 2}


class TestRangeMonitor:
    """値が範囲の外へ出た瞬間を、1 回の逸脱につき 1 度だけ知らせる（結節点の適用範囲の監視に使う）。"""

    @staticmethod
    def _monitor(rearm: float = 0.5):
        return RangeMonitor(["a", "b"], np.array([0.0, -math.inf]), np.array([10.0, 5.0]), rearm)

    def test_values_inside_report_nothing(self):
        monitor = self._monitor()
        for a in (0.0, 5.0, 10.0):  # 境界の上は範囲内
            assert monitor.update(np.array([a, -1.0e9])) == []
        assert monitor.outside == set()

    def test_leaving_is_reported_once_with_the_side(self):
        monitor = self._monitor()
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]
        assert monitor.update(np.array([10.4, 0.0])) == []  # 出たまま
        assert monitor.outside == {"a"}
        assert monitor.update(np.array([5.0, 0.0])) == []  # 戻った
        assert monitor.outside == set()
        assert monitor.update(np.array([-0.1, 0.0])) == [("a", "lo")]  # 反対側へ出れば、また知らせる

    def test_each_value_is_tracked_separately(self):
        monitor = self._monitor()
        assert monitor.update(np.array([11.0, 6.0])) == [("a", "hi"), ("b", "hi")]
        assert monitor.update(np.array([5.0, 6.0])) == []
        assert monitor.update(np.array([11.0, 6.0])) == [("a", "hi")]  # b は出たまま

    def test_hovering_on_the_boundary_does_not_repeat(self):
        """外へ出たあと、rearm（0.5）だけ内側へ戻るまでは同じ逸脱として数える。"""
        monitor = self._monitor()
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]
        for a in (9.9, 10.1, 9.6, 10.2, 9.5):  # 9.5 はちょうど境界（まだ戻っていない）
            assert monitor.update(np.array([a, 0.0])) == [], a
        assert monitor.update(np.array([9.49, 0.0])) == []  # ここで戻った
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]

    def test_exactly_rearm_inside_is_not_back_yet(self):
        """ちょうど rearm だけ内側（境界値）は、まだ戻っていない。そこからまた出ても同じ逸脱で、知らせ直さない。"""
        monitor = self._monitor()
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]
        assert monitor.update(np.array([9.5, 0.0])) == []  # 上限 10 − 0.5 ちょうど
        assert monitor.outside == {"a"}
        assert monitor.update(np.array([10.1, 0.0])) == []
        monitor.reset()
        assert monitor.update(np.array([-0.1, 0.0])) == [("a", "lo")]
        assert monitor.update(np.array([0.5, 0.0])) == []  # 下限 0 + 0.5 ちょうど
        assert monitor.outside == {"a"}
        assert monitor.update(np.array([-0.1, 0.0])) == []

    def test_hovering_on_the_lower_boundary_does_not_repeat_either(self):
        """下限の側でも、rearm（0.5）だけ内側へ戻るまでは同じ逸脱として数える（上限の側だけ見て戻ったことにしない）。"""
        monitor = self._monitor()
        assert monitor.update(np.array([-0.1, 0.0])) == [("a", "lo")]
        for a in (0.1, -0.1, 0.4, -0.2):
            assert monitor.update(np.array([a, 0.0])) == [], a
        assert monitor.outside == {"a"}
        assert monitor.update(np.array([0.51, 0.0])) == []  # ここで戻った
        assert monitor.outside == set()
        assert monitor.update(np.array([-0.1, 0.0])) == [("a", "lo")]

    def test_without_hysteresis_every_crossing_is_reported(self):
        monitor = self._monitor(rearm=0.0)
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]
        assert monitor.update(np.array([9.9, 0.0])) == []
        assert monitor.update(np.array([10.1, 0.0])) == [("a", "hi")]

    def test_reset_clears_and_can_carry_over_what_was_already_reported(self):
        monitor = self._monitor()
        assert monitor.update(np.array([11.0, 6.0])) == [("a", "hi"), ("b", "hi")]
        monitor.reset()
        assert monitor.outside == set()
        assert monitor.update(np.array([11.0, 6.0])) == [("a", "hi"), ("b", "hi")]
        monitor.reset({"b", "unknown"})  # 知らない名前（無くなった結節点）は無視する
        assert monitor.outside == {"b"}
        assert monitor.update(np.array([11.0, 6.0])) == [("a", "hi")]

    def test_nothing_to_watch(self):
        monitor = RangeMonitor([], np.array([]), np.array([]), 0.5)
        assert monitor.update(np.array([])) == []
        assert monitor.outside == set()

