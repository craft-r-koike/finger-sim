"""シナリオ -> MuJoCo モデルの組立（build_model）のテスト。

確かめること
    * どの組織集合でも組み上がり、指そのものには関節リミットも接触も無いこと
    * 自然長・剛性・減衰が定義式どおりであること（手計算した値と比べる）
    * モデルが組織「集合」だけで決まり、指定順に依らないこと（model_hash）
    * 積分器の自動選択と、明示指定が安定限界を超えるときの警告
    * 書き出した XML が MuJoCo 単体で読み直せ、同じ幾何を再現すること
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from fingersim.model.build import (
    AUTO_DISCRETE_MAX_TIMESTEP,
    AUTO_MIN_TIMESTEP,
    AUTO_RK4_SAFETY,
    BuiltModel,
    ModelBuildError,
    build_model,
    worst_case_spectrum,
)
from fingersim.model.builder import JOINTS, LOCK_SOLIMP, LOCK_SOLREF, lock_name
from fingersim.model.params import MM, default_params
from fingersim.model.scenario import Scenario
from fingersim.model.stability import ONE_STEP_LIMIT, RK4_RADIUS, one_step_reliable, rk4_amplification, rk4_stable
from fingersim.model.tissues import CATALOG, CATALOG_BY_ID, PRESETS
from fingersim.sim.diagnostics import cable_tensions, tendon_jacobian

PRESET_NAMES = sorted(PRESETS)
G = 9.81


def _forward(built: BuiltModel, pose_deg: dict[str, float] | None = None, nodes_mm: dict[str, float] | None = None):
    """姿勢（関節角 [deg]・ノード変位 [mm]）を与えて順動力学まで計算した MjData を返す。"""
    data = mujoco.MjData(built.model)
    for joint, deg in (pose_deg or {}).items():
        data.qpos[built.joint_qpos[joint]] = math.radians(deg)
    for node, mm in (nodes_mm or {}).items():
        data.qpos[built.node_qpos[node]] = mm * MM
    mujoco.mj_forward(built.model, data)
    return data


def _names(model: mujoco.MjModel, obj: mujoco.mjtObj, count: int) -> list[str]:
    return [mujoco.mj_id2name(model, obj, i) for i in range(count)]


@pytest.fixture(scope="module")
def built_presets() -> dict[str, BuiltModel]:
    return {name: build_model(Scenario.from_preset(name)) for name in PRESET_NAMES}


@pytest.fixture(scope="module")
def full(built_presets) -> BuiltModel:
    return built_presets["full"]


# ============================================================================ 構造
class TestStructure:
    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_every_preset_builds(self, built_presets, preset):
        built = built_presets[preset]
        assert isinstance(built, BuiltModel)
        assert built.tissue_ids == list(PRESETS[preset])
        assert built.warnings == []
        assert built.model.nq == built.model.nv == 3 + len(built.nodes)

    @pytest.mark.parametrize("tissue", [t.id for t in CATALOG])
    def test_every_tissue_builds_alone(self, tissue):
        built = build_model(Scenario(tissues=[tissue]))
        expected_muscles = set(CATALOG_BY_ID[tissue].muscles)
        assert set(built.muscles) == expected_muscles
        assert {s.tissue for s in built.strings.values() if not s.structural} <= {tissue}

    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_no_joint_limits_and_no_contacts(self, built_presets, preset):
        """指そのものには MuJoCo の拘束（関節リミット・腱リミット・接触）を使わない。"""
        m = built_presets[preset].model
        assert not np.any(m.jnt_limited)
        assert not np.any(m.tendon_limited)
        assert m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        assert not np.any(m.geom_contype) and not np.any(m.geom_conaffinity)
        # 適当に動かしても接触・拘束行は 1 つも生まれない
        d = mujoco.MjData(m)
        d.qpos[:3] = [0.4, 1.9, -0.7]
        d.qvel[:3] = [5.0, -8.0, 3.0]
        for _ in range(20):
            mujoco.mj_step(m, d)
        assert d.ncon == 0 and d.nefc == 0
        assert np.isfinite(d.qpos).all()

    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_safety_flags(self, built_presets, preset):
        """エネルギー計算は有効、発散時の自動リセットは無効（発散を隠さない）。"""
        opt = built_presets[preset].model.opt
        assert opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        assert opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)

    def test_skeleton_is_three_hinges_about_y(self, built_presets):
        m = built_presets["bare"].model
        assert _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt) == list(JOINTS)
        assert _names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody) == ["world", "mc", "pp", "mp", "dp"]
        assert np.all(m.jnt_type == int(mujoco.mjtJoint.mjJNT_HINGE))
        np.testing.assert_allclose(m.jnt_axis, np.tile([0.0, 1.0, 0.0], (3, 1)))
        np.testing.assert_array_equal(m.qpos0, np.zeros(3))
        assert m.ntendon == 0 and m.nu == 0

    def test_masses_follow_params(self, full):
        m, p = full.model, full.params
        mass = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): float(m.body_mass[i]) for i in range(m.nbody)}
        assert mass["pp"] == pytest.approx(p.pp.mass)
        assert mass["mp"] == pytest.approx(p.mp.mass)
        assert mass["dp"] == pytest.approx(p.dp.mass)
        assert mass["mc"] == 0.0 and mass["world"] == 0.0
        for node in ("H", "B", "T"):
            assert mass[f"node_{node}"] == pytest.approx(p.node_mass)

    def test_lookup_tables_match_the_model(self, full):
        m = full.model
        for joint in JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
            assert full.joint_qpos[joint] == m.jnt_qposadr[jid]
            assert full.joint_dof[joint] == m.jnt_dofadr[jid]
        assert set(full.nodes) == set(full.node_qpos) == set(full.node_dof) == {"H", "B", "T"}
        for node, info in full.nodes.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, info.joint)
            assert m.jnt_type[jid] == int(mujoco.mjtJoint.mjJNT_SLIDE)
            assert full.node_qpos[node] == m.jnt_qposadr[jid]
            np.testing.assert_allclose(m.jnt_axis[jid], [1.0, 0.0, 0.0])  # レールは骨の長軸方向
        names = full.qpos_names()
        assert sorted(names) == sorted([*JOINTS, "rail_H", "rail_B", "rail_T"])
        for joint in JOINTS:
            assert names[full.joint_qpos[joint]] == joint
        for name, s in full.strings.items():
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, s.tendon_id) == name
        assert len(full.strings) == m.ntendon
        for muscle, act in full.muscles.items():
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, act) == f"m_{muscle}"
            assert full.strings[muscle].actuator_id == act
        assert len(full.muscles) == m.nu == 4

    def test_fingertip_follows_planar_forward_kinematics(self, built_presets):
        """座標系の約束（+x 遠位・+z 背側・正の角度 = 屈曲 = 掌側 -z へ回る）を順運動学で確かめる。"""
        built = built_presets["bare"]
        p = built.params
        angles = {"mcp": 20.0, "pip": 35.0, "dip": -10.0}
        d = _forward(built, angles)
        c = np.cumsum(np.radians([angles[j] for j in JOINTS]))
        lengths = np.array([p.pp.length, p.mp.length, p.dp.length])
        expected = [float(lengths @ np.cos(c)), 0.0, -float(lengths @ np.sin(c))]
        tip = mujoco.mj_name2id(built.model, mujoco.mjtObj.mjOBJ_GEOM, "dp_tip")
        np.testing.assert_allclose(d.geom_xpos[tip], expected, atol=1e-12)
        mcp_head = mujoco.mj_name2id(built.model, mujoco.mjtObj.mjOBJ_GEOM, "mc_head")
        np.testing.assert_allclose(d.geom_xpos[mcp_head], [0.0, 0.0, 0.0], atol=1e-15)  # MCP 中心が世界原点

    def test_gravity_torque_of_a_horizontal_finger(self, built_presets):
        """水平に伸ばした指の重力トルク（屈曲方向が正）を質量・重心から手計算した値と比べる。"""
        built = built_presets["bare"]
        p = built.params
        d = _forward(built)
        dip = p.dp.mass * G * p.dp.com
        pip = p.mp.mass * G * p.mp.com + p.dp.mass * G * (p.mp.length + p.dp.com)
        mcp = (p.pp.mass * G * p.pp.com + p.mp.mass * G * (p.pp.length + p.mp.com)
               + p.dp.mass * G * (p.pp.length + p.mp.length + p.dp.com))
        # qfrc_bias は「重力に逆らうのに要る力」の符号反転 = 重力が掛ける一般化力の符号反転
        np.testing.assert_allclose(-d.qfrc_bias, [mcp, pip, dip], rtol=1e-12)

    def test_inertia_about_mcp_of_a_straight_finger(self, built_presets):
        """伸展位での MCP まわりの慣性 = Σ(重心まわり慣性 + 質量 × 距離²)（平行軸の定理）。"""
        built = built_presets["bare"]
        p = built.params
        d = _forward(built)
        mass = np.zeros((3, 3))
        mujoco.mj_fullM(built.model, d, mass)
        expected = (
            p.pp.inertia_flex + p.pp.mass * p.pp.com**2
            + p.mp.inertia_flex + p.mp.mass * (p.pp.length + p.mp.com) ** 2
            + p.dp.inertia_flex + p.dp.mass * (p.pp.length + p.mp.length + p.dp.com) ** 2
        )
        assert mass[0, 0] == pytest.approx(expected, rel=1e-12)
        assert mass[2, 2] == pytest.approx(p.dp.inertia_flex + p.dp.mass * p.dp.com**2, rel=1e-12)

    def test_options_are_applied(self):
        built = build_model(Scenario(options={"timestep": 5.0e-4, "gravity": [1.0, 0.0, -3.0]}))
        assert built.model.opt.timestep == 5.0e-4
        np.testing.assert_array_equal(built.model.opt.gravity, [1.0, 0.0, -3.0])


# ============================================================================ 関節の保持・受動特性
class TestJointElements:
    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_one_inactive_lock_per_joint_by_default(self, built_presets, preset):
        built = built_presets[preset]
        m = built.model
        assert m.neq == 3
        assert set(built.lock_eq) == set(JOINTS)
        for joint in JOINTS:
            eq = built.lock_eq[joint]
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, eq) == lock_name(joint)
            assert m.eq_type[eq] == int(mujoco.mjtEq.mjEQ_JOINT)
            assert not m.eq_active0[eq]

    def test_locked_joints_activate_their_constraint_at_the_given_angle(self):
        built = build_model(Scenario.from_preset("full", locked_joints_deg={"pip": 25.0, "dip": -400.0}))
        m = built.model
        active = {j: bool(m.eq_active0[built.lock_eq[j]]) for j in JOINTS}
        assert active == {"mcp": False, "pip": True, "dip": True}
        assert m.eq_data[built.lock_eq["pip"], 0] == pytest.approx(math.radians(25.0))
        assert m.eq_data[built.lock_eq["dip"], 0] == pytest.approx(math.radians(-400.0))
        for joint in JOINTS:
            eq = built.lock_eq[joint]
            assert m.eq_data[eq, 1] == 1.0
            np.testing.assert_allclose(m.eq_solref[eq], LOCK_SOLREF)
            np.testing.assert_allclose(m.eq_solimp[eq], LOCK_SOLIMP)

    def test_lock_time_constant_is_resolved_by_default_timestep(self):
        """保持の時定数は刻み幅の 2 倍以上（MuJoCo の拘束が安定に働く条件）。"""
        assert LOCK_SOLREF[0] >= 2.0 * Scenario().options.timestep

    def test_no_passive_joint_properties_without_the_joint_tissues(self, built_presets):
        m = built_presets["bare"].model
        assert not np.any(m.dof_damping) and not np.any(m.jnt_stiffness)

    def test_joint_viscosity(self):
        built = build_model(Scenario(tissues=["joint_viscosity"],
                                     tissue_settings={"joint_viscosity": {"stiffness_scale": 2.5}}))
        expected = 2.5 * np.array(default_params().joint_damping)
        np.testing.assert_allclose([built.model.dof_damping[built.joint_dof[j]] for j in JOINTS], expected)
        assert not np.any(built.model.jnt_stiffness)

    def test_joint_elasticity(self):
        built = build_model(Scenario(tissues=["joint_elasticity"]))
        m, p = built.model, built.params
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        np.testing.assert_allclose(m.jnt_stiffness[jid], p.joint_stiffness)
        np.testing.assert_allclose(m.qpos_spring[[built.joint_qpos[j] for j in JOINTS]], np.radians(p.joint_rest_deg))
        assert not np.any(m.dof_damping)
        # 中立角から 10° 屈曲させると、ばねは -k·Δθ の復元トルクを出す
        d = _forward(built, {j: rest + 10.0 for j, rest in zip(JOINTS, p.joint_rest_deg, strict=True)})
        np.testing.assert_allclose(d.qfrc_spring, -np.array(p.joint_stiffness) * math.radians(10.0), rtol=1e-12)

    @pytest.mark.parametrize(
        ("tissues", "expected"),
        [
            ([], set()),
            (["joint_viscosity"], set()),
            (["lateral_band"], set()),  # 弦だけ（2π 周期）
            (["fdp", "fds", "intrinsic", "orl", "lateral_slip"], set()),
            (["volar_plate_pip"], {"pip"}),
            (["edc"], {"mcp"}),
            (["central_slip"], {"pip"}),
            (["medial_slip"], {"pip"}),
            (["terminal_tendon"], {"dip"}),
            (["joint_elasticity"], {"mcp", "pip", "dip"}),
            (["edc", "terminal_tendon", "lateral_band"], {"mcp", "dip"}),
        ],
        ids=lambda v: "+".join(v) if isinstance(v, list) else None,
    )
    def test_turn_holding_joints(self, tissues, expected):
        """周回数を覚えている要素 = ドラムに巻く索と線形の関節ばね。弦は含まれない。"""
        assert build_model(Scenario(tissues=tissues)).turn_holding == expected


# ============================================================================ 索（自然長・剛性・減衰）
class TestStrings:
    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_rest_lengths_are_positive_and_stored_as_cables(self, built_presets, preset):
        built = built_presets[preset]
        m = built.model
        for s in built.strings.values():
            assert s.rest_length > 1.0e-3, s.name  # どの索も 1 mm より長い
            assert m.tendon_lengthspring[s.tendon_id, 0] == 0.0, s.name  # springlength = [0, L]（引っ張り専用）
            assert m.tendon_lengthspring[s.tendon_id, 1] == pytest.approx(s.rest_length, rel=1e-12), s.name
            assert m.tendon_stiffness[s.tendon_id] == pytest.approx(s.stiffness, rel=1e-12), s.name
            assert m.tendon_damping[s.tendon_id] == pytest.approx(s.damping, rel=1e-12), s.name
            assert s.stiffness > 0.0 and s.damping > 0.0, s.name

    def test_tissue_cables_are_exactly_at_rest_length_in_the_reference_pose(self, full):
        """基準姿勢（全関節 0°・ノード基準位置）では腱膜の索はちょうど自然長で、張力 0。"""
        d = _forward(full)
        tension = cable_tensions(full.model, d)
        for s in full.strings.values():
            if s.kind == "cable" and not s.structural and not s.rest_pose_deg:
                assert d.ten_length[s.tendon_id] == pytest.approx(s.rest_length, abs=1e-12), s.name
                assert tension[s.tendon_id] == 0.0, s.name

    @pytest.mark.parametrize("joint", JOINTS)
    def test_volar_plate_engages_at_its_engage_angle(self, full, joint):
        """掌側板は vol_engage_deg（過伸展側）でちょうど張り始める。"""
        s = full.strings[f"volar_plate_{joint}"]
        engage = full.params.joint(joint).vol_engage_deg
        assert engage < 0.0
        at = _forward(full, {joint: engage})
        assert at.ten_length[s.tendon_id] == pytest.approx(s.rest_length, abs=1e-12)
        before = _forward(full, {joint: engage + 1.0})
        beyond = _forward(full, {joint: engage - 1.0})
        assert before.ten_length[s.tendon_id] < s.rest_length < beyond.ten_length[s.tendon_id]
        # 張っている側ではモーメントアーム = ドラム半径（1° で r·π/180 だけ伸びる）
        r = full.params.joint(joint).r_vol
        assert beyond.ten_length[s.tendon_id] - s.rest_length == pytest.approx(r * math.radians(1.0), rel=1e-9)

    @pytest.mark.parametrize("muscle", ["edc", "intrinsic", "fdp", "fds"])
    def test_muscle_passive_tension_equals_tone_in_the_reference_pose(self, full, muscle):
        """筋の受動ばねは、基準姿勢でちょうど ``tone`` [N] を出すように予張力を与えてある。"""
        s = full.strings[muscle]
        p = full.params
        tone = getattr(p, f"tone_{muscle}")
        assert s.kind == "muscle" and s.tone == tone
        assert s.stiffness == p.muscle_k_passive and s.damping == p.muscle_damping
        assert s.slack == pytest.approx(-tone / p.muscle_k_passive)
        d = _forward(full)
        assert d.ten_length[s.tendon_id] - s.rest_length == pytest.approx(tone / p.muscle_k_passive, rel=1e-9)
        assert cable_tensions(full.model, d)[s.tendon_id] == pytest.approx(tone, rel=1e-9)

    @pytest.mark.parametrize("node", ["H", "B", "T"])
    def test_rail_ends_are_pull_only_cables_that_engage_at_the_limits(self, full, node):
        """レール端の係留索は範囲 [lo, hi] の内側ではたるみ、端を越えた瞬間に張る。"""
        info = full.nodes[node]
        lo_rein, hi_rein = full.strings[f"rein_{node}_lo"], full.strings[f"rein_{node}_hi"]
        assert lo_rein.structural and hi_rein.structural
        assert lo_rein.stiffness == hi_rein.stiffness == full.params.k_rein
        eps = 0.01  # mm
        cases = {
            (info.lo - info.x0) / MM - eps: (True, False),
            (info.lo - info.x0) / MM + eps: (False, False),
            0.0: (False, False),
            (info.hi - info.x0) / MM - eps: (False, False),
            (info.hi - info.x0) / MM + eps: (False, True),
        }
        for shift_mm, (lo_taut, hi_taut) in cases.items():
            d = _forward(full, nodes_mm={node: shift_mm})
            assert bool(d.ten_length[lo_rein.tendon_id] > lo_rein.rest_length) is lo_taut, shift_mm
            assert bool(d.ten_length[hi_rein.tendon_id] > hi_rein.rest_length) is hi_taut, shift_mm
        # 端を 1 mm 越えたときの復元力は k·1 mm（ノードを範囲へ押し戻す向き）
        dof = full.node_dof[node]
        d = _forward(full, nodes_mm={node: (info.lo - info.x0) / MM - 1.0})
        rein_part = full.params.k_rein * 1.0 * MM
        jac = tendon_jacobian(full.model, d)
        assert -jac[lo_rein.tendon_id, dof] * cable_tensions(full.model, d)[lo_rein.tendon_id] == pytest.approx(
            rein_part, rel=1e-9
        )

    def test_critical_damping_formula_for_node_cables(self, full):
        """腱膜の索の減衰は c = 2ζ√(k·m_node)。既定値では中央索が 2·0.5·√(5e4·5e-4) = 5 N s/m。"""
        p = full.params
        assert full.strings["central_slip"].damping == pytest.approx(5.0)
        for name, k in (("central_slip", p.k_central_slip), ("lateral_slip", p.k_lateral_slip),
                        ("medial_slip", p.k_medial_slip), ("lateral_band", p.k_lateral_band),
                        ("terminal_tendon", p.k_terminal_tendon), ("orl", p.k_orl)):
            s = full.strings[name]
            assert s.stiffness == k
            assert s.damping == pytest.approx(2.0 * p.cable_damping_ratio * math.sqrt(k * p.node_mass)), name

    def test_rail_end_reins_have_their_own_damping_ratio(self, full):
        """レール端の係留は c = 2·ζ_rein·√(k_rein·m_node)。索より小さい減衰比（既定 0.25）にしてある:
        端に当たった結節点には索の減衰も重なり、係留の減衰をそのぶん足すと陽解法の安定限界が近くなるため。"""
        p = full.params
        assert p.rein_damping_ratio == 0.25 < p.cable_damping_ratio
        for node in ("H", "B", "T"):
            for end in ("lo", "hi"):
                s = full.strings[f"rein_{node}_{end}"]
                assert s.structural and s.stiffness == p.k_rein
                assert s.damping == pytest.approx(2.0 * p.rein_damping_ratio * math.sqrt(p.k_rein * p.node_mass))
        heavier = build_model(Scenario.from_preset("full", param_overrides={"rein_damping_ratio": 0.5}))
        assert heavier.rate_max_worst > 1.2 * full.rate_max_worst  # 係留の減衰が最大固有値を押し上げる

    @pytest.mark.parametrize(("joint", "bone"), [("mcp", "pp"), ("pip", "mp"), ("dip", "dp")])
    def test_volar_plate_damping_uses_the_reflected_bone_inertia(self, full, joint, bone):
        p = full.params
        seg, r = p.segment(bone), p.joint(joint).r_vol
        ref_mass = (seg.inertia_flex + seg.mass * seg.com**2) / r**2
        s = full.strings[f"volar_plate_{joint}"]
        assert s.damping == pytest.approx(2.0 * p.cable_damping_ratio * math.sqrt(p.k_volar_plate * ref_mass))

    def test_slack_shifts_rest_length_and_scale_multiplies_stiffness(self, full):
        tuned = build_model(Scenario.from_preset(
            "full", tissue_settings={"terminal_tendon": {"slack_mm": 3.0},
                                     "orl": {"slack_mm": -1.5, "stiffness_scale": 4.0}}))
        base = full.strings
        assert tuned.strings["terminal_tendon"].rest_length - base["terminal_tendon"].rest_length == pytest.approx(3.0 * MM)
        assert tuned.strings["terminal_tendon"].stiffness == base["terminal_tendon"].stiffness
        assert tuned.strings["orl"].rest_length - base["orl"].rest_length == pytest.approx(-1.5 * MM)
        assert tuned.strings["orl"].stiffness == pytest.approx(4.0 * base["orl"].stiffness)
        assert tuned.strings["orl"].damping == pytest.approx(2.0 * base["orl"].damping)  # 減衰比を保つ（√4 倍）
        untouched = [n for n in base if n not in ("terminal_tendon", "orl")]
        for name in untouched:
            assert tuned.strings[name].rest_length == base[name].rest_length
            assert tuned.strings[name].stiffness == base[name].stiffness

    def test_muscle_actuator_pulls_with_exactly_the_commanded_tension(self, full):
        """ctrl = 張力 [N]。一般化力は -Jᵀ·ctrl（腱を縮める向き）で、指令範囲は [0, fmax]。"""
        m = full.model
        d = _forward(full, {"mcp": 25.0, "pip": 40.0, "dip": 15.0})
        ctrl = np.array([3.0, 2.0, 1.5, 0.5])
        d.ctrl[:] = ctrl
        mujoco.mj_forward(m, d)
        jac = tendon_jacobian(m, d)
        rows = [full.strings[name].tendon_id for name in full.muscles]
        np.testing.assert_allclose(d.qfrc_actuator, -jac[rows].T @ ctrl, rtol=1e-12, atol=1e-15)
        for name, act in full.muscles.items():
            np.testing.assert_array_equal(m.actuator_ctrlrange[act], [0.0, getattr(full.params, f"fmax_{name}")])
            assert m.actuator_ctrllimited[act]

    def test_drum_moment_arms_are_constant(self, full):
        """ドラム（スプール）に巻く索のモーメントアームは、巻いている範囲で半径に等しく一定。"""
        p = full.params
        cases = [("edc", "mcp", p.mcp.r_ext), ("central_slip", "pip", p.pip.r_ext),
                 ("medial_slip", "pip", p.pip.r_ext), ("terminal_tendon", "dip", p.dip.r_ext)]
        for deg in (-15.0, 0.0, 30.0, 75.0, 110.0, 400.0):
            d = _forward(full, dict.fromkeys(JOINTS, deg))
            jac = tendon_jacobian(full.model, d)
            for name, joint, radius in cases:
                arm = jac[full.strings[name].tendon_id, full.joint_dof[joint]]
                assert arm == pytest.approx(radius, rel=1e-9), (name, deg)  # 屈曲で伸びる = 伸展モーメント

    def test_flexor_chords_have_flexion_moment_arms_near_the_cited_values(self, full):
        """屈筋腱（弦区間）の伸展位でのモーメントアームは出典値（FDP 11/10/6, FDS 13/9 mm）に近い。"""
        d = _forward(full)
        jac = tendon_jacobian(full.model, d)
        fdp = [-jac[full.strings["fdp"].tendon_id, full.joint_dof[j]] / MM for j in JOINTS]
        fds = [-jac[full.strings["fds"].tendon_id, full.joint_dof[j]] / MM for j in JOINTS]
        np.testing.assert_allclose(fdp, [11.0, 10.0, 6.0], atol=0.1)
        np.testing.assert_allclose(fds, [13.0, 9.0, 0.0], atol=0.1)

    @pytest.mark.parametrize("joint", JOINTS)
    def test_tendon_lengths_are_continuous_over_two_full_turns(self, full, joint, rng):
        """関節を ±2 回転させても、どの腱長も跳ばない。

        1° 刻みで回し、長さの変化がモーメントアーム（ヤコビアン）の台形積分と一致することを見る。
        巻き付き経路が跳ぶ（sidesite 方式で起きる 1 回転ごとのスナップなど）と mm オーダの差が出る。
        """
        m = full.model
        d = mujoco.MjData(m)
        base = np.zeros(m.nq)
        for other in JOINTS:
            base[full.joint_qpos[other]] = rng.uniform(-0.5, 1.2)
        for node in full.nodes:
            base[full.node_qpos[node]] = rng.uniform(-3.0, 3.0) * MM
        step = math.radians(1.0)
        angles = np.arange(-720, 721) * step
        length = np.zeros((len(angles), m.ntendon))
        arm = np.zeros_like(length)
        dof = full.joint_dof[joint]
        for i, a in enumerate(angles):
            d.qpos[:] = base
            d.qpos[full.joint_qpos[joint]] = a
            mujoco.mj_forward(m, d)
            length[i] = d.ten_length
            arm[i] = tendon_jacobian(m, d)[:, dof]
        unexplained = np.abs(np.diff(length, axis=0) - 0.5 * (arm[1:] + arm[:-1]) * step)
        assert unexplained.max() < 1.0e-6  # 1 µm 未満（実測は 0.1 µm 程度の台形則誤差）
        assert np.isfinite(length).all() and (length > 0.0).all()


# ============================================================================ モデルの同一性
class TestModelHash:
    @pytest.mark.parametrize("preset", PRESET_NAMES)
    def test_same_scenario_gives_same_hash_and_xml(self, built_presets, preset):
        again = build_model(Scenario.from_preset(preset))
        assert again.model_hash == built_presets[preset].model_hash
        assert again.xml == built_presets[preset].xml
        assert len(again.model_hash) == 64 and int(again.model_hash, 16) >= 0

    def test_presets_have_distinct_hashes(self, built_presets):
        assert len({b.model_hash for b in built_presets.values()}) == len(built_presets)

    @pytest.mark.parametrize("seed", range(4))
    def test_tissue_order_and_duplicates_do_not_change_the_model(self, full, seed):
        ids = list(PRESETS["full"])
        shuffled = ids + ids[::2]
        random.Random(seed).shuffle(shuffled)
        built = build_model(Scenario(tissues=shuffled))
        assert built.model_hash == full.model_hash
        assert built.xml == full.xml
        assert list(built.strings) == list(full.strings)
        np.testing.assert_array_equal(built.model.tendon_lengthspring, full.model.tendon_lengthspring)

    def test_hash_ignores_everything_that_is_not_the_model(self, full):
        """名前・説明・初期姿勢・筋力は初期条件であってモデルではない。"""
        other = build_model(Scenario.from_preset(
            "full", description="別の説明", muscle_forces={"edc": 5.0}, initial_pose_deg={"pip": 40.0},
            initial_velocity_deg_s={"dip": 100.0}, tissue_settings={}))
        assert other.model_hash == full.model_hash

    def test_setting_of_an_unattached_tissue_does_not_change_the_model(self, built_presets):
        built = build_model(Scenario.from_preset("passive_joints", tissue_settings={"orl": {"slack_mm": 2.0}}))
        assert built.model_hash == built_presets["passive_joints"].model_hash

    @pytest.mark.parametrize(
        "change",
        [
            {"tissue_settings": {"terminal_tendon": {"slack_mm": 0.1}}},
            {"tissue_settings": {"orl": {"stiffness_scale": 1.01}}},
            {"options": {"timestep": 5.0e-5}},
            {"options": {"gravity": [0.0, 0.0, 0.0]}},
            {"options": {"integrator": "implicitfast"}},
            {"locked_joints_deg": {"pip": 0.0}},
            {"locked_joints_deg": {"pip": 1.0}},
            {"param_overrides": {"pip.r_ext": 0.0045}},
            {"param_overrides": {"node_mass": 0.6e-3}},
        ],
        ids=lambda c: f"{next(iter(c))}:{next(iter(next(iter(c.values()))))}",
    )
    def test_hash_changes_when_the_model_changes(self, full, change):
        assert build_model(Scenario.from_preset("full", **change)).model_hash != full.model_hash

    def test_requested_timestep_that_gives_the_same_effective_step_is_the_same_model(self, full):
        """auto は 0.2 ms の指定を 0.1 ms に細かくする。はじめから 0.1 ms を指定しても、できるモデルは同じ。"""
        other = build_model(Scenario.from_preset("full", options={"timestep": 1.0e-4}))
        assert other.timestep == full.timestep == 1.0e-4
        assert other.model_hash == full.model_hash

    def test_detaching_one_tissue_changes_the_hash(self, full):
        hashes = {full.model_hash}
        for tissue in PRESETS["full"]:
            hashes.add(build_model(Scenario(tissues=[t for t in PRESETS["full"] if t != tissue])).model_hash)
        assert len(hashes) == len(PRESETS["full"]) + 1

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ({"tissue_settings": {"terminal_tendon": {"slack_mm": 3.0}}},
             {"tissue_settings": {"terminal_tendon": {"slack_mm": 3.00001}}}),
            ({"locked_joints_deg": {"pip": 10.0}}, {"locked_joints_deg": {"pip": 10.00001}}),
        ],
        ids=["rest-length", "lock-angle"],
    )
    def test_different_compiled_models_have_different_hashes(self, a, b):
        built_a = build_model(Scenario.from_preset("full", **a))
        built_b = build_model(Scenario.from_preset("full", **b))
        differs = (
            not np.array_equal(built_a.model.tendon_lengthspring, built_b.model.tendon_lengthspring)
            or not np.array_equal(built_a.model.eq_data, built_b.model.eq_data)
        )
        assert differs  # 前提: コンパイル済みモデルは実際に違う
        assert built_a.model_hash != built_b.model_hash

    def test_hash_distinguishes_differences_below_xml_precision(self):
        """書き出した XML は有効数字 6 桁程度に丸められる。ハッシュはそれより細かい差も区別する。"""
        built_a = build_model(Scenario.from_preset("full", tissue_settings={"terminal_tendon": {"slack_mm": 3.0}}))
        built_b = build_model(Scenario.from_preset("full", tissue_settings={"terminal_tendon": {"slack_mm": 3.00001}}))
        assert built_a.xml == built_b.xml  # 前提: XML では見分けがつかない
        assert built_a.model_hash != built_b.model_hash

    def test_hash_is_reproducible_in_a_fresh_process(self, built_presets):
        """ハッシュは記録（再生時の照合）に使うので、プロセスが変わっても同じ値でなければならない。"""
        code = (
            "from fingersim.model.build import build_model\n"
            "from fingersim.model.scenario import Scenario\n"
            f"print(' '.join(build_model(Scenario.from_preset(p)).model_hash for p in {sorted(built_presets)!r}))\n"
        )
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONHASHSEED": "4242"}
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env, check=True)
        assert out.stdout.split() == [built_presets[p].model_hash for p in sorted(built_presets)]


# ============================================================================ 積分器
class TestIntegratorPolicy:
    @staticmethod
    def _spectrum(built: BuiltModel) -> np.ndarray:
        """積分器の選択に使った、最悪ケースの線形化系の固有値。"""
        return worst_case_spectrum(built.model, _forward(built), built.strings)[1]

    @pytest.mark.parametrize(
        ("preset", "expected"),
        [("bare", 2.0e-4), ("passive_joints", 2.0e-4), ("extensor_mechanism", 1.0e-4), ("full", 1.0e-4)],
    )
    def test_auto_policy_on_presets(self, built_presets, preset, expected):
        """auto は RK4 を使い、最悪ケースの固有値が安全率込みで安定領域に入るまで、指定の刻み（0.2 ms）を半分ずつ細かくする。"""
        built = built_presets[preset]
        assert built.integrator == "RK4"
        assert built.integrator_reason.strip()
        assert built.model.opt.integrator == int(mujoco.mjtIntegrator.mjINT_RK4)
        assert built.timestep == built.model.opt.timestep == expected
        assert built.scenario.options.timestep == 2.0e-4  # シナリオの指定値は変えない
        lam = self._spectrum(built)
        assert built.rate_max_worst == pytest.approx(float(np.max(np.abs(lam))) if lam.size else 0.0)
        assert rk4_stable(lam, built.timestep, AUTO_RK4_SAFETY)
        if expected < 2.0e-4:  # 細かくしたのは必要だったから（1 段粗いと基準を超える）
            assert not rk4_stable(lam, 2.0 * built.timestep, AUTO_RK4_SAFETY)
            assert "0.2 ms" in built.integrator_reason and "0.1 ms" in built.integrator_reason

    def test_safety_factor_leaves_real_margin(self):
        assert 1.1 <= AUTO_RK4_SAFETY <= 2.0

    def test_rk4_stability_function(self):
        """RK4 の安定領域: 実軸上は |z| < 2.785、虚軸上は |z| < 2√2。"""
        assert rk4_amplification(np.array([-2.78 + 0j])) < 1.0 < rk4_amplification(np.array([-2.79 + 0j]))
        assert rk4_amplification(np.array([2.82j])) < 1.0 < rk4_amplification(np.array([2.84j]))
        assert rk4_amplification(np.zeros(0, dtype=complex)) == 0.0
        lam = np.array([-1000.0 + 0j, -200.0 + 900.0j, -200.0 - 900.0j, 0j])
        assert rk4_stable(lam, 2.7e-3) and not rk4_stable(lam, 2.9e-3)
        assert rk4_stable(lam, 2.7e-3 / 1.2, 1.2) and not rk4_stable(lam, 2.7e-3, 1.2)

    def test_full_model_is_limited_by_the_damping_of_the_light_nodes(self, built_presets):
        """安定限界を決めるのは振動数ではなく、軽い結節点に付く索の減衰が作る実固有値（過減衰のモード）。

        無減衰の最高振動数 ω_max だけを見ると ω·dt = 3.1 で「0.2 ms では不安定」という結論は同じでも、0.1 ms での
        余裕を見誤る: 減衰を入れた最大固有値は |λ| ≈ 22000 /s で、RK4・0.1 ms の実軸上の限界 27850 /s に対して
        2 割強の余裕しか無い。
        """
        built = built_presets["full"]
        lam = self._spectrum(built)
        worst = lam[np.argmax(np.abs(lam))]
        assert abs(worst.imag) < 1e-6 * abs(worst) and worst.real < 0.0  # 実固有値（過減衰）
        assert built.rate_max_worst > 1.3 * built.omega_max_worst
        assert 2.0 < built.rate_max_worst * built.timestep < 2.785 / AUTO_RK4_SAFETY
        assert np.all(lam.real <= 0.0)  # K, C は半正定値: 実部が正の固有値は無い

    def test_worst_case_includes_a_node_resting_on_its_rail_end(self):
        """結節点がレール端に当たって止まる（係留索が張る）のは普通の状態なので、最悪ケースに含める。"""
        built = build_model(Scenario(tissues=["lateral_slip"]))  # 結節点 H, B と索 1 本
        p = built.params
        without_reins = math.sqrt(2.0 * p.k_lateral_slip / p.node_mass)
        assert built.omega_max_worst == pytest.approx(without_reins, rel=1e-6)  # 報告用の値は係留を数えない
        # 索と係留が同じ結節点に同時に張ると、より速いモードができる
        assert built.rate_max_worst > 1.05 * without_reins

    def test_joint_viscosity_alone_limits_the_step(self):
        """剛性が 0 でも、関節の粘性が速い減衰モード（λ = -c/I）を作る。RK4 は減衰も陽的に積分する。"""
        built = build_model(Scenario(tissues=["joint_viscosity"]))
        assert built.omega_max_worst == 0.0 and built.rate_max_worst > 3000.0
        dt_limit = 2.785 / built.rate_max_worst  # 実固有値に対する RK4 の限界
        coarse = build_model(Scenario(tissues=["joint_viscosity"], options={"timestep": 1.0e-3}))
        assert 1.0e-3 > dt_limit  # 前提: 指定の 1 ms は不安定
        assert (coarse.integrator, coarse.timestep) == ("RK4", 5.0e-4)
        forced = build_model(Scenario(tissues=["joint_viscosity"], options={"timestep": 1.0e-3, "integrator": "RK4"}))
        assert forced.timestep == 1.0e-3 and len(forced.warnings) == 1  # 明示した場合は指定を守り、警告する

    def test_bare_model_has_no_stiffness(self, built_presets):
        assert built_presets["bare"].omega_max_worst == 0.0
        assert built_presets["bare"].rate_max_worst == 0.0

    def test_auto_policy_refines_a_coarse_timestep(self, built_presets):
        """同じモデルでも刻み幅を粗く指定すると基準を超えるので、RK4 のまま刻みを半分にする。"""
        lam = self._spectrum(built_presets["passive_joints"])
        lo, hi = 1.0e-5, 1.0e-2  # 基準を満たす最大の刻みを二分法で探す
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if rk4_stable(lam, mid, AUTO_RK4_SAFETY) else (lo, mid)
        fine, coarse = 0.95 * lo, 1.05 * lo
        built_fine = build_model(Scenario.from_preset("passive_joints", options={"timestep": fine}))
        built_coarse = build_model(Scenario.from_preset("passive_joints", options={"timestep": coarse}))
        assert (built_fine.integrator, built_fine.timestep) == ("RK4", fine)
        assert (built_coarse.integrator, built_coarse.timestep) == ("RK4", 0.5 * coarse)
        assert built_coarse.model.opt.timestep == 0.5 * coarse
        assert "timestep=\"" in built_coarse.xml  # 書き出す XML にも実際の刻みが入る
        recompiled = mujoco.MjModel.from_xml_string(built_coarse.xml)
        assert recompiled.opt.timestep == pytest.approx(0.5 * coarse, rel=1e-5)  # XML の有効数字は 6 桁

    @pytest.mark.parametrize(("requested", "expected"), [(1.0e-3, 6.25e-5), (2.0e-3, 6.25e-5), (5.0e-3, 7.8125e-5)])
    def test_auto_policy_keeps_halving_a_very_coarse_timestep(self, requested, expected):
        """どれだけ粗い刻みを指定されても、RK4 が安定するまで半分にし続ける（回数では打ち切らない）。

        以前は 4 回（1/16）で打ち切り、足りなければ 1 次精度の discrete を指定の粗い刻みのまま使っていた。
        全組織モデルに 2 ms を指定するとそうなり、筋力や弾きを与えたときの運動が大きく狂った。
        """
        built = build_model(Scenario.from_preset("full", options={"timestep": requested}))
        assert (built.integrator, built.timestep) == ("RK4", expected)
        assert built.timestep <= requested / 16.0  # 以前の打ち切り（1/16）以下まで細かくしている
        lam = self._spectrum(built)
        assert rk4_stable(lam, built.timestep, AUTO_RK4_SAFETY) and not rk4_stable(lam, 2.0 * built.timestep, AUTO_RK4_SAFETY)
        assert built.warnings == []
        assert f"{requested * 1e3:g} ms" in built.integrator_reason and f"{expected * 1e3:g} ms" in built.integrator_reason

    def test_auto_policy_falls_back_to_discrete_only_when_no_legal_step_is_stable(self):
        """刻みを下限（1 µs）まで細かくしても RK4 が安定しないほど減衰の強い系だけ、陰的な discrete に切り替えて警告する。"""
        scenario = Scenario.from_preset("full", param_overrides={"cable_damping_ratio": 50.0})
        built = build_model(scenario)
        lam = self._spectrum(built)
        assert not rk4_stable(lam, 2.0 * AUTO_MIN_TIMESTEP, AUTO_RK4_SAFETY)  # 前提: 下限近くでも安定しない
        assert (built.integrator, built.timestep) == ("discrete", AUTO_DISCRETE_MAX_TIMESTEP)
        assert built.model.opt.integrator == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
        assert built.model.opt.timestep == AUTO_DISCRETE_MAX_TIMESTEP
        assert len(built.warnings) == 1 and "discrete" in built.warnings[0]
        assert "discrete" in built.integrator_reason
        # 指定がそれより細かければ、指定の刻みのまま使う
        fine = build_model(scenario.model_copy(update={"options": scenario.options.model_copy(update={"timestep": 2.0e-5})}))
        assert (fine.integrator, fine.timestep) == ("discrete", 2.0e-5)
        # 粗い指定は上限まで下げる（指定の粗い刻みのままでは使わない）
        coarse = build_model(scenario.model_copy(update={"options": scenario.options.model_copy(update={"timestep": 5.0e-3})}))
        assert (coarse.integrator, coarse.timestep) == ("discrete", AUTO_DISCRETE_MAX_TIMESTEP)

    @pytest.mark.parametrize("requested", [5.0e-3, 2.0e-3, 5.0e-4, 2.0e-4, 1.28e-4, 1.0e-4])
    def test_auto_policy_tries_the_floor_itself_before_giving_up_on_rk4(self, requested):
        """半分ずつでは下限（1 µs）の手前、最大でその 2 倍で止まる。下限そのものなら安定なときは、それを使う。

        以前は、同じモデルでも指定の刻みによって RK4 と discrete が入れ替わった（0.128 ms を指定すると RK4、
        0.2 ms を指定すると 1 次精度の discrete）。粗い刻みを指定したほうが精度が落ちる、という逆転になる。
        """
        overrides = {"cable_damping_ratio": 26.0}
        built = build_model(Scenario.from_preset("full", param_overrides=overrides, options={"timestep": requested}))
        lam = self._spectrum(built)
        assert rk4_stable(lam, AUTO_MIN_TIMESTEP, AUTO_RK4_SAFETY)  # 前提: 下限の刻みなら安定
        assert not rk4_stable(lam, 1.5 * AUTO_MIN_TIMESTEP, AUTO_RK4_SAFETY)  # 前提: その少し上では安定しない
        assert built.integrator == "RK4" and built.warnings == []
        assert AUTO_MIN_TIMESTEP <= built.timestep < 1.5 * AUTO_MIN_TIMESTEP
        assert rk4_stable(lam, built.timestep, AUTO_RK4_SAFETY)
        assert built.model.opt.timestep == built.timestep
        assert f"{built.timestep * 1e3:g} ms" in built.integrator_reason

    def test_explicit_integrator_keeps_the_requested_timestep(self):
        for integrator in ("RK4", "discrete", "implicitfast", "Euler"):
            built = build_model(Scenario.from_preset("full", options={"integrator": integrator}))
            assert (built.integrator, built.timestep) == (integrator, 2.0e-4)

    def test_worst_case_frequency_of_a_single_cable(self):
        """DIP 掌側板 1 本だけなら K = k·r²（DIP 成分のみ）。ω² = k·r²·(M⁻¹)₃₃ と手で解ける。"""
        built = build_model(Scenario(tissues=["volar_plate_dip"]))
        d = _forward(built)
        mass = np.zeros((3, 3))
        mujoco.mj_fullM(built.model, d, mass)
        k, r = built.params.k_volar_plate, built.params.dip.r_vol
        expected = math.sqrt(k * r * r * np.linalg.inv(mass)[2, 2])
        assert built.omega_max_worst == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize(
        ("preset", "integrator"),
        [("full", "RK4"), ("full", "Euler"), ("full", "implicitfast"), ("extensor_mechanism", "RK4")],
    )
    def test_explicit_choice_beyond_the_stability_limit_warns(self, preset, integrator):
        built = build_model(Scenario.from_preset(preset, options={"integrator": integrator}))
        assert built.integrator == integrator  # 指定は尊重する
        if integrator == "RK4":
            assert not rk4_stable(self._spectrum(built), built.timestep)
        else:  # Euler / implicitfast は関節の粘性を陰的に扱うので、それを除いた系で判定する
            lam = worst_case_spectrum(built.model, _forward(built), built.strings, joint_damping=False)[1]
            assert not one_step_reliable(lam, built.timestep)
        assert len(built.warnings) == 1
        assert integrator in built.warnings[0]

    @pytest.mark.parametrize(
        ("preset", "integrator"),
        [("full", "discrete"), ("bare", "Euler"), ("bare", "RK4"), ("passive_joints", "RK4"),
         ("passive_joints", "implicitfast"), ("passive_joints", "Euler")],
    )
    def test_explicit_choice_within_the_limit_does_not_warn(self, preset, integrator):
        built = build_model(Scenario.from_preset(preset, options={"integrator": integrator}))
        assert built.integrator == integrator
        assert built.warnings == []

    def test_one_step_integrators_are_judged_with_their_own_condition(self):
        """Euler / implicitfast は索の剛性を陽的に扱う。信用できるのは |λ|·dt <= 1.2 まで（実測に基づく）で、
        振動するモードには半陰的オイラーの安定条件 (ωh)² + 4ζ(ωh) < 4 も課す。"""
        assert 1.0 <= ONE_STEP_LIMIT < 2.0
        assert one_step_reliable(np.array([-1000.0 + 0j]), 0.99 * ONE_STEP_LIMIT / 1000.0)
        assert not one_step_reliable(np.array([-1000.0 + 0j]), 1.01 * ONE_STEP_LIMIT / 1000.0)
        assert one_step_reliable(np.zeros(0, dtype=complex), 1.0)
        w, zeta = 1000.0, 0.9  # 減衰の強い振動モード: |λ|·dt が 1.2 より手前で不安定になる
        lam = np.array([w * (-zeta + 1j * math.sqrt(1 - zeta * zeta)), w * (-zeta - 1j * math.sqrt(1 - zeta * zeta))])
        limit = 2.0 * (math.sqrt(zeta * zeta + 1.0) - zeta) / w
        assert limit * w < ONE_STEP_LIMIT
        assert one_step_reliable(lam, 0.99 * limit) and not one_step_reliable(lam, 1.01 * limit)

    def test_one_step_warning_says_which_condition_failed(self):
        """Euler / implicitfast の警告は、破れた条件を言い分ける: 固有値が大きすぎる（剛性）のか、減衰の強い振動モード
        （減衰）なのか。利用者が見る数字（|λ|×dt、減衰比）の意味が、文面と食い違ってはならない。"""
        assert 1.1 < ONE_STEP_LIMIT < 1.3
        model = {"tissues": ["central_slip"], "param_overrides": {"cable_damping_ratio": 0.9}}  # 減衰比 0.9 の振動モードを持つ
        rate = build_model(Scenario(**model, options={"integrator": "Euler"})).rate_max_worst
        (damped,) = build_model(Scenario(**model, options={"integrator": "Euler", "timestep": 1.1 / rate})).warnings
        assert "減衰を陽的に" in damped and "剛性を陽的に" not in damped
        assert "|λ|×dt = 1.10" in damped and "減衰比 0.90" in damped
        (stiff,) = build_model(Scenario(**model, options={"integrator": "Euler", "timestep": 1.3 / rate})).warnings
        assert "剛性を陽的に" in stiff and "減衰を陽的に" not in stiff
        assert "|λ|×dt = 1.30" in stiff and "減衰比" not in stiff

    def test_one_step_integrators_handle_joint_viscosity_implicitly(self):
        """関節の粘性だけが速いモードを作る組み合わせでは、Euler / implicitfast は警告しない（陰的に積分するため。
        刻み 0.4 ms での実測誤差は 0.04° 以下）。同じ刻みで RK4 を指定すると警告する。"""
        scenario = {"timestep": 4.0e-4}
        for integrator in ("Euler", "implicitfast"):
            built = build_model(Scenario(tissues=["joint_viscosity", "joint_elasticity"], options={**scenario, "integrator": integrator}))
            assert built.rate_max_worst * built.timestep > ONE_STEP_LIMIT  # 粘性を含めた固有値は大きいが
            assert built.warnings == []
        forced = build_model(Scenario(tissues=["joint_viscosity", "joint_elasticity"], options={"timestep": 1.0e-3, "integrator": "RK4"}))
        assert len(forced.warnings) == 1

    @pytest.mark.parametrize(
        ("integrator", "dt", "warned"),
        [("RK4", 1.0e-4, False), ("Euler", 1.0e-4, True), ("implicitfast", 1.0e-4, True), ("Euler", 6.0e-5, True),
         ("implicitfast", 6.0e-5, True), ("Euler", 5.0e-5, False), ("implicitfast", 5.0e-5, False)],
    )
    def test_full_model_warning_thresholds(self, integrator, dt, warned):
        """全組織モデルでの実測: Euler / implicitfast は 0.05 ms で RK4 の参照解と一致し、0.06 ms で張力がずれ始める。"""
        built = build_model(Scenario.from_preset("full", options={"integrator": integrator, "timestep": dt}))
        assert bool(built.warnings) is warned

    def test_rk4_radius_is_inside_the_stability_region(self):
        """表示用の目安 RK4_RADIUS: 左半平面の |z| <= RK4_RADIUS は全て RK4 の安定領域の内側。"""
        angles = np.linspace(math.pi / 2, 3 * math.pi / 2, 721)
        assert rk4_amplification(RK4_RADIUS * np.exp(1j * angles)) <= 1.0
        assert rk4_amplification(2.7 * np.exp(1j * angles)) > 1.0  # 少し外は不安定な向きがある

    def test_warning_disappears_with_a_fine_enough_timestep(self):
        coarse = build_model(Scenario.from_preset("full", options={"integrator": "RK4"}))
        dt = 0.5 * 2.785 / coarse.rate_max_worst
        fine = build_model(Scenario.from_preset("full", options={"integrator": "RK4", "timestep": dt}))
        assert coarse.warnings and fine.warnings == []

    @pytest.mark.parametrize("integrator", ["RK4", "discrete", "implicitfast", "Euler"])
    def test_explicit_choice_is_written_to_model_and_xml(self, integrator):
        built = build_model(Scenario.from_preset("passive_joints", options={"integrator": integrator}))
        recompiled = mujoco.MjModel.from_xml_string(built.xml)
        assert recompiled.opt.integrator == built.model.opt.integrator
        code = getattr(mujoco.mjtIntegrator, {"RK4": "mjINT_RK4", "discrete": "mjINT_DISCRETE",
                                              "implicitfast": "mjINT_IMPLICITFAST", "Euler": "mjINT_EULER"}[integrator])
        assert built.model.opt.integrator == int(code)


# ============================================================================ XML の書き出し
XML_SCENARIOS = {
    "bare": Scenario.from_preset("bare"),
    "passive_joints": Scenario.from_preset("passive_joints"),
    "extensor_mechanism": Scenario.from_preset("extensor_mechanism"),
    "full": Scenario.from_preset("full"),
    "full_tuned_locked": Scenario.from_preset(
        "full",
        tissue_settings={"terminal_tendon": {"slack_mm": 3.0}, "central_slip": {"stiffness_scale": 0.5}},
        locked_joints_deg={"mcp": 15.0},
        options={"timestep": 1.0e-4, "gravity": [0.0, 0.0, 0.0]},
    ),
}


class TestXmlExport:
    @pytest.mark.parametrize("key", sorted(XML_SCENARIOS))
    def test_xml_recompiles_to_the_same_structure(self, key):
        built = build_model(XML_SCENARIOS[key])
        m, r = built.model, mujoco.MjModel.from_xml_string(built.xml)
        for attr in ("nq", "nv", "nbody", "njnt", "ngeom", "nsite", "ntendon", "nwrap", "nu", "neq"):
            assert getattr(r, attr) == getattr(m, attr), attr
        for obj, count in ((mujoco.mjtObj.mjOBJ_JOINT, m.njnt), (mujoco.mjtObj.mjOBJ_TENDON, m.ntendon),
                           (mujoco.mjtObj.mjOBJ_ACTUATOR, m.nu), (mujoco.mjtObj.mjOBJ_EQUALITY, m.neq),
                           (mujoco.mjtObj.mjOBJ_SITE, m.nsite), (mujoco.mjtObj.mjOBJ_BODY, m.nbody)):
            assert _names(r, obj, count) == _names(m, obj, count)
        assert r.opt.integrator == m.opt.integrator
        assert r.opt.timestep == m.opt.timestep
        assert r.opt.disableflags == m.opt.disableflags and r.opt.enableflags == m.opt.enableflags
        np.testing.assert_allclose(r.opt.gravity, m.opt.gravity)
        np.testing.assert_array_equal(r.eq_active0, m.eq_active0)
        assert not np.any(r.jnt_limited)

    @pytest.mark.parametrize("key", sorted(XML_SCENARIOS))
    def test_xml_reproduces_physical_parameters(self, key):
        """XML は有効数字 6 桁程度で書かれる。その精度で質量・剛性・自然長が一致する。"""
        built = build_model(XML_SCENARIOS[key])
        m, r = built.model, mujoco.MjModel.from_xml_string(built.xml)
        for attr in ("body_mass", "body_inertia", "jnt_stiffness", "dof_damping", "qpos_spring", "tendon_stiffness",
                     "tendon_damping", "actuator_gainprm", "actuator_ctrlrange", "eq_solref", "eq_solimp"):
            np.testing.assert_allclose(getattr(r, attr), getattr(m, attr), rtol=2e-5, atol=1e-9, err_msg=attr)
        # 関節の等式拘束が使うのは多項式係数（先頭 5 要素）だけ。残りは他種の拘束用の欄で意味を持たない
        np.testing.assert_allclose(r.eq_data[:, :5], m.eq_data[:, :5], rtol=2e-5, atol=1e-9)
        np.testing.assert_allclose(r.tendon_lengthspring, m.tendon_lengthspring, rtol=0.0, atol=1.0e-7)  # 0.1 µm

    @pytest.mark.parametrize("key", sorted(XML_SCENARIOS))
    def test_xml_reproduces_tendon_lengths_at_random_poses(self, key, rng):
        """読み直したモデルが、何回転もした乱数姿勢で同じ腱長を返す（巻き数の基準が保存されている）。"""
        built = build_model(XML_SCENARIOS[key])
        m, r = built.model, mujoco.MjModel.from_xml_string(built.xml)
        d, dr = mujoco.MjData(m), mujoco.MjData(r)
        for _ in range(25):
            q = np.zeros(m.nq)
            for joint in JOINTS:
                q[built.joint_qpos[joint]] = rng.uniform(-3.0 * math.pi, 3.0 * math.pi)
            for node in built.nodes:
                q[built.node_qpos[node]] = rng.uniform(-4.0, 4.0) * MM
            d.qpos[:], dr.qpos[:] = q, q
            mujoco.mj_forward(m, d)
            mujoco.mj_forward(r, dr)
            np.testing.assert_allclose(dr.ten_length, d.ten_length, rtol=0.0, atol=1.0e-7)
            np.testing.assert_allclose(dr.xpos, d.xpos, rtol=0.0, atol=1.0e-7)

    def test_xml_is_a_standalone_mjcf_document(self, full):
        assert full.xml.lstrip().startswith("<mujoco")
        assert "fingersim_index_default" in full.xml
        assert "<include" not in full.xml and "file=" not in full.xml  # 外部ファイルに依存しない


# ============================================================================ 組立の失敗
class TestBuildErrors:
    def test_model_build_error_is_a_value_error(self):
        assert issubclass(ModelBuildError, ValueError)

    def test_absurd_negative_slack(self):
        """外側索への線維は基準長 10 mm。10 mm 縮めると自然長が 0 になり、索として成り立たない。"""
        scenario = Scenario(tissues=["lateral_slip"], tissue_settings={"lateral_slip": {"slack_mm": -10.0}})
        with pytest.raises(ModelBuildError, match="lateral_slip"):
            build_model(scenario)

    def test_slack_just_short_of_absurd_still_builds(self):
        built = build_model(Scenario(tissues=["lateral_slip"], tissue_settings={"lateral_slip": {"slack_mm": -9.0}}))
        assert built.strings["lateral_slip"].rest_length == pytest.approx(1.0 * MM)

    def test_large_positive_slack_builds(self):
        built = build_model(Scenario.from_preset("full", tissue_settings={"terminal_tendon": {"slack_mm": 30.0}}))
        assert built.strings["terminal_tendon"].rest_length > 30.0 * MM

    def test_unknown_parameter_preset(self):
        with pytest.raises(ModelBuildError, match="no_such_hand"):
            build_model(Scenario(preset="no_such_hand"))

    def test_unknown_parameter_override(self):
        with pytest.raises(ModelBuildError, match="no_such_parameter"):
            build_model(Scenario(param_overrides={"no_such_parameter": 1.0}))

    @pytest.mark.parametrize(
        "overrides",
        [{"pp.mass": 0.0}, {"pp.length": 0.0}, {"pip.r_ext": 0.0}, {"pip.r_ext": -0.005},
         {"node_mass": 0.0}, {"fmax_edc": -1.0}],
        ids=lambda o: f"{next(iter(o))}={next(iter(o.values()))}",
    )
    def test_unbuildable_geometry_is_reported_as_build_error(self, overrides):
        with pytest.raises(ModelBuildError):
            build_model(Scenario.from_preset("full", param_overrides=overrides))

    def test_failed_build_does_not_poison_later_builds(self, full):
        with pytest.raises(ModelBuildError):
            build_model(Scenario(preset="no_such_hand"))
        assert build_model(Scenario.from_preset("full")).model_hash == full.model_hash

    def test_via_point_inside_a_node_rail_is_refused(self):
        """結節点のレールの範囲の中に隣の経由点があると、結節点が普通に動くだけで通り抜け、索の向きが反転する。

        寸法の上書きで作れてしまう配置で、以前は組み上がり、適用範囲の見張り（node_overrun）からも漏れていた。
        """
        tissues = ["joint_viscosity", "intrinsic", "lateral_band"]
        built = build_model(Scenario(tissues=tissues))
        rail = built.nodes["T"]
        assert rail.lo < 10.0 * MM < rail.hi  # 前提: 10 mm は T のレールの中
        with pytest.raises(ModelBuildError, match="node T would run into via lb_c2 inside its rail"):
            build_model(Scenario(tissues=tissues, param_overrides={"lateral_band_pip.dist": [10.0 * MM, rail.z]}))
        # レールの線から離れた経由点（1 mm より上）は、通り抜けないので組み上がる
        build_model(Scenario(tissues=tissues, param_overrides={"lateral_band_pip.dist": [10.0 * MM, rail.z + 2.5 * MM]}))

