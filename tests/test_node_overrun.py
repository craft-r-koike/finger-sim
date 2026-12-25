"""結節点が端止めを越えてドラムに入ったときの報告（経路の跳びを、本物の跳びで端から端まで確かめる）。

結節点はレール端の索（端止め）で止めているだけなので、端止めが負荷に負けて伸びきると、結節点がドラムの円筒の
内側に入る。MuJoCo は経由点が円筒の内側にあると巻き付けをやめるので、そこで腱長が数 mm 跳ぶ。索・端止め・筋の
減衰をすべて 0 にして強い屈筋力をかけると簡単に起こる。既定の減衰でも、関節の粘性を付けていない指の屈筋を
時刻 0 から上限の力で引くと起こる組み合わせがある（このファイルの最後のテスト）。これはモデルの適用範囲の外で、
エンジンは、結節点が適用範囲を出た瞬間に node_overrun を、腱長が跳んだら path_jump を、原因（どの結節点が
どのドラムに入ったか、どの経由点を通り抜けたか）を付けて報告する。

ここで起きる跳びは作り物ではない（モデルを書き換えていない）ので、「エンジンが本物の跳びを報告する」ことの
端から端までの確認になる。
"""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

import fingersim.sim.engine as engine_module
from fingersim.model import PRESETS, Scenario, build_model
from fingersim.model.builder import StringInfo
from fingersim.model.kinematics import node_travel_limits
from fingersim.sim.engine import Engine

TISSUES = ["lateral_slip", "intrinsic", "medial_slip", "terminal_tendon", "fdp", "fds"]
FORCES = {"intrinsic": 11.37, "fdp": 23.92, "fds": 11.44}
UNDAMPED = {"cable_damping_ratio": 0.0, "rein_damping_ratio": 0.0, "muscle_damping": 0.0}
STEPS = 400  # 0.04 s。最初の跳びは 0.024 s で起きる


# 積分器と刻みを指定して、自動（auto）の刻みの細分を止める。1 ステップごとの腱長の跳びを、テストの側から直接調べるため
FIXED_STEP = {"integrator": "RK4", "timestep": 1.0e-4}


def _scenario(*, options: dict | None = None, **overrides) -> Scenario:
    return Scenario(name="overrun", tissues=TISSUES, muscle_forces=FORCES, param_overrides=overrides,
                    options=options or {})


def _margin_to_the_dip_drum(engine: Engine) -> float:
    """結節点 T がレールの遠位端を越えてから、DIP 背側ドラムの円筒に入るまでの距離 [m]（幾何からの手計算）。"""
    p, t = engine.built.params, engine.built.nodes["T"]
    return p.mp.length - math.sqrt(p.dip.r_ext**2 - t.z**2) - t.hi


def _jumps(engine: Engine) -> list[dict]:
    return [ev for ev in engine.drain_events() if ev["type"] == "path_jump"]


def test_node_dragged_into_a_drum_is_reported_as_a_path_jump_with_its_cause():
    engine = Engine(_scenario(options=FIXED_STEP, **UNDAMPED))
    margin = _margin_to_the_dip_drum(engine)
    assert 6.0e-3 < margin < 7.0e-3  # 前提: 既定の寸法で約 6.45 mm
    tid = engine.built.strings["terminal_tendon"].tendon_id
    node_q = engine.built.node_qpos["T"]
    t = engine.built.nodes["T"]
    lengths, overruns, jumps = [], [], []
    for _ in range(STEPS):
        engine.step(1)
        lengths.append(float(engine.data.ten_length[tid]))
        overruns.append(t.x0 + float(engine.data.qpos[node_q]) - t.hi)
        jumps += [dict(ev, at=len(lengths) - 1) for ev in _jumps(engine)]
    assert engine.halted is None  # 跳びは報告するだけで、計算は止めない
    assert max(overruns) > margin  # 前提: 結節点が本当にドラムの円筒まで届いた
    assert len(jumps) >= 2
    assert engine.snapshot(paths=False)["diag"]["path_jumps"] == len(jumps)
    json.dumps(jumps, allow_nan=False)
    for ev in jumps:
        assert ev["tendon"] == "terminal_tendon"
        assert (ev["node"], ev["drum"]) == ("T", "dip_ext")
        assert ev["overrun_mm"] > margin * 1e3  # 跳びの前後どちらかで、円筒の内側にいた
        assert 3.0 < abs(ev["size_mm"]) < 15.0  # 巻き付けをやめた／始めたぶんの長さ（数 mm）
        # 報告された大きさは、そのステップで実際に起きた腱長の変化（mm 単位）と同じ向きで同じ桁
        change_mm = (lengths[ev["at"]] - lengths[ev["at"] - 1]) * 1e3
        assert change_mm * ev["size_mm"] > 0.0
        assert abs(change_mm - ev["size_mm"]) < 0.5 * abs(ev["size_mm"])
        assert ev["length_mm"] == lengths[ev["at"]] * 1e3


def test_the_jump_is_real_and_not_an_artifact_of_the_detector():
    """報告された跳びの位置で、素の MuJoCo で腱長を測り直す（エンジンの検出器を通さない確認）。"""
    engine = Engine(_scenario(options=FIXED_STEP, **UNDAMPED))
    m = engine.model
    tid = engine.built.strings["terminal_tendon"].tendon_id
    node_q = engine.built.node_qpos["T"]
    before = engine.data.qpos.copy()
    for _ in range(STEPS):
        before[:] = engine.data.qpos
        engine.step(1)
        if _jumps(engine):
            break
    else:
        raise AssertionError("no path_jump was reported")
    after = engine.data.qpos.copy()
    probe = mujoco.MjData(m)

    def length(q: np.ndarray) -> float:
        probe.qpos[:] = q
        mujoco.mj_kinematics(m, probe)
        mujoco.mj_comPos(m, probe)
        mujoco.mj_tendon(m, probe)
        return float(probe.ten_length[tid])

    # 2 つの姿勢を結ぶ直線上で二分法: 腱長の差が縮まらない点（不連続点）に追い込む
    lo, hi = 0.0, 1.0
    gap = abs(length(after) - length(before))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        q_mid = before + mid * (after - before)
        if abs(length(q_mid) - length(before + lo * (after - before))) > 0.5 * gap:
            hi = mid
        else:
            lo = mid
    left, right = before + lo * (after - before), before + hi * (after - before)
    assert hi - lo < 1.0e-9  # 姿勢はほぼ同じ
    assert abs(length(right) - length(left)) > 3.0e-3  # なのに腱長が 3 mm 以上違う: 本物の不連続
    # その点は、結節点 T がドラムの円筒の表面を横切る位置
    t = engine.built.nodes["T"]
    crossing = t.x0 + float(left[node_q]) - t.hi
    assert abs(crossing - _margin_to_the_dip_drum(engine)) < 1.0e-5


def test_blind_confirmation_stage_would_miss_it(monkeypatch):
    """確認役（path_discontinuity）が何も見つけなければ、同じ運動でも報告は出ない（配線が生きていることの裏返し）。"""
    monkeypatch.setattr(engine_module, "path_discontinuity",
                        lambda model, scratch, q0, q1, tendon_ids, n=64: np.zeros(len(list(tendon_ids))))
    engine = Engine(_scenario(options=FIXED_STEP, **UNDAMPED))
    engine.step(STEPS)
    assert _jumps(engine) == []
    assert engine.snapshot(paths=False)["diag"]["path_jumps"] == 0


def test_same_load_with_the_default_damping_stays_clear_of_the_drum():
    engine = Engine(_scenario())
    margin = _margin_to_the_dip_drum(engine)
    node_q = engine.built.node_qpos["T"]
    t = engine.built.nodes["T"]
    worst = -math.inf
    for _ in range(200):  # 0.5 s（端止めに当たるのは最初の 0.1 s）
        engine.step(25)
        worst = max(worst, t.x0 + float(engine.data.qpos[node_q]) - t.hi)
    assert engine.halted is None
    assert _jumps(engine) == []
    assert 0.0 < worst < 0.5 * margin  # 端止めには当たるが、ドラムまでの余裕の半分にも届かない（実測 1.6 mm / 6.45 mm）


# ---------------------------------------------------------------- 適用範囲の外に出たことの報告（node_overrun）


def _overruns(events: list[dict]) -> list[dict]:
    return [ev for ev in events if ev["type"] == "node_overrun"]


def test_travel_limits_follow_from_the_geometry():
    """全組織のモデルで、端止めを越えた先にある「モデルが成り立たなくなる場所」は 2 つ（幾何からの手計算と比べる）。"""
    built = build_model(Scenario(tissues=list(PRESETS["full"])))
    p, nodes = built.params, built.nodes
    limits = node_travel_limits(built.model, built.nodes, built.strings, built.drums)
    assert set(limits) == {"B", "T"}  # H の先には何も無い（PIP 背側ドラムはレールに接するだけ、端止めの固定点は数えない）
    # T の遠位側: 終止腱が巻く DIP 背側ドラム。レール（高さ z）が半径 r の円筒に入る位置は 中節骨長 − √(r² − z²)
    position, kind, target = limits["T"]["hi"]
    assert (kind, target) == ("drum", "dip_ext") and set(limits["T"]) == {"hi"}
    assert position == pytest.approx(p.mp.length - math.sqrt(p.dip.r_ext**2 - nodes["T"].z**2), abs=1e-9)
    assert position - nodes["T"].hi == pytest.approx(6.451e-3, abs=1e-6)
    # B の遠位側: 側索が PIP を越える弦の近位端（PIP 中心の 7 mm 近位、レールと同じ高さ）
    position, kind, target = limits["B"]["hi"]
    assert (kind, target) == ("via", "lb_c1") and set(limits["B"]) == {"hi"}
    assert position == pytest.approx(p.pp.length - 7.0e-3, abs=1e-9)
    assert position - nodes["B"].hi == pytest.approx(2.1e-3, abs=1e-9)


def test_limits_exist_only_for_the_attached_tissues():
    def limits(tissues):
        built = build_model(Scenario(tissues=tissues))
        return node_travel_limits(built.model, built.nodes, built.strings, built.drums)

    assert limits([]) == {}
    assert limits(["edc", "central_slip", "lateral_slip"]) == {}
    assert set(limits(["terminal_tendon"])) == {"T"}
    assert set(limits(["lateral_band"])) == {"B"}


def test_leaving_the_valid_range_is_reported_when_it_happens_and_once_per_excursion():
    engine = Engine(_scenario(options=FIXED_STEP, **UNDAMPED))
    limit = engine.built.nodes["T"].hi + _margin_to_the_dip_drum(engine)
    node_q, x0 = engine.built.node_qpos["T"], engine.built.nodes["T"].x0
    outside_before, entries, reported = False, [], []
    for step in range(STEPS):
        engine.step(1)
        outside = x0 + float(engine.data.qpos[node_q]) > limit
        if outside and not outside_before:
            entries.append(step)
        outside_before = outside
        reported += [dict(ev, at=step) for ev in _overruns(engine.drain_events())]
    assert len(entries) >= 2  # 前提: 何度か出入りしている
    # 出たステップで必ず 1 回。0.5 mm 内側へ戻らないうちの出入りは、同じ逸脱として数える
    assert reported and reported[0]["at"] == entries[0]
    assert {ev["at"] for ev in reported} <= set(entries) and len(reported) <= len(entries)
    for ev in reported:
        assert (ev["node"], ev["end"], ev["drum"]) == ("T", "hi", "dip_ext") and "via" not in ev
        assert ev["overrun_mm"] > _margin_to_the_dip_drum(engine) * 1e3
    json.dumps(reported, allow_nan=False)
    assert engine.halted is None


def test_passing_a_via_point_is_reported_even_when_the_length_does_not_jump():
    """結節点 B が側索の経由点を通り抜ける。腱長は連続（折れるだけ）なので、遅い通過は path_jump にはならない。"""
    engine = Engine(Scenario(tissues=["lateral_band"]))
    built = engine.built
    node = built.nodes["B"]
    engine.step(5)
    engine.drain_events()
    engine.data.qpos[built.node_qpos["B"]] = node.hi - node.x0  # レールの遠位端に置き、遠位へ 20 m/s で打ち出す
    engine.data.qvel[built.node_dof["B"]] = 20.0
    engine.step(12)
    events = engine.drain_events()
    (overrun,) = _overruns(events)
    assert (overrun["node"], overrun["end"], overrun["via"]) == ("B", "hi", "lb_c1") and "drum" not in overrun
    assert 2.1 < overrun["overrun_mm"] < 3.0  # 経由点は端の 2.1 mm 先
    assert not [ev for ev in events if ev["type"] == "path_jump"]


def test_slower_launch_that_stays_short_of_the_via_point_is_not_reported():
    engine = Engine(Scenario(tissues=["lateral_band"]))
    built = engine.built
    node = built.nodes["B"]
    engine.step(5)
    engine.drain_events()
    engine.data.qpos[built.node_qpos["B"]] = node.hi - node.x0
    engine.data.qvel[built.node_dof["B"]] = 10.0  # 端止めが 1.2 mm 伸びて止まる
    engine.step(12)
    events = engine.drain_events()
    assert not _overruns(events)
    assert [ev["string"] for ev in events if ev["type"] == "node_stop"] == ["rein_B_hi"]


def test_rebuild_does_not_repeat_the_report_and_reset_rearms_it():
    """範囲の外に出たままモデルを組み立て直しても、同じ逸脱を知らせ直さない。リセットすれば最初から数え直す。

    2 ステップ以上続く逸脱を探すために、同じエンジンを 2 つ並べて進める（決定的なので状態は一致する）。
    先行する方で「次のステップも外にいる」と分かったら、もう一方をその手前で組み立て直す。
    """
    lead, twin = Engine(_scenario(options=FIXED_STEP, **UNDAMPED)), Engine(_scenario(options=FIXED_STEP, **UNDAMPED))
    limit = lead.built.nodes["T"].hi + _margin_to_the_dip_drum(lead)

    def outside(engine: Engine) -> bool:
        return engine.built.nodes["T"].x0 + float(engine.data.qpos[engine.built.node_qpos["T"]]) > limit

    lead.step(1)  # lead は常に 1 ステップ先を行く
    for _ in range(STEPS):
        lead.step(1)
        twin.step(1)
        if outside(twin) and outside(lead):  # twin は外に出ていて、次のステップでも外にいる
            break
    else:
        raise AssertionError("no excursion lasting two steps was found")
    assert twin.step_count == lead.step_count - 1
    assert _overruns(twin.drain_events())  # この逸脱は、ここまでに知らせてある
    twin.apply({"type": "attach", "tissue": "volar_plate_dip"})  # 外に出たままの状態で組み立て直す
    twin.step(1)
    assert outside(twin)  # 前提: 組み立て直した後も外にいる
    assert not _overruns(twin.drain_events())

    lead.apply({"type": "reset"})
    lead.drain_events()
    lead.step(STEPS)
    assert _overruns(lead.drain_events())  # リセット後は、また最初の逸脱から知らせる


def test_auto_integrator_reports_the_same_failure_while_subdividing_the_step():
    """既定の自動（auto）では、関節が速く回る間は 1 ステップを細分して積分する。逸脱と跳びはその途中でも報告される。"""
    engine = Engine(_scenario(**UNDAMPED))
    assert engine.built.integrator == "RK4" and engine.scenario.options.integrator == "auto"
    subdivided = 0
    for _ in range(STEPS):
        engine.step(1)
        subdivided += engine.substeps > 1
    assert subdivided > STEPS // 2  # 前提: ほとんどのステップを細分している
    events = engine.drain_events()
    overruns, jumps = _overruns(events), [ev for ev in events if ev["type"] == "path_jump"]
    assert overruns and jumps
    margin_mm = _margin_to_the_dip_drum(engine) * 1e3
    for ev in overruns:
        assert (ev["node"], ev["end"], ev["drum"]) == ("T", "hi", "dip_ext") and ev["overrun_mm"] > margin_mm
    for ev in jumps:
        assert (ev["tendon"], ev["node"], ev["drum"]) == ("terminal_tendon", "T", "dip_ext")
        assert 3.0 < abs(ev["size_mm"]) < 20.0
    assert engine.halted is None
    assert engine.time == pytest.approx(STEPS * engine.timestep, rel=1e-9)  # 細分しても、1 ステップの時間は変わらない


def _worst_overrun_mm(engine: Engine, seconds: float) -> dict[str, float]:
    """seconds 進める間に、各結節点がレールの端を越えた最大の距離 [mm]（qpos から直接。負 = 越えていない）。"""
    worst = dict.fromkeys(engine.built.nodes, -math.inf)
    for _ in range(round(seconds / engine.timestep)):
        engine.step(1)
        for name, node in engine.built.nodes.items():
            x = node.x0 + float(engine.data.qpos[engine.built.node_qpos[name]])
            worst[name] = max(worst[name], (x - node.hi) * 1e3, (node.lo - x) * 1e3)
    return worst


def test_these_full_force_cases_stay_inside_the_valid_range_with_the_default_damping():
    """既定の減衰で、筋力を上限にして端止めに当てる。この 2 組では、端止めは伸びるが適用範囲は出ない。

    「既定の減衰なら出ない」という一般的な保証ではない（次のテスト）。ここで見ているのは、端止めに当たっただけでは
    報告しないことと、余裕の大きさ。
    """
    cases = [
        # T を遠位へ引く（4.7 mm / 余裕 6.45 mm）
        (TISSUES, {"intrinsic": 20.0, "fdp": 30.0, "fds": 30.0}, "T", 6.451),
        # B を遠位へ引く（1.4 mm / 余裕 2.1 mm）
        (["lateral_band", "terminal_tendon", "fdp"], {"fdp": 30.0}, "B", 2.1),
    ]
    for tissues, forces, node, margin in cases:
        engine = Engine(Scenario(tissues=tissues, muscle_forces=forces))
        worst = _worst_overrun_mm(engine, 0.5)
        events = engine.drain_events()
        assert [ev for ev in events if ev["type"] == "node_stop"]  # 前提: 端止めには当たっている
        assert 0.5 * margin < worst[node] < 0.8 * margin  # 余裕の 6〜8 割まで伸びる
        assert not _overruns(events) and not [ev for ev in events if ev["type"] == "path_jump"]
        assert engine.halted is None


def test_full_flexor_force_on_a_finger_without_viscosity_can_leave_the_valid_range_and_is_reported():
    """既知の限界: 既定の減衰でも、関節の粘性の無い指の屈筋を時刻 0 から上限の力で引くと、結節点 B が隣の経由点
    （2.1 mm 先）を通り抜けることがある。端止め（20 N/mm）は、勢いのついた指を受け止めるには柔らかい。

    エンジンは止めも直しもしないが、黙って続けもしない: 適用範囲を出た瞬間に node_overrun で知らせる。
    同じ組でも、関節の粘性を付ければ出ない（docs/model.md 7.5 節）。
    """
    tissues = ["medial_slip", "lateral_band", "orl", "fdp", "fds"]
    forces = {"fdp": 30.0, "fds": 30.0}
    engine = Engine(Scenario(tissues=tissues, muscle_forces=forces))
    limit = (engine._limits["B"]["hi"][0] - engine.built.nodes["B"].hi) * 1e3
    assert limit == pytest.approx(2.1, abs=0.01) and engine._limits["B"]["hi"][1:] == ("via", "lb_c1")
    worst = _worst_overrun_mm(engine, 0.1)
    assert limit < worst["B"] < limit + 1.0  # 前提（既知の限界そのもの）: 経由点を 1 mm 未満だけ通り抜ける
    over = _overruns(engine.drain_events())
    assert over and {(ev["node"], ev["end"], ev["via"]) for ev in over} == {("B", "hi", "lb_c1")}
    assert all(limit <= ev["overrun_mm"] < limit + 0.1 for ev in over)  # 越えた、その刻みで知らせている
    assert engine.halted is None

    damped = Engine(Scenario(tissues=["joint_viscosity", *tissues], muscle_forces=forces))
    assert _worst_overrun_mm(damped, 0.1)["B"] < 0.6 * limit
    assert not _overruns(damped.drain_events())


# ---------------------------------------------------------------- 適用範囲の決め方の細部（node_travel_limits）


def _travel_limits(built) -> dict:
    return node_travel_limits(built.model, built.nodes, built.strings, built.drums)


def _site_x(built, name: str) -> float:
    """サイトの、載っている骨の座標での x [m]（同じ骨のレールなら、レール座標と同じ）。"""
    return float(built.model.site_pos[mujoco.mj_name2id(built.model, mujoco.mjtObj.mjOBJ_SITE, name)][0])


def _limits_of_a_handmade_string(built, *path) -> tuple[dict, list]:
    """手で経路を書いた索を 1 本だけ渡して、適用範囲を求める（カタログの組織には無い並びで規則を確かめるため）。"""
    strings = {"probe": StringInfo(name="probe", tissue="probe", kind="cable", path=tuple(path))}
    inside: list = []
    return node_travel_limits(built.model, built.nodes, strings, built.drums, inside=inside), inside


def test_limit_on_the_proximal_side_is_found_too():
    """適用範囲の端は近位側（lo）にもあり得る: T のレールを側索の遠位の経由点 lb_c2 の高さに寄せると、近位へ抜けた先で通り抜ける。"""
    built = build_model(Scenario(tissues=["lateral_band"], param_overrides={"rail_z_mp": 4.4e-3}))
    p, t = built.params, built.nodes["T"]
    assert p.lateral_band_pip.dist[1] - t.z == pytest.approx(0.6e-3)  # 前提: 経由点はレールの延長線から 0.6 mm（1 mm 以内）
    limits = _travel_limits(built)
    assert set(limits) == {"B", "T"} and set(limits["T"]) == {"lo"}
    position, kind, target = limits["T"]["lo"]
    assert (kind, target) == ("via", "lb_c2")
    assert position == pytest.approx(p.lateral_band_pip.dist[0], abs=1e-9)
    assert t.lo - position == pytest.approx(1.5e-3, abs=1e-9)  # レールの近位端の 1.5 mm 先


def test_via_point_on_another_bone_is_not_a_limit():
    """結節点と別の骨にある経由点は数えない（関節が回ればレールの延長線から外れるので、レール上の位置として表せない）。"""
    # 斜支靱帯の起始（基節骨）を、基準姿勢で T のレール（中節骨）の延長線上に来る高さに置く
    built = build_model(Scenario(tissues=["orl"], param_overrides={"orl_origin": [-8.0e-3, 3.8e-3]}))
    assert built.params.orl_origin[1] == pytest.approx(built.nodes["T"].z, abs=1e-12)
    assert _travel_limits(built) == {}
    # カタログに無い並びでも同じ: 中節骨の経由点 lb_c2 は、基節骨に載る H のレールと同じ高さにあるが数えない
    full = build_model(Scenario(tissues=list(PRESETS["full"])))
    assert full.params.lateral_band_pip.dist[1] == full.nodes["H"].z
    assert _limits_of_a_handmade_string(full, ("site", "n_H"), ("site", "lb_c2")) == ({}, [])


def test_drum_counts_only_for_a_node_on_one_of_the_bones_of_its_joint():
    """ドラムの円筒が端になるのは、結節点の載る骨がその関節の骨のときだけ（それ以外では、位置が姿勢で変わる）。
    レールの延長線は円筒を 2 回横切るので、近位側の端には、レールに近い方の交点を取る。"""
    built = build_model(Scenario(tissues=list(PRESETS["full"])))
    p, t = built.params, built.nodes["T"]
    # T（中節骨）と PIP 背側ドラム（基節骨と中節骨の関節）: 交点は中節骨の近位端から ±√(r² − z²)。どちらもレールの近位
    limits, inside = _limits_of_a_handmade_string(built, ("site", "anchor_pip_ext"), ("spool", "pip_ext"), ("site", "n_T"))
    assert set(limits) == {"T"} and set(limits["T"]) == {"lo"} and inside == []
    position, kind, target = limits["T"]["lo"]
    assert (kind, target) == ("drum", "pip_ext")
    assert position == pytest.approx(math.sqrt(p.pip.r_ext**2 - t.z**2), abs=1e-9) and 0.0 < position < t.lo
    # T と MCP 背側ドラム（中手骨と基節骨の関節）: 基準姿勢ではレールの延長線が円筒を横切るが、数えない
    assert t.z < p.mcp.r_ext
    assert _limits_of_a_handmade_string(built, ("site", "anchor_mcp_ext"), ("spool", "mcp_ext"), ("site", "n_T")) == ({}, [])


def test_nearest_of_two_points_on_the_proximal_side_is_the_limit():
    """近位側に候補が 2 つあれば、レールに近い方（先に届く方）が端。遠い方を取ると、手前の点を通り抜けても知らせない。"""
    built = build_model(Scenario(tissues=list(PRESETS["full"])))
    h = built.nodes["H"]
    far, near = _site_x(built, "rein_H_hi_a"), _site_x(built, "rein_B_hi_a")  # どちらも基節骨の、レールと同じ高さの点
    assert far < near < h.lo  # 前提（4.5 mm、6 mm、レールの近位端 10.5 mm）
    limits, inside = _limits_of_a_handmade_string(built, ("site", "rein_H_hi_a"), ("site", "n_H"), ("site", "rein_B_hi_a"))
    assert limits == {"H": {"lo": (pytest.approx(near, abs=1e-9), "via", "rein_B_hi_a")}} and inside == []


def test_point_inside_the_rail_is_never_a_limit():
    """レールの範囲の中にある点は「端」にしない（端にすると、範囲の中にいるだけで逸脱と報告される）。
    組み立てられない配置として、別の一覧（inside）に挙げるだけ。"""
    built = build_model(Scenario(tissues=list(PRESETS["full"])))
    b, x = built.nodes["B"], _site_x(built, "rein_H_lo_a")  # H の係留索の固定点: B のレールの範囲の中にある
    assert b.lo < x < b.hi
    limits, inside = _limits_of_a_handmade_string(built, ("site", "n_B"), ("site", "rein_H_lo_a"))
    assert limits == {}
    assert inside == [("B", pytest.approx(x, abs=1e-9), "via", "rein_H_lo_a")]


# ---------------------------------------------------------------- 見張りと原因の名指しの規則（結節点を台本どおりに置く）

# 結節点を置いた位置がそのまま観測されるように、刻みを 1 µs にする（端止めに 100 N で引き戻されても、1 ステップで
# 0.1 µm しか動かない）。積分器を指定するので、刻みの細分も起きない
SCRIPTED = {"integrator": "RK4", "timestep": 1.0e-6}


def _place(engine: Engine, node: str, x: float) -> list[dict]:
    """結節点をレール座標 x [m] に置いて 1 ステップ進め、その間に出たイベントを返す。"""
    engine.data.qpos[engine.built.node_qpos[node]] = x - engine.built.nodes[node].x0
    engine.data.qvel[:] = 0.0
    engine.step(1)
    assert engine.snapshot(paths=False)["nodes"][node]["x_mm"] == pytest.approx(x * 1e3, abs=1e-3)  # 置いた位置のまま
    return engine.drain_events()


def _path_jumps(events: list[dict], tendon: str) -> list[dict]:
    return [ev for ev in events if ev["type"] == "path_jump" and ev["tendon"] == tendon]


def test_overrun_on_the_proximal_side_is_watched_and_measured_outwards_from_that_end():
    """近位側の端も見張る。越えた距離 overrun_mm は、レールの近位端（lo）から外向きに測った正の値。"""
    engine = Engine(Scenario(tissues=["lateral_band"], param_overrides={"rail_z_mp": 4.4e-3}, options=SCRIPTED))
    t, limit = engine.built.nodes["T"], _travel_limits(engine.built)["T"]["lo"][0]
    assert t.lo - limit == pytest.approx(1.5e-3, abs=1e-9)  # 経由点 lb_c2 は、レールの近位端の 1.5 mm 先
    engine.drain_events()
    assert not _overruns(_place(engine, "T", limit + 0.2e-3))  # 端止めは越えたが、経由点の手前
    (ev,) = _overruns(_place(engine, "T", limit - 0.2e-3))
    assert (ev["node"], ev["end"], ev["via"]) == ("T", "lo", "lb_c2") and "drum" not in ev
    assert ev["overrun_mm"] == pytest.approx(1.7, abs=1e-3)


def test_same_excursion_is_not_repeated_until_the_node_is_half_a_millimetre_back_inside():
    """境界の上を行き来しても知らせ直さない。0.5 mm 内側へ戻ったら、次に出たときにまた知らせる。"""
    engine = Engine(Scenario(tissues=["lateral_band"], options=SCRIPTED))
    limit = _travel_limits(engine.built)["B"]["hi"][0]
    engine.drain_events()
    script = [(-1.0, 0), (0.2, 1), (-0.3, 0), (0.2, 0), (-0.8, 0), (0.2, 1)]  # (境界からの位置 [mm], 知らせの数)
    for offset_mm, expected in script:
        assert len(_overruns(_place(engine, "B", limit + offset_mm * 1e-3))) == expected, offset_mm


def test_path_jump_from_passing_a_via_point_names_that_point():
    """結節点が隣の経由点を通り抜けて経路が折れたときは、原因としてその経由点を名指しする。"""
    engine = Engine(Scenario(tissues=["lateral_band"], options=SCRIPTED))
    b, via = engine.built.nodes["B"], _travel_limits(engine.built)["B"]["hi"][0]
    engine.drain_events()
    # 確認役は前後の姿勢の間を 64 等分して折れ目を探す。6.4 mm を 1 ステップで動かし、経由点を区間の真ん中に置く
    assert not _path_jumps(_place(engine, "B", via - 3.25e-3), "lateral_band")  # レールの中の移動では、経路は折れない
    (jump,) = _path_jumps(_place(engine, "B", via + 3.15e-3), "lateral_band")
    assert (jump["node"], jump["via"]) == ("B", "lb_c1") and "drum" not in jump
    assert jump["overrun_mm"] == pytest.approx((via + 3.15e-3 - b.hi) * 1e3, abs=1e-3)
    assert abs(jump["size_mm"]) == pytest.approx(0.1, abs=0.01)  # 折れ目の区間だけ、増分が 1 区間ぶん（0.1 mm）ずれる


def test_passing_beside_a_via_point_off_the_rail_line_is_not_blamed_on_any_node():
    """経由点がレールの延長線から 1 mm 以上離れていれば、脇を通っただけで通り抜けてはいない。原因は付けずに報告する
    （分からない原因を、同じ索の別の結節点のせいにしない）。"""
    engine = Engine(Scenario(tissues=["lateral_band"], options=SCRIPTED))
    (x, z), t = engine.built.params.lateral_band_pip.dist, engine.built.nodes["T"]
    assert z - t.z == pytest.approx(1.2e-3)  # 前提: 経由点 lb_c2 は、T のレールの延長線から 1.2 mm
    engine.drain_events()
    assert not _path_jumps(_place(engine, "T", x + 6.5e-3), "lateral_band")
    # 12.8 mm を 1 ステップで動かして脇を通す。鋭い曲がりを、確認役が跳びとして拾う
    (jump,) = _path_jumps(_place(engine, "T", x - 6.3e-3), "lateral_band")
    assert not {"node", "via", "drum", "overrun_mm"} & set(jump)


def test_drum_is_blamed_only_for_a_node_inside_it_and_with_the_deeper_of_the_two_poses(monkeypatch):
    """原因にドラムを挙げるのは、跳びの前後どちらかの姿勢で結節点が円筒の内側にいたときだけ。越えた距離は深い方の姿勢の値。

    実際の運動で腱長が跳ぶのは円筒の表面を横切る刻みだけなので、内側の姿勢は 1 つしか無い。ここでは確認役を
    「必ず跳びと答える」ものに差し替え、結節点を台本どおりに置いて、名指しの規則だけを確かめる。
    """
    monkeypatch.setattr(engine_module, "path_discontinuity",
                        lambda model, scratch, q0, q1, tendon_ids, n=64: np.full(len(list(tendon_ids)), 1.0e-3))
    engine = Engine(Scenario(tissues=["terminal_tendon"], options=SCRIPTED))
    p, t, margin = engine.built.params, engine.built.nodes["T"], _margin_to_the_dip_drum(engine)
    engine.drain_events()

    def cause(overrun: float) -> dict:
        (jump,) = _path_jumps(_place(engine, "T", t.hi + overrun), "terminal_tendon")
        return {key: jump[key] for key in ("node", "drum", "via", "overrun_mm") if key in jump}

    def blamed(overrun: float) -> dict:
        return {"node": "T", "drum": "dip_ext", "overrun_mm": pytest.approx(overrun * 1e3, abs=1e-3)}

    # 端止めを越えたが、円筒の外（軸から半径の 2 倍以内には入っている）: 原因は分からないまま
    for outside in (1.5e-3, 3.0e-3):
        assert p.dip.r_ext < math.hypot(p.mp.length - (t.hi + outside), t.z) < 2.0 * p.dip.r_ext
        assert cause(outside) == {}
    assert cause(margin + 0.3e-3) == blamed(margin + 0.3e-3)  # 内側へ入る刻み: 内側にいるのは後の姿勢
    assert cause(margin + 0.9e-3) == blamed(margin + 0.9e-3)  # 内側どうし: 深い方（後の姿勢）
    assert cause(margin + 0.5e-3) == blamed(margin + 0.9e-3)  # 内側どうし: 深い方（前の姿勢）
    assert cause(1.0e-3) == blamed(margin + 0.5e-3)  # 外へ出る刻み: 内側にいたのは前の姿勢
