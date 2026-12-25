"""パラメータ（FingerParams）・組織カタログ・シナリオ（Scenario）の単体テスト。

物理エンジンを動かさずに確かめられる「入力の検査」と「正規化」が対象。
期待値は実装の現在値の写しではなく、定義（寸法の関係式・カタログ順・値域）から導いたものを使う。
"""

from __future__ import annotations

import dataclasses
import json
import math
import random

import pytest
import yaml
from pydantic import ValidationError

from fingersim.model import scenario as scenario_module
from fingersim.model.build import ModelBuildError, build_model, resolve_params
from fingersim.model.params import (
    MM,
    PROVENANCE,
    Chord,
    FingerParams,
    chord_rho,
    default_params,
    validate_params,
)
from fingersim.model.scenario import MAX_SCENARIO_VALUES, Scenario, SimOptions, TissueSetting, parse_scenario_text
from fingersim.model.tissues import (
    CATALOG,
    CATALOG_BY_ID,
    CATALOG_ORDER,
    PRESETS,
    canonical_tissues,
    catalog_public,
)
from fingersim.scenarios import list_scenarios, load_scenario

CHORD_KEYS = ("lateral_band_pip", "intrinsic_mcp", "fdp_mcp", "fdp_pip", "fdp_dip", "fds_mcp", "fds_pip")
NODE_KEYS = ("node_h", "node_b", "node_t")
NAN, INF = float("nan"), float("inf")


def _error_keys(params: FingerParams) -> list[str]:
    return [i.key for i in validate_params(params) if i.severity == "error"]


# ============================================================================ FingerParams
class TestDefaultParams:
    def test_default_params_validate_clean(self):
        assert validate_params(default_params()) == []

    def test_default_params_are_plain_frozen_values(self):
        p = default_params()
        assert p == FingerParams()
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.node_mass = 1.0  # type: ignore[misc]

    def test_dimensions_are_si_and_anatomically_ordered(self):
        """単位が SI（m, kg）で、指節は遠位ほど短く軽いという解剖学的な順序を保っている。"""
        p = default_params()
        segs = [p.pp, p.mp, p.dp]
        for seg in segs:
            assert 5 * MM < seg.length < 80 * MM
            assert 0.0 < seg.com < seg.length
            assert 0.0 < seg.mass < 0.1
            assert seg.inertia_flex > 0.0 and seg.inertia_long > 0.0
        assert segs[0].length > segs[1].length > segs[2].length
        assert segs[0].mass > segs[1].mass > segs[2].mass
        for joint in ("mcp", "pip", "dip"):
            jg = p.joint(joint)
            assert 0.0 < jg.r_ext < 20 * MM and 0.0 < jg.r_vol < 20 * MM
        # ノードのレールは骨の上に収まっている
        assert 0.0 < p.node_h[1] < p.node_h[0] < p.node_h[2] < p.pp.length
        assert 0.0 < p.node_b[1] < p.node_b[0] < p.node_b[2] < p.pp.length
        assert 0.0 < p.node_t[1] < p.node_t[0] < p.node_t[2] < p.mp.length

    def test_accessors(self):
        p = default_params()
        assert p.joint("mcp") is p.mcp and p.joint("pip") is p.pip and p.joint("dip") is p.dip
        assert p.segment("pp") is p.pp and p.segment("mp") is p.mp and p.segment("dp") is p.dp
        with pytest.raises(KeyError):
            p.joint("wrist")

    def test_as_dict_is_json_serialisable(self, json_strict):
        d = default_params().as_dict()
        assert json_strict(d)["pp"]["length"] == pytest.approx(default_params().pp.length)
        assert set(d) == {f.name for f in dataclasses.fields(FingerParams)}


class TestWithOverrides:
    def test_scalar_override(self):
        p = default_params().with_overrides({"node_mass": 1.0e-3})
        assert p.node_mass == 1.0e-3
        assert default_params().node_mass == 0.5e-3  # 元の値は変わらない（不変オブジェクト）

    def test_integer_is_converted_to_float(self):
        p = default_params().with_overrides({"k_orl": 20000})
        assert p.k_orl == 20000.0 and isinstance(p.k_orl, float)

    def test_dotted_key_changes_only_that_field(self):
        base = default_params()
        p = base.with_overrides({"pp.length": 0.050})
        assert p.pp.length == 0.050
        assert dataclasses.replace(p.pp, length=base.pp.length) == base.pp
        assert p.mp == base.mp and p.dp == base.dp and p.mcp == base.mcp

    def test_dotted_key_on_joint_geometry(self):
        p = default_params().with_overrides({"pip.r_ext": 2.75e-3, "dip.vol_engage_deg": -5})
        assert p.pip.r_ext == 2.75e-3
        assert p.dip.vol_engage_deg == -5.0
        assert p.pip.r_vol == default_params().pip.r_vol

    def test_two_fields_of_the_same_group_both_apply(self):
        p = default_params().with_overrides({"pp.length": 0.05, "pp.mass": 0.02})
        assert (p.pp.length, p.pp.mass) == (0.05, 0.02)

    def test_tuple_override(self):
        p = default_params().with_overrides({"joint_damping": [1, 2, 3], "node_h": (0.015, 0.006, 0.03)})
        assert p.joint_damping == (1.0, 2.0, 3.0)
        assert p.node_h == (0.015, 0.006, 0.03)
        assert all(isinstance(v, float) for v in p.joint_damping)

    def test_string_override(self):
        assert default_params().with_overrides({"name": "middle"}).name == "middle"

    def test_empty_override_returns_equal_params(self):
        assert default_params().with_overrides({}) == default_params()

    @pytest.mark.parametrize(
        "overrides",
        [
            {"no_such_parameter": 1.0},
            {"pp.no_such_field": 1.0},
            {"pp.length.extra": 1.0},
            {"": 1.0},
            {"joint_damping": [1.0, 2.0]},  # 要素数の不一致
            {"lateral_band_pip": [1.0, 2.0]},  # 入れ子はフィールドごとに指定する決まり
            {"pp": 0.05},
            {"pp.length": "long"},
        ],
        ids=lambda o: next(iter(o)) or "empty-key",
    )
    def test_invalid_override_raises_value_error(self, overrides):
        with pytest.raises(ValueError):
            default_params().with_overrides(overrides)

    def test_chord_end_points_can_be_overridden(self):
        """弦（関節をまたぐ直線区間）の端点は ``<弦>.prox`` / ``<弦>.dist`` に (x, z) を渡して上書きする。"""
        p = default_params().with_overrides({"lateral_band_pip.prox": [-0.007, 0.004], "fdp_pip.dist": (0.01, -0.0105)})
        assert p.lateral_band_pip.prox == (-0.007, 0.004)
        assert p.lateral_band_pip.dist == default_params().lateral_band_pip.dist
        assert p.fdp_pip.dist == (0.01, -0.0105)
        built = build_model(Scenario.from_preset("full", param_overrides={"lateral_band_pip.prox": [-0.007, 0.004]}))
        assert built.params.lateral_band_pip.prox == (-0.007, 0.004)

    def test_whole_chord_override_names_the_fields_to_use(self):
        with pytest.raises(ValueError, match=r"lateral_band_pip\.prox, lateral_band_pip\.dist"):
            default_params().with_overrides({"lateral_band_pip": 1.0})

    @pytest.mark.parametrize(
        "overrides",
        [
            {"no_such_parameter": 1.0},
            {"pp.no_such_field": 1.0},
            {"node_h.count": 1.0},  # タプルにはフィールドが無い
            {"lateral_band_pip.prox": [1.0, 2.0, 3.0]},  # 弦の端点は (x, z) の 2 値
            {"lateral_band_pip.prox": 1.0},
            {"node_mass": [1.0, 2.0]},
            {"joint_damping": 3.0},
        ],
        ids=lambda o: next(iter(o)),
    )
    def test_invalid_override_in_scenario_is_a_build_error(self, overrides):
        """シナリオ経由では、どんな不正な上書きも ModelBuildError として報告される。"""
        with pytest.raises(ModelBuildError):
            resolve_params(Scenario(param_overrides=overrides))


class TestValidateParams:
    def test_chord_rho_is_distance_from_joint_centre(self):
        assert chord_rho(Chord((-3.0 * MM, 4.0 * MM), (6.0 * MM, -8.0 * MM))) == pytest.approx((5.0 * MM, 10.0 * MM))

    @pytest.mark.parametrize("key", CHORD_KEYS)
    def test_default_chords_are_not_degenerate(self, key):
        r1, r2 = chord_rho(getattr(default_params(), key))
        assert abs(r1 - r2) > 0.5 * MM

    @pytest.mark.parametrize("key", CHORD_KEYS)
    def test_chord_with_equal_rho_is_an_error(self, key):
        """弦の両端が関節中心から等距離だと、ある角度で長さ 0（モーメントアームの不連続）になる。"""
        bad = Chord((-6.0 * MM, 8.0 * MM), (10.0 * MM, 0.0))  # どちらも中心から 10 mm
        issues = [i for i in validate_params(dataclasses.replace(default_params(), **{key: bad})) if i.key == key]
        assert len(issues) == 1
        assert issues[0].severity == "error"
        assert issues[0].detail["rho_prox"] == pytest.approx(10.0 * MM)
        assert issues[0].detail["rho_dist"] == pytest.approx(10.0 * MM)

    def test_chord_with_nearly_equal_rho_is_an_error(self):
        bad = Chord((-10.1 * MM, 0.0), (10.0 * MM, 0.0))  # 差 0.1 mm
        assert "fdp_pip" in _error_keys(dataclasses.replace(default_params(), fdp_pip=bad))

    def test_chord_with_clearly_different_rho_is_accepted(self):
        ok = Chord((-12.0 * MM, 0.0), (10.0 * MM, 0.0))  # 差 2 mm
        assert validate_params(dataclasses.replace(default_params(), fdp_pip=ok)) == []

    @pytest.mark.parametrize("key", NODE_KEYS)
    @pytest.mark.parametrize("where", ["at_lower_end", "at_upper_end", "below", "above"])
    def test_node_reference_must_lie_strictly_inside_the_rail(self, key, where):
        x0, lo, hi = getattr(default_params(), key)
        bad_x0 = {"at_lower_end": lo, "at_upper_end": hi, "below": lo - 1 * MM, "above": hi + 1 * MM}[where]
        assert key in _error_keys(dataclasses.replace(default_params(), **{key: (bad_x0, lo, hi)}))

    def test_inverted_rail_range_is_an_error(self):
        x0, lo, hi = default_params().node_h
        assert "node_h" in _error_keys(dataclasses.replace(default_params(), node_h=(x0, hi, lo)))

    def test_rail_of_node_h_must_stop_before_the_pip_drum(self):
        p = default_params()
        x0, lo, _ = p.node_h
        hi = p.pp.length - p.pip.r_ext  # ドラムの縁ちょうど（余裕 1 mm を割る）
        assert "node@pip" in _error_keys(dataclasses.replace(p, node_h=(x0, lo, hi)))

    def test_rail_of_node_t_must_stop_before_the_dip_drum(self):
        p = default_params()
        x0, lo, _ = p.node_t
        hi = p.mp.length - p.dip.r_ext
        assert "node@dip" in _error_keys(dataclasses.replace(p, node_t=(x0, lo, hi)))

    def test_rail_of_node_b_must_stop_before_the_lateral_band_via_point(self):
        p = default_params()
        x0, lo, _ = p.node_b
        via_x = p.pp.length + p.lateral_band_pip.prox[0]  # PP 座標での側索の経由点
        assert "node_b" in _error_keys(dataclasses.replace(p, node_b=(x0, lo, via_x + 0.1 * MM)))

    def test_rail_of_node_b_must_stop_before_the_pip_drum(self):
        p = default_params()
        x0, lo, _ = p.node_b
        # 経由点をずっと近位へ逃がしても、ドラムに近すぎれば別の検査に掛かる
        p = dataclasses.replace(p, node_b=(x0, lo, p.pp.length - p.pip.r_ext))
        assert "node_b" in _error_keys(p)

    @pytest.mark.parametrize("mass", [0.0, -1.0e-3])
    def test_node_mass_must_be_positive(self, mass):
        assert "node_mass" in _error_keys(dataclasses.replace(default_params(), node_mass=mass))

    def test_validation_errors_block_the_build(self):
        x0, lo, hi = default_params().node_t
        with pytest.raises(ModelBuildError, match="node_t"):
            build_model(Scenario(param_overrides={"node_t": [hi + 1 * MM, lo, hi]}))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"joint_damping": [-1.0e-3, 0.0, 0.0]},
            {"joint_stiffness": [-0.02, 0.029, 0.01]},
            {"cable_damping_ratio": -0.5},
            {"k_orl": -1.0},
            {"k_rein": -2.0e4},
            {"tone_fdp": -0.1},
            {"muscle_tau": -0.02},
            {"fmax_edc": 0.0},
            {"fmax_fds": -5.0},
            {"pp.mass": 0.0},
            {"dp.inertia_flex": -1.0e-8},
            {"mp.length": 0.0},
            {"pip.r_ext": 0.0},
            {"dip.r_vol": -1.0e-3},
        ],
        ids=lambda o: f"{next(iter(o))}={next(iter(o.values()))}",
    )
    def test_negative_or_zero_physical_parameters_are_rejected(self, overrides):
        """負の剛性・減衰・張力、0 以下の質量・長さ・半径・筋力上限は、検査で名指しされビルドもされない。"""
        (key,) = overrides
        assert key in _error_keys(default_params().with_overrides(overrides))
        with pytest.raises(ModelBuildError, match=key.replace(".", r"\.")):
            build_model(Scenario.from_preset("full", param_overrides=overrides))

    @pytest.mark.parametrize(
        "overrides",
        [{"joint_damping": [0.0, 0.0, 0.0]}, {"joint_stiffness": [0.0, 0.0, 0.0]}, {"cable_damping_ratio": 0.0},
         {"k_orl": 0.0}, {"tone_edc": 0.0}, {"muscle_tau": 0.0}],
        ids=lambda o: next(iter(o)),
    )
    def test_zero_is_allowed_for_stiffness_damping_and_tone(self, overrides):
        assert validate_params(default_params().with_overrides(overrides)) == []
        build_model(Scenario.from_preset("full", param_overrides=overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"joint_damping": [NAN, 0.0, 0.0]},
            {"cable_damping_ratio": NAN},
            {"k_orl": INF},
            {"k_rein": NAN},
            {"tone_edc": NAN},
            {"fmax_edc": NAN},
            {"joint_rest_deg": [NAN, 35.0, 15.0]},
            {"pip.vol_engage_deg": NAN},
            {"pp.length": -INF},
            {"node_h": [NAN, 0.008, 0.024]},
        ],
        ids=lambda o: f"{next(iter(o))}={next(iter(o.values()))}",
    )
    def test_non_finite_physical_parameters_are_rejected(self, overrides):
        """NaN / inf はどの物理量でも受け付けない（検査で名指しされ、シナリオとしても不正）。

        非有限値があると幾何の検査そのものが意味を持たないので、報告されるのはそのキーだけ。
        """
        (key,) = overrides
        issues = validate_params(default_params().with_overrides(overrides))
        assert [i.key for i in issues] == [key]
        assert all(i.severity == "error" for i in issues)
        with pytest.raises(ValidationError):
            Scenario.from_preset("full", param_overrides=overrides)

    def test_several_non_finite_parameters_are_all_reported(self):
        p = default_params().with_overrides({"k_orl": NAN, "node_mass": INF, "dip.r_ext": NAN})
        assert _error_keys(p) == ["dip.r_ext", "k_orl", "node_mass"]

    def test_non_finite_parameters_block_the_build_even_without_scenario_validation(self):
        """検証を飛ばして作ったシナリオ（model_construct）でも、ビルドの段階で必ず止まる。"""
        scenario = Scenario.model_construct(**{**Scenario().__dict__, "param_overrides": {"k_orl": INF}})
        with pytest.raises(ModelBuildError, match="k_orl"):
            build_model(scenario)


class TestProvenance:
    def test_every_source_referenced_by_the_catalog_exists(self):
        missing = {(t.id, s) for t in CATALOG for s in t.sources if s not in PROVENANCE}
        assert missing == set()

    def test_every_tissue_with_a_string_cites_a_source(self):
        """索・筋を持つ組織は、値の出典（PROVENANCE のキー）を少なくとも 1 つ示している。"""
        assert [t.id for t in CATALOG if not t.sources] == []

    @pytest.mark.parametrize("key", sorted(PROVENANCE))
    def test_source_entries_are_well_formed(self, key):
        src = PROVENANCE[key]
        assert src.text.strip()
        assert src.confidence in {"high", "medium", "low", "provisional"}


# ============================================================================ 組織カタログ
class TestCatalog:
    def test_catalog_has_fifteen_unique_tissues(self):
        ids = [t.id for t in CATALOG]
        assert len(ids) == 15
        assert len(set(ids)) == 15
        assert CATALOG_BY_ID.keys() == set(ids)
        assert [CATALOG_ORDER[i] for i in ids] == list(range(15))

    @pytest.mark.parametrize("tissue", CATALOG, ids=lambda t: t.id)
    def test_catalog_entry_is_well_formed(self, tissue):
        assert tissue.group in {"muscle", "aponeurosis", "ligament", "joint"}
        assert tissue.label_ja.strip() and tissue.label_en.strip() and tissue.description_ja.strip()
        assert set(tissue.tunable) <= {"slack_mm", "stiffness_scale"}
        assert len(tissue.color) == 4 and all(0.0 <= c <= 1.0 for c in tissue.color)
        assert callable(tissue.build)
        assert (tissue.group == "muscle") == bool(tissue.muscles)

    def test_every_muscle_has_force_limit_and_tone_parameters(self):
        p = default_params()
        muscles = [m for t in CATALOG for m in t.muscles]
        assert sorted(muscles) == ["edc", "fdp", "fds", "intrinsic"]
        for m in muscles:
            assert getattr(p, f"fmax_{m}") > 0.0
            assert getattr(p, f"tone_{m}") >= 0.0

    def test_presets_reference_known_tissues_in_catalog_order(self):
        assert set(PRESETS) == {"bare", "passive_joints", "extensor_mechanism", "full"}
        for name, ids in PRESETS.items():
            assert tuple(ids) == canonical_tissues(ids), name
        assert PRESETS["bare"] == ()
        assert PRESETS["full"] == tuple(t.id for t in CATALOG)
        assert set(PRESETS["passive_joints"]) < set(PRESETS["extensor_mechanism"]) < set(PRESETS["full"])

    def test_catalog_public_is_json_and_follows_params(self, json_strict):
        params = default_params().with_overrides({"fmax_edc": 12.5})
        public = json_strict(catalog_public(params))
        assert [t["id"] for t in public] == [t.id for t in CATALOG]
        edc = next(t for t in public if t["id"] == "edc")
        assert edc["muscles"] == [{"id": "edc", "fmax": 12.5}]
        assert all(set(t["sources"]) <= set(PROVENANCE) for t in public)

    def test_canonical_tissues_sorts_and_deduplicates(self):
        assert canonical_tissues(["fds", "edc", "orl", "edc", "joint_viscosity"]) == (
            "joint_viscosity", "edc", "orl", "fds",
        )
        assert canonical_tissues([]) == ()

    @pytest.mark.parametrize("seed", range(5))
    def test_canonical_tissues_is_order_independent(self, seed):
        ids = [t.id for t in CATALOG]
        shuffled = ids + ids[:4]
        random.Random(seed).shuffle(shuffled)
        assert canonical_tissues(shuffled) == tuple(ids)

    def test_canonical_tissues_rejects_unknown_ids_by_name(self):
        with pytest.raises(ValueError, match="flexor_sheath"):
            canonical_tissues(["edc", "flexor_sheath"])


# ============================================================================ Scenario
class TestScenarioDefaults:
    def test_defaults(self):
        sc = Scenario()
        assert sc.schema_version == 1
        assert sc.tissues == [] and sc.tissue_settings == {} and sc.muscle_forces == {}
        assert sc.initial_pose_deg == {} and sc.locked_joints_deg == {}
        assert sc.options == SimOptions()
        assert sc.options.integrator == "auto"
        assert sc.options.timestep == 2.0e-4
        assert sc.options.gravity == (0.0, 0.0, -9.81)
        assert TissueSetting() == TissueSetting(slack_mm=0.0, stiffness_scale=1.0)

    def test_mutable_defaults_are_not_shared(self):
        a, b = Scenario(), Scenario()
        a.tissues.append("edc")
        a.muscle_forces["edc"] = 1.0
        assert b.tissues == [] and b.muscle_forces == {}


class TestScenarioCanonicalisation:
    def test_tissues_are_sorted_into_catalog_order_without_duplicates(self):
        sc = Scenario(tissues=["fdp", "edc", "central_slip", "edc", "joint_viscosity", "fdp"])
        assert sc.tissues == ["joint_viscosity", "edc", "central_slip", "fdp"]

    @pytest.mark.parametrize("seed", range(4))
    def test_input_order_does_not_matter(self, seed):
        ids = list(PRESETS["full"])
        shuffled = ids + ids[::3]
        random.Random(seed).shuffle(shuffled)
        assert Scenario(tissues=shuffled) == Scenario(tissues=ids)
        assert Scenario(tissues=shuffled).tissues == ids

    def test_with_tissues_returns_canonical_copy(self):
        base = Scenario(name="x", tissues=["edc"], muscle_forces={"edc": 2.0})
        new = base.with_tissues(["orl", "edc", "orl"])
        assert new.tissues == ["edc", "orl"]
        assert base.tissues == ["edc"]
        assert new.muscle_forces == {"edc": 2.0} and new.name == "x"
        with pytest.raises(ValueError):
            base.with_tissues(["no_such_tissue"])

    @pytest.mark.parametrize("preset", sorted(PRESETS))
    def test_from_preset(self, preset):
        sc = Scenario.from_preset(preset, initial_pose_deg={"pip": 30.0})
        assert sc.name == preset
        assert tuple(sc.tissues) == PRESETS[preset]
        assert sc.initial_pose_deg == {"pip": 30.0}

    def test_from_preset_rejects_unknown_name(self):
        with pytest.raises(ValueError, match="no_such_preset"):
            Scenario.from_preset("no_such_preset")

    def test_settings_that_a_tissue_cannot_tune_are_rejected(self):
        """その組織で調整できない項目（筋のたるみ量・剛性倍率、関節粘性のたるみ量）はモデルに反映されない。

        既定値と違う値が書かれたシナリオは拒否する（黙って捨てると、効いていない設定に利用者が気づけない）。
        動いているエンジンへの set_tissue_setting でも、同じ指定が拒否される（test_engine）。
        """
        for tissue, setting, field in (
            ("edc", {"slack_mm": 5.0}, "slack_mm"),
            ("edc", {"stiffness_scale": 3.0}, "stiffness_scale"),
            ("fdp", {"slack_mm": -1.0}, "slack_mm"),
            ("joint_viscosity", {"slack_mm": 2.0, "stiffness_scale": 2.0}, "slack_mm"),
        ):
            with pytest.raises(ValueError, match=rf"tissue_settings\[{tissue}\]\.{field} is not adjustable"):
                Scenario(tissues=[tissue], tissue_settings={tissue: setting})

    def test_tunable_settings_and_explicit_defaults_are_accepted(self):
        given = {
            "edc": {"slack_mm": 0.0, "stiffness_scale": 1.0},  # 調整できない項目でも、既定値を明示するのは構わない
            "joint_viscosity": {"stiffness_scale": 2.0},
            "orl": {"slack_mm": 1.5, "stiffness_scale": 0.5},
        }
        sc = Scenario(tissues=list(given), tissue_settings=given)
        assert sc.tissue_settings["edc"] == TissueSetting()
        assert sc.tissue_settings["joint_viscosity"] == TissueSetting(stiffness_scale=2.0)
        assert sc.tissue_settings["orl"] == TissueSetting(slack_mm=1.5, stiffness_scale=0.5)
        plain = Scenario(tissues=list(given),
                         tissue_settings={"joint_viscosity": {"stiffness_scale": 2.0}, "orl": given["orl"]})
        assert build_model(sc).model_hash == build_model(plain).model_hash  # 既定値の明示はモデルを変えない
        assert build_model(sc).model_hash != build_model(Scenario(tissues=list(given))).model_hash  # 効く項目は効いている
        assert Scenario.model_validate(sc.model_dump(mode="json")) == sc  # 書き出して読み直しても同じ


class TestScenarioRejectsBadInput:
    def test_unknown_tissue(self):
        with pytest.raises(ValidationError, match="flexor_sheath"):
            Scenario(tissues=["edc", "flexor_sheath"])

    def test_unknown_tissue_in_settings(self):
        with pytest.raises(ValidationError, match="flexor_sheath"):
            Scenario(tissue_settings={"flexor_sheath": {"slack_mm": 1.0}})

    @pytest.mark.parametrize(
        "payload",
        [
            {"tissue": ["edc"]},  # tissues の綴り間違い
            {"options": {"time_step": 1.0e-4}},
            {"tissue_settings": {"orl": {"slack": 1.0}}},
            {"gravity": [0, 0, 0]},
        ],
        ids=["top-level", "options", "tissue-setting", "misplaced-option"],
    )
    def test_extra_fields_are_rejected(self, payload):
        with pytest.raises(ValidationError):
            Scenario.model_validate(payload)

    @pytest.mark.parametrize("version", [0, 2, "1.0"])
    def test_unsupported_schema_version(self, version):
        with pytest.raises(ValidationError):
            Scenario(schema_version=version)

    @pytest.mark.parametrize("field", ["initial_pose_deg", "initial_velocity_deg_s", "locked_joints_deg"])
    def test_unknown_joint_name(self, field):
        with pytest.raises(ValidationError):
            Scenario(**{field: {"wrist": 10.0}})

    @pytest.mark.parametrize("field", ["initial_pose_deg", "initial_velocity_deg_s", "locked_joints_deg"])
    @pytest.mark.parametrize("value", [NAN, INF, -INF, 1.0e7], ids=["nan", "inf", "-inf", "huge"])
    def test_non_finite_joint_values(self, field, value):
        with pytest.raises(ValidationError):
            Scenario(**{field: {"pip": value}})

    @pytest.mark.parametrize("field", ["initial_pose_deg", "initial_velocity_deg_s", "locked_joints_deg"])
    def test_multi_turn_joint_values_are_allowed(self, field):
        """関節に可動域制限は無い。何回転ぶんの角度でも有限なら受け付ける。"""
        assert getattr(Scenario(**{field: {"pip": -1234.5}}), field) == {"pip": -1234.5}

    @pytest.mark.parametrize("force", [NAN, -0.1, -INF], ids=["nan", "negative", "-inf"])
    def test_bad_muscle_force(self, force):
        with pytest.raises(ValidationError):
            Scenario(muscle_forces={"edc": force})

    @pytest.mark.parametrize("timestep", [NAN, INF, 0.0, -1.0e-4, 9.9e-7, 5.1e-3], ids=str)
    def test_bad_timestep(self, timestep):
        with pytest.raises(ValidationError):
            Scenario(options={"timestep": timestep})

    @pytest.mark.parametrize("timestep", [1.0e-6, 2.0e-4, 5.0e-3])
    def test_timestep_range_is_inclusive(self, timestep):
        assert Scenario(options={"timestep": timestep}).options.timestep == timestep

    @pytest.mark.parametrize("integrator", ["rk4", "implicit", "", None])
    def test_bad_integrator(self, integrator):
        with pytest.raises(ValidationError):
            Scenario(options={"integrator": integrator})

    @pytest.mark.parametrize("integrator", ["auto", "RK4", "discrete", "implicitfast", "Euler"])
    def test_supported_integrators(self, integrator):
        assert Scenario(options={"integrator": integrator}).options.integrator == integrator

    @pytest.mark.parametrize("gravity", [[0.0, 0.0], [0.0, 0.0, 0.0, 0.0], "down", [0.0, "x", 0.0]], ids=str)
    def test_malformed_gravity(self, gravity):
        with pytest.raises(ValidationError):
            Scenario(options={"gravity": gravity})

    @pytest.mark.parametrize("slack", [NAN, INF, -INF, -10.01, 30.01], ids=str)
    def test_bad_slack(self, slack):
        with pytest.raises(ValidationError):
            Scenario(tissue_settings={"orl": {"slack_mm": slack}})

    @pytest.mark.parametrize("scale", [NAN, INF, 0.0, -1.0, 100.01, 0.999e-3, 5e-324], ids=str)
    def test_bad_stiffness_scale(self, scale):
        """剛性の倍率には下限がある（0.001 倍）。実質 0 の剛性では、張力の計算が 0/0 になって意味を失う。"""
        with pytest.raises(ValidationError):
            Scenario(tissue_settings={"orl": {"stiffness_scale": scale}})

    @pytest.mark.parametrize(("slack", "scale"), [(-10.0, 100.0), (30.0, 1.0e-3)])
    def test_tissue_setting_range_is_inclusive(self, slack, scale):
        setting = Scenario(tissue_settings={"orl": {"slack_mm": slack, "stiffness_scale": scale}}).tissue_settings["orl"]
        assert (setting.slack_mm, setting.stiffness_scale) == (slack, scale)

    @pytest.mark.parametrize(
        "gravity", [[NAN, 0.0, -9.81], [0.0, 0.0, INF], [0.0, -INF, 0.0], [0.0, 0.0, -1000.1], [1.0e300, 0.0, 0.0]], ids=str
    )
    def test_non_finite_or_absurd_gravity_is_rejected(self, gravity):
        with pytest.raises(ValidationError):
            Scenario(options={"gravity": gravity})
        with pytest.raises(ValidationError):
            SimOptions(gravity=gravity)

    @pytest.mark.parametrize("gravity", [(0.0, 0.0, 0.0), (0.0, 0.0, -1.62), (3.0, -4.0, 5.0), (0.0, 0.0, -1000.0)], ids=str)
    def test_any_finite_gravity_vector_is_accepted(self, gravity):
        assert Scenario(options={"gravity": list(gravity)}).options.gravity == gravity

    @pytest.mark.parametrize("force", [INF, 1.0e300, 10000.1], ids=str)
    def test_infinite_or_absurd_muscle_force_is_rejected(self, force):
        """+inf を通すとシナリオの JSON 表現（scene の配信）が厳密な JSON でなくなる。"""
        with pytest.raises(ValidationError):
            Scenario(muscle_forces={"edc": force})

    @pytest.mark.parametrize("force", [0.0, 30.0, 500.0])
    def test_muscle_force_above_fmax_is_a_valid_scenario(self, force):
        """上限（fmax）はパラメータに依存するので、シナリオの検査では問わない（エンジンが fmax で頭打ちにする）。"""
        assert Scenario(muscle_forces={"edc": force}).muscle_forces == {"edc": force}

    @pytest.mark.parametrize("value", [NAN, INF, -INF, [NAN, 0.0, 0.0], [0.0, INF, 0.0]], ids=str)
    def test_non_finite_param_override_is_rejected(self, value):
        key = "joint_damping" if isinstance(value, list) else "node_mass"
        with pytest.raises(ValidationError):
            Scenario(param_overrides={key: value})

    def test_string_param_override_is_still_accepted(self):
        assert Scenario(param_overrides={"name": "custom"}).param_overrides == {"name": "custom"}

    @pytest.mark.parametrize("key", sorted(Scenario.model_fields))
    def test_every_valid_scenario_dump_is_strict_json(self, key):
        """受理されたシナリオは必ず厳密な JSON（NaN / Infinity なし）に書き出せる。"""
        scenario = Scenario.model_validate(RICH_SCENARIO)
        dumped = scenario.model_dump(mode="json")
        assert key in dumped
        json.dumps(dumped[key], allow_nan=False)


RICH_SCENARIO = {
    "name": "槌指の検討（往復テスト）",
    "description": "終止腱を 3 mm 延長。「引用符」や: コロン、改行\nも保てること。",
    "param_overrides": {"pip.r_ext": 0.00275, "joint_damping": [0.002, 0.001, 0.0005], "name": "custom"},
    "tissues": ["terminal_tendon", "edc", "joint_viscosity", "lateral_band", "central_slip"],
    "tissue_settings": {"terminal_tendon": {"slack_mm": 3.0}, "orl": {"stiffness_scale": 0.5}},
    "muscle_forces": {"edc": 8.0, "fdp": 0.25},
    "initial_pose_deg": {"mcp": 20.0, "pip": -5.5, "dip": 400.0},
    "initial_velocity_deg_s": {"pip": -120.0},
    "locked_joints_deg": {"mcp": 0.0},
    "options": {"integrator": "discrete", "timestep": 1.0e-4, "gravity": [0.0, 0.0, 0.0]},
}


class TestScenarioSerialisation:
    def test_yaml_round_trip_via_file(self, tmp_path):
        original = Scenario.model_validate(RICH_SCENARIO)
        path = tmp_path / "scenario.yaml"
        path.write_text(original.to_yaml(), encoding="utf-8")
        assert Scenario.from_yaml(path) == original
        assert Scenario.from_yaml(str(path)) == original

    def test_yaml_is_plain_and_keeps_japanese_readable(self):
        text = Scenario.model_validate(RICH_SCENARIO).to_yaml()
        assert "槌指の検討" in text  # \u エスケープにしない
        assert "!!python" not in text  # safe_load で読める素の YAML
        raw = yaml.safe_load(text)
        assert raw["tissues"] == ["joint_viscosity", "edc", "central_slip", "lateral_band", "terminal_tendon"]
        assert raw["options"]["gravity"] == [0.0, 0.0, 0.0]
        assert list(raw)[:2] == ["schema_version", "name"]  # キーの順序は定義順のまま

    def test_yaml_round_trip_is_a_fixed_point(self):
        text = Scenario.model_validate(RICH_SCENARIO).to_yaml()
        assert Scenario.model_validate(yaml.safe_load(text)).to_yaml() == text

    def test_json_round_trip(self, json_strict):
        original = Scenario.model_validate(RICH_SCENARIO)
        assert Scenario.model_validate(json_strict(original.model_dump(mode="json"))) == original
        assert Scenario.model_validate_json(original.model_dump_json()) == original

    @pytest.mark.parametrize(
        ("text", "kind"), [("", "empty"), ("# only a comment\n", "empty"), ("null\n", "empty"), ("- edc\n", "list"), ("3\n", "int")]
    )
    def test_yaml_file_that_is_not_a_mapping_is_rejected(self, tmp_path, text, kind):
        """空のファイルを既定のシナリオとして受け取らない（書き損じや保存の失敗に気付けなくなる）。"""
        path = tmp_path / "bad.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=f"must be a mapping of settings, not {kind}"):
            Scenario.from_yaml(path)

    def test_mapping_without_any_setting_is_the_default_scenario(self, tmp_path):
        path = tmp_path / "defaults.yaml"
        path.write_text("{}\n", encoding="utf-8")
        assert Scenario.from_yaml(path) == Scenario()

    def test_yaml_with_unknown_key_is_rejected(self, tmp_path):
        path = tmp_path / "typo.yaml"
        path.write_text("tissues: [edc]\nmuscle_force: {edc: 1.0}\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            Scenario.from_yaml(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Scenario.from_yaml(tmp_path / "nope.yaml")


# ============================================================================ 同梱シナリオ
BUILTIN = list_scenarios()
BUILTIN_IDS = [s["id"] for s in BUILTIN]


class TestBuiltinScenarios:
    def test_listing(self):
        assert len(BUILTIN) == 8
        assert BUILTIN_IDS == sorted(BUILTIN_IDS)
        assert len(set(BUILTIN_IDS)) == 8
        assert [i[:2] for i in BUILTIN_IDS] == [f"{n:02d}" for n in range(1, 9)]
        for entry in BUILTIN:
            assert set(entry) == {"id", "name", "description"}
            assert entry["name"].strip() and entry["description"].strip()

    def test_unknown_id_raises_key_error(self):
        with pytest.raises(KeyError):
            load_scenario("99_no_such_scenario")
        with pytest.raises(KeyError):
            load_scenario("../scenario")

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_loads_and_matches_listing(self, scenario_id):
        sc = load_scenario(scenario_id)
        listed = next(s for s in BUILTIN if s["id"] == scenario_id)
        assert isinstance(sc, Scenario)
        assert sc.name == listed["name"]
        assert sc.description == listed["description"]

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_is_internally_consistent(self, scenario_id):
        """筋力・調整値は、実際に張り付けてある組織に対するものだけを書いてある。"""
        sc = load_scenario(scenario_id)
        params = resolve_params(sc)
        attached_muscles = {m for t in sc.tissues for m in CATALOG_BY_ID[t].muscles}
        assert set(sc.muscle_forces) <= attached_muscles
        for muscle, force in sc.muscle_forces.items():
            assert 0.0 <= force <= getattr(params, f"fmax_{muscle}")
        assert set(sc.tissue_settings) <= set(sc.tissues)
        assert all(math.isfinite(g) for g in sc.options.gravity)

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_builds(self, scenario_id):
        sc = load_scenario(scenario_id)
        built = build_model(sc)
        assert built.scenario == sc
        assert built.tissue_ids == sc.tissues
        assert built.warnings == []
        assert set(built.muscles) == {m for t in sc.tissues for m in CATALOG_BY_ID[t].muscles}

    @pytest.mark.parametrize("scenario_id", BUILTIN_IDS)
    def test_round_trips_through_yaml_and_json(self, scenario_id, tmp_path, json_strict):
        sc = load_scenario(scenario_id)
        path = tmp_path / f"{scenario_id}.yaml"
        path.write_text(sc.to_yaml(), encoding="utf-8")
        assert Scenario.from_yaml(path) == sc
        assert Scenario.model_validate(json_strict(sc.model_dump(mode="json"))) == sc
        json.dumps(sc.model_dump(mode="json"), allow_nan=False)


class TestScenarioYamlIsReadStrictly:
    """シナリオの YAML は、書き損じを黙って受け取らない読み方をする（PyYAML の既定とは 2 点違う）。"""

    def _file(self, tmp_path, text: str):
        path = tmp_path / "scenario.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("name: a\nname: b\n", "duplicate key 'name'"),
            ("options: {timestep: 1.0e-4}\noptions: {timestep: 2.0e-4}\n", "duplicate key 'options'"),
            ("muscle_forces: {edc: 1.0, edc: 2.0}\n", "duplicate key 'edc'"),
            ("name: [1, 2\n", "not valid YAML"),
            ("name: \"unterminated\n", "not valid YAML"),
            ("name: !!python/object/apply:os.getcwd []\n", "not valid YAML"),
            ("[" * 5000, "nested too deeply|nesting depth"),  # libyaml があれば、読む段階で上限に当たる
            # タグと合わない値。以前は KeyError / AttributeError / TypeError がそのまま漏れて、サーバは 500 を返していた
            ("description: !!bool maybe\n", "not valid YAML"),
            ("name: !!timestamp abc\n", "not valid YAML"),
            ("tissues: !!map [edc, fdp]\n", "not valid YAML: expected a mapping"),
            ("schema_version: !!int 0x10\n", "not valid YAML: expected an integer"),
            ("options: {timestep: !!float abc}\n", "not valid YAML: expected a number"),
            ("schema_version: " + "9" * 5000 + "\n", "not valid YAML: expected an integer"),
            ("name: !" + "T" * 100_000 + " x\n", "not valid YAML"),  # 長いタグ名をエラー文に書き戻さない
            # 「<<」を 2 つ書くと、PyYAML は後のものだけを採る（最初の取り込みが黙って消える）
            ("a: &x {p: 1}\nb: &y {q: 2}\nc: {<<: *x, <<: *y}\n", "duplicate key '<<'"),
            ("- edc\n- fdp\n", "must be a mapping"),
            ("", "must be a mapping"),
            ("just a sentence\n", "must be a mapping"),
        ],
    )
    def test_unreadable_documents_are_value_errors(self, tmp_path, text, message):
        """文法の誤り・同じキーの重複・深すぎる入れ子・マッピングでない文書は、どれも ValueError（1 種類だけ受ければ済む）。"""
        with pytest.raises(ValueError, match=message) as caught:
            Scenario.from_yaml(self._file(tmp_path, text))
        assert len(str(caught.value)) < 300

    def test_recursion_limit_while_reading_is_a_value_error_too(self, monkeypatch):
        """libyaml の無い環境では、深い入れ子を読む途中で Python の再帰の上限に当たる。それも ValueError にする。"""
        import fingersim.model.scenario as module

        def overflowing(text):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(module, "_read_yaml", overflowing)
        with pytest.raises(ValueError, match="not valid YAML: values are nested too deeply"):
            parse_scenario_text("name: x\n")

    def test_merge_keys_still_work(self):
        text = "base: &b {x: 1}\nuse:\n  <<: *b\n  y: 2\n"
        assert parse_scenario_text(text) == {"base": {"x": 1}, "use": {"x": 1, "y": 2}}

    @pytest.mark.parametrize(("length", "keys"), [(3000, 200), (20, 2000)])
    def test_document_that_grows_through_aliases_is_refused_before_validation(self, length, keys):
        """1 つの配列に別名を付けて何千回も参照する文書は、数十 kB でも、検査の段階で参照の数だけ複製される
        （検証での実測: 123 kB の文書で 4 千万個の値、11 秒、385 MB）。書き出したときの値の数に上限を置いて、先に断る。"""
        from fingersim.model.scenario import MAX_SCENARIO_VALUES

        assert length * keys > 3 * MAX_SCENARIO_VALUES
        text = ("param_overrides:\n  k: &a [" + ", ".join(["1.5"] * length) + "]\n"
                + "".join(f"  k{i}: *a\n" for i in range(keys)))
        with pytest.raises(ValueError, match="too large: more than 10000 values"):
            parse_scenario_text(text)

    def test_ordinary_use_of_an_alias_is_fine(self):
        text = "tissue_settings:\n  orl: &soft {stiffness_scale: 0.5}\n  central_slip: *soft\n"
        scenario = Scenario.from_mapping(parse_scenario_text(text))
        assert scenario.tissue_settings["orl"] == scenario.tissue_settings["central_slip"]

    def test_bundled_scenarios_are_far_below_the_size_limit(self):
        from importlib import resources

        from fingersim.model.scenario import MAX_SCENARIO_VALUES, _expanded_size

        for entry in resources.files("fingersim.scenarios").iterdir():
            if entry.name.endswith(".yaml"):
                size = _expanded_size(parse_scenario_text(entry.read_text(encoding="utf-8")), MAX_SCENARIO_VALUES)
                assert size < MAX_SCENARIO_VALUES // 50, (entry.name, size)

    def test_duplicate_key_error_names_the_line(self):
        with pytest.raises(ValueError, match=r"duplicate key 'tissues' \(line 3, column 1\)"):
            parse_scenario_text("tissues: [edc]\nname: x\ntissues: [fdp]\n")

    def test_same_key_in_different_mappings_is_fine(self, tmp_path):
        text = "tissue_settings:\n  central_slip: {slack_mm: 1.0}\n  terminal_tendon: {slack_mm: 1.0}\n"
        scenario = Scenario.from_yaml(self._file(tmp_path, text))
        assert set(scenario.tissue_settings) == {"central_slip", "terminal_tendon"}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("1e-4", 1.0e-4), ("1E-4", 1.0e-4), ("2.0e-4", 2.0e-4), ("0.0002", 2.0e-4), (".0002", 2.0e-4), ("+0.0002", 2.0e-4)],
    )
    def test_numbers_are_read_as_written(self, tmp_path, value, expected):
        """PyYAML（YAML 1.1）は小数点の無い 1e-4 を文字列として読む。ここでは数として読む。"""
        raw = parse_scenario_text(f"options:\n  timestep: {value}\n")
        assert raw["options"]["timestep"] == expected and isinstance(raw["options"]["timestep"], float)
        assert Scenario.from_yaml(self._file(tmp_path, f"options:\n  timestep: {value}\n")).options.timestep == expected

    def test_sexagesimal_and_octal_forms_are_not_numbers_in_disguise(self):
        """PyYAML は 1:30 を 60 進法の 90、010 を 8 進法の 8 と読む。角度や力の欄でそれが起きると、気付けない。"""
        assert parse_scenario_text("initial_pose_deg: {mcp: 1:30}\n") == {"initial_pose_deg": {"mcp": "1:30"}}
        with pytest.raises(ValueError, match="initial_pose_deg.mcp"):
            Scenario.from_mapping(parse_scenario_text("initial_pose_deg: {mcp: 1:30}\n"))
        assert parse_scenario_text("initial_pose_deg: {mcp: 010}\n") == {"initial_pose_deg": {"mcp": 10}}
        assert parse_scenario_text("a: -12\nb: +3\nc: 0\nd: 1_000\n") == {"a": -12, "b": 3, "c": 0, "d": "1_000"}
        special = parse_scenario_text("a: .inf\nb: -.inf\nc: .nan\n")
        assert special["a"] == INF and special["b"] == -INF and math.isnan(special["c"])

    def test_other_scalars_keep_their_meaning(self):
        raw = parse_scenario_text("a: true\nb: null\nc: text\nd: '5'\ne: [1, 2.5]\n")
        assert raw == {"a": True, "b": None, "c": "text", "d": "5", "e": [1, 2.5]}

    def test_bundled_scenarios_read_the_same_as_with_the_plain_loader(self):
        from importlib import resources

        for entry in resources.files("fingersim.scenarios").iterdir():
            if entry.name.endswith(".yaml"):
                text = entry.read_text(encoding="utf-8")
                assert parse_scenario_text(text) == yaml.safe_load(text), entry.name

    def test_what_a_scenario_writes_it_reads_back(self):
        original = Scenario.model_validate(RICH_SCENARIO)
        assert Scenario.from_mapping(parse_scenario_text(original.to_yaml())) == original

    def test_any_mapping_type_is_accepted(self):
        import collections
        import types

        assert Scenario.from_mapping(collections.OrderedDict(name="ordered")).name == "ordered"
        assert Scenario.from_mapping(types.MappingProxyType({"name": "proxy"})).name == "proxy"
        existing = Scenario(name="existing")
        assert Scenario.from_mapping(existing) is existing
        for bad in (None, [], "name: x", 3, [("name", "x")]):
            with pytest.raises(ValueError, match="must be a mapping"):
                Scenario.from_mapping(bad)

    @pytest.mark.parametrize(
        "data",
        [
            {"tissues": ["z" * 5000]},
            {"tissues": [f"{'z' * 200}{i}" for i in range(100)]},
            {"tissue_settings": {"z" * 5000: {}}},
            {"muscle_forces": {"z" * 5000: 1.0}},
            {"param_overrides": {"z" * 5000: 1.0}},
            {"param_overrides": {"z" * 5000: True}},
            {"initial_pose_deg": {"mcp": INF}},
        ],
    )
    def test_refusals_do_not_quote_long_names_back(self, data):
        from fingersim.model.build import ModelBuildError, build_model

        with pytest.raises(ValueError) as caught:  # noqa: PT011  文面の長さを見る（種類は項目ごとに違う）
            build_model(Scenario.from_mapping(data))
        rows = caught.value.errors(include_input=False, include_url=False) if hasattr(caught.value, "errors") else None
        text = "; ".join(str(r["msg"]) for r in rows) if rows else str(caught.value)
        assert "z" * 60 not in text and len(text) < 400
        assert isinstance(caught.value, ValueError) and (rows is not None or isinstance(caught.value, ModelBuildError))



class TestScenarioYamlRoundTrip:
    """書き出したシナリオは、読み戻すと同じシナリオになる（記録した実行の再生は、これに依っている）。"""

    @pytest.mark.parametrize("name", [
        "1e5", "1e-4", "1E5", "+1e3", "-2e-3", "0e0", "08", "09", "0089", "-08", "+09",  # 読むときだけ数に見える文字列
        "yes", "No", "on", "1:30", "0x10", "0o17", "1_000", ".inf", ".nan", "~", "null", "true",  # YAML 1.1 の数や真偽値
        "", " lead", "trail ", "multi\nline\n", "tab\tx", "a\rb", "nel\x85x", "ls\u2028x", "ps\u2029x",
        "日本語　全角", "#hash", "- dash", "a: b", "[x]", "{y}", "'q'", '"dq"', "*alias", "&anchor", "!tag", "<<", "2024-01-01",
    ], ids=repr)
    def test_text_that_looks_like_something_else_comes_back_as_text(self, name):
        scenario = Scenario(name=name, description=name, param_overrides={"note": name} if name else {})
        again = Scenario.from_mapping(parse_scenario_text(scenario.to_yaml()))
        assert again == scenario and type(again.name) is str

    def test_numbers_come_back_bit_for_bit(self):
        scenario = Scenario(options={"timestep": 1.0e-6, "gravity": [1.0e-300, -0.0, 5e-324]}, muscle_forces={"edc": 1.0e-7},
                            initial_pose_deg={"mcp": 123456.789}, param_overrides={"node_mass": 5.0e-7, "lateral_band_pip.dist": [0.01, 0.0038]})
        again = Scenario.from_mapping(parse_scenario_text(scenario.to_yaml()))
        assert again == scenario
        assert math.copysign(1.0, again.options.gravity[1]) == -1.0  # -0.0 の符号も保つ

    def test_output_is_also_read_correctly_by_a_plain_yaml_reader(self):
        """ほかの道具（PyYAML の既定の読み方）で読んでも、同じ値になる。"""
        scenario = load_scenario("04_full_finger").model_copy(update={"name": "1e5"})
        assert Scenario.from_mapping(yaml.safe_load(scenario.to_yaml())) == scenario


class TestScenarioNumbersAreNumbers:
    """シナリオの数の欄は、数だけを受け付ける。真偽値（true → 1.0）や数字の文字列（"5" → 5.0）を数に読み替えない
    （コマンドの引数と同じ扱い。YAML の yes / on は真偽値なので、書き損じが 1 N や 1°として通っていた）。"""

    @pytest.mark.parametrize("patch", [
        {"muscle_forces": {"edc": True}}, {"muscle_forces": {"edc": "5"}},
        {"initial_pose_deg": {"mcp": True}}, {"initial_pose_deg": {"mcp": " 7 "}},
        {"initial_velocity_deg_s": {"pip": False}}, {"locked_joints_deg": {"pip": True}}, {"locked_joints_deg": {"pip": "10"}},
        {"options": {"gravity": [True, False, True]}}, {"options": {"gravity": ["1", "2", "3"]}},
        {"options": {"timestep": "0.0001"}}, {"options": {"timestep": True}},
        {"tissue_settings": {"central_slip": {"slack_mm": True}}}, {"tissue_settings": {"central_slip": {"stiffness_scale": "2"}}},
        {"schema_version": True}, {"schema_version": 1.0}, {"schema_version": "1"},
    ], ids=str)
    def test_booleans_and_numeric_text_are_refused(self, patch):
        with pytest.raises(ValidationError):
            Scenario(**patch)

    def test_whole_numbers_are_accepted_as_numbers(self):
        scenario = Scenario(muscle_forces={"edc": 5}, initial_pose_deg={"mcp": 10}, locked_joints_deg={"pip": 0},
                            options={"gravity": [0, 0, -9], "timestep": 1.0e-4}, tissue_settings={"orl": {"slack_mm": 1, "stiffness_scale": 2}})
        assert scenario.muscle_forces == {"edc": 5.0} and scenario.options.gravity == (0.0, 0.0, -9.0)
        assert all(type(x) is float for x in (*scenario.options.gravity, scenario.muscle_forces["edc"], scenario.initial_pose_deg["mcp"]))

    @pytest.mark.parametrize("text", [
        "options: {gravity: [yes, no, on]}\n", "muscle_forces: {edc: on}\n", "schema_version: yes\n", "schema_version: 1.0\n",
        "muscle_forces: {edc: 1_0}\n", "options: {timestep: 1_0e-5}\n", "initial_pose_deg: {mcp: '7'}\n",
    ])
    def test_the_same_holds_for_yaml(self, text):
        with pytest.raises(ValidationError):
            Scenario.from_mapping(parse_scenario_text(text))

# --------------------------------------------------------------------------- 変異テストで見つかった、検査の抜け
# （コードを 1 か所ずつわざと壊しても全テストが通った箇所。壊すと落ちるテストを足した）
@pytest.mark.parametrize("text", [
    "options: {timestep: 0." + "0" * 500 + "1}\n",
    "muscle_forces: {edc: " + "1" * 401 + ".0}\n",
    "initial_pose_deg: {mcp: !!float " + "9" * 5000 + "}\n",
])
def test_numbers_hundreds_of_digits_long_are_refused_like_long_integers(text):
    """何百桁もある小数は、整数と同じく数として読まない（400 文字まで）。"""
    with pytest.raises(ValueError, match="not valid YAML: expected a number") as caught:
        parse_scenario_text(text)
    assert len(str(caught.value)) < 300


# --------------------------------------------------------------------------- 独立検証で見つかった欠陥の再発防止
def _self_list(n: int) -> str:
    return "&a [" + "0," * n + "*a]"  # 最後の要素が自分自身の配列


def _merge_fan(keys: int, copies: int) -> str:
    return "m: &m {" + ", ".join(f"k{i}: 0" for i in range(keys)) + "}\nl:\n" + "- {<<: *m}\n" * copies


class TestScenarioSizeIsCheckedBeforeItIsBuilt:
    """以前: 値の数の上限（10000）は、値を組み立ててから数えていた。数える処理そのものが、10 kB の文書で 800 MB を
    使い（自分自身を含む配列）、取り込み「<<」で増える文書では、数える前に PyYAML が 4〜18 秒かけて展開していた。"""

    @pytest.mark.parametrize("text", [
        _self_list(20_000), _merge_fan(4000, 1000), _merge_fan(8000, 2000),
        "m0: &m0 {" + ", ".join(f"k{i}: 0" for i in range(4000)) + "}\n" + "".join(f"m{i}: &m{i} {{<<: *m{i - 1}}}\n" for i in range(1, 1000)),
        "a: &a [&b [*a]]\n", "a: &a {k: *a}\n",
    ], ids=["list-in-itself", "merge-fan", "merge-fan-large", "merge-chain", "two-lists-in-each-other", "mapping-in-itself"])
    def test_documents_that_grow_are_refused_without_building_them(self, text, monkeypatch):
        import tracemalloc

        import fingersim.model.scenario as module

        built = []
        construct = module._ScenarioLoader.construct_document
        monkeypatch.setattr(module._ScenarioLoader, "construct_document", lambda self, node: built.append(1) or construct(self, node))
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="the document is too large: more than 10000 values"):
                parse_scenario_text(text)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert built == [], "値を組み立てる前に断る"
        assert peak < 40e6, f"読むのに {peak / 1e6:.0f} MB 使った"

    def test_counting_built_values_stops_at_the_limit(self):
        """組み立てた後の数え直し（JSON や、Python から渡された値のため）も、上限までしか積まない。"""
        import tracemalloc

        from fingersim.model.scenario import _expanded_size

        value: list = [0] * 20_000
        value.append(value)
        tracemalloc.start()
        try:
            assert _expanded_size(value, 10_000) > 10_000
            assert _expanded_size([value] * 5000, 10_000) > 10_000
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 5e6
        assert _expanded_size({"a": [1, 2, 3], "b": {"c": None}}, 100) == 1 + 4 + 3 + 2

    @pytest.mark.parametrize("text", [
        "a: &a [1, 2, 3]\nb: [*a, *a]\n", "x: {y: [1, {z: 2}], w: null}\n", "- 1\n- [2, 3]\n", "name: plain\n",
        "a: &a {p: 1}\nb: {q: *a, r: *a}\nc: [*a]\n",
    ])
    def test_size_before_building_equals_the_size_after_building(self, text):
        """組み立てる前の数え方は、組み立てた後の数え方と同じ値を返す（別名は、参照のたびに数える）。"""
        import fingersim.model.scenario as module

        loader = module._ScenarioLoader(text)
        try:
            node = loader.get_single_node()
            before = module._node_size(node, 10**9)
        finally:
            loader.dispose()
        assert before == module._expanded_size(parse_scenario_text(text), 10**9)

    def test_merged_mappings_are_counted_as_copies(self):
        import fingersim.model.scenario as module

        text = _merge_fan(50, 20)
        loader = module._ScenarioLoader(text)
        try:
            before = module._node_size(loader.get_single_node(), 10**9)
        finally:
            loader.dispose()
        after = module._expanded_size(parse_scenario_text(text), 10**9)
        assert after <= before <= after + 2 * 20 + 2  # 取り込みの印（<<）とその値のぶんだけ多い
        assert parse_scenario_text("base: &b {slack_mm: 1.0}\nuse:\n  <<: *b\n  stiffness_scale: 2\n")["use"] == {"slack_mm": 1.0, "stiffness_scale": 2}

    def test_size_limit_is_exact(self):
        assert len(parse_scenario_text("tissues: [" + ",".join(["edc"] * 9997) + "]")["tissues"]) == 9997  # 全部で 10000 個
        with pytest.raises(ValueError, match="too large"):
            parse_scenario_text("tissues: [" + ",".join(["edc"] * 9998) + "]")
        with pytest.raises(ValueError, match="too large"):
            parse_scenario_text(json.dumps({"tissues": ["edc"] * 9998}))

    def test_running_out_of_memory_while_reading_is_reported_as_too_large(self, monkeypatch):
        import fingersim.model.scenario as module

        def exhausted(text):
            raise MemoryError

        monkeypatch.setattr(module, "_read_yaml", exhausted)
        with pytest.raises(ValueError, match="the document is too large"):
            parse_scenario_text("name: x\n")


class TestScenarioJsonIsReadAsJson:
    """``{`` で始まる文書は、まず JSON として読む。JSON は YAML としても読めるが、同じにならない書き方がある。"""

    def test_characters_outside_the_bmp_written_as_escape_pairs(self):
        """以前: Python の json.dumps が既定で書く形（𠮷 → \\ud842\\udfb7）を、YAML として読んで断っていた。"""
        scenario = Scenario(name="𠮷野 😀", tissues=["edc"])
        text = json.dumps(scenario.model_dump(mode="json"))
        assert "\\ud842\\udfb7" in text and "𠮷" not in text
        assert Scenario.from_mapping(parse_scenario_text(text)) == scenario
        assert parse_scenario_text(json.dumps({"name": "𠮷野 😀"}, ensure_ascii=False)) == {"name": "𠮷野 😀"}

    @pytest.mark.parametrize(("text", "message"), [
        ('{"name": "a", "name": "b"}', "found duplicate key 'name'"),
        ('{"options": {"timestep": 1e-4, "timestep": 2e-4}}', "found duplicate key 'timestep'"),
        ('{"name": "\\ud800"}', "invalid Unicode character escape code"),
        ('{"schema_version": ' + "9" * 5000 + "}", "expected an integer"),
        ('{"a":' * 5000 + "1" + "}" * 5000, "nest"),
    ], ids=["duplicate", "nested-duplicate", "lone-surrogate", "huge-integer", "deep"])
    def test_json_that_is_refused(self, text, message):
        with pytest.raises(ValueError, match="not valid YAML: .*" + message) as caught:
            parse_scenario_text(text)
        assert len(str(caught.value)) < 300

    def test_json_keeps_what_yaml_would_fold(self):
        assert parse_scenario_text('{"name": "a\u0085b"}') == {"name": "a\u0085b"}  # YAML では改行の一種で、空白に畳まれる
        assert parse_scenario_text('\ufeff{"name": "a"}') == {"name": "a"}  # 先頭の BOM は YAML として読む
        assert parse_scenario_text('  \n{"tissues": ["edc"], "options": {"timestep": 1e-4}}') == {"tissues": ["edc"], "options": {"timestep": 1e-4}}

    def test_flow_mappings_that_are_not_json_are_still_yaml(self):
        assert parse_scenario_text("{name: a, tissues: [edc],}") == {"name": "a", "tissues": ["edc"]}
        # NaN / Infinity は JSON の数ではない: YAML として読まれて文字列になり、数の欄の検査で落ちる
        assert parse_scenario_text('{"options": {"timestep": NaN}}') == {"options": {"timestep": "NaN"}}
        with pytest.raises(ValidationError):
            Scenario.from_mapping(parse_scenario_text('{"options": {"timestep": Infinity}}'))


class TestScenarioValuesAreNotReinterpreted:
    @pytest.mark.parametrize("text", [
        "options: {gravity: !!set {2, 1, 0}}\n", "param_overrides: {joint_damping: !!set {0.001, 0.002, 0.003}}\n",
        "name: !!binary MQ==\n", "param_overrides: {joint_damping: [!!binary MQ==, 2, 3]}\n",
        "tissues: !!omap [edc: 1]\n", "tissues: !!pairs [edc: 1]\n",
    ])
    def test_tags_that_scenarios_never_use_are_refused(self, text):
        """以前: 「gravity: !!set {2, 1, 0}」が (0, 1, 2) として読み込まれた（集合は書いた順序を持たない）。"""
        with pytest.raises(ValueError, match=r"not valid YAML: the tag !!(set|binary|omap|pairs) is not used in scenario files \(line 1"):
            parse_scenario_text(text)

    @pytest.mark.parametrize("value", [
        ["0.002", "0.001", "0.0005"], [" 2 ", 2, 3], [None, 2, 3], [[1], 2, 3], {0.001, 0.002, 0.003}, {"a": 1}, None, b"1",
    ], ids=["quoted", "padded", "null", "nested", "set", "mapping", "none", "bytes"])
    def test_override_values_are_numbers_or_lists_of_numbers(self, value):
        """以前: 配列の中の数字の文字列（'0.002'）が数として読み込まれた（スカラの '1e-3' は断るのに）。"""
        with pytest.raises(ValidationError) as caught:
            Scenario(param_overrides={"joint_damping": value})
        errors = caught.value.errors()
        assert len(errors) == 1, "理由は 1 つにまとめる（型の候補ごとに 3 つ並べない）"
        assert errors[0]["loc"] == ("param_overrides",) and "joint_damping must be a number or a list of numbers" in errors[0]["msg"]

    def test_override_values_that_are_accepted(self):
        import numpy as np

        scenario = Scenario(param_overrides={"joint_damping": [1, 0.001, np.float64(0.0005)], "node_mass": 1})
        assert scenario.param_overrides == {"joint_damping": [1.0, 0.001, 0.0005], "node_mass": 1.0}
        with pytest.raises(ValidationError):
            Scenario(param_overrides={"node_mass": np.bool_(True)})

    @pytest.mark.parametrize("value", [{2, 1, 0}, frozenset({0.0, 1.0, 2.0}), "abc", {"x": 0}, 9.81])
    def test_gravity_must_be_an_ordered_list(self, value):
        with pytest.raises(ValidationError, match="gravity must be a list of 3 numbers"):
            SimOptions(gravity=value)
        assert SimOptions(gravity=[0, 0, -1]).gravity == (0.0, 0.0, -1.0)

    @pytest.mark.parametrize("key", ["pp.__class__", "pip.__doc__", "pp.__dict__", "joint_damping.real", "mcp.__init__"])
    def test_override_names_are_matched_against_the_fields_only(self, key):
        """以前: 「pp.__class__」が「ある項目」とみなされ、Python の内部のエラー文
        （Segment.__init__() got an unexpected keyword argument）がそのまま出ていた。"""
        with pytest.raises(ValueError, match="unknown parameter: ") as caught:
            default_params().with_overrides({key: 1})
        assert "__init__()" not in str(caught.value) and "keyword" not in str(caught.value)


class TestErrorTextsOfTheReader:
    @pytest.mark.parametrize(("text", "message"), [
        ("name: \x1b[31m\n", r"control characters are not allowed \(character 7\)"),
        ("a: &x 1\nb: &x 2\nc: *x\n", r"found duplicate anchor; first occurrence: second occurrence \(line 2, column 4\)"),
        ("a: 1\n---\nb: 2\n", r"expected a single document in the stream: but found another document \(line 2, column 1\)"),
        ("name: [1, 2\n", r"while parsing a flow sequence: did not find expected ',' or '\]' \(line 2, column 1\)"),
    ], ids=["control-character", "duplicate-anchor", "two-documents", "unclosed"])
    def test_message_says_what_and_where(self, text, message):
        """以前: 「invalid YAML」（位置なし）、「second occurrence」「but found another document」（何の話か分からない）。
        libyaml が無い環境では文面が少し違うので、libyaml のあるときだけ文面まで確かめる。"""
        with pytest.raises(ValueError, match="not valid YAML: ") as caught:
            parse_scenario_text(text)
        assert "\n" not in str(caught.value) and "\x1b" not in str(caught.value) and len(str(caught.value)) < 300
        if hasattr(yaml, "CSafeLoader"):
            assert __import__("re").search(message, str(caught.value)), str(caught.value)

    def test_model_that_mujoco_cannot_compile_is_reported_on_one_line(self):
        """以前: MuJoCo のコンパイルエラー（理由と、どの要素かの 2 行）が、改行つきのまま応答やログに出ていた。"""
        with pytest.raises(ModelBuildError, match="MuJoCo compile failed: ") as caught:
            build_model(Scenario(tissues=["edc"], param_overrides={"node_mass": 1.0e-300}))
        text = str(caught.value)
        assert "\n" not in text and "; " in text and "node_H" in text



# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_json_after_leading_blank_lines_is_still_read_as_json():
    """先頭に空行や字下げがあっても、「{」で始まる文書は JSON として読む（YAML として読むと、𠮷 を 2 つに分けた
    書き方は誤りになり、U+0085 は空白に畳まれる）。"""
    assert parse_scenario_text('\n  {"name": "\\ud842\\udfb7"}') == {"name": "𠮷"}
    assert parse_scenario_text('\r\n\t{"name": "a\u0085b"}') == {"name": "a\u0085b"}


def test_duplicate_json_key_is_cut_and_escaped_in_the_message():
    """JSON の重複キーも、YAML の重複キーと同じく、先頭 40 文字だけを、制御文字を書き換えて載せる。"""
    key = json.dumps("k\x1b[31m" + "x" * 5000)
    with pytest.raises(ValueError, match="not valid YAML: found duplicate key 'k") as caught:
        parse_scenario_text("{" + key + ": 1, " + key + ": 2}")
    assert len(str(caught.value)) < 120 and "\x1b" not in str(caught.value)


@pytest.mark.parametrize("value", [10**1001, -(10**2000), [1, 10**1001, 3], (0.001, 0.002, 10**400)],
                         ids=["scalar", "negative", "in-a-list", "in-a-tuple"])
def test_override_integers_that_no_float_can_hold_are_refused_with_one_reason(value):
    """小数にできない桁数の整数は、スカラでも配列の中でも「out of range」の 1 つの理由で断る。"""
    with pytest.raises(ValidationError) as caught:
        Scenario(param_overrides={"joint_damping": value})
    errors = caught.value.errors()
    assert len(errors) == 1 and errors[0]["loc"] == ("param_overrides",)
    assert "joint_damping is out of range" in errors[0]["msg"] and len(str(caught.value)) < 1000


def test_override_values_are_strict_whatever_kind_of_mapping_carries_them():
    """上書きの値の検査は、dict に限らず、どのマッピングにも働く。"""
    import types

    for carrier in (dict, types.MappingProxyType):
        with pytest.raises(ValidationError, match="joint_damping must be a number or a list of numbers"):
            Scenario(param_overrides=carrier({"joint_damping": ["0.002", "0.001", "0.0005"]}))


def test_override_name_in_the_refusal_is_cut():
    """断る理由に載せる上書きの名前は、先頭 40 文字まで（理由の文そのものを短く保つ）。"""
    with pytest.raises(ValidationError) as caught:
        Scenario(param_overrides={"k" * 5000: [None]})
    (error,) = caught.value.errors()
    assert error["msg"].endswith("must be a number or a list of numbers") and len(error["msg"]) < 100


def test_unknown_nested_override_name_is_cut():
    """入れ子の名前（pp.xxx）が未知のときも、名前は 40 文字までで切って載せる（先頭の部分が未知のときと同じ）。"""
    for key in ("x" * 5000, "pp." + "x" * 5000):
        with pytest.raises(ValueError, match="unknown parameter: ") as caught:
            default_params().with_overrides({key: 1.0})
        assert len(str(caught.value)) < 80


def test_compile_error_in_the_second_pass_is_reported_on_one_line_too(monkeypatch):
    """モデルは 2 回コンパイルする（自然長を入れる前と後）。2 回目のエラーも 1 行にする。"""
    import mujoco

    compile_spec, calls = mujoco.MjSpec.compile, []

    def second_fails(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("Error: mass and inertia of moving bodies must be larger than mjMINVAL\nElement name 'node_H', id 5")
        return compile_spec(self, *args, **kwargs)

    monkeypatch.setattr(mujoco.MjSpec, "compile", second_fails)
    with pytest.raises(ModelBuildError, match="MuJoCo compile failed: ") as caught:
        build_model(Scenario(tissues=["edc"]))
    assert len(calls) == 2 and "\n" not in str(caught.value) and "larger than mjMINVAL; Element name 'node_H'" in str(caught.value)


def test_override_lists_may_be_tuples():
    """Python から渡す場合、数の並びはタプルでもよい（配列と同じ扱い。中の値の検査も同じ）。"""
    scenario = Scenario(param_overrides={"joint_damping": (0.002, 0.001, 0.0005)})
    assert scenario.param_overrides == {"joint_damping": [0.002, 0.001, 0.0005]}
    assert resolve_params(scenario).joint_damping == (0.002, 0.001, 0.0005)
    with pytest.raises(ValidationError, match="joint_damping must be a number or a list of numbers"):
        Scenario(param_overrides={"joint_damping": ("0.002", 0.001, 0.0005)})


def test_counting_built_values_does_not_stack_a_container_that_is_already_over_the_limit():
    """入れ物は、中身を積む前に個数を数える: 上限を超える入れ物は、中身を 1 つも積まない（200 万個の配列でも、
    数えるのに使うメモリは増えない）。上の検査の 2 万個では、積んでも 0.2 MB で、5 MB の上限に掛からない。"""
    import tracemalloc

    from fingersim.model.scenario import _expanded_size

    value: list = [0] * 2_000_000
    value.append(value)
    table = dict.fromkeys(range(1_000_000), 0)
    tracemalloc.start()
    try:
        assert _expanded_size(value, 10_000) > 10_000
        assert _expanded_size(table, 10_000) > 10_000
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1e6, f"数えるのに {peak / 1e6:.1f} MB 使った"


def test_compile_error_text_is_safe_to_print(monkeypatch):
    """MuJoCo のコンパイルエラーの文は、制御文字（ESC、NUL、文字の向きを変える印）を書き換えてから載せる。"""
    import mujoco

    def failing(self, *args, **kwargs):
        raise ValueError("Error: bad \x1b[31mvalue\x00\nElement name 'a\u202eb', id 5")

    monkeypatch.setattr(mujoco.MjSpec, "compile", failing)
    with pytest.raises(ModelBuildError) as caught:
        build_model(Scenario(tissues=["edc"]))
    assert str(caught.value) == "MuJoCo compile failed: Error: bad \\x1b[31mvalue\\x00; Element name 'a\\u202eb', id 5"


def test_json_saved_with_a_byte_order_mark_is_read_as_json_too(tmp_path):
    """BOM 付きで保存した JSON（Windows のメモ帳や PowerShell の既定）も、JSON として読む。"""
    assert parse_scenario_text('\ufeff{"name": "\\ud842\\udfb7"}') == {"name": "𠮷"}
    assert parse_scenario_text('\ufeff{"name": "a\u0085b"}') == {"name": "a\u0085b"}
    with pytest.raises(ValueError, match="^not valid YAML: found duplicate key 'name'$"):
        parse_scenario_text('\ufeff{"name": "a", "name": "b"}')
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"name": "𠮷", "tissues": ["edc"]}).encode("ascii"))
    assert Scenario.from_yaml(path).name == "𠮷"
    assert parse_scenario_text("\ufeffname: a\n") == {"name": "a"}  # YAML の BOM は、これまでどおり読み飛ばす


# =========================================================================== 2 回目の独立検証で見つかった欠陥の再発防止
def test_node_that_is_referenced_thousands_of_times_is_walked_once():
    """別名で何千回も参照されるマッピングは、最初の 1 回だけ中身を数え、あとは覚えた値を使う。以前は、参照の
    たびに中身を並べ直していた（49 kB の文書で 7.5 秒、256 kB で 400 秒。その間、配信もシミュレーションも止まった）。
    経過時間ではなく、マッピングの中身をたどった回数で確かめる。"""
    from fingersim.model import scenario as module

    class Counted(list):
        walks = 0

        def __iter__(self):
            type(self).walks += 1
            return super().__iter__()

    text = "a: &a {" + ", ".join(f"k{i}: 0" for i in range(2000)) + "}\nb: [" + ", ".join(["*a"] * 3000) + "]\n"
    root = yaml.compose(text, Loader=module._ScenarioLoader)
    shared = root.value[0][1]
    assert isinstance(shared, yaml.MappingNode) and len(shared.value) == 2000
    shared.value = Counted(shared.value)
    assert module._node_size(root, 10_000) == 10_001
    assert Counted.walks <= 2, f"参照のたびに中身を並べ直している（{Counted.walks} 回）"


@pytest.mark.parametrize("text", ["{" + "a," * 131_000 + "}", "[" + "1," * 131_000 + "]", "- 1\n" * 65_000,
                                  "a: &a {" + ",".join(["?"] * 60_000) + "}\nb: [" + ",".join(["*a"] * 40_000) + "]\n"],
                         ids=["flow-mapping", "flow-sequence", "block-sequence", "alias-of-a-large-mapping"])
def test_document_packed_with_values_is_refused_before_its_nodes_are_built(text):
    """値をびっしり並べた 256 kB の文書は、ノードを作る前に（書かれている値を 1 万個数えたところで）断る。
    以前はノードを全部作ってから数えていたので、断るまでに 1 秒と 100 MB を使った。"""
    import tracemalloc

    assert 200_000 < len(text) <= 262_144
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="^the document is too large"):
            parse_scenario_text(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8e6, f"断るまでに {peak / 1e6:.0f} MB 使った"


def test_counting_written_values_never_refuses_a_document_that_fits():
    """書かれている値の数は、書き下したときの値の数を超えない: 上限ちょうどの文書は、これまでどおり読める。"""
    from fingersim.model.scenario import MAX_SCENARIO_VALUES

    exact = "[" + ", ".join(["0"] * (MAX_SCENARIO_VALUES - 1)) + "]"  # 配列 1 + 中身 9999 = 1 万個
    assert len(parse_scenario_text(exact)) == MAX_SCENARIO_VALUES - 1
    with pytest.raises(ValueError, match="^the document is too large"):
        parse_scenario_text("[" + ", ".join(["0"] * MAX_SCENARIO_VALUES) + "]")
    pairs = "{" + ", ".join(f"k{i}: 0" for i in range((MAX_SCENARIO_VALUES - 1) // 2)) + "}"  # 1 + 2 × 4999 = 9999 個
    assert len(parse_scenario_text(pairs)) == (MAX_SCENARIO_VALUES - 1) // 2
    shared = "a: &a [1, 2, 3]\nb: [" + ", ".join(["*a"] * 2000) + "]\n"  # 書かれているのは 2 千個余り、書き下すと 8 千個余り
    assert len(parse_scenario_text(shared)["b"]) == 2000


@pytest.mark.parametrize(("text", "reason"), [
    ('{"muscle_forces": {"edc": 4.' + "0" * 5000 + "}}", "expected a number"),
    ('{"schema_version": ' + "1" * 500 + "}", "expected an integer"),
], ids=["float", "integer"])
def test_json_numbers_hundreds_of_digits_long_are_refused_like_yaml_numbers(text, reason):
    """JSON として読む文書でも、400 文字を超える数は断る（YAML として読むときと同じ理由になる）。"""
    with pytest.raises(ValueError, match=f"^not valid YAML: {reason} ") as caught:
        parse_scenario_text(text)
    assert len(str(caught.value)) < 120
    assert parse_scenario_text('{"a": 1.' + "0" * 300 + "}") == {"a": 1.0}


@pytest.mark.parametrize("text", ["name: 2001-13-41\n", "a: 2001-02-30\n", "description: 2001-01-01 00:00:00 +99:00\n"])
def test_value_that_looks_like_a_date_but_is_not_one_is_refused_in_the_readers_own_words(text):
    """以前は PyYAML の内部の文（month must be in 1..12、datetime.timedelta(days=4, …)）がそのまま出ていた。"""
    with pytest.raises(ValueError) as caught:
        parse_scenario_text(text)
    assert str(caught.value) == "not valid YAML: a value could not be read (it looks like a date or a number, but is not one)"


def test_position_of_a_control_character_is_counted_in_characters():
    """文書に書けない文字の位置は、文字数で示す。libyaml は UTF-8 のバイト数で数えるので、日本語の後ろでは
    位置がずれていた（「name: 日本語」の直後の ESC は 10 文字目なのに、16 と出ていた）。"""
    with pytest.raises(ValueError, match=r"\(character 10\)$"):
        parse_scenario_text("name: 日本語\x1b\n")
    with pytest.raises(ValueError, match=r"\(character 7\)$"):
        parse_scenario_text("name: \x07\n")


def test_text_with_a_lone_surrogate_is_refused_in_the_readers_own_words():
    """Python から渡した文字列に、対になっていないサロゲートがある場合（ファイルや HTTP からは来ない）。"""
    for text in ("name: \ud800x\n", "\ud800"):
        with pytest.raises(ValueError, match="^not valid YAML: ") as caught:
            parse_scenario_text(text)
        assert "codec" not in str(caught.value)


def test_name_override_must_be_text():
    """パラメータ一式の名前（name）だけは文字列を書ける。数や配列を書いたときに、その表記（'5.0'、'[1.0, 2.0]'）を
    名前として受け取らない。"""
    assert default_params().with_overrides({"name": "my hand"}).name == "my hand"
    for value in (5, 5.0, [1, 2]):
        with pytest.raises(ValueError, match="^name must be text$"):
            default_params().with_overrides({"name": value})
    # シナリオでは、検証の段階で同じ文面で断る。真偽値や null を書いたときに「数にせよ」と言わない
    # （言われたとおり数にすると、今度は「文字列にせよ」と断られることになる）
    for value in (5, 5.0, [1, 2], True, False, None, {"a": 1}):
        with pytest.raises(ValidationError) as caught:
            Scenario(param_overrides={"name": value})
        reasons = [error["msg"] for error in caught.value.errors()]
        assert reasons == ["Value error, name must be text"], value
    assert build_model(Scenario(param_overrides={"name": "my hand"})).params.name == "my hand"
    with pytest.raises(ValidationError, match="must be a number, not a boolean"):  # ほかの欄の文面は変わらない
        Scenario(param_overrides={"node_mass": True})


def test_override_name_that_ends_with_a_dot_is_an_unknown_parameter():
    """「pp.」のような書きかけの名前。以前は「pp..length, pp..mass, …」と、点が 2 つ並んだ案内が出ていた。"""
    with pytest.raises(ValueError, match=r"^unknown parameter: pp\.$"):
        default_params().with_overrides({"pp.": 1.0})
    with pytest.raises(ValueError, match=r"must be overridden per field \(pp\.length, pp\.mass, "):
        default_params().with_overrides({"pp": 1.0})


def test_deep_nesting_is_refused_without_reading_ten_thousand_levels(monkeypatch):
    """入れ子の深さは、値の数とは別に数えて断る。純 Python の読み手（libyaml の無い環境）は、深い入れ子の字句解析に
    深さの 2 乗の手間が掛かるので、値の数の上限（1 万段）まで読ませると、240 kB の「[[[[…」を断るのに 18 秒掛かった。
    経過時間ではなく、読み取ったイベントの数で確かめる。純 Python の読み手に差し替えて行う。"""
    from fingersim.model import scenario as module

    pure = type("Pure", (yaml.SafeLoader,), {
        "yaml_constructors": dict(module._ScenarioLoader.yaml_constructors),
        "yaml_implicit_resolvers": dict(module._ScenarioLoader.yaml_implicit_resolvers),
    })
    read = []
    get_event = pure.get_event
    monkeypatch.setattr(pure, "get_event", lambda self: read.append(1) or get_event(self))
    monkeypatch.setattr(module, "_ScenarioLoader", pure)
    monkeypatch.setattr(module, "_MAX_DEPTH", 50)
    assert parse_scenario_text("[" * 50 + "]" * 50) == eval("[" * 50 + "]" * 50)  # noqa: S307  上限ちょうどは読める
    read.clear()
    with pytest.raises(ValueError, match="^not valid YAML: values are nested too deeply$"):
        parse_scenario_text("[" * 400)
    assert len(read) <= 60, f"断るまでに {len(read)} 個のイベントを読んだ"


def test_depth_limit_is_not_below_what_either_reader_accepts():
    """libyaml は 1000 段を超える入れ子を自分で断り、純 Python の読み手は 500 段足らずで再帰の上限に達する。
    上限はそれより浅くしない（これまで読めていた文書を断らない）。純 Python の読み手では、読めない深さ（500 段超）まで
    進ませない: 999 段の入れ子を 10 個並べた 20 kB の文書は、1 万個の値を数え終わるまでに 7〜10 秒掛かった。"""
    assert scenario_module._MAX_DEPTH >= (1000 if hasattr(yaml, "CSafeLoader") else 500)
    assert parse_scenario_text("[" * 200 + "]" * 200) is not None


# ---------------------------------------------------------------- 最終の独立検証で見つかった、検査の抜け


@pytest.mark.parametrize("text", [
    "[" + ",".join(["0"] * MAX_SCENARIO_VALUES) + "]",   # 1 list + 10000 numbers: exactly one written value too many
    "[&a 0," + ",".join(["*a"] * 87_000) + "]",          # 260 kB of aliases
    "[" + ",".join(["{}"] * 87_000) + "]",               # 260 kB of empty mappings
    "[" + ",".join(["[]"] * 87_000) + "]",               # 260 kB of empty lists
], ids=["one-value-over-the-limit", "aliases", "empty-mappings", "empty-lists"])
def test_document_over_the_limit_is_refused_before_its_nodes_are_built(text, monkeypatch):
    """Kills: the first pass does not count aliases / does not count mapping starts / refuses one value late
    (``written > MAX + 1``) / refuses at twice the limit.  The written values are counted exactly: aliases and the starts
    of mappings and lists count, and the 10001st written value stops the reader before the node tree is built."""
    built = []
    get_single_node = scenario_module._ScenarioLoader.get_single_node
    monkeypatch.setattr(scenario_module._ScenarioLoader, "get_single_node", lambda self: built.append(1) or get_single_node(self))
    with pytest.raises(ValueError, match="^the document is too large"):
        parse_scenario_text(text)
    assert built == [], "the node tree was built although the document has more than 10000 written values"


def test_document_with_exactly_the_limit_of_written_values_reaches_the_second_pass(monkeypatch):
    """Companion of the test above (the first pass must not refuse one value early)."""
    built = []
    get_single_node = scenario_module._ScenarioLoader.get_single_node
    monkeypatch.setattr(scenario_module._ScenarioLoader, "get_single_node", lambda self: built.append(1) or get_single_node(self))
    assert len(parse_scenario_text("[" + ",".join(["0"] * (MAX_SCENARIO_VALUES - 1)) + "]")) == MAX_SCENARIO_VALUES - 1
    assert built == [1]


def test_depth_is_the_depth_of_nesting_not_the_number_of_lists_and_mappings():
    """Kills: the depth is never decreased when a list or a mapping ends (a document with more than 1000 lists or
    mappings, none of them nested deeper than 2, was refused as 'nested too deeply')."""
    assert parse_scenario_text("[" + ",".join(["[]"] * 2000) + "]") == [[] for _ in range(2000)]
    block = "a:\n" + "".join(f"  k{i}: {{}}\n" for i in range(1500)) + "b:\n" + "- [0]\n" * 1500
    assert parse_scenario_text(block) == {"a": {f"k{i}": {} for i in range(1500)}, "b": [[0] for _ in range(1500)]}


@pytest.mark.parametrize("text", [
    "name: a\n",                                                   # accepted
    "",                                                            # empty document
    "a: [\n",                                                      # syntax error (first pass)
    "[" + "0," * 20_000 + "]",                                     # too many written values (first pass)
    "a: *x\n",                                                     # undefined alias (second pass, while composing)
    "a: &a [1, 2]\nb: [" + ",".join(["*a"] * 6000) + "]\n",        # too many values once written out (node count)
    "a: 2001-13-41\n",                                             # a value that cannot be built
    "a: 1\na: 2\n",                                                # duplicate key (while building)
], ids=["accepted", "empty", "syntax-error", "too-many-written", "undefined-alias", "too-many-nodes", "bad-date", "duplicate-key"])
def test_every_loader_the_reader_creates_is_disposed(text, monkeypatch):
    """Kills: the first loader is not disposed before the second one is created / nothing is disposed in ``finally``."""
    created, disposed = [], []
    init, dispose = scenario_module._ScenarioLoader.__init__, scenario_module._ScenarioLoader.dispose

    def counted_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        created.append(self)  # kept alive, so that no two loaders can share an id

    def counted_dispose(self):
        disposed.append(id(self))
        dispose(self)

    monkeypatch.setattr(scenario_module._ScenarioLoader, "__init__", counted_init)
    monkeypatch.setattr(scenario_module._ScenarioLoader, "dispose", counted_dispose)
    try:
        parse_scenario_text(text)
    except ValueError:
        pass
    assert created, "no loader was created"
    assert {id(loader) for loader in created} == set(disposed), f"{len(created)} created, {len(set(disposed))} disposed"


def test_only_one_leading_byte_order_mark_is_removed():
    """Kills: every leading byte order mark is removed (``lstrip``).  With two marks the document is no longer read as
    JSON, so the pair of escapes is not turned into one character."""
    text = "\ufeff\ufeff" + '{"name": "\\ud83d\\ude00"}'
    try:
        value = parse_scenario_text(text)
    except ValueError as e:
        assert str(e).startswith("not valid YAML: ")  # libyaml: a pair of surrogate escapes is not valid YAML
    else:
        assert value != {"name": "\U0001f600"}  # pure-Python reader: reads the two escapes one by one
    assert parse_scenario_text("\ufeff" + '{"name": "\\ud83d\\ude00"}') == {"name": "\U0001f600"}


@pytest.mark.parametrize(("literal", "value"), [
    ("1" * 400, int("1" * 400)),
    ("-" + "1" * 399, -int("1" * 399)),
    ("1." + "0" * 398, 1.0),
    ("0." + "0" * 394 + "1e+3", float("0." + "0" * 394 + "1e+3")),
], ids=["integer", "negative-integer", "float", "float-with-exponent"])
def test_json_number_of_exactly_400_characters_is_read(literal, value):
    """Kills: the limit for JSON integers / floats is 399 characters."""
    assert len(literal) == 400
    result = parse_scenario_text('{"a": ' + literal + "}")
    assert result == {"a": value} and type(result["a"]) is type(value)
    assert parse_scenario_text('{"a": [' + literal + "]}") == {"a": [value]}
    # read by the JSON reader, not by the YAML reader after a refusal: a pair of escapes is one character only in JSON
    assert parse_scenario_text('{"name": "\\ud83d\\ude00", "a": ' + literal + "}") == {"name": "\U0001f600", "a": value}


@pytest.mark.parametrize(("literal", "reason"), [
    ("1" * 401, "expected an integer"),
    ("-" + "1" * 400, "expected an integer"),
    ("1." + "0" * 399, "expected a number"),
    ("1" + "0" * 397 + "e-1", "expected a number"),
], ids=["integer", "negative-integer", "float", "float-with-exponent"])
def test_json_number_of_401_characters_is_refused(literal, reason):
    """Kills: the limit for JSON integers is 401 characters / the limit for JSON floats is 401 or 4000 characters."""
    assert len(literal) == 401
    with pytest.raises(ValueError, match=f"^not valid YAML: {reason} "):
        parse_scenario_text('{"a": ' + literal + "}")
    with pytest.raises(ValueError, match=f"^not valid YAML: {reason} "):
        parse_scenario_text('{"a": {"b": [0, ' + literal + "]}}")


def test_document_with_many_directives_is_refused_before_it_is_parsed(monkeypatch):
    """libyaml は %TAG 指令を、数の 2 乗の手間で調べる（256 kB に収まる 2 万行で 1.7 秒。その間はシミュレーションも
    応答も止まる）。シナリオに指令は要らないので、行頭が % の行が 100 を超える文書は、読み手を作る前に断る。"""
    created = []
    init = scenario_module._ScenarioLoader.__init__
    monkeypatch.setattr(scenario_module._ScenarioLoader, "__init__", lambda self, *a, **k: created.append(1) or init(self, *a, **k))
    many = "".join(f"%TAG !t{i}! tag:example.com,2000:{i}/\n" for i in range(101)) + "---\nname: a\n"
    for text in (many, many.replace("\n", "\r\n"), many.replace("\n", "\r"), "\ufeff" + many,
                 "%TAG !a! !\n" * 20000 + "---\nname: a\n"):
        with pytest.raises(ValueError, match="^not valid YAML: too many directives"):
            parse_scenario_text(text)
    assert created == []


def test_document_with_a_few_directives_is_still_read():
    """指令そのものは断らない（%YAML と、少数の %TAG）。行頭以外の % は数えない。"""
    assert parse_scenario_text("%YAML 1.1\n---\nname: a\n") == {"name": "a"}
    hundred = "".join(f"%TAG !t{i}! tag:example.com,2000:{i}/\n" for i in range(100)) + "---\nname: a\n"
    assert parse_scenario_text(hundred) == {"name": "a"}
    percent = {"name": "50 % of force", "description": " ".join(["100%"] * 500), "tissues": ["%a"] * 300}
    assert parse_scenario_text(yaml.safe_dump(percent, width=40)) == percent
    assert parse_scenario_text(json.dumps(percent, indent=0)) == percent
