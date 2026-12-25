"""組織カタログ: 利用者が 1 つずつ「張り付ける」ことのできる組織の定義。

各組織は SpecBuilder の部品（ノード・ドラム・弦・索・筋）を呼ぶ ``build`` 関数を持つ。
モデルは常にカタログ順（CATALOG_ORDER）で組み立てるので、同じ組織集合からは
張り付けた順番に関係なく同一のモデルが得られる。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .builder import MM, SpecBuilder, StringInfo
from .params import FingerParams
from .text import brief_names


@dataclass(frozen=True)
class TissueConfig:
    """組織ごとの調整値（シナリオで指定）。"""

    slack_mm: float = 0.0  # 自然長の上乗せ（正 = 延長・弛緩、負 = 短縮・予張力）
    stiffness_scale: float = 1.0


@dataclass(frozen=True)
class TissueDef:
    id: str
    label_ja: str
    label_en: str
    group: str  # "muscle" | "aponeurosis" | "ligament" | "joint"
    description_ja: str
    build: Callable[[SpecBuilder, TissueConfig], None]
    color: tuple[float, float, float, float] = (0.8, 0.2, 0.2, 1.0)
    tunable: tuple[str, ...] = ("slack_mm", "stiffness_scale")
    sources: tuple[str, ...] = ()
    muscles: tuple[str, ...] = field(default_factory=tuple)  # この組織が持つ筋（張力スライダ）


C_EXT = (0.86, 0.25, 0.22, 1.0)
C_BAND = (0.93, 0.55, 0.15, 1.0)
C_FLEX = (0.20, 0.45, 0.85, 1.0)
C_LIG = (0.25, 0.65, 0.45, 1.0)
C_INT = (0.60, 0.35, 0.75, 1.0)


# ---------------------------------------------------------------------------- ノード
def _node_h(b: SpecBuilder) -> str:
    x0, lo, hi = b.p.node_h
    return b.node("H", "pp", x0, lo, hi, b.p.rail_z_pp, rein_stiffness=b.p.k_rein)


def _node_b(b: SpecBuilder) -> str:
    x0, lo, hi = b.p.node_b
    return b.node("B", "pp", x0, lo, hi, b.p.rail_z_pp, rein_stiffness=b.p.k_rein)


def _node_t(b: SpecBuilder) -> str:
    x0, lo, hi = b.p.node_t
    return b.node("T", "mp", x0, lo, hi, b.p.rail_z_mp, rein_stiffness=b.p.k_rein)


def _ext_drum(b: SpecBuilder, joint: str):
    jg = b.p.joint(joint)
    return b.drum(f"{joint}_ext", joint, "dorsal", jg.r_ext, jg.ext_advance_deg)


def _cable(b: SpecBuilder, cfg: TissueConfig, tissue: str, name: str, path, k: float, color, *, ref_mass: float,
           rest_pose_deg: dict[str, float] | None = None) -> None:
    k_eff = k * cfg.stiffness_scale
    b.add_string(
        StringInfo(
            name=name, tissue=tissue, kind="cable", path=tuple(path), stiffness=k_eff,
            damping=b.critical_damping(k_eff, ref_mass), slack=cfg.slack_mm * MM,
            rest_pose_deg=dict(rest_pose_deg or {}), rgba=color,
        )
    )


def _muscle(b: SpecBuilder, tissue: str, name: str, path, fmax: float, color) -> None:
    """筋 = 能動張力（スライダで与える力源）+ 受動弾性（基準姿勢で ``tone`` を出す引っ張り専用ばね）。"""
    p = b.p
    tone = getattr(p, f"tone_{name}")
    b.add_string(
        StringInfo(
            name=name, tissue=tissue, kind="muscle", path=tuple(path), fmax=fmax, rgba=color, width=0.8 * MM,
            stiffness=p.muscle_k_passive, damping=p.muscle_damping, tone=tone,
            slack=-tone / p.muscle_k_passive if p.muscle_k_passive > 0 else 0.0,
        )
    )


# ---------------------------------------------------------------------------- 筋
def _build_edc(b: SpecBuilder, cfg: TissueConfig) -> None:
    h = _node_h(b)
    drum = _ext_drum(b, "mcp")
    origin = b.joint_site("edc_o", "mcp", "prox", b.p.edc_origin)
    _muscle(b, "edc", "edc", [("site", h), *b.spool(drum), ("site", origin)], b.p.fmax_edc, C_EXT)


def _build_intrinsic(b: SpecBuilder, cfg: TissueConfig) -> None:
    node = _node_b(b)
    via = b.joint_site("int_via", "mcp", "dist", b.p.intrinsic_mcp.dist)
    origin = b.joint_site("int_o", "mcp", "prox", b.p.intrinsic_mcp.prox)
    _muscle(b, "intrinsic", "intrinsic", [("site", node), ("site", via), ("site", origin)], b.p.fmax_intrinsic, C_INT)


def _build_fdp(b: SpecBuilder, cfg: TissueConfig) -> None:
    p = b.p
    path = [  # 筋の経路は停止 -> 起始の順に並べる（描画で起始側に張力の矢印を置くため）
        ("site", b.joint_site("fdp_ins", "dip", "dist", p.fdp_dip.dist)),
        ("site", b.joint_site("fdp_mp2", "dip", "prox", p.fdp_dip.prox)),
        ("site", b.joint_site("fdp_mp1", "pip", "dist", p.fdp_pip.dist)),
        ("site", b.joint_site("fdp_pp2", "pip", "prox", p.fdp_pip.prox)),
        ("site", b.joint_site("fdp_pp1", "mcp", "dist", p.fdp_mcp.dist)),
        ("site", b.joint_site("fdp_o", "mcp", "prox", p.fdp_mcp.prox)),
    ]
    _muscle(b, "fdp", "fdp", path, p.fmax_fdp, C_FLEX)


def _build_fds(b: SpecBuilder, cfg: TissueConfig) -> None:
    p = b.p
    path = [
        ("site", b.joint_site("fds_ins", "pip", "dist", p.fds_pip.dist)),
        ("site", b.joint_site("fds_pp2", "pip", "prox", p.fds_pip.prox)),
        ("site", b.joint_site("fds_pp1", "mcp", "dist", p.fds_mcp.dist)),
        ("site", b.joint_site("fds_o", "mcp", "prox", p.fds_mcp.prox)),
    ]
    _muscle(b, "fds", "fds", path, p.fmax_fds, (0.15, 0.6, 0.9, 1.0))


# ---------------------------------------------------------------------------- 指背腱膜
def _build_central_slip(b: SpecBuilder, cfg: TissueConfig) -> None:
    h = _node_h(b)
    drum = _ext_drum(b, "pip")
    _cable(b, cfg, "central_slip", "central_slip", [*b.spool(drum), ("site", h)], b.p.k_central_slip, C_EXT,
           ref_mass=b.p.node_mass)


def _build_lateral_slip(b: SpecBuilder, cfg: TissueConfig) -> None:
    h, node_b = _node_h(b), _node_b(b)
    _cable(b, cfg, "lateral_slip", "lateral_slip", [("site", h), ("site", node_b)], b.p.k_lateral_slip, C_BAND,
           ref_mass=b.p.node_mass)


def _build_medial_slip(b: SpecBuilder, cfg: TissueConfig) -> None:
    node_b = _node_b(b)
    drum = _ext_drum(b, "pip")
    _cable(b, cfg, "medial_slip", "medial_slip", [*b.spool(drum), ("site", node_b)], b.p.k_medial_slip, C_INT,
           ref_mass=b.p.node_mass)


def _build_lateral_band(b: SpecBuilder, cfg: TissueConfig) -> None:
    node_b, node_t = _node_b(b), _node_t(b)
    c1 = b.joint_site("lb_c1", "pip", "prox", b.p.lateral_band_pip.prox)
    c2 = b.joint_site("lb_c2", "pip", "dist", b.p.lateral_band_pip.dist)
    _cable(b, cfg, "lateral_band", "lateral_band", [("site", node_b), ("site", c1), ("site", c2), ("site", node_t)],
           b.p.k_lateral_band, C_BAND, ref_mass=b.p.node_mass)


def _build_terminal_tendon(b: SpecBuilder, cfg: TissueConfig) -> None:
    node_t = _node_t(b)
    drum = _ext_drum(b, "dip")
    _cable(b, cfg, "terminal_tendon", "terminal_tendon", [*b.spool(drum), ("site", node_t)], b.p.k_terminal_tendon,
           C_EXT, ref_mass=b.p.node_mass)


def _build_orl(b: SpecBuilder, cfg: TissueConfig) -> None:
    node_t = _node_t(b)
    origin = b.joint_site("orl_o", "pip", "prox", b.p.orl_origin)
    _cable(b, cfg, "orl", "orl", [("site", origin), ("site", node_t)], b.p.k_orl, C_LIG, ref_mass=b.p.node_mass)


# ---------------------------------------------------------------------------- 靱帯・関節
def _volar_plate(joint: str) -> Callable[[SpecBuilder, TissueConfig], None]:
    def build(b: SpecBuilder, cfg: TissueConfig) -> None:
        jg = b.p.joint(joint)
        drum = b.drum(f"{joint}_vol", joint, "volar", jg.r_vol, jg.vol_advance_deg)
        origin = b.joint_site(f"vp_{joint}_o", joint, "prox", (-(jg.r_vol + 5.0 * MM), -jg.r_vol))
        _cable(b, cfg, f"volar_plate_{joint}", f"volar_plate_{joint}", [*b.spool(drum), ("site", origin)],
               b.p.k_volar_plate, C_LIG, ref_mass=b.bone_reference_mass(joint, jg.r_vol),
               rest_pose_deg={joint: jg.vol_engage_deg})

    return build


def _build_joint_viscosity(b: SpecBuilder, cfg: TissueConfig) -> None:
    for joint, c in zip(("mcp", "pip", "dip"), b.p.joint_damping, strict=True):
        b.set_joint_passive(joint, damping=c * cfg.stiffness_scale)


def _build_joint_elasticity(b: SpecBuilder, cfg: TissueConfig) -> None:
    for joint, k, rest in zip(("mcp", "pip", "dip"), b.p.joint_stiffness, b.p.joint_rest_deg, strict=True):
        b.set_joint_passive(joint, stiffness=k * cfg.stiffness_scale, rest_deg=rest)


CATALOG: tuple[TissueDef, ...] = (
    TissueDef(
        "joint_viscosity", "関節の粘性（軟部組織）", "Joint viscosity", "joint",
        "関節包・皮膚など軟部組織の粘性抵抗を各関節の粘性トルクとして与える。振動を減衰させるだけで平衡姿勢は変えない。",
        _build_joint_viscosity, (0.5, 0.5, 0.5, 1.0), ("stiffness_scale",), ("joint_passive",),
    ),
    TissueDef(
        "joint_elasticity", "関節包の弾性", "Capsular elasticity", "joint",
        "関節包の受動弾性。各関節を中立角（安静肢位）へ戻す弱い回転ばね。",
        _build_joint_elasticity, (0.5, 0.5, 0.5, 1.0), ("stiffness_scale",), ("joint_passive",),
    ),
    TissueDef(
        "volar_plate_mcp", "掌側板（MP 関節）", "Volar plate (MCP)", "ligament",
        "MP 関節の過伸展を止める掌側の靱帯性組織。", _volar_plate("mcp"), C_LIG, sources=("tissue_stiffness",),
    ),
    TissueDef(
        "volar_plate_pip", "掌側板（PIP 関節）", "Volar plate (PIP)", "ligament",
        "PIP 関節の過伸展を止める。弛緩させるとスワンネック変形の条件になる。", _volar_plate("pip"), C_LIG,
        sources=("tissue_stiffness",),
    ),
    TissueDef(
        "volar_plate_dip", "掌側板（DIP 関節）", "Volar plate (DIP)", "ligament",
        "DIP 関節の過伸展を止める。", _volar_plate("dip"), C_LIG, sources=("tissue_stiffness",),
    ),
    TissueDef(
        "edc", "総指伸筋腱（EDC）", "Extensor digitorum communis", "muscle",
        "中手骨背側から MP 関節背側を越え、基節骨背面の結節点 H に入る外在伸筋。張力をスライダで与える。",
        _build_edc, C_EXT, (), ("extensor_moment_arm",), ("edc",),
    ),
    TissueDef(
        "central_slip", "中央索", "Central slip", "aponeurosis",
        "結節点 H から PIP 関節背側を越えて中節骨底背側に付く。切離するとボタン穴変形の起点になる。",
        _build_central_slip, C_EXT, sources=("extensor_moment_arm", "tissue_stiffness"),
    ),
    TissueDef(
        "lateral_slip", "外側索への線維（EDC 側）", "Lateral slips", "aponeurosis",
        "EDC から側索へ向かう線維。結節点 H と側索の結節点 B を結ぶ。",
        _build_lateral_slip, C_BAND, sources=("tissue_stiffness",),
    ),
    TissueDef(
        "intrinsic", "骨間筋・虫様筋", "Interosseous / lumbrical", "muscle",
        "MP 関節の屈伸軸の掌側を通り、側索の結節点 B に入る内在筋（橈側・尺側をまとめた 1 本）。",
        _build_intrinsic, C_INT, (), ("muscle_path",), ("intrinsic",),
    ),
    TissueDef(
        "medial_slip", "内側索（骨間筋側）", "Medial slip", "aponeurosis",
        "内在筋から中央索の付着部へ向かう線維。結節点 B から PIP 背側を越えて中節骨底に付く。",
        _build_medial_slip, C_INT, sources=("tissue_stiffness",),
    ),
    TissueDef(
        "lateral_band", "側索", "Lateral band", "aponeurosis",
        "結節点 B から PIP 関節の側方を通り中節骨背面の結節点 T に至る。PIP 屈曲とともにモーメントアームが"
        "5 mm から 0 へ減り、深屈曲では掌側に回る（弦区間で表現）。",
        _build_lateral_band, C_BAND, sources=("lateral_band_arm", "tissue_stiffness"),
    ),
    TissueDef(
        "terminal_tendon", "終止腱", "Terminal tendon", "aponeurosis",
        "結節点 T から DIP 関節背側を越えて末節骨底に付く。延長・切離すると槌指になる。",
        _build_terminal_tendon, C_EXT, sources=("extensor_moment_arm", "tissue_stiffness"),
    ),
    TissueDef(
        "orl", "斜支靱帯（ORL）", "Oblique retinacular ligament", "ligament",
        "基節骨掌側（PIP 軸の掌側）から終止腱の結節点 T へ。PIP 伸展で張り DIP を伸展させる受動連動。",
        _build_orl, C_LIG, sources=("tissue_stiffness",),
    ),
    TissueDef(
        "fdp", "深指屈筋腱（FDP）", "Flexor digitorum profundus", "muscle",
        "腱鞘プーリー（経由点）を通って末節骨底掌側に付く。張力をスライダで与える。",
        _build_fdp, C_FLEX, (), ("flexor_moment_arm",), ("fdp",),
    ),
    TissueDef(
        "fds", "浅指屈筋腱（FDS）", "Flexor digitorum superficialis", "muscle",
        "中節骨底掌側に付く屈筋腱。", _build_fds, (0.15, 0.6, 0.9, 1.0), (), ("flexor_moment_arm",), ("fds",),
    ),
)

CATALOG_BY_ID: dict[str, TissueDef] = {t.id: t for t in CATALOG}
CATALOG_ORDER: dict[str, int] = {t.id: i for i, t in enumerate(CATALOG)}

#: よく使う組織セット（UI のプリセット、検証シナリオ）
PRESETS: dict[str, tuple[str, ...]] = {
    "bare": (),
    "passive_joints": ("joint_viscosity", "volar_plate_mcp", "volar_plate_pip", "volar_plate_dip"),
    "extensor_mechanism": (
        "joint_viscosity", "volar_plate_mcp", "volar_plate_pip", "volar_plate_dip",
        "edc", "central_slip", "lateral_slip", "intrinsic", "medial_slip", "lateral_band", "terminal_tendon", "orl",
    ),
    "full": tuple(t.id for t in CATALOG),
}


def canonical_tissues(ids) -> tuple[str, ...]:
    """重複を除きカタログ順に並べる。未知の id は ValueError。"""
    unknown = [i for i in ids if not isinstance(i, str) or i not in CATALOG_BY_ID]
    if unknown:
        raise ValueError(f"unknown tissue id(s): {brief_names(sorted({i for i in unknown if isinstance(i, str)}) or unknown)}")
    return tuple(sorted(set(ids), key=CATALOG_ORDER.__getitem__))


def catalog_public(params: FingerParams) -> list[dict]:
    """API / UI 向けのカタログ表現。"""
    out = []
    for t in CATALOG:
        out.append(
            {
                "id": t.id, "label_ja": t.label_ja, "label_en": t.label_en, "group": t.group,
                "description_ja": t.description_ja, "color": list(t.color), "tunable": list(t.tunable),
                "sources": list(t.sources),
                "muscles": [{"id": m, "fmax": getattr(params, f"fmax_{m}")} for m in t.muscles],
            }
        )
    return out
