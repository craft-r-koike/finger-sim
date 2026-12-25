"""指モデルの寸法・質量・組織パラメータ。

座標系（全モジュール共通）
    各骨のボディ座標は「その骨の近位関節中心」を原点とし、
    +x = 遠位, +z = 背側, +y = 屈伸軸（ヒンジ軸）。正の関節角 = 屈曲。単位は SI（m, kg, N, s）。

値の出典と確からしさは :data:`PROVENANCE` に持たせる。文献で裏が取れていない値は
``confidence="provisional"`` とし、API（GET /api/v1/meta の ``provenance``）と docs/model.md にそのまま出す。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from typing import Any

from .text import brief

MM = 1.0e-3


@dataclass(frozen=True)
class Segment:
    """指節 1 本。慣性は平面モデル用に簡約（質量・軸方向重心・屈伸軸まわり慣性）。"""

    length: float  # 関節中心間距離 [m]
    mass: float  # [kg]
    com: float  # 近位関節中心から重心まで [m]
    inertia_flex: float  # 重心まわり・屈伸軸 (y) [kg m^2]
    inertia_long: float  # 重心まわり・長軸 (x) [kg m^2]
    radius: float  # 骨幹の表示半径 [m]


@dataclass(frozen=True)
class JointGeometry:
    """関節 1 つの腱走行ジオメトリ。"""

    r_ext: float  # 背側ドラム半径 = 伸筋腱モーメントアーム [m]
    ext_advance_deg: float  # 付着部がドラム頂点より遠位へ回り込む角。過伸展でもアーム一定に保つ範囲
    r_vol: float  # 掌側ドラム半径（掌側板のモーメントアーム） [m]
    vol_advance_deg: float
    vol_engage_deg: float  # 掌側板が張り始める角度（負 = 過伸展側）
    head_radius: float  # 関節頭の表示半径 [m]


@dataclass(frozen=True)
class Chord:
    """関節をまたぐ直線（弦）区間の両端。近位骨上 (x, z)・遠位骨上 (x, z) [m]。

    x は「その関節中心」から測る（近位側は負、遠位側は正）。
    """

    prox: tuple[float, float]
    dist: tuple[float, float]


@dataclass(frozen=True)
class FingerParams:
    name: str = "index_default"
    # --- 骨格 -------------------------------------------------------------
    mc_length: float = 68.0 * MM  # 中手骨（固定・表示のみ）
    mc_radius: float = 4.5 * MM
    pp: Segment = Segment(46.6 * MM, 15.8e-3, 25.3 * MM, 2.40e-6, 5.63e-7, 4.0 * MM)
    mp: Segment = Segment(27.2 * MM, 4.9e-3, 15.4 * MM, 2.84e-7, 7.30e-8, 3.0 * MM)
    dp: Segment = Segment(18.4 * MM, 1.8e-3, 10.0 * MM, 4.60e-8, 1.58e-8, 2.5 * MM)
    # --- 関節ジオメトリ ---------------------------------------------------
    mcp: JointGeometry = JointGeometry(9.0 * MM, 45.0, 7.0 * MM, 20.0, -20.0, 6.4 * MM)
    pip: JointGeometry = JointGeometry(5.0 * MM, 30.0, 5.0 * MM, 20.0, -3.0, 4.3 * MM)
    dip: JointGeometry = JointGeometry(4.0 * MM, 30.0, 3.5 * MM, 20.0, -8.0, 3.1 * MM)
    # --- 腱膜の結節点（ノード）: 骨背面のレール上を滑る小質点 --------------------
    node_mass: float = 0.5e-3  # 腱膜の集中質量 [kg]
    rail_z_pp: float = 5.0 * MM  # PP 背面レール高さ
    rail_z_mp: float = 3.8 * MM  # MP 背面レール高さ
    # 下限は、係留索が最大筋力（30 N）で 1.5 mm 伸びても近位関節の背側ドラム（MCP: 9 mm）の外に留まる位置に置く
    node_h: tuple[float, float, float] = (14.0 * MM, 10.5 * MM, 30.0 * MM)  # (基準 x, 下限, 上限) PP 上
    node_b: tuple[float, float, float] = (24.0 * MM, 12.0 * MM, 37.5 * MM)  # PP 上
    node_t: tuple[float, float, float] = (11.0 * MM, 6.5 * MM, 19.5 * MM)  # MP 上
    # --- 弦（経由点間の直線）区間 -------------------------------------------
    lateral_band_pip: Chord = Chord((-7.0 * MM, 5.0 * MM), (5.0 * MM, 5.0 * MM))
    orl_origin: tuple[float, float] = (-8.0 * MM, -3.0 * MM)  # PIP 中心基準、PP 掌側
    intrinsic_mcp: Chord = Chord((-12.0 * MM, -7.0 * MM), (10.0 * MM, -5.0 * MM))
    fdp_mcp: Chord = Chord((-15.0 * MM, -11.5 * MM), (12.0 * MM, -10.5 * MM))
    fdp_pip: Chord = Chord((-12.0 * MM, -10.5 * MM), (10.0 * MM, -9.5 * MM))
    fdp_dip: Chord = Chord((-8.0 * MM, -6.5 * MM), (7.0 * MM, -5.5 * MM))
    fds_mcp: Chord = Chord((-15.0 * MM, -13.5 * MM), (12.0 * MM, -12.5 * MM))
    fds_pip: Chord = Chord((-12.0 * MM, -9.5 * MM), (9.0 * MM, -8.5 * MM))
    edc_origin: tuple[float, float] = (-25.0 * MM, 9.0 * MM)  # MCP 中心基準、中手骨背側
    # --- 組織の剛性 [N/m] ---------------------------------------------------
    k_central_slip: float = 5.0e4
    k_lateral_slip: float = 2.0e4
    k_medial_slip: float = 3.0e4
    k_lateral_band: float = 3.0e4
    k_terminal_tendon: float = 5.0e4
    k_orl: float = 1.0e4
    k_volar_plate: float = 3.0e4
    k_rein: float = 2.0e4  # ノードのレール端係留（矢状索・骨付着に相当）
    cable_damping_ratio: float = 0.5  # 各索の減衰比（基準質量に対して）
    # レール端係留の減衰比（結節点の質量に対して）。端に当たった結節点には他の索の減衰も重なるので、ここを
    # 大きくすると最も速い減衰モード（陽解法の刻みを決める固有値）がさらに速くなる。0.5 では全組織で
    # |λ| = 27750 /s となり RK4・0.1 ms の安定限界（27850 /s）に余裕が無い。0.25 なら 22090 /s で、端での
    # 跳ね返り（node_stop の回数）や数値誤差は 0.5 と変わらない。0.05 まで下げると誤差が増える。
    rein_damping_ratio: float = 0.25
    # --- 関節の受動特性（軟部組織） ------------------------------------------
    joint_damping: tuple[float, float, float] = (1.5e-3, 8.0e-4, 3.0e-4)  # MCP, PIP, DIP [N m s/rad]
    joint_stiffness: tuple[float, float, float] = (0.020, 0.029, 0.010)  # [N m/rad]
    joint_rest_deg: tuple[float, float, float] = (30.0, 35.0, 15.0)  # 弾性の中立角
    # --- 筋の受動弾性（安静時トーン）: 基準姿勢での張力 [N] と受動剛性 [N/m] ----------
    muscle_k_passive: float = 80.0
    muscle_damping: float = 0.5  # [N s/m]
    muscle_tau: float = 0.02  # 能動張力が指令値へ近づく時定数 [s]（0 で即時）
    tone_edc: float = 0.3
    tone_intrinsic: float = 0.2
    tone_fdp: float = 0.6
    tone_fds: float = 0.4
    # --- 筋力の上限（UI スライダ） ------------------------------------------
    fmax_edc: float = 30.0
    fmax_intrinsic: float = 20.0
    fmax_fdp: float = 30.0
    fmax_fds: float = 30.0

    def with_overrides(self, overrides: dict[str, Any]) -> FingerParams:
        """値の上書き（未知のキーは ValueError）。入れ子は ``pp.length`` や ``fdp_pip.prox`` のようにドットで指定。

        スカラには数値、タプル（``joint_damping``、弦の端点 ``lateral_band_pip.prox`` など）には同じ長さの列を渡す。
        """
        out = self
        for key, value in overrides.items():
            head, _, tail = key.partition(".")
            names = {f.name for f in fields(out)}
            if head not in names or key.endswith("."):  # 「pp.」は、項目名の無い書きかけ
                raise ValueError(f"unknown parameter: {brief(key)}")
            if tail:
                sub = getattr(out, head)
                # 項目名で確かめる（hasattr では __class__ や __doc__ も「ある」ことになり、内部のエラー文が漏れる）
                if not is_dataclass(sub) or tail not in {f.name for f in fields(sub)}:
                    raise ValueError(f"unknown parameter: {brief(key)}")
                cur = getattr(sub, tail)
                if isinstance(cur, tuple):
                    new: Any = _as_floats(key, value, len(cur))
                else:
                    new = _as_float(key, value)
                out = replace(out, **{head: replace(sub, **{tail: new})})
            else:
                cur = getattr(out, head)
                if isinstance(cur, (int, float)) and not isinstance(cur, bool):
                    out = replace(out, **{head: _as_float(key, value)})
                elif isinstance(cur, tuple) and all(isinstance(c, (int, float)) for c in cur):
                    out = replace(out, **{head: _as_floats(key, value, len(cur))})
                elif isinstance(cur, str):
                    if not isinstance(value, str):  # 数や配列を文字列に読み替えない（'5.0' や '[1.0, 2.0]' という名前になる）
                        raise ValueError(f"{brief(key)} must be text")
                    out = replace(out, **{head: value})
                else:
                    names_sub = ", ".join(f"{head}.{f.name}" for f in fields(cur))
                    raise ValueError(f"parameter {brief(key)} must be overridden per field ({names_sub})")
        return out

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def joint(self, name: str) -> JointGeometry:
        return {"mcp": self.mcp, "pip": self.pip, "dip": self.dip}[name]

    def segment(self, name: str) -> Segment:
        return {"pp": self.pp, "mp": self.mp, "dp": self.dp}[name]


@dataclass(frozen=True)
class Source:
    text: str
    confidence: str  # "high" | "medium" | "low" | "provisional"
    note: str = ""


#: パラメータ群ごとの出典。docs/model.md と GET /api/v1/meta（``provenance``）にそのまま出す。
PROVENANCE: dict[str, Source] = {
    "segment_inertia": Source(
        "Binder-Markey & Murray 2017, Table 1（示指; 手の質量を骨に配分したモデル値）",
        "medium",
        "原表は 3 軸慣性と慣性乗積を持つ。本モデルは平面 3 ヒンジのため質量・軸方向重心・屈伸軸まわり慣性のみ使用。",
    ),
    "segment_length": Source(
        "Buchholz, Armstrong & Goldstein 1992 の係数（示指 0.245/0.143/0.097 × 手長 190 mm）",
        "low",
        "二次情報で未照合。比較用に Dogadov 2025（中指 44.6/26.3/17.4 mm）がある。",
    ),
    "extensor_moment_arm": Source(
        "Spoor 1983（Leijnse 1997 の表）: MCP 伸筋 9 mm, PIP 中央索 5 mm, DIP 終止腱 4 mm",
        "medium",
        "別系統（An 1983 / Valero-Cuevas 1998）は PIP 2.75 mm, DIP 1.5 mm と 2〜3 倍小さい。掃引対象。",
    ),
    "flexor_moment_arm": Source(
        "Spoor 1983（Leijnse 1997 の表）: FDP 11/10/6 mm, FDS 13/9 mm（MCP/PIP/DIP, 伸展位）",
        "medium",
        "Franko 2011（示指 FDP 15.5/10.7/7.7, FDS 16.8/9.1 mm）とは最大 40% 異なる。",
    ),
    "lateral_band_arm": Source(
        "側索の PIP モーメントアーム: 伸展位 ≈5 mm、深屈曲で ≈0、過伸展で増加（Leijnse 1997 ほか）",
        "medium",
        "弦区間の幾何（近位 7 mm・遠位 5 mm、高さ 5 mm）で再現。0 になる角度は 80.5°。",
    ),
    "tissue_stiffness": Source(
        "報告値は 1〜294 N/mm と 2 桁ばらつく: Garcia-Elias 1991（構造全体 40–275）、Qian 2014（2 mm 短冊 20.6–55.5）、"
        "Dogadov 2025（同定前初期値 約 1–14）。既定値は中間域の 10–50 N/mm",
        "low",
        "剛性は stiffness_scale で掃引する前提。平衡姿勢への影響は小さく、主に過渡応答と刻み幅の要求に効く。",
    ),
    "joint_passive": Source(
        "PIP 受動剛性 0.029 N m/rad（Dionysian 2005）。それ以外の剛性・粘性・中立角は仮値",
        "provisional",
        "Kamper 2002: 受動関節トルクがないと生理的な屈曲パターンにならない。",
    ),
    "node_mass": Source("腱膜の集中質量 0.5 g（幅 10 mm × 厚 1.5 mm × 長 40 mm × 1.1 g/cm³ の概算）", "provisional"),
    "muscle_passive": Source(
        "筋の受動弾性（剛性 80 N/m、基準姿勢での張力 0.2–0.6 N）は仮値",
        "provisional",
        "筋を純粋な力源にすると、力 0 のとき腱膜ノードが重力で滑る。安静時の受動張力を引っ張り専用ばねで与える。",
    ),
    "muscle_activation": Source(
        "能動張力は指令値へ 1 次遅れ（時定数 20 ms）で追従させる。Hill 型筋モデルで一般に使われる"
        "活性化の時定数（10〜50 ms 程度）の範囲から選んだ単一の値",
        "provisional",
        "筋力は瞬時には変わらない。階段状の力は刻み幅で分解できない結節点の振動を励起するので、数値的にも有利。",
    ),
    "muscle_path": Source("骨間筋の MCP 屈曲アーム ≈6 mm（Spoor 1983）。経由点座標はアームに合わせて設定", "medium"),
}


def default_params() -> FingerParams:
    return FingerParams()


def chord_rho(chord: Chord) -> tuple[float, float]:
    """弦の両端の関節中心からの距離。両者が等しいと L=0 の折れ点が生じるので検査に使う。"""
    (ax, az), (bx, bz) = chord.prox, chord.dist
    return (ax * ax + az * az) ** 0.5, (bx * bx + bz * bz) ** 0.5


@dataclass
class ParamIssue:
    key: str
    message: str
    severity: str = "error"
    detail: dict[str, float] = field(default_factory=dict)


#: 0 以上でなければならない量（剛性・減衰・張力・時定数）
_NON_NEGATIVE = (
    "k_central_slip", "k_lateral_slip", "k_medial_slip", "k_lateral_band", "k_terminal_tendon", "k_orl",
    "k_volar_plate", "k_rein", "cable_damping_ratio", "rein_damping_ratio", "joint_damping", "joint_stiffness", "muscle_k_passive",
    "muscle_damping", "muscle_tau", "tone_edc", "tone_intrinsic", "tone_fdp", "tone_fds",
)
#: 正でなければならない量（質量・長さ・慣性・半径・筋力の上限）
_POSITIVE = (
    "node_mass", "rail_z_pp", "rail_z_mp", "fmax_edc", "fmax_intrinsic", "fmax_fdp", "fmax_fds",
    "mc_length", "mc_radius",
    *(f"{seg}.{name}" for seg in ("pp", "mp", "dp")
      for name in ("length", "mass", "com", "inertia_flex", "inertia_long", "radius")),
    *(f"{joint}.{name}" for joint in ("mcp", "pip", "dip") for name in ("r_ext", "r_vol", "head_radius")),
)


def _as_float(key: str, value: Any) -> float:
    """上書き値を数値として受け取る。文字列や真偽値は数値に読み替えない（"12" や true を黙って通さない）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"parameter {key} expects a number")
    return float(value)


def _as_floats(key: str, value: Any, n: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"parameter {key} expects {n} values")
    return tuple(_as_float(key, v) for v in value)


def _upper_bound(key: str) -> tuple[float, str]:
    """パラメータの絶対値の上限（単位つき）。現実の指より桁違いに大きい値をはじくための、ゆるい上限。"""
    leaf = key.rsplit(".", 1)[-1]
    if leaf.endswith("_deg"):
        return 360.0, "°"
    if leaf == "mass" or key == "node_mass":
        return 10.0, "kg"
    if leaf.startswith("inertia"):
        return 1.0, "kg m²"
    if key.startswith("k_") or key == "muscle_k_passive":
        return 1.0e9, "N/m"
    if key in ("joint_stiffness", "joint_damping", "muscle_damping"):
        return 1.0e6, "（SI 単位）"
    if key in ("cable_damping_ratio", "rein_damping_ratio"):
        return 100.0, ""
    if key == "muscle_tau":
        return 100.0, "s"
    if key.startswith(("tone_", "fmax_")):
        return 1.0e4, "N"
    return 1.0, "m"  # 残りは全て長さ・座標


def _numbers(value: Any, key: str):
    """パラメータを (ドット区切りのキー, 数値) に展開する。入れ子のデータクラスとタプルをたどる。"""
    if isinstance(value, bool) or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        yield key, float(value)
    elif isinstance(value, tuple):
        for v in value:
            yield from _numbers(v, key)
    elif hasattr(value, "__dataclass_fields__"):
        for f in fields(value):
            yield from _numbers(getattr(value, f.name), f"{key}.{f.name}" if key else f.name)


def validate_params(p: FingerParams) -> list[ParamIssue]:
    """数値と幾何の健全性検査。エラーがあるモデルはビルドしない。"""
    issues: list[ParamIssue] = []
    values: dict[str, list[float]] = {}
    for key, x in _numbers(p, ""):
        values.setdefault(key, []).append(x)
    bad = sorted(k for k, xs in values.items() if not all(math.isfinite(x) for x in xs))
    if bad:  # 非有限値があると以降の幾何検査が意味を持たないので、ここで返す
        return [ParamIssue(k, "有限の数値でなければならない") for k in bad]
    for key, xs in values.items():
        bound, unit = _upper_bound(key)
        if any(abs(x) > bound for x in xs):
            issues.append(ParamIssue(key, f"絶対値が大きすぎる（上限 {bound:g} {unit}）".replace(" ）", "）")))
    if issues:  # 桁違いの値があると以降の幾何検査が意味を持たない
        return issues
    for key in _NON_NEGATIVE:
        if any(x < 0.0 for x in values.get(key, ())):
            issues.append(ParamIssue(key, "0 以上でなければならない"))
    for jname in ("mcp", "pip", "dip"):
        for field_name in ("ext_advance_deg", "vol_advance_deg"):
            if not (0.0 <= getattr(p.joint(jname), field_name) < 360.0):
                issues.append(ParamIssue(f"{jname}.{field_name}", "0° 以上 360° 未満でなければならない（係留点の回り込み角）"))
    if math.hypot(*p.edc_origin) <= p.mcp.r_ext + 1.0 * MM:
        issues.append(ParamIssue(
            "edc_origin", "EDC の起始が MCP 背側ドラムの内側か近すぎる（腱がドラムに巻き付けず、モーメントアームが変わる）",
            "error", {"distance": math.hypot(*p.edc_origin), "r_ext": p.mcp.r_ext},
        ))
    for key in _POSITIVE:
        if any(x <= 0.0 for x in values.get(key, ())):
            issues.append(ParamIssue(key, "正でなければならない"))
    for key in ("lateral_band_pip", "intrinsic_mcp", "fdp_mcp", "fdp_pip", "fdp_dip", "fds_mcp", "fds_pip"):
        r1, r2 = chord_rho(getattr(p, key))
        if abs(r1 - r2) < 0.5 * MM:
            issues.append(
                ParamIssue(key, "弦の両端が関節中心から等距離で、長さ 0 の折れ点が生じる", "error", {"rho_prox": r1, "rho_dist": r2})
            )
    for jname, seg_prox in (("pip", p.pp), ("dip", p.mp)):
        jg = p.joint(jname)
        node = p.node_h if jname == "pip" else p.node_t
        if seg_prox.length - node[2] <= jg.r_ext + 1.0 * MM:
            issues.append(ParamIssue(f"node@{jname}", "ノードのレール上限が背側ドラムに近すぎる（フェアリードがドラム内に入る）"))
    if p.pp.length - p.node_b[2] <= p.pip.r_ext + 1.0 * MM:
        issues.append(ParamIssue("node_b", "ノード B のレール上限が PIP 背側ドラムに近すぎる"))
    if p.node_b[2] >= p.pp.length + p.lateral_band_pip.prox[0]:
        issues.append(ParamIssue("node_b", "ノード B のレール上限が側索の PIP 経由点より遠位にある"))
    for name in ("node_h", "node_b", "node_t"):
        x0, lo, hi = getattr(p, name)
        if not (lo < x0 < hi):
            issues.append(ParamIssue(name, "基準位置がレール範囲の外"))
    for name, rail_z, prox in (("node_h", p.rail_z_pp, p.mcp), ("node_b", p.rail_z_pp, p.mcp), ("node_t", p.rail_z_mp, p.pip)):
        lo = getattr(p, name)[1]
        if math.hypot(lo, rail_z) <= prox.r_ext + 1.0 * MM:
            issues.append(ParamIssue(
                name, "レール下限が近位関節の背側ドラムに近すぎる（結節点がドラムの内側に入り、腱が巻き付けなくなる）",
                "error", {"distance": math.hypot(lo, rail_z), "r_ext": prox.r_ext},
            ))
    return issues
