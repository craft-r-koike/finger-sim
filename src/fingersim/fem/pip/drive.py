"""屈筋と伸筋の近位荷重から PIP 単独または PIP・DIP の自由運動を解く。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from functools import cached_property

import numpy as np

from ..model import tag
from ..solid import Solid, extrude
from .distal import add_dip, check_distal_surfaces
from .geometry import dip_origin, rotate
from .ip_restraints import CONFIGURATIONS, LOCAL, ORL, add_local_supports, inspect_surfaces
from .model import PipCase, PipDeck, extensors, flexors
from .restraints import PASSIVE, add_restraints, attachment_response, distal_response

FDS_TEST = ("release-fds", "hold-fds")
FDS_SWITCH = 0.60


@dataclass(frozen=True)
class DriveCase:
    """近位引張力 [N]。FDS は一束あたり、伸筋は共通把持部の合計。"""

    variant: str = "cycle"
    flexor: float = 0.60
    fds: float = 0.18
    extensor: float = 0.68
    damping: float = 1.2
    steps: int = 80
    duration: float = 0.24
    profile: tuple[tuple[float, ...], ...] = ()
    supports: str = "all"
    plate_scale: float = 1.0
    collateral_scale: float = 1.0
    plate_contact: str = "fds"
    dip: bool = False
    dip_damping: float = 0.65
    dip_supports: str | None = None
    test: str = "PIP-free"
    dynamic = contact = requires_patch = True
    level = preload = 0
    layers = 2
    slip_x = reverse = paired_contact = False

    def __post_init__(self):
        allowed = ("cycle", "relax", "unloaded", "custom", "extension")
        if self.dip:
            allowed += ("half-fdp", *FDS_TEST)
        if self.test != "PIP-free" or self.variant not in allowed:
            raise ValueError("未知の自由運動試験です")
        if self.supports not in ("all", "plate", "collaterals", "none"):
            raise ValueError("掌側板・側副靱帯の構成が不正です")
        if self.plate_contact not in ("fds", "plate"):
            raise ValueError("掌側板と浅指屈筋腱の主面は fds または plate です")
        if type(self.dip) is not bool or (not self.dip and self.dip_damping != 0.65):
            raise ValueError("DIP の減衰の指定には二関節モデルが必要です")
        if self.dip_supports is not None and (not self.dip or self.dip_supports not in CONFIGURATIONS):
            raise ValueError("二関節モデルの支持組織の構成が不正です")
        for name in (
            "flexor",
            "fds",
            "extensor",
            "damping",
            "dip_damping",
            "duration",
            "plate_scale",
            "collateral_scale",
        ):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"{name} は非負の有限値を指定してください")
            object.__setattr__(self, name, float(x))
        if self.plate_scale <= 0 or self.collateral_scale <= 0:
            raise ValueError("受動組織の線維剛性倍率は正値を指定してください")
        if type(self.steps) is not int or not 10 <= self.steps <= 2000 or self.duration <= 0:
            raise ValueError("正の解析時間と 10〜2000 の増分数を指定してください")
        if self.variant in FDS_TEST and self.steps % 40:
            raise ValueError("斜支靱帯の対照試験では荷重の折れ点に合わせて増分数を 40 の倍数にします")
        if bool(self.profile) != (self.variant == "custom"):
            raise ValueError("自由入力の荷重履歴と試験種別が一致しません")
        if not self.profile:
            object.__setattr__(self, "profile", ())  # JSON の空配列も既定値と同じ型に戻す。
        else:
            data = np.asarray(self.profile, dtype=float)
            if (
                data.ndim != 2
                or data.shape[1] != 4
                or len(data) < 2
                or not np.isfinite(data).all()
                or np.any(data < 0)
                or data[0].any()
                or np.any(np.diff(data[:, 0]) <= 0)
                or data[-1, 0] != self.duration
            ):
                raise ValueError("0 秒・無荷重から始まる昇順の時刻と、3 列の非負の張力を指定してください")
            # 短いパルスが保存時刻の間に消えないよう全ての折れ点を必須時刻にする。
            steps = data[:, 0] / self.duration * self.steps
            if not np.allclose(steps, steps.round(), rtol=0, atol=1e-7):
                raise ValueError("CSV の各時刻が増分の境界に来るよう --steps を指定してください")
            object.__setattr__(self, "profile", tuple(map(tuple, data.tolist())))

    @classmethod
    def from_csv(cls, path, **kwargs):
        with path.open(encoding="utf-8-sig", newline="") as fp:
            rows = csv.reader(fp)
            header = ["time_s", "fdp_N", "fds_each_N", "extensor_N"]
            if next(rows, None) != header:
                raise ValueError("荷重 CSV の列は " + ",".join(header) + " です")
            data = tuple(tuple(map(float, row)) for row in rows)
        if not data or not data[-1]:
            raise ValueError("荷重 CSV が空です")
        return cls(variant="custom", profile=data, duration=data[-1][0], **kwargs)

    @property
    def distal_supports(self):
        return (self.dip_supports or "all") if self.dip else "none"

    @property
    def key(self):
        inputs = asdict(self)
        if self.distal_supports == "none":
            inputs.pop("dip_supports")
        else:
            inputs["dip_supports"] = self.distal_supports
        if not self.dip:
            inputs.pop("dip")
            inputs.pop("dip_damping")
        if self.plate_contact == "plate" or self.supports in ("none", "collaterals"):
            inputs.pop("plate_contact")
        if not self.profile:
            inputs.pop("profile")
        if self.supports == "none":
            inputs.pop("supports")
        for name in ("plate_scale", "collateral_scale"):
            if inputs[name] == 1:
                inputs.pop(name)
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
        return f"{self.test}-{self.variant}-{digest}"

    @cached_property
    def times(self):
        return np.linspace(0.0, self.duration, self.steps + 1)

    @cached_property
    def loads(self):
        if self.profile:
            t, *columns = np.array(self.profile).T
            return np.column_stack([np.interp(self.times, t, v) for v in columns])
        if self.variant == "unloaded":
            return np.zeros((len(self.times), 3))
        t = self.times / self.duration
        rise = np.minimum(1, t / 0.2) ** 4
        if self.variant in FDS_TEST:
            # まず全条件で同じ予荷重。最後の切替では P2 に停止する FDS だけを緩める。
            change = np.clip((t - 0.35) / 0.175, 0, 1)
            change = change**2 * (3 - 2 * change)
            release = np.clip((t - FDS_SWITCH) / 0.10, 0, 1)
            release = release**2 * (3 - 2 * release) if self.variant == "release-fds" else 0
            return np.column_stack(
                (
                    rise * self.flexor * (1 - 0.85 * change),
                    rise * self.fds * (1 - 0.94 * release),
                    rise * self.extensor * (0.12 + 0.88 * change),
                )
            )
        if self.variant == "extension":
            # 伸筋の負荷を保持し、除荷後の戻りも自由にする。
            fall = np.clip((t - 0.70) / 0.15, 0, 1)
            load = self.extensor * rise * (1 - fall**2 * (3 - 2 * fall))
            return np.column_stack((np.zeros((len(t), 2)), load))
        change = np.clip((t - 0.4) / 0.25, 0, 1)
        change = change**2 * (3 - 2 * change)
        flex = rise * (1 - 0.82 * change)
        ext = rise * (0.12 + (0.88 * change if self.variant != "relax" else 0))
        fdp = self.flexor / 2 if self.variant == "half-fdp" else self.flexor
        return np.column_stack((flex * fdp, flex * self.fds, ext * self.extensor))

    @property
    def forces(self):
        return self.loads[:, 2]


class DriveDeck(PipDeck):
    def __init__(self, drive):
        self.drive = drive
        self.rb = {}
        self.triangles = {}
        self.anchors = {}
        dorsal = PipCase(dynamic=True, solid_layers=drive.layers)
        super().__init__(dorsal, drive=drive)
        # 先に背側の共有節点を組み直す。掌側は同じ P2 の面・剛体自由度を再利用する。
        extensors(self, distal=drive.dip)
        for name in ORL:
            if name in self.sheets:
                self.mount(self.sheets[name], (slice(None), 0), 0)
        self.dorsal_sheets = self.sheets.copy()
        self.case = replace(dorsal, variant="flexors", mu=0.04)
        self.fdp_curve = self.curve(self.times, drive.loads[:, 0])
        self.fds_curve = self.curve(self.times, drive.loads[:, 1])
        flexors(self, distal=drive.dip)
        add_restraints(self, drive.supports)
        if drive.dip:
            add_dip(self)
            add_local_supports(self)
        self.case = drive
        for name, ids in self.anchors.items():
            group = tag(self.bc, "bc", type="rigid", node_set=self.nodeset(np.concatenate(ids)))
            tag(group, "rb", self.rb[name])
        damper = tag(self.rigid, "rigid_connector", type="rigid angular damper")
        tag(damper, "body_a", self.rb["p1"])
        tag(damper, "body_b", self.rb["p2"])
        tag(damper, "c", drive.damping)

    def bone(self, bone):
        if bone.name not in self.triangles:
            self.triangles[bone.name] = self.bone_mesh(bone, prescribe=False)
            self.rb[bone.name] = len(self.mat)
        return self.triangles[bone.name]

    def sheet(self, name, top, h, **kwargs):
        # 基準形状の表裏をそろえて間引く。接合縁の節点を共有する部位は変更しない。
        if name in {"central", "fdp", "fds_radial", "fds_ulnar", "a3"}:
            kwargs["back"] = extrude(top.round(11), h, 1)[0, ::2, ::2]
            top = top[::2, ::2]
        return super().sheet(name, top, h, **kwargs)

    def anchor_distal(self, s):
        self.anchors.setdefault("p3", []).append(s.nodes[:, :, -1].ravel())

    def mount(self, s, index, fraction, *, underside=False):
        # P01 の半角運動は使わず、A3 と横支靱帯の掌側縁は P1 側で受ける。
        # 骨へ付着する端面の反力も剛体の運動方程式へ戻す。
        if underside or not s.solid or fraction not in (0, 0.5, 1.0):
            raise ValueError("未対応の自由運動の支持条件です")
        ids = s.nodes[(slice(None), *index)].ravel()
        self.anchors.setdefault("p2" if fraction == 1 else "p1", []).append(ids)

    def pull(self, s, share, *, param=None):
        # P01 の一定配分を使わず、それぞれの荷重曲線を端面全体に分配する。
        self.ramp = self.fdp_curve if s.name == "fdp" else self.fds_curve
        super().pull(s, 1.0, param=param)

    def set_steps(self, times, indices):
        self.times, self.base_indices = times, indices
        self.applied = np.column_stack([np.interp(times, self.drive.times, v) for v in self.drive.loads.T])


def measured_angles(reference, displacement):
    """x-z 平面での回転を原点固定の最小二乗で復元。+y 周りが屈曲。"""
    current = reference + displacement
    x, z = reference[:, 0], reference[:, 2]
    cross = (z * current[..., 0] - x * current[..., 2]).sum(axis=1)
    dot = (x * current[..., 0] + z * current[..., 2]).sum(axis=1)
    if not np.isfinite(cross + dot).all() or np.any(np.hypot(cross, dot) == 0):
        raise ValueError("骨の回転を復元できません")
    return np.rad2deg(np.unwrap(np.arctan2(cross, dot)))


def measured_dip(reference, displacement, pip, *, axis=None):
    """P3 全点の重心移動を分離し、P2 からの相対角と両骨の軸の離隔を独立に復元。"""
    center = reference.mean(0)
    translation = displacement.astype(float).mean(1)
    absolute = measured_angles(reference - center, displacement - translation[:, None])
    if axis is None:
        axis = dip_origin()
    pivot = center + translation + rotate(axis - center, absolute)
    gap = np.linalg.norm(pivot - rotate(axis, pip), axis=1)
    # 間引いた履歴で P3 の絶対角の差が半回転を超えても、関節ごとの変化で連続化する。
    return np.unwrap(absolute - pip, period=360.0), pivot, gap


def section_tension(grid, stress, station):
    """無荷重時の x 位置から決めた同じ材料断面の軸力を追う。"""
    from .mechanics import section

    x = grid[0, :, :, :, 0].mean((0, 1))
    j = int(np.searchsorted(x, station) - 1)
    if not 0 <= j < len(x) - 1 or not np.all(np.diff(x) > 0):
        raise ValueError(f"x = {station} mm の材料断面が不正です")
    u = (station - x[j]) / (x[j + 1] - x[j])
    return section(grid, stress, np.full(len(grid), j), np.full(len(grid), u))[2]


def analyse(deck, fields):
    from ..contact_metrics import jacobian_minimum
    from .mechanics import bone_displacement, history, pulley_lengths
    from .metrics import contact

    ids = deck.bone_ids["p2"]
    displacement = fields["displacement", 0]
    a = deck.angles = measured_angles(deck.pieces["p2"][0], displacement[:, ids - 1])
    fdp, fds, ext = deck.applied.T
    s = dict(angle_deg=a, fdp_input_N=fdp, fds_each_input_N=fds, extensor_input_N=ext)
    if deck.case.dip:
        ids = deck.bone_ids["p3"]
        deck.dip_angles, deck.dip_centers, gap = measured_dip(deck.pieces["p3"][0], displacement[:, ids - 1], a)
        s.update(pip_angle_deg=a, dip_angle_deg=deck.dip_angles, dip_axis_error_mm=gap)
        s["dip_passive_moment_N_mm"] = np.zeros_like(a)
    pos = history(deck, fields)
    s["passive_moment_N_mm"] = np.zeros_like(a)
    reference = np.concatenate([part[0] for part in deck.pieces.values()])
    error = 0.0
    for key, groups in deck.anchors.items():
        nodes = np.concatenate(groups) - 1
        x = reference[nodes]
        expected = bone_displacement(deck, key, x)
        error = max(error, float(np.max(np.abs(displacement[:, nodes] - expected))))
    checks = {"attachments": dict(ok=error <= 8e-6, max_error_mm=error)}
    minimum = np.full(len(a), np.inf)
    for name, grid in pos.items():
        body = Solid(grid, None)
        for layer in body.layers:
            minimum = np.minimum(minimum, jacobian_minimum(layer))
        if name == "a3":
            pulley_lengths(s, body, body.mid)
        if name in PASSIVE or name in LOCAL:
            distal = name in LOCAL
            moment, stretch, error = distal_response(deck, fields, name, centers=deck.dip_centers if distal else None)
            s[name + "_moment_N_mm"] = moment
            s[name + "_max_stretch"] = stretch
            s["dip_passive_moment_N_mm" if distal else "passive_moment_N_mm"] += moment
            checks[name + "_energy"] = dict(ok=error < 1e-5, max_error_N_mm=error)
            continue
        if deck.sheets[name].axis != 2:
            continue
        if deck.case.dip and name in ("fdp", "terminal"):
            moment, stretch, energy_error = distal_response(deck, fields, name, centers=deck.dip_centers)
            s[name + "_dip_moment_N_mm"] = moment
            s[name + "_max_stretch"] = stretch
            checks[name + "_energy"] = dict(ok=energy_error < 1e-5, max_error_N_mm=energy_error)
        domain = list(deck.pieces).index(name) + 1
        stress = fields["stress", domain].reshape(len(a), *(n - 1 for n in grid.shape[1:4]), 6)
        if name in ORL:
            # 斜支靱帯の遠位端は側索に縫合。末節骨に直接かかるモーメントには加算しない。
            force, _, _, error = attachment_response(deck, fields, name)
            s[name + "_band_pull_N"] = -rotate(force, -a)[:, 0]
            checks[name + "_energy"] = dict(ok=error < 1e-5, max_error_N_mm=error)
            s[name + "_tension_N"] = section_tension(grid, stress, 6.0)
            path = np.linalg.norm(np.diff(grid, axis=3), axis=-1).sum(3).mean((1, 2))
            s[name + "_extension_mm"] = path - path[0]
            chord = np.linalg.norm(grid[:, :, :, -1] - grid[:, :, :, 0], axis=-1).mean((1, 2))
            s[name + "_end_distance_mm"] = chord
        elif name != "terminal":
            s[name + "_tension_N"] = section_tension(grid, stress, -8)
        if deck.case.dip and name in ("fdp", "terminal"):
            key = "terminal_tension_N" if name == "terminal" else "fdp_distal_tension_N"
            s[key] = section_tension(grid, stress, dip_origin()[0])
    s["minimum_volume_ratio"] = minimum
    checks["jacobian"] = dict(ok=bool(minimum.min() > 0), minimum_ratio=float(minimum.min()))
    checks["initial"] = dict(ok=bool(abs(a[0]) < 1e-5 and not deck.applied[0].any()))
    if not deck.applied.any():
        checks["unloaded"] = dict(ok=bool(np.max(abs(a)) < 1e-4), drift_deg=float(np.max(abs(a))))
    metrics = dict(
        peak_deg=float(a.max()),
        minimum_deg=float(a.min()),
        hyperextension_deg=float(max(0, -a.min())),
        peak_restoring_moment_N_mm=float(s["passive_moment_N_mm"].max()),
        final_deg=float(a[-1]),
        peak_time_s=float(deck.times[a.argmax()]),
        extension_deg=float(np.max(np.maximum.accumulate(a) - a)),
        a3_peak_extension_mm=float(s["a3_extension_mm"].max()),
    )
    if deck.case.dip:
        b = deck.dip_angles
        if ORL[0] in pos:
            s["orl_tension_N"] = sum(s[name + "_tension_N"] for name in ORL)
            s["orl_band_pull_N"] = sum(s[name + "_band_pull_N"] for name in ORL)
            metrics["peak_orl_tension_N"] = float(s["orl_tension_N"].max())
        metrics["dip_passive_peak_moment_N_mm"] = float(s["dip_passive_moment_N_mm"].max())
        check_distal_surfaces(deck, displacement, pos, checks, metrics, s)
        inspect_surfaces(deck, displacement, pos, checks, s)
        checks["dip_axis"] = dict(ok=bool(gap.max() < 2e-5), max_error_mm=float(gap.max()))
        checks["dip_initial"] = dict(ok=bool(abs(b[0]) < 1e-5))
        if not deck.applied.any():
            checks["dip_unloaded"] = dict(ok=bool(abs(b).max() < 1e-4), drift_deg=float(abs(b).max()))
        metrics.update(
            dip_peak_deg=float(b.max()),
            dip_peak_time_s=float(deck.times[b.argmax()]),
            dip_minimum_deg=float(b.min()),
            dip_final_deg=float(b[-1]),
            dip_extension_deg=float(np.max(np.maximum.accumulate(b) - b)),
            dip_max_axis_error_mm=float(gap.max()),
            fdp_peak_flexion_moment_N_mm=float(s["fdp_dip_moment_N_mm"].max()),
            terminal_peak_extension_moment_N_mm=float(-s["terminal_dip_moment_N_mm"].min()),
        )
    if deck.case.variant == "extension":
        # 自動細分の有無によらず全条件で同じ保持時刻。判定には表示丸め前の値を使う。
        held = deck.base_indices[deck.case.steps * 7 // 10]
        metrics.update(
            hold_time_s=float(deck.times[held]),
            hold_angle_deg=float(a[held]),
            rebound_deg=float(a[-1] - a.min()),
            hold_moment_N_mm={k: float(s[k + "_moment_N_mm"][held]) for k in PASSIVE if k in pos},
        )
    contact(deck, fields, s, checks, metrics, pos)
    return metrics, checks, s
