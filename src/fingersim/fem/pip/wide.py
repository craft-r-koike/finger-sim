"""厚みを持つ二関節自由運動モデル。座標、力、時間の単位は mm, N, s。"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from ..model import tag
from .distal import add_dip
from .drive import DriveDeck
from .geometry import bones, dip_origin
from .model import PipCase, PipDeck, face, sew

SIDES = ((1, "radial"), (-1, "ulnar"))


@dataclass(frozen=True)
class WideCase:
    steps: int = 150
    duration: float = 0.45
    flexor: float = 1.2
    fds: float = 0.125
    central: float = 2.63
    lateral: float = 1.37
    damping: float = 1.31
    dip_damping: float = 0.49
    test: str = "IP-ROM"
    variant: str = "release"
    dynamic = contact = requires_patch = dip = True
    level = preload = 0
    layers = 2
    slip_x = reverse = paired_contact = False

    def __post_init__(self):
        if self.variant not in ("release", "taper", "hold"):
            raise ValueError("終盤の荷重は release、taper または hold です")
        if self.test != "IP-ROM" or type(self.steps) is not int or not 10 <= self.steps <= 2000:
            raise ValueError("IP-ROM の解析条件が不正です")
        for name in ("duration", "flexor", "fds", "central", "lateral", "damping", "dip_damping"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} には有限の正値を指定してください")

    @property
    def key(self):
        data = json.dumps(asdict(self), sort_keys=True).encode()
        return "IP-ROM-" + hashlib.sha256(data).hexdigest()[:12]

    @cached_property
    def times(self):
        return np.linspace(0, self.duration, self.steps + 1)

    @cached_property
    def loads(self):
        """近位の4荷重 [N]。FDS は片側、側索は両側の合計。"""

        def smooth(t):
            u = np.clip(t, 0.0, 1.0)
            return u * u * (3 - 2 * u)

        t = self.times
        up = smooth(t / 0.059)
        down = smooth((t - 0.133) / 0.062)
        f = up * (1 - down)
        # 時間だけを参照する開ループ入力。中央索の増荷に続いて左右の側索を引く。
        if self.variant in ("release", "hold"):
            central = 1 - 0.72 * smooth((t - 0.309) / 0.088)
            lateral = smooth((t - 0.265) / 0.094)
        else:
            central = 1 - 0.78 * smooth((t - 0.315) / 0.092)
            lateral = smooth((t - 0.275) / 0.095) * (1 - 0.65 * smooth((t - 0.389) / 0.057))
        # 保持対照と同じ立ち上げを使い、終盤のみ両伸筋の荷重を緩める。
        relax = 1 - smooth((t - 0.421) / 0.025) if self.variant == "release" else 1
        return np.column_stack(
            (
                self.flexor * f + (0.08 - 0.05 * down) * up,
                self.fds * f + (0.04 - 0.029 * down) * up,
                up * (0.04 + self.central * down * central * relax),
                up * (0.10 + self.lateral * down * (0.045 + 0.955 * lateral) * relax),
            )
        )

    @property
    def forces(self):
        return self.loads[:, 2]


def xyz(*args):
    return np.stack(np.broadcast_arrays(*args), axis=-1)


def dorsal(d):
    """左右の側索は全厚で三角靱帯・終止腱に連続。横支・斜支の遠位縁も縫合する。"""
    x, y = np.meshgrid(np.r_[np.linspace(-20, -11, 10)[:-1], np.linspace(-11, 4.6, 40)], np.linspace(-1.45, 1.45, 7))
    z = 5.49 + 0.7 * (4.6 - x) / 24.6
    top = xyz(x, y, z + 0.62)
    d.sheet("central", top, 0.62, back=top - [0, 0, 0.62])
    bands = []
    for side, label in SIDES:
        x, w = np.meshgrid(np.arange(-20.0, 21.0), np.linspace(-0.9, 0.9, 5))
        t = np.clip((x - 8.0) / 12.0, 0.0, 1.0)
        s = t * t * (3 - 2 * t)
        a = side * (1 - s) * np.pi / 2
        center = xyz(x, side * (8.35 - 6.35 * s) + w * np.cos(a), 3.0 + 1.32 * s - w * np.sin(a))
        normal = 0.30 * xyz(0, np.sin(a), np.cos(a))
        band = d.sheet("band_" + label, center + normal, 0.60, back=center - normal)
        bands.append(band)
        for name, lo, origin, e, ksi in (
            ("retinaculum", -6, (-7.4, 9.4, -4.25), 0.48, 4.0),
            ("orl", 5, (-0.3, 10.55, -3.4), 0.48, 4.0),
        ):
            win = slice(lo + 20, lo + 23)
            edge = -1 if side > 0 else 0
            end = band.reference[:, edge, win]
            ids = band.nodes[:, edge, win]
            u = np.arange(3)
            start = xyz(origin[0] + u * 0.85, side * origin[1], origin[2])
            if lo > 0:
                start[:, 2] -= 0.50 * (u - 1)
            if side < 0:
                start, end, ids = start[::-1], end[:, ::-1], ids[:, ::-1]
            t = np.linspace(0, 1, 6 if lo < 0 else 10)[None, :, None]
            mid = (1 - t) * start[:, None] + t * end[1, :, None]
            mid[..., 1] += side * (0.68 if lo > 0 else 0.75) * np.sin(np.pi * t[..., 0])
            n = (1 - t) * np.array([0, side * 0.19, 0]) + t * (end[-1] - end[0])[:, None] / 2
            strip = d.sheet(name + "_" + label, mid + n, 0.38, e=e, ksi=ksi, back=mid - n)
            d.ties.append((strip.nodes[:, :, -1], ids))
    r, u = bands
    a, b = u.reference[-1, -1, -6:], r.reference[-1, 0, -6:]
    tri = d.sheet(
        "triangle",
        np.linspace(a, b, 9),
        0.6,
        back=np.linspace(u.reference[0, -1, -6:], r.reference[0, 0, -6:], 9),
        transverse=True,
    )
    d.ties.extend([(tri.nodes[:, 0], u.nodes[:, -1, -6:]), (tri.nodes[:, -1], r.nodes[:, 0, -6:])])
    seam = np.concatenate((u.nodes[:, :, -1], tri.nodes[:, 1:-1, -1], r.nodes[:, :, -1]), axis=1)
    edge = np.concatenate((u.reference[-1, :, -1], tri.reference[-1, 1:-1, -1], r.reference[-1, :, -1]))
    t = np.linspace(0, 1, 24)[None, :, None]
    end = xyz(28.8, np.linspace(-2.75, 2.05, len(edge)), 4.04)
    top = (1 - t) * edge[:, None] + t * end[:, None]
    tt = d.sheet("terminal", top, 0.60, back=top - [0, 0, 0.60])
    d.ties.append((tt.nodes[:, :, 0], seam))
    sew(d)
    for name, s in d.sheets.items():
        if name.startswith("orl_"):
            # 近位縁の厚み方向の列で力を受け、長軸の向きが変わるのを許す。
            # 端面全体を固定すると、深屈曲で第一列の要素角が折り返す。
            d.mount(s, (1, 0), 0)
        elif name.startswith("retinaculum_"):
            d.mount(s, (slice(None), 0), 0)
    # 側方への脱落だけを防ぐ理想案内。長軸 x と背掌方向 z は自由。
    for b in bands:
        d.fix(b.nodes[1, 2, 10:34:2], "y")
    d.anchor_distal(tt)
    d.mount(d.sheets["central"], (slice(None), -1), 1)


def volar(d):
    """中節骨に停止する FDS の二束の間を FDP が通り、末節骨へ達する。"""
    x, y = np.meshgrid(
        np.r_[np.linspace(-19.0, 2.0, 31)[:-1], np.linspace(2.0, 21.0, 45)[:-1], np.linspace(21.0, 31.2, 16)],
        np.linspace(-1.5, 1.5, 4),
    )
    z = np.interp(x, [-19, 0, 12, 24, 28, 31.2], [-7.1, -6.65, -5.35, -4.45, -4.6, -3.24])
    top = xyz(x, y, z)
    fdp = d.sheet("fdp", top, 0.9, back=top - [0, 0, 0.9])
    d.anchor_distal(fdp)
    for side, label in SIDES:
        x, y = np.meshgrid(np.linspace(-19.0, 11.5, 33), side * 2.78 + np.linspace(-0.58, 0.58, 3))
        z = np.interp(x, [-19, 0, 6, 11.5], [-8.04, -6.95, -5.86, -3.62])
        top = xyz(x, y, z)
        fds = d.sheet("fds_" + label, top, 0.70, back=top - [0, 0, 0.70])
        d.mount(fds, (slice(None), -1), 1)
    for name, x0, z0, width in (("a3", -10.15, -8.55, 4.9), ("a4", 16.4, -6.55, 3.85)):
        t, y = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(-width, width, 9))
        z = z0 + 0.15 * (y / width) ** 12 - 0.98 * t * t
        top = xyz(x0 + 2.7 * t, y, z)
        back = top - [0, 0, 0.80]
        # 掌側の近位支持部は末端の角で荷重を受けない円弧状の立体。
        if name == "a3":
            t, y = np.meshgrid(np.linspace(-0.58, 1.35, 20), np.linspace(-width, width, 11))
            top = xyz(x0 + 4.15 * np.sin(t), y, z0 + 4.15 * (np.cos(t) - 1))
            back = top - 0.8 * xyz(np.sin(t), 0, np.cos(t))
        arch = d.sheet(name, top, 0.8, back=back, e=12.0, ksi=150.0, transverse=True)
        d.mount(arch, ([0, -1], slice(None)), int(name == "a4"))


def supports(d, distal):
    """掌側板の近位両翼と遠位端を骨に結合。左右の側副靱帯は独立した体積を持つ。"""
    base = d.dip_axis if distal else np.zeros(3)
    start, end = ("p2", "p3") if distal else ("p1", "p2")
    prefix = "dip_" if distal else ""
    span = 5.55 if distal else 6.85
    depth = 3.17 if distal else 4.06
    t, w = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 13))
    corner = w**12 if distal else w**24
    x = (1 - t) * ((2.35 - 2.55 * corner) if distal else (2.92 - 3.02 * corner)) + t * (4.38 if distal else 4.12)
    z = -depth + (depth - (0.78 if distal else 0.47)) * corner * (1 - t)
    top = xyz(x, span * w, z) + base
    h = 0.30 if distal else 0.4
    plate = d.sheet(prefix + "plate" if distal else "volar_plate", top, h, back=top - [0, 0, h], e=0.55, ksi=45.0)
    d.anchors.setdefault(start, []).append(plate.nodes[:, [0, -1], 0].ravel())
    d.anchors.setdefault(end, []).append(plate.nodes[:, :, -1].ravel())
    for side, label in SIDES:
        t, w = np.meshgrid(np.linspace(0, 1, 8), np.linspace(-0.58, 0.58, 5))
        y = side * (span + 0.16)
        inside = base + xyz(-0.18 + 5.65 * t, y, 0.10 - 1.28 * t - side * w)
        strip = d.sheet(
            prefix + "collateral_" + label, inside + [0, side * 0.36, 0], 0.36, e=0.5, ksi=35.0, back=inside
        )
        d.anchors[start].append(strip.nodes[:, 2, 0].ravel())
        d.anchors[end].append(strip.nodes[:, :, -1].ravel())


class WideDeck(DriveDeck):
    sheet = PipDeck.sheet

    def __init__(self, drive):
        self.drive = drive
        # P2 座標で一定。関節拘束と P3 の剛体中心、姿勢の独立検査で共通。
        self.dip_axis = dip_origin() + [-0.30, 0, -0.50]
        self.rb = {}
        self.triangles = {}
        self.anchors = {}
        self.pairs = {}
        PipDeck.__init__(
            self, PipCase(dynamic=True, solid_layers=drive.layers, ls_check_jacobians=True, penalty=0.30), drive=drive
        )
        dorsal(self)
        self.dorsal_sheets = self.sheets.copy()
        volar(self)
        supports(self, False)
        supports(self, True)
        for b in bones(distal=True):
            self.bone(b)
        for col, names in enumerate(
            (("fdp",), ("fds_radial", "fds_ulnar"), ("central",), ("band_radial", "band_ulnar"))
        ):
            self.ramp = self.curve(self.times, drive.loads[:, col])
            for name in names:
                PipDeck.pull(self, self.sheets[name], 0.5 if col == 3 else 1.0)
        add_dip(self)

        for a, b in (("fdp", "p2"), ("fdp", "p3"), ("terminal", "p3")):
            self.pairs[a + "_" + b] = (a, b)
        self.connect()
        for name, ids in self.anchors.items():
            group = tag(self.bc, "bc", type="rigid", node_set=self.nodeset(np.concatenate(ids)))
            tag(group, "rb", self.rb[name])
        damper = tag(self.rigid, "rigid_connector", type="rigid angular damper")
        tag(damper, "body_a", self.rb["p1"])
        tag(damper, "body_b", self.rb["p2"])
        tag(damper, "c", drive.damping)
        self.case = drive
        tag(self.root.find("Control/solver"), "lstol", 0.9)
        self.root.find("Control/solver/max_refs").text = "17"

    def connect(self):
        def pair(a, b, bottom=True, scale=1.0):
            second = (self.triangles[b], False) if b in self.triangles else face(self.sheets[b], not bottom)
            if b == "p2" and a in ("triangle", "terminal"):
                scale = 3.05
            if a.startswith("band") and b == "p2":
                scale = 2.0
            if a == "central":
                scale = 2.1
            self.pair(a + "_" + b, face(self.sheets[a], bottom), second, penalty_scale=scale)
            self.pairs[a + "_" + b] = (a, b)

        for a in ("central", "band_radial", "band_ulnar", "triangle", "terminal"):
            for b in ("p2",) if a in ("triangle", "terminal") else ("p1", "p2"):
                pair(a, b)
        for a in ("fdp", "fds_radial", "fds_ulnar"):
            pair(a, "a3")
            pair(a, "p1", False)
            pair(a, "volar_plate", False)
            if a != "fdp":
                pair(a, "p2", False)
        pair("fdp", "a4")
        pair("fdp", "dip_plate", False)
        for prefix, parts in (("", ("p1", "p2")), ("dip_", ("p2", "p3"))):
            for b in parts:
                pair("dip_plate" if prefix else "volar_plate", b, False, 5)
                for _, label in SIDES:
                    pair(prefix + "collateral_" + label, b, True, 5)
