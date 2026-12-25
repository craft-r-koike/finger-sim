"""同一の Q4EAS シェルを表裏から接触させる独立試験。単位は mm, N, s, t。

F09 の支持部は変位ゼロ。駆動は深側の腱の端面に分配した一つの軸力のみ。
"""

from __future__ import annotations

import math

import numpy as np

from .model import Deck, tag

BOTH = (False, True)


def build_experiment(d: Deck) -> None:
    if d.case.test == "F09":
        tendon_pair(d)
    else:
        double_contact(d)


def double_contact(d: Deck) -> None:
    """中央は一層。全節点の z と sz は自由で、平板を介してのみ厚さ方向に駆動。"""
    c = d.case
    slide = c.test == "F08"
    h = c.thickness
    _, ids, faces = d.part("strip", c.shape, 0, 20.0, 4.0, h / 2, h)
    d.fix(ids, "y", BOTH)
    d.fix(ids[:, :, [0, -1]] if slide else ids, "x", BOTH)

    t = c.times
    s = t / t[-1]

    def ramp(x):
        return (1 - np.cos(np.pi * np.clip(x, 0, 1))) / 2

    press = ramp(6 * s) * ramp(6 * (1 - s))
    excursion = ramp((s - 1 / 6) * 3) * ramp((5 / 6 - s) * 3)
    sweep = d.curve(t, excursion.round(13)) if slide else None
    if slide:
        # ν=0 の neo-Hookean 一様圧縮を解き、各面の法線力 1 N を狙う。
        pressure = 1 / 80
        closure = h * (1 + pressure - math.sqrt(1 + pressure**2))
        clearance = 0.0
    else:
        clearance = 0.02
        closure = 0.05
    shift = 0.01 if c.variant == "offset" else 0.0
    mu = 0.1 if c.variant == "opposed" else 0.0
    for label, sign in (("upper", 1), ("lower", -1)):
        z = h / 2 + clearance
        _, plate, surface = d.part(label, (1, 1), 1, 24.0, 6.0, z + 1 if sign > 0 else -z, 1.0)
        d.fix(plate, "y")
        closure_wave = -sign * (clearance + closure / 2) * press + shift * excursion
        d.move(plate, "z", 1.0, lc=d.curve(t, closure_wave.round(13)))
        if slide:
            d.move(plate, "x", sign * 0.6, lc=sweep)
        else:
            d.fix(plate, "x")
        # 面は同じ節点・同じ並びを使う。下面の座標と自由度はソルバが選択する。
        d.interface(label, faces[0], surface[0][:, ::-1] if sign > 0 else surface[-1], bottom=sign < 0, friction=mu)


def pull_phase(c):
    """初期化を挟まず、時刻歴の同じ増分で同じ荷重を与える。"""
    cycle = c.times[: c.steps + 1]
    return np.r_[np.tile(cycle[:-1] / cycle[-1], c.cycles), 1.0]


def pull_curve(c):
    """無荷重から立ち上げ、一定荷重を保持し、除荷して最後は自由にする。"""
    s = pull_phase(c)

    def smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x**3 * (10 + x * (-15 + 6 * x))

    return smooth(s / 0.35) * smooth((0.85 - s) / 0.35)


def tendon_pair(d: Deck) -> None:
    """2 本の腱の軸方向を +x、両脇で支持した腱鞘の周方向を y とする合成模型。

    上側の腱は 2 接触組で同じ領域と節点を共有する。下面は深側の腱の上面、
    上面は腱鞘の下面に対向する。外部からの引張は深側にしか与えない。
    """
    c = d.case
    layers = c.solid_layers
    band_layers = c.sheath_layers or layers
    solver = d.root.find("Control/solver")
    # 接触が始まる時刻に準 Newton 更新を続けず、Newton 反復ごとに接線を作り直す。
    tag(solver.find("qn_method"), "max_ups", 0)
    solver.find("max_refs").text = str(c.max_reforms)
    k = c.shape[1]
    unloaded = c.variant == "unloaded"
    # 対照でも両方の接触判定は有効。隙間を大きくして一方の経路だけを切る。
    pair_gap = 1.2 if c.variant == "no-pair" else 0.03
    sheath_gap = 2.4 if c.variant == "no-sheath" else 0.02

    def tendon(name, length, width, z, rise):
        # 中央 5 mm は直線、外側は端に向かってなだらかに上がる。
        def height(x, y):
            return rise * (np.maximum(0.0, abs(x - 10) - 2.5) / 6.5) ** 2

        _, ids, faces = d.part(
            name,
            (6 * k, k),
            layers,
            length,
            width,
            z,
            0.4,
            height=height,
            nu=0.3,
            modulus=2.0,
            fiber=True,
            ksi=72.0,
            beta=3,
        )
        return ids, faces

    deep, deep_face = tendon("deep", 18.0, 2.0, -0.4 - pair_gap, 0.95)
    other, other_face = tendon("superficial", 20.0, 3.0, 0.0, 1.2)

    def arch(x, y):
        return -0.35 * np.maximum(0.0, np.abs(y) - 1.65) ** 2

    _, support, support_face = d.part(
        "sheath",
        (2 * k, 4 * k),
        band_layers,
        4.0,
        6.0,
        0.35 + sheath_gap,
        0.35,
        height=arch,
        nu=0.3,
        modulus=2.0 * c.sheath_scale,
        fiber=True,
        ksi=36.0 * c.sheath_scale,
        beta=3,
        fiber_axis="0,1,0",
    )

    def hold(nodes, axes, depth=layers):
        # 反力を読み取れるよう、拘束した 0 変位を明記する。
        for axis in axes:
            d.move(nodes, axis, 0, (False,) if depth else BOTH)

    hold(deep[:, :, -1], "xyz")
    hold(deep[:, :, 0], "yz")
    hold(other[:, :, [0, -1]], "xyz")
    hold(support[:, [0, -1], :], "xyz", band_layers)
    if c.damping_s:
        tag(tag(d.loads, "body_load", type="mass damping"), "C", c.damping_s)
    d.ramp = d.curve(c.times, pull_curve(c))
    # 引張端の幅方向は台形則、厚み方向は上下に等分。端部に与える合力は -pull_n。
    load = 0.0 if unloaded else -c.pull_n
    if layers:
        from .solid import end_weights

        weights = end_weights(layers, k)
        for w in np.unique(weights):
            d.force(deep[:, :, 0][weights == w], load * w, False)
    else:
        q = load / (2 * k)
        for bottom in BOTH:
            d.force(deep[0, 1:-1, 0], q, bottom)
            d.force(deep[0, [0, -1], 0], q / 2, bottom)

    params = dict(penalty=c.contact_scale, tolerance=0.001, gaptol=0.0001, radius=1.0, search_tol=0.001)
    free = c.variant == "frictionless"
    d.interface(
        "tendons",
        deep_face[-1],
        other_face[0][:, ::-1] if layers else other_face[0],
        bottom=False,
        second_bottom=not layers,
        friction=0.0 if free else c.tendon_mu,
        **params,
    )
    # 接触の片側積分による偏りを調べる。向きと座標は維持し、積分を行う面だけを選ぶ。
    band_face = support_face[0][:, ::-1] if band_layers else support_face[0]
    from_tendon = c.pulley_primary == "tendon"
    d.interface(
        "pulley",
        other_face[-1] if from_tendon else band_face,
        band_face if from_tendon else other_face[-1],
        bottom=not band_layers and not from_tendon,
        second_bottom=not band_layers and from_tendon,
        friction=0.0 if free else c.sheath_mu,
        **params,
    )
