"""P01 の二つの不具合を切り分ける再試験。従来の full は変更しない。"""

from __future__ import annotations

from dataclasses import replace

from .model import baselines

LEVELS = ("", "_medium", "_fine")
LAYERS = {2: "_two", 4: "_four", 8: "_eight"}


def insertion():
    d = baselines()[0]
    cases = {}
    # 上下両面を固定した旧条件と骨側の面だけを固定した条件を、同じ系列で比較。
    for mount in ("clamp", "footprint"):
        prefix = "dorsal" if mount == "clamp" else "dorsal_footprint"
        c = replace(d, central_mount=mount)
        for level, suffix in enumerate(LEVELS):
            native = replace(c, level=level)
            mixed = replace(native, central_shell="standard")
            cases[prefix + suffix] = native
            cases[prefix + "_central_standard" + suffix] = mixed
            cases[prefix + "_all_standard" + suffix] = replace(mixed, peripheral_shell="standard")
            for n, label in LAYERS.items():
                cases[prefix + label + suffix] = replace(native, solid_layers=n)
    for level, suffix in enumerate(LEVELS):
        cases["dorsal_edge" + suffix] = replace(d, central_mount="edge", level=level)
    cases["dorsal_tail_fine"] = replace(d, central_mount="tail", level=2)
    cases["dorsal_edge_central_standard_fine"] = replace(d, central_mount="edge", central_shell="standard", level=2)
    cases["dorsal_edge_all_standard_fine"] = replace(
        cases["dorsal_edge_central_standard_fine"], peripheral_shell="standard"
    )
    # 中央索の要素形式とは別に、基節骨側の接触と厚さ分割の感度を調べる。
    for mount in ("clamp", "footprint"):
        prefix = "dorsal" if mount == "clamp" else "dorsal_footprint"
        solid = replace(d, central_mount=mount, solid_layers=2)
        cases[prefix + "_q89_two"] = replace(solid, contact_points=89)
        cases[prefix + "_tensor_two"] = replace(solid, tensor_penalty=True)
        base = replace(solid, tensor_penalty=True, contact_points=89)
        for n, label in LAYERS.items():
            cases[prefix + "_q89_tensor" + label] = replace(base, solid_layers=n)
        for level in (1, 2):
            cases[prefix + "_q89_tensor_two" + LEVELS[level]] = replace(base, level=level)
        for n in (233, 625):
            cases[prefix + f"_q{n}_tensor_two"] = replace(base, contact_points=n)
        cases[prefix + "_q89_tensor_all_standard"] = replace(
            base, solid_layers=0, central_shell="standard", peripheral_shell="standard"
        )
    return cases


def pressure():
    v = baselines()[1]
    cases = {}
    for n in (4, 16, 64, 89, 233, 625):
        prefix = "volar" if n == 4 else f"volar_q{n}"
        base = replace(v, contact_points=n)
        for layers, label in LAYERS.items():
            suffix = "" if layers == 2 else label
            cases[prefix + suffix] = replace(base, solid_layers=layers)
            if n in (89, 233, 625) or (n in (4, 64) and layers == 2):
                cases[prefix + "_tensor" + suffix] = replace(base, solid_layers=layers, tensor_penalty=True)
    # 同一の平面片内を分割した場合と、分割後に上下の輪郭を再生成した場合。
    for factor in (1, 2, 4):
        if factor != 1:
            cases[f"volar_a3_x{factor}"] = replace(v, a3_refinement=factor)
        for section in ("mesh", "analytic", "facets"):
            if factor == 1 and section != "analytic":
                continue
            cases[f"volar_{section}_x{factor}"] = replace(v, fdp_section=section, fdp_width_factor=factor)
    for n in (4, 89):
        for edge in ("refined", "rounded"):
            cases[f"volar_{edge}_q{n}"] = replace(v, contact_points=n, fds_edges=edge)
    for n, label in LAYERS.items():
        cases["volar_q1597_tensor" + (label if n != 2 else "")] = replace(
            v, solid_layers=n, tensor_penalty=True, contact_points=1597
        )
    # 面内のめり込みを追加検査したうえで、補正後も従来の P02 の全軸を比較。
    for suffix, variant in {
        "_medium": dict(level=1),
        "_fine": dict(level=2),
        "_low": dict(load=0.5),
        "_mid_load": dict(load=0.75),
        "_low_medium": dict(level=1, load=0.5),
        "_stiff": dict(penalty=2),
    }.items():
        cases["volar" + suffix] = replace(v, **variant)
        cases["volar_q89_tensor" + suffix] = replace(cases["volar_q89_tensor"], **variant)
    for suffix, variant in {
        "bone_medium": dict(bone_level=1),
        "bone_fine": dict(bone_level=2),
        "two_degree": dict(increment=2),
        "half_degree": dict(increment=0.5),
        "soft": dict(penalty=0.5),
        "reverse": dict(reverse=True),
        "long": dict(extension=4),
        "shell": dict(solid_layers=0),
        "refined": dict(fds_edges="refined"),
        "rounded": dict(fds_edges="rounded"),
    }.items():
        cases["volar_q89_tensor_" + suffix] = replace(cases["volar_q89_tensor"], **variant)
    return cases


def sections():
    """接触区間で計算する立体。各接触の主面で固定 4 点とも比較する。"""
    d, v = baselines()
    cases = {}
    for stem, base in (
        ("volar", v),
        ("dorsal", replace(d, solid_layers=2)),
        ("dorsal_footprint", replace(d, solid_layers=2, central_mount="footprint")),
    ):
        shared = replace(base, tensor_penalty=True)
        cases[f"{stem}_tensor"] = shared
        for order in (2, 4, 8):
            for layers, label in LAYERS.items():
                cases[f"{stem}_section{order}{label}"] = replace(shared, section_order=order, solid_layers=layers)
        # 数値感度は中間次数に固定して計算する。
        c = replace(shared, section_order=4)
        for suffix, options in {
            "medium": dict(level=1),
            "fine": dict(level=2),
            "soft": dict(penalty=0.5),
            "stiff": dict(penalty=2),
        }.items():
            cases[f"{stem}_section4_{suffix}"] = replace(c, **options)
        if not base.volar:
            continue
        for suffix, options in {
            "low": dict(load=0.5),
            "mid_load": dict(load=0.75),
            "low_medium": dict(level=1, load=0.5),
            "two_degree": dict(increment=2),
            "half_degree": dict(increment=0.5),
            "bone_medium": dict(bone_level=1),
            "bone_fine": dict(bone_level=2),
            "long": dict(extension=4),
            "reverse": dict(reverse=True),
            "refined": dict(fds_edges="refined"),
            "rounded": dict(fds_edges="rounded"),
        }.items():
            cases[f"{stem}_section4_{suffix}"] = replace(c, **options)
    return cases


def support():
    """全体の荷重配分と仮想層を同時に解く。材料差と層数差は区別する。"""
    base = replace(baselines()[0], central_mount="footprint")
    cases = {}
    for n, layer in LAYERS.items():
        for level, scale in enumerate(LEVELS):
            fixed = replace(base, level=level, solid_layers=n)
            attached = replace(fixed, support_layers=2, support_modulus=6)
            suffix = layer + scale
            cases["dorsal" + suffix] = replace(fixed, central_mount="clamp")
            cases["dorsal_footprint" + suffix] = fixed
            cases["dorsal_bond" + suffix] = attached
            if level == 0 or n == 2:
                for key, c in (("footprint", fixed), ("bond", attached)):
                    cases["dorsal_" + key + "_section4" + suffix] = replace(c, tensor_penalty=True, section_order=4)
            if (n, level) in ((2, 0), (4, 0), (2, 1)):
                for count in (1, 4):
                    cases[f"dorsal_bond{count}" + suffix] = replace(attached, support_layers=count)
                for e in (3, 12):
                    cases[f"dorsal_bond_E{e}" + suffix] = replace(attached, support_modulus=e)
            # 同一の補正済み接触で厚さ・弾性率を再検査する。腱側も 2、4、8 層で照合。
            if level == 0 or (level == 1 and n == 2):
                corrected = cases["dorsal_bond_section4" + suffix]
                for count in (1, 4):
                    cases[f"dorsal_bond{count}_section4" + suffix] = replace(corrected, support_layers=count)
                for e in (3, 12):
                    cases[f"dorsal_bond_E{e}_section4" + suffix] = replace(corrected, support_modulus=e)
    return cases


def fitting():
    """支持底面の高さの上界だけを細分。保持するすき間、骨・腱、要素数は同じ。"""
    base = thickness() | support()
    trials = {}
    for suffix in (*LAYERS.values(), "_sixteen", "_two_medium"):
        key = "dorsal_bond_section4" + suffix
        for n in (8, 128, 2048):
            name = key if n == 8 else f"{key}_fit{n}"
            trials[name] = replace(base[key], support_resolution=n)
    return trials


def enthesis():
    """縁の分布と厚さ方向の勾配を独立に変更。同じ材料分布内だけで P02 を判定する。"""
    base = support()["dorsal_bond_section4_two"]
    trials = {}
    for profile in ("uniform", "soft_rim", "proximal"):
        for grade in ("constant", "bone", "tendon"):
            for tendon, bond in ((2, 1), (2, 2), (2, 4), (2, 8), (4, 4), (8, 4)):
                name = f"dorsal_enthesis_{profile}_{grade}_t{tendon}_b{bond}"
                trials[name] = replace(
                    base, solid_layers=tendon, support_layers=bond, support_profile=profile, support_grade=grade
                )
    return trials


def recess():
    """自由壁の形状だけを変更。腱・支持の厚さ分割の比較は同じ形状ごとに行う。"""
    cases = {}
    for name, case in enthesis().items():
        varied = (case.support_profile, case.support_grade) == ("proximal", "bone")
        control = (
            case.support_profile == "uniform"
            and case.support_grade in ("constant", "bone")
            and case.layers == 2
            and case.support_layers == 4
        )
        if not (varied or control) or case.support_layers < 2:
            continue
        cases[name] = case
        levels = (2, 4, 8, 16) if varied and (case.layers, case.support_layers) == (2, 4) else (2, 4, 8)
        for n in levels:
            cases[f"{name}_r{n}"] = replace(case, support_recess=n / 16)
    return cases


def compression():
    """同じ壁形状と材料分布を保ち、支持層だけの体積圧縮の硬化を調べる。"""
    cases = {}
    for name, case in recess().items():
        if (case.support_profile, case.support_grade) != ("proximal", "bone") or case.support_recess not in (0, 0.25):
            continue
        cases[name] = case
        for a in (2, 4):
            cases[f"{name}_k{a}"] = replace(case, support_compression=float(a))
    return cases


def distortion():
    """同じ付着形状で体積項と等容項を独立に振る。別材料を格子収束の組に含めない。"""
    cases = {}
    for name, case in compression().items():
        if case.support_recess != 0.25 or case.support_compression not in (0.0, 2.0):
            continue
        cases[name] = case
        for b in (0.25, 1.0):
            cases[f"{name}_b{int(4 * b)}"] = replace(case, support_distortion=b)
    return cases


def mounts():
    """自動増分時の弦と円弧の差。指定角・荷重・支持面と求解条件を保つ。"""
    bases = support()
    cases = {}
    for key in ("dorsal_footprint_section4_two", "dorsal_bond_section4_two"):
        cases[key] = bases[key]
        for n in (2, 4):
            cases[f"{key}_mount{n}"] = replace(bases[key], mount_substeps=n)
    fine = replace(baselines()[0], level=2)
    return cases | {"dorsal_fine": fine, "dorsal_fine_mount8": replace(fine, mount_substeps=8)}


def profiles():
    """積分法を固定し、曲率による接触係数の変化・縁・断面の影響を分ける。"""
    base = replace(baselines()[1], section_order=4, tensor_penalty=True)
    cases = {}
    for n, layer in LAYERS.items():
        c = replace(base, solid_layers=n)
        cases["volar_section4" + layer] = c
        cases["volar_section4_nominal" + layer] = replace(c, tensor_penalty=False, nominal_penalty=True)
        for edge in ("refined", "rounded"):
            cases["volar_section4_" + edge + ("" if n == 2 else layer)] = replace(c, fds_edges=edge)
    for factor in (1, 2, 4):
        cases[f"volar_section4_analytic_x{factor}"] = replace(base, fdp_width_factor=factor, fdp_section="analytic")
        if factor != 1:
            cases[f"volar_section4_facets_x{factor}"] = replace(base, fdp_width_factor=factor, fdp_section="facets")
            cases[f"volar_section4_a3_x{factor}"] = replace(base, a3_refinement=factor)
    return cases


def widths():
    """FDP 幅 20→320 列。既存の両面を保つ系列と解析形状から切る系列を別々に扱う。"""
    base = profiles()["volar_section4_two"]
    cases = {"volar_section4_two": base}
    for section in ("analytic", "facets"):
        for n in (1, 2, 4, 8, 16):
            if section == "facets" and n == 1:
                continue
            cases[f"volar_section4_{section}_x{n}"] = replace(base, fdp_section=section, fdp_width_factor=n)
    return cases


def section_components():
    """80・160・320 列で FDP の基準面と厚さベクトルを交差させ、4 形状で解き直す。"""
    base = widths()["volar_section4_two"]
    return {
        f"volar_section4_{shape}_x{n}": replace(base, fdp_section=shape, fdp_width_factor=n)
        for n in (4, 8, 16)
        for shape in ("facets", "analytic_profile", "analytic_offset", "analytic")
    }


def fds_margin():
    """接触側の外縁を二倍刻みで細分し、CT への停止位置を新しい節点でも保つ。"""
    base = sections()["volar_section4_two"]
    return {
        "volar_section4_two": base,
        **{f"volar_section4_fds_margin_x{n}": replace(base, fds_edge_factor=n) for n in (2, 4, 8, 16)},
    }


def lengths():
    """FDP の長手の分割。2 軸目に幅分割を振り、方向を混ぜない比較を残す。"""
    cases = {name: c for name, c in widths().items() if c.fdp_width_factor <= 4 and c.fdp_section != "analytic"}
    for name, c in list(cases.items()):
        for n in (2, 4, 8) if c.fdp_width_factor == 1 else (2, 4):
            cases[f"{name}_longitudinal_x{n}"] = replace(c, fdp_length_factor=n)
    return cases


def fdp_length():
    """同一の区間積分で FDP の長手だけ 4→8→16 倍にする。"""
    base = sections()["volar_section4_two"]
    return {f"volar_section4_two_longitudinal_x{n}": replace(base, fdp_length_factor=n) for n in (4, 8, 16)}


def directions():
    """通常向きと主面入替を公称係数でも対にする。FDS と P2 の主面は同じまま。"""
    complete = sections() | profiles()
    cases = {f"volar_section4_{k}": complete[f"volar_section4_{k}"] for k in ("two", "reverse", "nominal_two")}
    cases["volar_section4_nominal_reverse"] = replace(cases["volar_section4_nominal_two"], reverse=True)
    return cases


def paired():
    """区間積分の両面化。主面の入替、積分の次数、厚み、係数をそれぞれ変更する。"""
    direct = profiles()["volar_section4_nominal_two"]
    base = replace(direct, paired_contact=True)
    return {
        "volar_section4_nominal_two": direct,
        "volar_section4_nominal_reverse": replace(direct, reverse=True),
        "volar_paired_two": base,
        "volar_paired_reverse": replace(base, reverse=True),
        "volar_paired_soft": replace(base, penalty=0.5),
        "volar_paired_stiff": replace(base, penalty=2.0),
        "volar_paired_order2": replace(base, section_order=2),
        "volar_paired_order8": replace(base, section_order=8),
        "volar_paired_four": replace(base, solid_layers=4),
        "volar_paired_eight": replace(base, solid_layers=8),
    }


def variation():
    """面内の線形化と移動境界を独立に検査。基準は同じ圧力・滑走則の両面積分。"""
    pair = paired()
    base = pair["volar_paired_two"]
    return {
        "volar_paired_two": base,
        "volar_paired_reverse": pair["volar_paired_reverse"],
        "volar_variation_rim": replace(base, contact_tangent="rim"),
        "volar_variation_interior": replace(base, contact_tangent="interior"),
        **{
            name.replace("_paired_", "_variation_"): replace(c, contact_tangent="full")
            for name, c in pair.items()
            if c.paired_contact
        },
    }


def paired_margin():
    """両向きの接触積分を保ち、FDS の接触縁細分と CT 停止点の再登録を併用する。"""
    base = precision()["volar_precision_two"]
    return {
        "volar_precision_two": base,
        **{f"volar_precision_fds_margin_x{n}": replace(base, fds_edge_factor=n) for n in (2, 4, 8, 16)},
    }


def paired_steps():
    """同じ時間・荷重履歴での角度刻み 2°・1°・0.5° と厚さ 2〜32 層を直交させる。"""
    return {
        name + suffix: replace(case, increment=step)
        for name, case in paired_layers().items()
        for suffix, step in (("_two_degrees", 2.0), ("", 1.0), ("_half_degree", 0.5))
    }


def paired_layers():
    """両向きの完全接線と丸め残差ありで、掌側4組織の厚さ方向を独立に検査する。"""
    base = precision()["volar_precision_two"]
    return {
        f"volar_precision_{name}": replace(base, solid_layers=n)
        for name, n in zip(("two", "four", "eight", "sixteen", "thirty_two"), (2, 4, 8, 16, 32), strict=True)
    }


def precision_controls():
    """厚み・面剛性を変えた両面積分にも変位の補正を適用し、通常出力と対にする。"""
    base = variation()
    return {
        f"volar_{suite}_{name}": replace(base[f"volar_variation_{name}"], position_correction=suite == "precision")
        for suite in ("variation", "precision")
        for name in ("two", "four", "eight", "soft", "stiff")
    }


def precision():
    """同じ両面接触を再計算し、変位の丸め残差を追加で保存した場合を比較する。"""
    base = variation()
    return {
        f"volar_{suite}_{name}": replace(base[f"volar_variation_{name}"], position_correction=suite == "precision")
        for suite in ("variation", "precision")
        for name in ("order2", "two")
    }


def edges():
    """同じ荷重履歴で、FDS 自由縁の形・細分と接触倍率への感度を交差させる。"""
    cases = sections()
    return {f"volar_section4_{s}": cases[f"volar_section4_{s}"] for s in ("soft", "two", "stiff")} | {
        prefix + suffix: replace(cases[prefix], penalty=k)
        for prefix in ("volar_section4_refined", "volar_section4_rounded")
        for suffix, k in (("_soft", 0.5), ("", 1.0), ("_stiff", 2.0))
    }


def thickness():
    """2→4→8 層の検査を保持し、同じ面内分割のまま 4→8→16 層でも検査する。"""
    inputs = sections() | support() | profiles()
    cases = {}
    for stem in (
        "volar_section4",
        "volar_section4_nominal",
        "dorsal_section4",
        "dorsal_footprint_section4",
        "dorsal_bond_section4",
    ):
        for label in LAYERS.values():
            cases[stem + label] = inputs[stem + label]
        cases[stem + "_sixteen"] = replace(inputs[stem + "_eight"], solid_layers=16)
    return cases


def volar_layers():
    """同じ面内格子での掌側の 8→16→32 層。2→4→8 層と 4→8→16 層の判定も残す。"""
    stem = "volar_section4_"
    cases = {k: v for k, v in thickness().items() if k in {stem + x for x in ("two", "four", "eight", "sixteen")}}
    cases[stem + "thirty_two"] = replace(cases[stem + "sixteen"], solid_layers=32)
    return cases


def attachment_controls():
    """付着を外した対照でも同じ補正接触を使い、中央索から側索への荷重移動を調べる。"""
    base = sections()
    return {
        f"{stem}_section4{suffix}": replace(base["dorsal_section4" + suffix], variant=variant)
        for stem, variant in (
            ("dorsal", "intact"),
            ("central_free", "central-release"),
            ("triangle_free", "triangle-release"),
            ("transverse_free", "transverse-release"),
        )
        for suffix in LAYERS.values()
    }


def dorsal_layers():
    """同じ中央索の拘束・材料・初期位置で厚さだけを細分する 5 系列。"""
    cases = {k: c for k, c in (thickness() | grading()).items() if not c.volar and c.layers >= 4}
    return cases | {
        k.removesuffix("_sixteen") + "_thirty_two": replace(c, solid_layers=32)
        for k, c in cases.items()
        if c.layers == 16
    }


def footprint_layers():
    """全厚固定・直接面支持・弾性支持を同じ 16→32→64 層で照合する。"""
    base = {k: c for k, c in dorsal_layers().items() if c.layers in (16, 32)}
    return base | {
        k.removesuffix("_thirty_two") + "_sixty_four": replace(c, solid_layers=64)
        for k, c in base.items()
        if c.layers == 32
    }


def volar_grading():
    """掌側の 4→8→16→32 層。層境界の配置と分割数を独立に変える。"""
    regular = {k: c for k, c in volar_layers().items() if c.layers >= 4}
    return regular | {
        k.replace("section4_", "section4_graded_"): replace(c, layer_spacing="graded") for k, c in regular.items()
    }


def grading():
    """表面近傍の厚さ方向の分割だけを変え、同じ層数の等間隔分割と比較。"""
    cases = {}
    regular = thickness()
    for stem in ("volar_section4", "dorsal_footprint_section4", "dorsal_bond_section4"):
        for suffix in ("_four", "_eight", "_sixteen"):
            c = regular[stem + suffix]
            cases[stem + suffix] = c
            cases[stem + "_graded" + suffix] = replace(c, layer_spacing="graded")
    return cases


def grids():
    """面内分割のたびに下面の節点と支持点が動く効果を分ける。"""
    cases = {}
    for label, base in (("volar_section4", sections()), ("volar_q89_tensor", pressure())):
        name = label + ("_two" if label.endswith("4") else "")
        c = base[name]
        cases[name] = c
        cases[label + "_medium"] = base[label + "_medium"]
        cases[label + "_fine"] = base[label + "_fine"]
        cases[label + "_sampled"] = replace(c, volar_grid="fine")
        cases[label + "_sampled_medium"] = replace(c, volar_grid="fine", level=1)
        cases[label + "_subdivided_medium"] = replace(c, volar_grid="coarse", level=1)
    return cases
