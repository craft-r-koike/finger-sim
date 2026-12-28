"""P02。初期の荷重立上げを除き、屈曲・伸展を分けて共通角度で比較する。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import combinations

import numpy as np

from .. import jobs
from .metrics import onset
from .model import PipCase, baselines

AXES = (
    "level",
    "increment",
    "penalty",
    "reverse",
    "solid_layers",
    "bone_level",
    "extension",
    "central_shell",
    "peripheral_shell",
    "contact_points",
    "section_order",
    "support_layers",
    "support_resolution",
    "fdp_width_factor",
    "fdp_length_factor",
    "fds_edge_factor",
    "a3_refinement",
    "volar_grid",
    "layer_spacing",
    "mount_substeps",
    "tensor_penalty",
    "nominal_penalty",
    "paired_contact",
    "contact_tangent",
    "position_correction",
)
SWEEPS = {
    "level": (0, 1, 2),
    "bone_level": (0, 1, 2),
    "increment": (2.0, 1.0, 0.5),
    "penalty": (0.5, 1.0, 2.0),
    "solid_layers": (2, 4, 8),
}
# 既存の P02 の必須軸と区別し、追加試験もすべて同じ trend で判定する。
# テンソル積と格子則をまたぐ二点差は残すが、別の積分則を細分段階に混ぜない。
EXTRA_SWEEPS = (
    ("solid_layers", (4, 8, 16)),
    ("solid_layers", (8, 16, 32)),
    ("solid_layers", (16, 32, 64)),
    ("contact_points", (4, 16, 64)),
    ("contact_points", (16, 64, 256)),
    ("contact_points", (89, 233, 625)),
    ("contact_points", (233, 625, 1597)),
    ("section_order", (2, 4, 8)),
    ("mount_substeps", (1, 2, 4)),
    ("mount_substeps", (2, 4, 8)),
    ("support_layers", (1, 2, 4)),
    ("support_layers", (2, 4, 8)),
    ("support_resolution", (8, 128, 2048)),
    ("fds_edge_factor", (2, 4, 8)),
    ("fds_edge_factor", (4, 8, 16)),
    ("fdp_width_factor", (1, 2, 4)),
    ("fdp_width_factor", (2, 4, 8)),
    ("fdp_width_factor", (4, 8, 16)),
    ("fdp_length_factor", (1, 2, 4)),
    ("fdp_length_factor", (2, 4, 8)),
    ("fdp_length_factor", (4, 8, 16)),
    ("a3_refinement", (1, 2, 4)),
)


@dataclass
class Observation:
    case: PipCase
    row: dict
    angles: np.ndarray
    series: dict

    @classmethod
    def from_trial(cls, trial):
        c = trial.deck.case
        if trial.series is None:
            return cls(c, trial.row, np.empty(0), {})
        ix = trial.deck.base_indices[c.preload :]
        series = {k: np.asarray(v)[ix] for k, v in trial.series.items()}
        if not np.array_equal(series["angle_deg"], c.angles[c.preload :]):
            raise ValueError("指定した角度列と保存された PIP の時系列が異なります")
        return cls(c, trial.row, series["angle_deg"], series)

    @property
    def samples(self):
        top = int(np.argmax(self.angles))
        keys = [(int(i > top), float(a)) for i, a in enumerate(self.angles)]
        if len(keys) != len(set(keys)):
            raise ValueError("同一方向で角度が重複しています")
        return {k: i for i, k in enumerate(keys)}


def criteria(case, solid):
    # 量名 -> 相対許容差、絶対許容差、分類。N・mm・MPa、ひずみは無次元。
    tests = {"holding_N_mm": (0.03, 0.01, "transfer")}
    tendons = ("fdp", "fds_radial", "fds_ulnar") if case.volar else ("central", "band_radial", "band_ulnar")
    pairs = ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2") if case.volar else ("p1_dorsal", "p2_dorsal")
    for part in tendons:
        tests[part + "_tension_N"] = (0.03, 0.001, "transfer")
        tests[part + "_fiber_strain"] = (0.05, 0.0001, "tissue")
        if part.startswith("band"):
            for axis in "yz":
                tests[part + "_section_" + axis + "_mm"] = (0.0, 0.1, "position")
        if solid:
            tests[part + "_section_force_N"] = (0.05, 0.001, "boundary")
            tests[part + "_section_moment_N_mm"] = (0.05, 0.01, "boundary")
            tests[part + "_axial_MPa"] = (0.05, 0.001, "tissue")
    if solid:
        tests["external_work_N_mm"] = (0.05, 0.001, "boundary")
        tests["elastic_energy_N_mm"] = (0.05, 0.001, "boundary")
    if case.volar:
        for key in ("a3_strain", "a3_inside_strain", "a3_outside_strain", "a3_fiber_strain"):
            tests[key] = (0.05, 0.0001, "tissue")
        tests["a3_extension_mm"] = (0.05, 0.001, "tissue")
        tests["a3_axial_MPa"] = (0.05, 0.001, "tissue")
        tests["friction_loss_N_mm"] = (0.05, 0.001, "transfer")
    else:
        for key in ("triangle", "retinaculum_radial", "retinaculum_ulnar"):
            tests[key + "_fiber_strain"] = (0.05, 0.0001, "tissue")
    for name in pairs:
        tests[name + "_resultant_N"] = (0.05, 0.001, "transfer")
        tests[name + "_p95_MPa"] = (0.05, 0.001, "pressure")
        if name.endswith(("_fdp", "_a3")):
            tests[name + "_slip_mm"] = (0.05, 0.001, "sliding")
            if case.slip_x:
                tests[name + "_slip_x_mm"] = (0.05, 0.001, "sliding")
    return tests, pairs


def quantity(obs, key, ix):
    if key in obs.series:
        return obs.series[key][ix]
    # 切断面のベクトル値は成分の差を取ってからノルムを取る。
    part, unit = key.split("_section_")
    what, unit = unit.split("_", 1)
    return np.column_stack([obs.series[f"{part}_section_{what}_{axis}_{unit}"][ix] for axis in "xyz"])


def curve(a, b, rtol, atol, group, points):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or len(a) != len(points) or not len(a):
        raise ValueError("曲線の比較点が一致しません")
    delta = a - b
    if delta.ndim == 2:
        delta = np.linalg.norm(delta, axis=1)
        b = np.linalg.norm(b, axis=1)
    valid = np.isfinite(delta)
    # 両方とも全域で離れているとき、面圧は判定対象外。片方だけ接触は別に検出。
    missing = int(np.count_nonzero(np.isfinite(a) ^ np.isfinite(b))) if a.ndim == 1 else 0
    if not np.any(valid):
        return dict(ok=bool(group == "pressure" and not missing), group=group, defined=False, unmatched=missing)
    k = int(np.argmax(np.where(valid, abs(delta), -1)))
    peak = float(np.max(abs(b[valid])))
    err = float(abs(delta[k]))
    limit = max(atol, rtol * peak)
    branch, angle = points[k]
    values = dict(first_value=float(a[k]), second_value=float(b[k])) if a.ndim == 1 else {}
    return dict(
        ok=bool(err <= limit and (group == "pressure" or valid.all())),
        group=group,
        defined=True,
        max_abs=err,
        reference_peak=peak,
        relative=err / peak if peak else None,
        limit=limit,
        angle_deg=angle,
        branch="extension" if branch else "flexion",
        unmatched=missing,
        errors=[float(v) if np.isfinite(v) else None for v in delta],
        **values,
    )


def contact_changes(a, b, angles):
    """1 mN を超える接触が二点以上続き、相手の 2° 以内に対応がない点を検出。"""

    def sustained(x):
        active = x > 0.001
        pair = active[:-1] & active[1:]
        return np.r_[pair, False] | np.r_[False, pair]

    ix, iy = sustained(a), sustained(b)
    near = np.abs(angles[:, None] - angles[None, :]) <= 2
    missing = (ix & ~near[:, iy].any(1)) | (iy & ~near[:, ix].any(1))
    return angles[missing].tolist()


def numerical_axis(a, b):
    left, right = asdict(a), asdict(b)
    diff = {k for k in left if left[k] != right[k]}
    if bool(a.layers) != bool(b.layers):
        # 立体にはシェルの形式がない。両シェルを同じ立体に照合する。
        diff.discard("central_shell")
        diff.discard("peripheral_shell")
    if diff == {"nominal_penalty", "tensor_penalty"}:
        # 同じ自動係数に対する二つの排他的な補正法。
        diff.remove("tensor_penalty")
    if diff == {"level", "volar_grid"}:
        # L0 の双一次面の分割と L2 の共通節点の抽出には、それぞれ元の端点を用いる。
        native, derived = sorted((a, b), key=lambda c: c.volar_grid != "native")
        if native.volar_grid == "native" and (native.level, derived.volar_grid) in ((0, "coarse"), (2, "fine")):
            diff.remove("volar_grid")
    if diff == {"fdp_width_factor", "fdp_section"}:
        # 既存の双一次面を 1 倍のまま分割した場合は元のメッシュそのもの。
        coarse, fine = sorted((a, b), key=lambda c: c.fdp_width_factor)
        if coarse.fdp_width_factor == 1 and coarse.fdp_section == "mesh" and fine.fdp_section == "facets":
            diff.remove("fdp_section")
    if len(diff) != 1:
        return None
    name = diff.pop()
    return name if name in AXES else None


def compare(a, b, axis):
    """入力の違いが一因子だけの観測を比較。棄却解の差も診断用に残す。"""
    if axis not in AXES or numerical_axis(a.case, b.case) != axis:
        raise ValueError("P02 では一度に一因子だけ変更します")
    valid = all(x.row["status"] == "completed" for x in (a, b))
    head = dict(first=a.case.key, second=b.case.key, axis=axis, inputs_accepted=valid)
    if not a.series or not b.series:
        return dict(**head, ok=False, reason="未完了の計算を含む")
    tests, pairs = criteria(
        a.case,
        axis
        in ("solid_layers", "extension", "central_shell", "peripheral_shell", "support_layers", "support_resolution"),
    )
    if axis == "extension":
        tests = {k: v for k, v in tests.items() if k.endswith("_axial_MPa")}
        pairs = ()
    points, groups, curves = curve_set(a, b, tests, pairs)
    return dict(**head, ok=bool(valid and all(groups.values())), points=points, groups=groups, curves=curves)


def curve_set(a, b, tests, pairs):
    """共通指定姿勢での曲線、接触開始・継続と符号。入力条件の照合は呼び出し元で行う。"""
    x, y = a.samples, b.samples
    points = [p for p in x if p in y]
    if not points or len(points) != min(len(x), len(y)):
        raise ValueError("比較する角度列が包含関係になっていません")
    i, j = ([m[p] for p in points] for m in (x, y))
    curves = {k: curve(quantity(a, k, i), quantity(b, k, j), *rule, points) for k, rule in tests.items()}
    for name in pairs:
        # 面圧だけが大きく変化する場合に、同時点の分担荷重と面積も検証できるよう残す。
        pressure = curves[name + "_p95_MPa"]
        if pressure["defined"]:
            point = (int(pressure["branch"] == "extension"), pressure["angle_deg"])
            for label, obs, at in (("first", a, x[point]), ("second", b, y[point])):
                for field in ("normal_N", "area_mm2"):
                    series = obs.series.get(name + "_" + field)
                    if series is not None:
                        pressure[label + "_" + field] = float(series[at])
        key = name + "_resultant_N"
        for branch in ("flexion", "extension"):
            events = []
            for ob in (a, b):
                top = int(ob.angles.argmax())
                ix = slice(top + 1) if branch == "flexion" else slice(top, None)
                events.append(onset(ob.angles[ix], ob.series[key][ix]))
            u, v = events
            ok = (u is None and v is None) or (u is not None and v is not None and abs(u[1] - v[1]) <= 2)
            curves[name + "_" + branch + "_onset_deg"] = dict(ok=bool(ok), group="contact", first=u, second=v)
            turn = int(np.argmax(a.angles[i]))
            cut = slice(turn + 1) if branch == "flexion" else slice(turn, None)
            changes = contact_changes(a.series[key][i][cut], b.series[key][j][cut], a.angles[i][cut])
            curves[name + "_" + branch + "_state"] = dict(ok=not changes, group="contact", angles_deg=changes)
    ha, hb = a.series["holding_N_mm"][i], b.series["holding_N_mm"][j]
    sign = (ha * hb < 0) & (np.minimum(abs(ha), abs(hb)) > 0.01)
    curves["holding_sign"] = dict(ok=not sign.any(), group="transfer", reversals=np.flatnonzero(sign).tolist())
    groups = {
        g: all(v["ok"] for v in curves.values() if v["group"] == g)
        for g in sorted({v["group"] for v in curves.values()})
    }
    return points, groups, curves


def comparisons(obs):
    """同じ試験で数値設定が一つだけ異なる組を抽出。荷重・付着・切離条件は混ぜない。"""
    pairs = []
    for a, b in combinations(obs, 2):
        axis = numerical_axis(a.case, b.case)
        if axis is None:
            continue
        if (getattr(a.case, axis) > getattr(b.case, axis)) != (axis == "increment"):
            a, b = b, a
        pairs.append(compare(a, b, axis))
    return pairs


def trend(first, second):
    """粗対中が不合格の量は、中対細の絶対差が縮小することも要求する。"""
    if "curves" not in first or "curves" not in second:
        return dict(ok=False, reason="比較点が不足")
    failed = []
    for k, v in second["curves"].items():
        old = first["curves"][k]
        if not v["ok"] or (not old["ok"] and "max_abs" in old and v.get("max_abs", np.inf) >= old["max_abs"]):
            failed.append(k)
    return dict(ok=bool(not failed and first["inputs_accepted"] and second["inputs_accepted"]), violations=failed)


def _scopes(obs, sweeps, index, references):
    """各基準試験の必要条件。背側はシェル、掌側は HEX8 2 層の数値感度を調べる。"""
    seen = {o.case.key for o in obs}
    results = []
    for c in references:
        if c.key not in seen:
            continue

        axes = {}
        for axis, levels in SWEEPS.items():
            keys = [replace(c, **{axis: level}).key for level in levels]
            axes[axis] = next((s["ok"] for s in sweeps if s["ids"] == keys), None)
        solid = replace(c, solid_layers=2)
        axes.update(
            reverse=index.get((c.key, replace(c, reverse=True).key), {}).get("ok"),
            domain=index.get((solid.key, replace(solid, extension=4).key), {}).get("ok"),
            shell_solid=None
            if c.section_order
            else index.get((replace(c, solid_layers=0).key, replace(c, solid_layers=8).key), {}).get("ok"),
        )
        results.append(dict(baseline=c.key, variant=c.variant, required=axes, ok=all(axes.values())))
    return results


def projection_repeats(obs):
    """x 方向の出力有無だけを変えた再計算の、全共通系列を検査する。"""
    by_case = {o.case: o for o in obs}
    extra = {
        pair + "_slip_x" + suffix
        for pair in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3")
        for suffix in ("_step_mm", "_mm")
    }
    checks = []
    for b in obs:
        if not b.case.slip_x:
            continue
        a = by_case.get(replace(b.case, slip_x=False))
        if a is None:
            continue
        row = dict(first=a.case.key, second=b.case.key, ok=False)
        if not a.series or not b.series:
            row["reason"] = "未完了の計算を含む"
        elif (a.series.keys() ^ b.series.keys()) != extra or not extra.issubset(b.series):
            row["reason"] = "滑走 x 成分以外の出力にも相違があるか、出力が足りない"
        else:
            common = {k: b.series[k] for k in a.series}
            errors = jobs.history_difference(common, a.series)
            row.update(
                ok=all(o.row["status"] == "completed" for o in (a, b))
                and not any(v["failed_steps"] for v in errors.values()),
                samples=len(a.angles),
                signals=len(errors),
                series=errors,
            )
        checks.append(row)
    return checks


def evaluate(obs):
    if not obs or len({v.case.key for v in obs}) != len(obs):
        raise ValueError("試験が未指定または重複しています")
    pairs = comparisons(obs)
    index = {(p["first"], p["second"]): p for p in pairs}
    sweeps = []
    by_key = {o.case.key: o.case for o in obs}
    later = {}
    for p in pairs:
        later.setdefault((p["axis"], p["first"]), []).append(p["second"])
    diagnostic = set()
    solid_final = set()
    for p in pairs:
        axis = p["axis"]
        first, second = p["first"], p["second"]
        values = (getattr(by_key[first], axis), getattr(by_key[second], axis))
        end = next(
            (seq[2] for key, seq in (*SWEEPS.items(), *EXTRA_SWEEPS) if axis == key and seq[:2] == values),
            None,
        )
        if end is None:
            continue
        # 実在する一因子対をつなぐ。L2 の形状から抽出した格子では最終段が
        # 通常の L2 と共通であり、属性を機械的に置換すると取り落とす。
        ends = [
            k
            for k in later.get((axis, second), ())
            if getattr(by_key[k], axis) == end and index.get((first, k), {}).get("axis") == axis
        ]
        if not ends:
            continue
        if len(ends) != 1:
            raise ValueError("同一の細分系列に複数の終点があります")
        last = ends[0]
        sweeps.append(dict(axis=axis, ids=[first, second, last], **trend(p, index[second, last])))
        # 粗対中および粗対細も報告する。三段階の合否には中対細と差の縮小を用いる。
        diagnostic.update([(first, second), (first, last)])
        if axis == "solid_layers":
            solid_final.add((second, last))
            if end > 8:
                # 追加の細分で元の最終対やシェル対 8 層の判定を上書きしない。
                for earlier, case in by_key.items():
                    if 0 < case.layers < values[0] and index.get((earlier, first), {}).get("axis") == axis:
                        diagnostic.add((earlier, last))
                continue
            # 立体 3 段階をすべて解いた場合は、同じ条件の各シェルを 8 層と比較。
            # 立体専用の形状から存在しないシェルを生成しない。
            for shell, case in by_key.items():
                if not case.layers and (shell, last) in index and index[shell, last]["axis"] == axis:
                    diagnostic.update([(shell, first), (shell, second)])
    for key, item in index.items():
        item["diagnostic_only"] = key in diagnostic and key not in solid_final
    scopes = _scopes(obs, sweeps, index, baselines())
    # 旧入力と補正後の基準系列は別に判定し、不足する軸は旧系列の結果で補わない。
    candidate = replace(baselines()[1], contact_points=89, tensor_penalty=True)
    candidate_scopes = _scopes(obs, sweeps, index, [candidate])
    for scope in candidate_scopes:
        scope["label"] = "掌側・89 点・法線剛性補正"
    clipped = replace(baselines()[1], section_order=4, tensor_penalty=True)
    for scope in _scopes(obs, sweeps, index, [clipped]):
        scope["label"] = "掌側・区間積分 4 点・法線剛性補正"
        candidate_scopes.append(scope)
    paired = replace(clipped, tensor_penalty=False, nominal_penalty=True, paired_contact=True)
    for scope in _scopes(obs, sweeps, index, [paired]):
        scope["label"] = "掌側・両面の区間積分 4 点・公称係数"
        candidate_scopes.append(scope)
    for scope in _scopes(obs, sweeps, index, [replace(paired, contact_tangent="full")]):
        scope["label"] = "掌側・両面の区間積分 4 点・公称係数・接触域の変化を含む接線"
        candidate_scopes.append(scope)
    repeats = projection_repeats(obs)
    ok = bool(
        pairs
        and all(v.row["status"] == "completed" for v in obs)
        and all(r["ok"] for r in repeats)
        and all(item["ok"] for item in sweeps)
        and all(p["ok"] for p in pairs if not p["diagnostic_only"])
    )
    return dict(
        format=1,
        test="P02",
        ok=ok,
        full_convergence=bool(ok and len(scopes) == len(baselines()) and all(v["ok"] for v in scopes)),
        inputs=[dict(case=asdict(v.case), row=v.row) for v in obs],
        pairs=pairs,
        repeats=repeats,
        sweeps=sweeps,
        scopes=scopes,
        candidate_scopes=candidate_scopes,
    )


def read_inputs(directories):
    for root in directories:
        for job, c, meta in jobs.batches(root):
            if c.test != "P01":
                raise ValueError("P02 の入力は P01 だけです")
            yield Observation.from_trial(jobs.read_trial(job, c, meta))


def assess(directories, out):
    if out.exists():
        raise FileExistsError(f"既存の結果を上書きしません {out}")
    data = evaluate(list(read_inputs(directories)))
    jobs.save(out, data)
    print(
        out,
        len(data["pairs"]),
        "comparisons",
        "PASS" if data["ok"] else "FAIL",
        "P02 全項目合格" if data["full_convergence"] else "P02 全項目未達",
    )
    return data["ok"]
