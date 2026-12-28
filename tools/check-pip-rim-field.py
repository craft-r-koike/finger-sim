"""同じ初期形状・材料・端の運動の付着層を材料座標で比較。全積分点の評価とは区別する。"""

from __future__ import annotations

import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import fold_bounds, rim_field, rim_pressure

gradient = runpy.run_path(str(Path(__file__).with_name("check-pip-attachment-gradient.py")))
checks = gradient["api"]["checks"]
api = checks["api"]
table = gradient["table"]
check = gradient["check"]


def points():
    """区画幅の 1/3, 2/3 で腱幅を標本化。深さ 3/4, 7/8 は両側から評価。"""
    along = np.r_[0.0, 2.0 ** (-np.arange(9, -1, -1)) / 24]
    across = (np.arange(12)[:, None] + np.array([1 / 3, 2 / 3])).ravel() / 12
    depths = np.array([1 / 6, 1 / 3, 2 / 3, 17 / 24, 3 / 4, 3 / 4, 19 / 24, 5 / 6, 7 / 8, 7 / 8, 11 / 12, 23 / 24, 1.0])
    ijk = np.indices((len(along), len(across), len(depths))).reshape(3, -1).T
    values = np.column_stack([k[ijk[:, j]] for j, k in enumerate((along, across, depths))])
    side = np.zeros_like(values, bool)
    side[:, 2] = np.isin(ijk[:, 2], [4, 8, 12])
    return values, side


def field(model, x, r):
    """変形を解いた積分則・材料分布で元の値を検算。全体と第 1 区画を固定する。"""
    g = model.blocks[1]
    E, _, ksi = model.laws[1]
    J, _, tau, W, _ = g.field(x, E, ksi, model.factors[1])
    vol = g.volume
    mean = rim_field.volume_moments(vol, tau)
    for key, value in (
        ("min_J", J.min()),
        ("max_shear_MPa", tau.max()),
        ("mean_shear_MPa", mean["mean"]),
        ("volume_mm3", vol.sum()),
        ("energy_N_mm", (W * vol).sum()),
    ):
        check(value, float(r["support_" + key]), key)
    q = g.extreme(tau)
    cell = np.ravel_multi_index((q["layer"], q["row"], q["col"]), g.shape)
    for key in ("depth", "s", "layer", "row", "col", "gp"):
        check(q[key], float(r["support_max_shear_MPa_" + key]), key)
    width = g.position(np.arange(g.shape[2] + 1))
    use = g.indices[:, 2] < model.old_bond[1]
    if width[model.old_bond[1]] != 1 / 8:
        raise ValueError("近位の評価域の長さが異なります")
    return dict(
        volume_mm3=vol.sum(),
        shear_rms_MPa=mean["rms"],
        shear_volume_mm3=mean["effective_volume_mm3"],
        first_volume_mm3=vol[use].sum(),
        first_energy_N_mm=(W[use] * vol[use]).sum(),
        first_mean_shear_MPa=np.average(tau[use], weights=vol[use]),
        peak_s=q["s"],
        peak_depth=q["depth"],
        peak_width_row=q["row"],
        peak_width_start=model.row_coordinates[q["row"]],
        peak_width_end=model.row_coordinates[q["row"] + 1],
        peak_cell_volume_mm3=vol[cell].sum(),
        peak_cell_energy_N_mm=(vol[cell] * W[cell]).sum(),
        peak_cell_fraction=vol[cell].sum() / vol.sum(),
        peak_J=J[cell, q["gp"]],
        peak_cell_interval=width[q["col"] + 1] - width[q["col"]],
    )


def surface_check(model, op, x, head, response, wall):
    """保存済みの P2 接触の面積、荷重、順位面を別の積分実装で照合。"""
    if not model.p2_order:
        raise ValueError("中節骨に接触するモデルが必要です")
    ids = model.grid[0]
    q = rim_pressure.Surface(
        model.row_coordinates, model.columns, model.X[ids], x[ids], model.stiffness, model.triangles, model.radius
    )
    if not np.array_equal(ids.ravel()[q.faces], model.faces):
        raise ValueError("主面の番号または向きが一致しません")
    saved = dict(
        source=head["source"],
        trial=head["trial"],
        order=model.p2_order,
        **{key: head[key] for key in ("width", "interior", "length", "tip", "contact_split", "wall_contact")},
    )
    detail = q.native(model.p2_order, api["strip"]["quad"]["sections"])
    for key, src in (("area_mm2", "area_mm2"), ("load_N", "normal_N"), ("p95_MPa", "p95_MPa"), ("face", "face_id")):
        value = detail[src] if detail else (0.0 if key in ("area_mm2", "load_N") else None)
        if not checks["check_value"](value, response["p2_" + key]):
            raise ValueError(f"中節骨の接触量が一致しません {key} {value} {response['p2_' + key]}")
    if detail:
        j, k = divmod(detail["face_id"] - 1, len(q.columns) - 1)
        saved.update(**detail, row_from=q.rows[j], row_to=q.rows[j + 1], col_from=q.columns[k], col_to=q.columns[k + 1])
    hold = {
        k: v
        for k, v in checks["model_options"](op).items()
        if k not in ("width", "interior", "length", "tip", "contact_split")
    }
    if wall is not None:
        mode = dict(wall)
        mode["first_column"] = model.columns[model.rim - mode.pop("columns")]
        hold["wall"] = mode
    return q, saved, hold


def pressure_tables(test):
    """横と長手の片方だけを細分。他の数値条件と付着層の材料分布は保つ。"""
    rows = []
    combinations = []
    for (a, first, params), (b, second, options) in itertools.permutations(test, 2):
        if params != options:
            continue
        width = np.array_equal(a.rows, b.rows)
        length = np.array_equal(a.columns, b.columns)
        if width == length or not np.isin(a.rows, b.rows).all() or not np.isin(a.columns, b.columns).all():
            continue
        changed = [k for k in ("length", "tip", "contact_split") if first[k] != second[k]]
        if (not length and len(changed) != 1) or (length and changed):
            continue
        for order in dict.fromkeys([first["order"], 8]):
            result, table = rim_pressure.pressure_changes(a, b, order, api["strip"]["quad"]["sections"])
            if order == first["order"]:
                for key, ref in (("first_MPa", first), ("second_MPa", second)):
                    if result[key] != ref.get("p95_MPa"):
                        raise ValueError("同じ主面の再積分が一致しません")
            pair = dict(
                axis="width" if length else changed[0],
                first=first["trial"],
                second=second["trial"],
                first_source=first["source"],
                second_source=second["source"],
                order=order,
                solver_rule=order == first["order"],
            )
            rows.append({**pair, **result})
            combinations.extend({**pair, **r} for r in table)
    if not rows:
        raise ValueError("一方向を細分した有効な組が必要です")
    samples = []
    for q, saved, _ in test:
        sample = rim_pressure.pressure_map(q, saved["order"], api["strip"]["quad"]["sections"])
        if sample:
            samples.extend(
                {"source": saved["source"], **dict(zip(sample, z, strict=True))}
                for z in zip(*sample.values(), strict=True)
            )
    return {
        "tip-pressure": [r[1] for r in test],
        "tip-pressure-pairs": rows,
        "tip-pressure-paths": combinations,
        **({"tip-pressure-map": samples} if samples else {}),
    }


def analyze(src, parent, verified, bases, wall, surfaces=None):
    path = src / "source.json"
    info = json.loads(path.read_text())
    base = bases[info["source"]] if wall is not None else src
    op = json.loads((base / "source.json").read_text())
    if (
        op["parent_fields"] != parent[2]["hashes"]["fields.npz"]
        or op["parent_xplt"] != parent[2]["parent"]["xplt_sha256"]
        or op["parent"] != parent[0].key
        or op["full_cycle"]
        or len(op["indices"]) != 1
    ):
        raise ValueError("親の端面運動または指定姿勢が不一致です")
    ((minimum, _),) = gradient["local_case"](src, verified, False, walls=wall, bases=bases)
    if minimum["angle_deg"] != 90 or minimum["phase"] != "flexion":
        raise ValueError("同じ屈曲 90° のみを指定してください")
    model = api["Refined"](parent, **checks["model_options"](op))
    with np.load(base / "fields.npz", allow_pickle=False) as f:
        for key, k in (("reference", model.X), ("grid", model.grid), ("mount", model.mount)):
            if not np.array_equal(f[key], k):
                raise ValueError("保存された試験の初期形状が変わりました")
    x = np.load(src / "positions.npy", allow_pickle=False)[0]
    seed = model.interpolate(parent[5][op["indices"][0]])
    check(x[model.cut], seed[model.cut], "切断面の変位")
    check(x[model.bottom], model.X[model.bottom], "骨側固定")
    (r,) = table(src / "responses.csv")
    head = dict(
        trial=src.name,
        source=worker.digest(path),
        base=worker.digest(base / "source.json"),
        accepted=minimum["accepted"],
        wall_contact=wall is not None,
        interior=op.get("interior", 0),
        contact_split=op.get("contact_split", 0),
        **{
            k: (minimum.get(k) or "0") if k == "free_stations" else minimum[k]
            for k in (
                "angle_deg",
                "step",
                "width",
                "length",
                "tip",
                "tip_depth",
                "tendon_depth",
                "wall_depth",
                "resample_wall",
                "shape_depth",
                "matrix_depth",
                "fiber_depth",
                "wall_shared",
                "wall_density",
                "edge_density",
                "width_density",
                "side_edges",
                "fan_ridges",
                "wall_transverse",
                "continuous_rim",
                "closing_only",
                "tendon_edges",
                "track_active",
                "early_edges",
                "free_stations",
                "predictor",
                "fine_layers",
                "fine_support",
            )
        },
    )
    if wall is not None:
        cond = info["conditions"]
        contacts = table(src / "contacts.csv")
        extra = [c for c in contacts if c.get("facet") and float(c["facet"]) == -9]
        side_contacts = [c for c in contacts if c.get("facet") and float(c["facet"]) in (-10, -11)]
        opposite = [c for c in contacts if c.get("facet") and -49 <= float(c["facet"]) <= -34]
        if opposite and not cond.get("tendon_edges"):
            raise ValueError("中央索の横辺と壁での接触と候補の指定が不一致です")
        head.update(tendon_edge_active=len(opposite), tendon_edge_load_N=sum(float(c["force_N"]) for c in opposite))
        inner = [c for c in contacts if c.get("facet") and float(c["facet"]) == -33]
        if inner and not cond.get("continuous_rim"):
            raise ValueError("共有辺の内部での角度拘束と候補の指定が不一致です")
        head.update(rim_extrema=len(inner))
        transverse = [c for c in contacts if c.get("facet") and float(c["facet"]) == -32]
        if transverse and not cond.get("transverse"):
            raise ValueError("横辺と双一次面の接触が候補の指定と不一致です")
        head.update(transverse_active=len(transverse), transverse_load_N=sum(float(c["force_N"]) for c in transverse))
        ridge_contacts = [c for c in contacts if c.get("facet") and -31 <= float(c["facet"]) <= -12]
        if ridge_contacts and not cond.get("fan_ridges"):
            raise ValueError("稜の接触と候補の指定が不一致です")
        head.update(ridge_active=len(ridge_contacts), ridge_load_N=sum(float(c["force_N"]) for c in ridge_contacts))
        if side_contacts and not cond.get("side_edges"):
            raise ValueError("横辺の有効な接触と候補の指定が不一致です")
        head.update(side_active=len(side_contacts), side_load_N=sum(float(c["force_N"]) for c in side_contacts))
        candidate = sum(float(c["force_N"]) for c in extra)
        if len(contacts) != int(r["active_constraints"]) or candidate and not cond.get("shared_edge"):
            raise ValueError("接触の活動点数と辺の条件に不一致があります")
        head.update(
            contact_mode=cond["mode"],
            contact_columns=cond["columns"],
            contact_layers=cond["layers"],
            active_constraints=len(contacts),
            first_column=model.columns[model.rim - cond["columns"]],
            shared_active=len(extra),
            shared_load_N=candidate,
            wall_total_N=float(r["wall_total_N"]),
        )
        # 制約点と独立に、三種の面の全域を調べる。基準は旧検査のまま。
        for k, v in fold_bounds.inspect(x, model.grid, model.mount, cond["columns"]).items():
            if head["accepted"] and v.status != "within":
                raise ValueError("接触面の上界と合否に不一致があります")
            head[k + "_bound_status"] = v.status
            head[k + "_bound_lower_mm"] = v.lower_mm
            head[k + "_bound_upper_mm"] = v.upper_mm
        # 離隔の小さいところを比較するため、双一次面だけさらに狭く囲む。
        # この上下界で旧判定を置換しない。上界が広いままならそのまま残す。
        a, b = fold_bounds.faces(x, model.grid, model.mount, cond["columns"])
        z = fold_bounds.penetration(a, b, tol=1e-8, accuracy=1e-9, max_count=400000)
        if z.upper_mm + 1e-10 < head["hex_bound_lower_mm"] or z.lower_mm > head["hex_bound_upper_mm"] + 1e-10:
            raise ValueError("再細分前後の区間が交わりません")
        head.update(
            detail_lower_mm=z.lower_mm,
            detail_upper_mm=z.upper_mm,
            detail_wall=z.side,
            detail_tendon=z.face,
            detail_r=z.r,
            detail_s=z.s,
            detail_visited=z.visited,
        )
    if surfaces is not None and head["accepted"]:
        surfaces.append(surface_check(model, op, x, head, r, info["conditions"] if wall is not None else None))
    terms = field(model, x, r)
    keys = (
        "bond_min_lower_J",
        "bond_depth",
        "bond_across",
        "bond_from_rim",
        "central_min_lower_J",
        "support_max_shear_MPa",
        "support_mean_shear_MPa",
        "rim_max_shear_MPa",
        "near_mean_axial_MPa",
        "site_force_x_N",
        "site_force_z_N",
        "site_rim_z_N",
        "site_eighth_z_N",
        "support_energy_N_mm",
        "trace_rms_MPa",
        "p2_load_N",
        "p2_p95_MPa",
        "mutual_mm",
        "residual_N",
        "wall_resultant_N",
    )
    for name, y in (("reference", model.X), ("loaded", x)):
        if name == "loaded" and min(float(r["bond_min_lower_J"]), float(r["central_min_lower_J"])) <= 0:
            # 反転を否定できない立体の接線に外角を定義しない。
            if head["accepted"]:
                raise ValueError("J の下限が非正の立体を受理しています")
            head["loaded_opening_undefined"] = "nonpositive_J_bound"
            continue
        wedge = rim_field.opening(
            y[model.mount[-1, :, 0]],
            y[model.grid[0, :, model.rim - 1]],
            y[model.mount[-2, :, 0]],
            model.row_coordinates,
        )
        head.update({name + "_opening_" + k: v for k, v in wedge.items()})
    summary = dict(head, **terms, **{k: float(r[k]) if r.get(k) else None for k in keys})
    if float(r["bond_min_lower_J"]) <= 0:
        return summary, None
    sample, side = points()
    values = rim_field.sample(model, x, sample, side)
    if values["J"].min() + 1e-9 < summary["bond_min_lower_J"]:
        raise ValueError("標本点の J が全域の下限を下回りました")
    summary.update(sample_min_J=values["J"].min(), sample_max_shear_MPa=values["shear_MPa"].max())
    return summary, values


def profiles(head, values):
    if values is None:
        return
    u, side = points()
    for s in np.unique(u[:, 0]):
        idx = np.flatnonzero(u[:, 0] == s)
        for key, metric in (("min_J", "J"), ("max_shear", "shear_MPa")):
            i = idx[np.argmin(values["J"][idx])] if metric == "J" else idx[np.argmax(values["shear_MPa"][idx])]
            yield dict(
                source=head["source"],
                accepted=head["accepted"],
                criterion=key,
                s=s,
                index=i,
                across=u[i, 1],
                depth=u[i, 2],
                from_bone=side[i, 2],
                J=values["J"][i],
                shear_MPa=values["shear_MPa"][i],
                E_MPa=values["E_MPa"][i],
                element=values["element"][i],
                **dict(zip(("X_mm", "Y_mm", "Z_mm"), values["X"][i], strict=True)),
            )


def pair_factors(row):
    """曲線を区分した深さと接触候補を置く範囲を、節点数から独立させる。"""
    factors = dict(row)
    if row["resample_wall"]:
        factors["shape_depth"] = row["shape_depth"] or row["tip_depth"]
    if row["wall_contact"] and row["contact_layers"] == row["fine_support"]:
        # 全厚を対象にした二試験で深さ方向を細分すると候補の段数も増える。
        factors["contact_layers"] = "full"
    return factors


def depth_pair(first, second):
    """片方だけが独立に指定された場合も、腱側で実際に半減した回数を比較する。"""
    if not (first.get("tendon_depth") or second.get("tendon_depth")):
        return first, second
    return tuple(dict(row, tendon_depth=row.get("tendon_depth") or row["tip_depth"]) for row in (first, second))


def pairs(totals, fields):
    # 一条件だけが異なる組だけを抽出する。接触なしとありは同じ自由解を共有する。
    keys = (
        "width",
        "interior",
        "length",
        "contact_split",
        "tip",
        "tip_depth",
        "tendon_depth",
        "wall_depth",
        "resample_wall",
        "shape_depth",
        "matrix_depth",
        "fiber_depth",
        "wall_contact",
        "wall_shared",
        "wall_density",
        "edge_density",
        "width_density",
        "side_edges",
        "fan_ridges",
        "wall_transverse",
        "continuous_rim",
        "closing_only",
        "tendon_edges",
        "contact_layers",
        "contact_mode",
    )
    sample, side = points()
    for a, b in itertools.combinations(totals, 2):
        if not a["accepted"] or not b["accepted"] or any(t["source"] not in fields for t in (a, b)):
            continue
        a, b = depth_pair(a, b)
        if a["wall_contact"] != b["wall_contact"]:
            if a["base"] != b["base"]:
                continue
            axis = "wall_contact"
        else:
            u, v = pair_factors(a), pair_factors(b)
            changed = [k for k in keys if u.get(k) != v.get(k)]
            if len(changed) != 1:
                continue
            axis = changed[0]
            if axis in ("shape_depth", "resample_wall"):
                continue
            # 細分後に接触候補を増やしても、候補を取る長手範囲は同じにする。
            if a["wall_contact"]:
                i, j = (q["first_column"] for q in (a, b))
                if i != j:
                    continue
        if a[axis] > b[axis]:
            a, b = b, a
        first, second = a["source"], b["source"]
        for r in rim_field.section_differences(sample, fields[first], fields[second]):
            yield dict(
                first=first,
                second=second,
                axis=axis,
                low=a[axis],
                high=b[axis],
                from_bone=side[r["max_abs_index"], 2],
                **r,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--local", type=Path, nargs="+", required=True)
    p.add_argument("--verified", type=Path, nargs="+", required=True)
    p.add_argument("--wall", type=Path, nargs="+", default=[])
    p.add_argument("--wall-verified", type=Path, nargs="+", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--p2", action="store_true", help="細分と変位の効果を中節骨接触で照合")
    a = p.parse_args()
    parent = api["read"](a.parent)
    verified = {r["responses_sha256"]: r for path in a.verified for r in table(path / "bond-trials.csv")}
    bases = {worker.digest(path / "source.json"): path for path in a.local}
    wall = gradient["wall_index"](a.wall_verified)
    totals = []
    surfaces = [] if a.p2 else None
    series = []
    fields = []
    source = []
    held = None
    for original in (True, False):
        for path in a.local if original else a.wall:
            head, values = analyze(path, parent, verified, bases, None if original else wall, surfaces)
            totals.append(head)
            if values is not None:
                if held is None:
                    held = values
                for k in ("X", "E_MPa", "material_axis", "fiber_axis"):
                    check(values[k], held[k], k)
                source.append(head["source"])
                fields.append(values)
                series.extend(profiles(head, values))
            print(
                len(totals), path.name, "ok" if head["accepted"] else "rejected", head.get("sample_min_J"), flush=True
            )
    if len({r["source"] for r in totals}) != len(totals) or not fields:
        raise ValueError("重複試験または有効な材料点がありません")
    contact = {} if surfaces is None else pressure_tables(surfaces)
    a.out.mkdir(parents=True)
    for name, table_ in contact.items():
        checks["write"](a.out / (name + ".csv"), table_)
    checks["write"](a.out / "tip-summary.csv", totals)
    checks["write"](a.out / "tip-profile.csv", series)
    contrasts = list(pairs(totals, dict(zip(source, fields, strict=True))))
    if contrasts:
        checks["write"](a.out / "tip-pairs.csv", contrasts)
    points_, side = points()
    np.savez_compressed(
        a.out / "tip-fields.npz",
        points=points_,
        left=side,
        sources=source,
        **{k: np.stack([q[k] for q in fields]) for k in fields[0]},
    )
    if contact:
        paths = sorted(a.out.glob("tip-*.csv"))
        with (a.out / "checks.json").open("x") as output:
            json.dump({"parent": parent[0].key, "files": {q.name: worker.digest(q) for q in paths}}, output, indent=2)
    print(
        len(totals),
        "cases",
        sum(not r["accepted"] for r in totals),
        "rejected",
        len(source),
        "fields",
        len(points_),
        "points",
    )


if __name__ == "__main__":
    main()
