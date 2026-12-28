"""停止した L2 シェルの骨接触・局所変形を、同じ載荷履歴で切り分ける。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import xplt
from fingersim.fem.pip import normal
from fingersim.fem.pip.bone_visibility import clearance, closed_mesh, membership
from fingersim.fem.pip.insertion import minimum_states
from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.submodel import CELLS

cut = runpy.run_path(str(Path(__file__).with_name("check-pip-insertion.py")))
quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))


def screened_values(a, b, n, radius, raw):
    """正の射影点を閉曲面と照合し、外部の点を除いた面積と最大射影長を独立に積分。"""
    import igl

    mesh = closed_mesh(b)
    u, v, w = quad["rule"](n).T
    shapes = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=1)
    active = np.flatnonzero(raw[:, 3])
    if not len(active):
        return raw, 0
    points = shapes @ a[active]
    turn = igl.winding_number(*mesh, np.ascontiguousarray(points.reshape(-1, 3))).reshape(-1, n)
    if not np.isfinite(turn).all() or (np.minimum(np.abs(turn), np.abs(turn - 1)) > 1e-7).any():
        raise ValueError("閉曲面上の投影点の内外を判定できません")
    result = raw.copy()
    screened = 0
    for j in np.flatnonzero((turn < 0.5).any(axis=1)):
        k = active[j]
        _, gaps = quad["integrate"](a[k : k + 1], b, n, radius, profile=True)
        outside = (gaps > 0) & (turn[j] < 0.5)
        if not outside.any():
            continue
        if any(membership(x, *mesh)[0] for x in points[j, outside]):
            raise ValueError("骨外の射影点の内外判定が一致しません")
        screened += int(outside.sum())
        keep = (gaps > 0) & ~outside
        p, q, r, s = a[k]
        twist = p - q + r - s
        jac = np.linalg.norm(np.cross(q - p + v[:, None] * twist, s - p + u[:, None] * twist), axis=1)
        area = jac[keep] * w[keep]
        result[k] = area.sum(), area @ gaps[keep], gaps[keep].max(initial=0), int(keep.sum())
    return result, screened


def proof(active, a, b, observed, radius, order, *, closed=False):
    """非ゼロの主面で面積・最大射影長を再積分し、ライブラリの違いを数値で確認。"""
    if not active.any():
        return {}
    results = {}
    for n in (4, 16):
        raw = quad["integrate"](a[active], b, n, radius)
        if closed:
            raw, results[f"g{n}_excluded"] = screened_values(a[active], b, n, radius, raw)
        da, dg = np.abs(raw[:, [0, 2]] - observed[active][:, [0, 2]]).sum(0)
        results.update({f"g{n}_area_L1_mm2": da, f"g{n}_projection_L1_mm": dg})
    error = results[f"g{order}_area_L1_mm2"]
    rival = results[f"g{20 - order}_area_L1_mm2"]
    if not error < 1e-6 or not results[f"g{order}_projection_L1_mm"] < 1e-5 or not error * 100 < rival:
        raise ValueError("使用した接触積分則を確認できません")
    return results


def point_rows(a, b, mesh, radius, face_ids, n, observed, limit):
    """再積分で正の射影を生じた点を、座標・内外・最近接距離まで検査する。"""
    import igl

    points = quad["rule"](n)
    raw = quad["integrate"](a, b, n, radius)
    for k in np.flatnonzero(raw[:, 3]):
        _, gaps = quad["integrate"](a[k : k + 1], b, n, radius, profile=True)
        if (gaps > 0).sum() != raw[k, 3]:
            raise ValueError("主面の積分点数の不一致")
        for i in np.flatnonzero(gaps > 0):
            u, v, _ = points[i]
            x = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]) @ a[k]
            inside, counts = membership(x, *mesh)
            hit = dict(
                face_id=k + 1,
                lower_mm=gaps[i],
                upper_mm=gaps[i],
                limit_mm=limit,
                u=u,
                v=v,
                **dict(zip(("x_mm", "y_mm", "z_mm"), x, strict=True)),
            )
            detail = normal.witness(hit, a[k], b)
            if any(detail[f"winding_{axis}"] != int(inside) for axis in "xyz"):
                raise ValueError("3 軸の巻き数が斜めの半直線・立体角と不一致です")
            yield dict(
                rule=n,
                face=int(face_ids[k]) + 1,
                rule_point=i + 1,
                u=u,
                v=v,
                **dict(zip(("x_mm", "y_mm", "z_mm"), x, strict=True)),
                **detail,
                inside=inside,
                ray_counts="/".join(map(str, counts)),
                distance_mm=np.sqrt(igl.point_mesh_squared_distance(x[None, :], *mesh)[0][0]),
                face_load_N=observed[k, 1],
                solver_peak_mm=observed[k, 2],
                limit_mm=limit,
            )


def examine(source, order, common, *, require_unloaded=True):
    d = source.trial.deck
    saved = source.saved
    d.set_steps(saved, np.arange(len(saved)))
    fields = xplt.read(source.path, saved, deck=d)
    rows, cols = np.array(d.sheets["central"].nodes.shape[1:]) - 1
    ix = np.arange(rows * cols).reshape(rows, cols)[:, -CELLS:]
    top, back = normal.reference_faces(d)
    groups = [g for g in normal.contact_groups(d, None) if g[2] == "central"]
    if [g[1] for g in groups] != ["p1_dorsal", "p2_dorsal"]:
        raise ValueError("中央索の対向面が不正です")
    grid = history(d, fields)["central"][:, :, :, -CELLS - 1 :]
    samples = []
    projections = []
    checks = []
    for i, state in enumerate(minimum_states(grid)):
        stamp = dict(
            order=order,
            step=i,
            common=i < common,
            time=saved[i],
            angle_deg=d.angles[i],
            xplt_sha256=source.trial.row["xplt_sha256"],
        )
        x = top + fields["displacement", 0][i]
        y = back + fields["shell displacement", 0][i]
        for j, name, _, block, ab, a, bb, b, radius, limit in groups:
            if not ab or bb or block.start != 0:
                raise ValueError("シェル下面と骨の組合せが必要です")
            info = dict(**stamp, contact=name)
            obs = np.stack(
                [
                    fields["fs " + s, 2 * j + 1][i, :, 0].astype(float)
                    for s in ("contact area", "normal load", "peak overlap")
                ],
                axis=-1,
            )
            if not np.isfinite(obs).all() or (obs < 0).any() or np.any((obs[:, 0] > 0) != (obs[:, 1] > 0)):
                raise ValueError("保存された面積・荷重・射影長が不正です")
            target = x[b]
            mesh = closed_mesh(target)
            patch = y[a[ix]]
            face = ix.ravel()
            local = obs[face]
            if require_unloaded and i < common and np.any(local):
                raise ValueError("荷重なしの切り出し区間に接触出力があります")
            if i == len(saved) - 1:
                active = obs[:, 0] > 0
                all_faces = d.contacts[name][0][0].reshape(-1, 4)[:, ::-1] - 1
                fit = proof(active, y[all_faces], target, obs, radius, order, closed=d.case.closed_bone)
                if fit:
                    checks.append(dict(**info, active_faces=int(active.sum()), **fit))
            bound = clearance(patch, *mesh, accuracy=normal.ACCURACY_MM if j == 1 else None)
            flat = patch.reshape(-1, 4, 3)
            hit = normal.bound_gap(flat, target, limit, radius, accuracy=1e-5)
            k = (hit["face_id"] or 0) - 1
            detail = normal.witness(hit, flat[k] if k >= 0 else None, target)
            if k >= 0 or np.any(local):
                for n in (4, 16):
                    for record in point_rows(flat, target, mesh, radius, face, n, local, limit):
                        projections.append(dict(**info, actual_rule=order == n, **record))
            samples.append(
                dict(
                    **info,
                    **state,
                    **bound,
                    **detail,
                    projection_face=face[k] + 1 if k >= 0 else None,
                    projection_upper_mm=hit["upper_mm"],
                    projection_state=hit["state"],
                    solver_peak_mm=local[:, 2].max(),
                    load_N=local[:, 1].sum(),
                    active_faces=int((local[:, 1] > 0).sum()),
                    whole_load_N=obs[:, 1].sum(),
                    limit_mm=limit,
                )
            )
        if i % 10 == 0 or i >= common:
            print(
                order,
                i,
                d.angles[i],
                state["J_raw"],
                samples[-1]["location"],
                samples[-1]["clearance_lower_mm"],
                flush=True,
            )
    if not checks:
        raise ValueError("積分則を数値確認できる主面がありません")
    return samples, projections, checks


def compare_replays(parents, locals_, common):
    runs = []
    for i, folder in enumerate(locals_):
        ref = cut["replay_reference"](parents[i], "observed", common_with=parents[1 - i])
        cut["verify_batch"](ref, folder)
        runs.append({name: list(cut["measure"](ref, folder, name)) for name in cut["names"](ref)})
    if not runs[0] or runs[0].keys() != runs[1].keys():
        raise ValueError("切り出し条件の不一致")
    for name, a in runs[0].items():
        b = runs[1][name]
        if (
            len(a) != common
            or len(b) != common
            or not all(
                x["angle_deg"] == y["angle_deg"] and x["source_time"] == y["source_time"]
                for x, y in zip(a, b, strict=True)
            )
        ):
            raise ValueError("同じ載荷時刻・角度の比較が必要です")
        row = dict(name=name, common_steps=common, last_deg=a[-1]["angle_deg"])
        for n, series in zip((4, 16), (a, b), strict=True):
            row.update(
                {
                    f"g{n}_min_J_raw": min(r["J_raw"] for r in series),
                    f"g{n}_min_J_ans": min(r["J_ans"] for r in series),
                    f"g{n}_cut_work_N_mm": series[-1]["cut_work_N_mm"],
                    f"g{n}_peak_balance_fraction": series[-1]["peak_balance_fraction"],
                    f"g{n}_xplt_sha256": series[-1]["xplt_sha256"],
                }
            )
        for key in ("J_raw", "J_ans", "distal_axial_MPa", "cut_work_N_mm", "cut_force_x_N", "cut_moment_y_N_mm"):
            row[f"max_diff_{key}"] = max(abs(x[key] - y[key]) for x, y in zip(a, b, strict=True))
        yield row


def write(folder, name, rows):
    if not rows:
        return
    with (folder / f"{name}.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parents", nargs=2, type=Path, metavar="JOB", help="L2 背側 EAS の親を G4、G16 の順に指定")
    p.add_argument("--replays", nargs=2, type=Path, metavar=("LOCAL4", "LOCAL16"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    pair = [cut["replay_input"](job, "observed") for job in a.parents]
    count = cut["shared_prefix"](*pair)
    tables = [examine(src, n, count) for src, n in zip(pair, (4, 16), strict=True)]
    local = list(compare_replays(a.parents, a.replays, count)) if a.replays else []
    a.out.mkdir(parents=True, exist_ok=False)
    for i, key in enumerate(("loading", "projection", "rule")):
        write(a.out, key, tables[0][i] + tables[1][i])
    write(a.out, "replay", local)
    print("verified", count, len(local))


if __name__ == "__main__":
    main()
