"""同じ付着面の両側で伝達力を再構成し、中節骨への反力・モーメントと支持層の仕事に照合する。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs
from fingersim.fem.pip import normal, transfer
from fingersim.fem.pip.geometry import footprints
from fingersim.fem.pip.model import PipCase


def verify(job):
    meta = json.loads((job / "case.json").read_text())
    c = PipCase(**meta["case"])
    if (
        c.dynamic
        or c.volar
        or c.mu
        or c.variant != "intact"
        or c.central_mount != "footprint"
        or c.layers < 2
        or c.reverse
    ):
        raise ValueError("無摩擦・全付着・準静的な背側の面付着立体が必要です")
    jobs.verify_registration(job, meta)
    trial = jobs.read_trial(job, c, meta)
    if trial.fields and "normal_gap" not in trial.checks:
        normal.inspect_trial(trial)
    if trial.row["status"] != "completed":
        raise ValueError("単独検査を通過した全体モデルが必要です")
    return trial


def analyze(trial):
    d, f = trial.deck, trial.fields
    c = d.case
    X = np.concatenate([p[0] for p in d.pieces.values()])
    start = -1 - c.footprint_cells
    site = d.sheets["central"].nodes[0, :, start:] - 1
    bottom = d.attachment.nodes[0] - 1 if d.attachment is not None else site
    if d.attachment is not None and not np.array_equal(site, d.attachment.nodes[-1] - 1):
        raise ValueError("支持層と中央索は節点を共有していません")
    # 隣の接触面が停止縁と節点を共有し得る。外力を腱の内力から引き、
    # その節点で支持層・骨に伝わる分を分離。直接固定でも同じ符号を使う。
    contact = f["fs front contact", 0][:, site].astype(float)
    if d.attachment is not None and np.any(f["fs front contact", 0][:, bottom]):
        raise ValueError("接触面に含まれないはずの支持底面に接触力があります")
    # 長手の無次元座標は付着面の材料列で定義する。底面は対応する同じ列を使う。
    u = f["displacement", 0]
    x = transfer.frame(X[site] + u[:, site], d.angles)
    y = transfer.frame(X[bottom] + u[:, bottom], d.angles)
    move = np.linalg.norm(x - X[site], axis=-1).max((1, 2))
    rigid_err = np.linalg.norm(y - X[bottom], axis=-1).max((1, 2))
    prescribed_err, chord = transfer.path_error(X[bottom], y, d.angles, c.mount_knots, d.times)
    if np.max(rigid_err[d.base_indices]) > 1e-6 or np.max(prescribed_err) > 1e-6:
        raise ValueError("支持底面が指定時刻の剛体位置または追加時刻の規定変位と異なります")
    reaction = transfer.frame(-f["reaction forces", 0][:, bottom].astype(float), d.angles)
    central = transfer.block(d, "central", X, site)
    applied = np.empty_like(x)
    layer = d.attachment is not None
    if layer:
        channel = list(d.deformable).index("interface") + 1
        support = transfer.block(d, "interface", X, np.stack([site, bottom]))
        energy = f["element strain energy", channel][:, :, 0].astype(float).sum(1)
        minimum_J = np.empty(len(x))
        stored = np.empty(len(x))
        top, base = np.empty_like(x), np.empty_like(y)
    for i, state in enumerate(u):
        applied[i] = central.elastic(state)[0]
        if layer:
            force, stored[i], minimum_J[i] = support.elastic(state)
            top[i], base[i] = force
    raw = transfer.frame(applied, d.angles)
    contact = transfer.frame(contact, d.angles)
    applied = raw - contact

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    details = {}
    if layer:
        top = transfer.frame(top, d.angles)
        base = transfer.frame(base, d.angles)
        # 追加時刻で回転の弦と円弧の差がある。中節骨座標系でも底面の微小な仕事を取り込む。
        ends = np.concatenate([x, y], axis=1)
        w, r, ratio = transfer.energy_work(np.concatenate([top, base], axis=1), ends, energy)
        w2, r2, ratio2 = transfer.energy_work(np.concatenate([-applied, reaction], axis=1), ends, energy)
        bottom_work = transfer.work_steps(reaction.reshape(len(x), -1, 3), y.reshape(len(y), -1, 3))
        details.update(
            base_work_N_mm=np.r_[0, bottom_work.cumsum()],
            base_residual_N=norm(base - reaction).max((1, 2)),
            junction_residual_N=norm(top + applied).max((1, 2)),
            work_N_mm=w,
            work_error_N_mm=r,
            work_from_tendon_N_mm=w2,
            work_from_tendon_error_N_mm=r2,
            energy_N_mm=energy,
            from_stress_field_N_mm=stored,
            minimum_support_J=minimum_J,
        )
        if max(ratio, ratio2) > 0.02 or np.max(abs(stored - energy)) > 0.001:
            raise ValueError(
                f"支持層の仕事またはひずみエネルギーに不一致があります {ratio} {ratio2} {max(abs(stored - energy))}"
            )
    else:
        ratio = ratio2 = None
        details.update(junction_residual_N=norm(applied - reaction).max((1, 2)))
    origin = footprints(c.shift)["central"].grid()[3, 0]
    a, m, entry = transfer.resultants(applied, x, origin)
    b, n, out = transfer.resultants(reaction, y, origin)
    external, external_moment, _ = transfer.resultants(contact, x, origin)
    df = norm(a.sum(1) - b.sum(1))
    dm = norm(m.sum(1) - n.sum(1))
    if (
        df.max() > 0.01
        or dm.max() > 0.04
        or max(details["junction_residual_N"]) > 0.01
        or (layer and max(details["base_residual_N"]) > 0.01)
    ):
        raise ValueError(f"付着部の釣り合いを確認できません {df.max()} {dm.max()}")
    common = dict(
        id=c.key,
        xplt_sha256=trial.row["xplt_sha256"],
        level=c.level,
        tendon_layers=c.layers,
        support_layers=c.support_layers,
        **({"support_recess": c.support_recess} if c.support_recess else {}),
        **({"support_compression": c.support_compression} if c.support_compression else {}),
        **({"support_distortion": c.support_distortion} if c.support_distortion else {}),
        **({"support_resolution": c.support_resolution} if c.support_resolution != 8 else {}),
        **(
            {"support_profile": c.support_profile, "support_grade": c.support_grade}
            if c.support_profile != "uniform" or c.support_grade != "constant"
            else {}
        ),
        **({"mount_substeps": c.mount_substeps} if c.mount_substeps != 1 else {}),
        modulus_MPa=c.support_modulus,
        work_error_ratio=ratio,
        tendon_work_error_ratio=ratio2,
    )
    records = []
    fields = dict(
        **details,
        max_mount_motion_mm=move,
        rigid_error_mm=rigid_err,
        prescribed_error_mm=prescribed_err,
        chord_error_mm=chord,
        max_site_contact_N=norm(contact).max((1, 2)),
        site_contact_N=norm(external.sum(1)),
        site_contact_moment_N_mm=norm(external_moment.sum(1)),
        force_error_N=df,
        moment_error_N_mm=dm,
        **{"tendon_" + k: v for k, v in entry.items()},
        **{"bone_" + k: v for k, v in out.items()},
    )
    for i, t in enumerate(d.times):
        phase = "preload" if i < d.base_indices[c.preload] else "flexion" if i <= d.angles.argmax() else "extension"
        records.append(
            dict(
                **common,
                step=i,
                time=t,
                mandatory=i in d.base_indices,
                phase=phase,
                angle_deg=d.angles[i],
                **{k: v[i] for k, v in fields.items()},
            )
        )
    arrays = dict(
        tendon_force=applied,
        site_contact=contact,
        tendon_internal=raw,
        bone_force=reaction,
        tendon_position=x,
        bone_position=y,
        tendon_moment=m,
        bone_moment=n,
        origin=origin,
        time=d.times,
        angle=d.angles,
        mandatory=d.base_indices,
        reference=X[site],
        base_reference=X[bottom],
        xplt_sha256=common["xplt_sha256"],
    )
    return records, arrays


def write_table(path, rows):
    with path.open("x", newline="") as fp:
        w = csv.DictWriter(fp, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--enthesis", action="store_true", help="中央索と支持層の体積比の全域検査と両面の応力を追加")
    p.add_argument("--order", type=int, choices=(4, 8, 16), default=8)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    trial = verify(args.job)
    rows, arrays = analyze(trial)
    args.out.mkdir(parents=True)
    write_table(args.out / "transfer.csv", rows)
    np.savez_compressed(args.out / "nodes.npz", **arrays)
    if args.enthesis:
        from fingersim.fem import worker
        from fingersim.fem.pip import constitutive, enthesis

        extra, fields = enthesis.Attachment(trial.deck, args.order).history(trial, rows, arrays)
        write_table(args.out / "enthesis.csv", extra)
        write_table(args.out / "materials.csv", list(constitutive.verify(trial)))
        np.savez_compressed(args.out / "enthesis.npz", **fields)
        problems = [r["step"] for r in extra if not r["positive"] or r["p1_tail_load_N"] or r["p2_tail_covered_N"]]
        hashes = {p.name: worker.digest(p) for p in sorted(args.out.iterdir())}
        jobs.save(
            args.out / "source.json",
            dict(
                id=rows[0]["id"],
                xplt_sha256=rows[0]["xplt_sha256"],
                case=trial.deck.case.input_parameters(),
                hashes=hashes,
                violations=problems,
            ),
        )
        if problems:
            raise SystemExit(f"局所との照合で体積または骨接触の条件を満たさない時刻があります {problems}")
    print(
        rows[0]["id"],
        len(rows),
        rows[0]["work_error_ratio"],
        max(r["force_error_N"] for r in rows),
        max(r["moment_error_N_mm"] for r in rows),
    )


if __name__ == "__main__":
    main()
