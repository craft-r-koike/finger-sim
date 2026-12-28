"""P95 面や中央索の停止縁で、保存した変位から節点力の釣り合いを独立に再構成する。

選んだ全節点に一様な仮想並進を与える。節点を共有するすべての領域を含める。
この力に対する検査は、個々の接触面の荷重や面圧の判定を置き換えない。
"""

from __future__ import annotations

import argparse
import csv
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem.pip.constitutive import CORNERS, domain_material, gradients, response
from fingersim.fem.pip.mechanics import generalized_inertia
from fingersim.fem.pip.model import DENSITY
from fingersim.fem.pip.pressure import pressure_interval

SHAPE = np.prod(1 + CORNERS[:, None] * CORNERS / np.sqrt(3), -1) / 8


def projected(reference, displacement, test, start, end, params):
    """HEX8 の内力、変位に対する接線、整合質量を試験関数に投影。接線は出力の丸め感度用。"""
    E, nu, ksi, *option = params
    axis = reference[:, end] - reference[:, start]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    grad, dv = gradients(reference)
    F = np.eye(3) + displacement.transpose(0, 2, 1)[:, None] @ grad
    sigma, _ = response(F, axis, *params)
    J = np.linalg.det(F)
    # 各節点の形状関数を同じ仮想変位を与える節点について加えたもの。
    g = np.einsum("egaj,ea->egj", grad, test)
    inverse = np.linalg.inv(F)
    h = np.einsum("egj,egji->egi", g, inverse)
    force = np.einsum("egij,egj,eg->i", sigma, h, J * dv)
    mass = DENSITY * np.einsum("eg,gb->eb", dv * (test @ SHAPE.T), SHAPE)

    # P = μF + (λ ln J − μ) F^{-T} + H n ⊗ a,  n = F a, H = 2 ksi q² exp(q³)。
    # 隣り合う要素どうしで接線が相殺されるので、絶対値を取る前に節点番号で加算する。
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    n = np.einsum("egij,ej->egi", F, axis)
    q = np.maximum(np.sum(n**2, -1) - 1, 0) if ksi else np.zeros_like(J)
    k = 2 * ksi * np.exp(q**3)
    H, dH = k * q**2, k * (2 * q + 3 * q**4)
    fibers = np.einsum("egj,ej,egak,ek->ega", g, axis, grad, axis)
    v = grad @ inverse
    diagonal = np.asarray(mu)[..., None] * np.einsum("egj,egaj->ega", g, grad) + H[..., None] * fibers
    tangent = np.einsum("eg,ega,ik->eaik", dv, diagonal, np.eye(3))
    p, dp = lam * np.log(J), lam
    if option and option[0]:
        a = option[0]
        t = np.expm1(-a * np.minimum(np.log(J), 0))
        p = np.where(J < 1, -lam * t / a, p)
        dp = lam * (1 + t)
    if len(option) == 2:
        # 等容項の第一 Piola 応力は m (F − r F^{-T})。試験関数の勾配 g と
        # 各節点の形状関数の勾配 grad 双方に作用させ、接線の対称性を保つ。
        r = (F * F).sum((-1, -2)) / 3
        scale = J ** (-2 / 3)
        m = mu * option[1] * scale * (3 * r * scale - 3)
        test_dev = np.einsum("egij,egj->egi", F, g) - r[..., None] * h
        node_dev = np.einsum("egij,egaj->egai", F, grad) - r[..., None, None] * v
        tangent += np.einsum("eg,egi,egak->eaik", dv * (2 * mu * option[1] * scale**2), test_dev, node_dev)
        tangent -= np.einsum("eg,egi,egak->eaik", dv * (2 * m / 3), test_dev, v)
        tangent -= np.einsum("eg,egi,egak->eaik", dv * (2 * m / 3), h, node_dev)
        tangent += np.einsum("eg,egj,egaj,ik->eaik", dv * m, g, grad, np.eye(3))
        tangent += np.einsum("eg,egai,egk->eaik", dv * m * r, v, h)
        dp = dp - (2 / 3) * m * r
    tangent += np.einsum("eg,egi,egak->eaik", dv * dp, h, v)
    tangent += np.einsum("eg,egai,egk->eaik", dv * (mu - p), v, h)
    tangent += np.einsum("eg,ega,egi,egk->eaik", dv * 2 * dH, fibers, n, n)
    fiber = np.einsum("eg,egi,egj,ej->i", dv * H, n, g, axis)
    return force, tangent, mass, fiber


def half_step(values):
    """単精度の刻みの半分。2 のべき乗の位置では広い側を採る。"""
    return np.spacing(np.abs(values).astype(np.float32)).astype(float) / 2


def rank_face(samples):
    result = pressure_interval(*samples[:, :2].T)
    return None if result is None else result["face_id"] - 1


def probes(m, step):
    for key, (_, primary, *_) in m.par.items():
        samples = m.calc(key, step, 0)
        j = rank_face(samples)
        if j is not None:
            a, f = samples[j, :2]
            yield key, primary[j], dict(face_id=j + 1, face_load_N=f, area_mm2=a, p95_MPa=f / a)
    d = m.d
    if not d.case.volar and d.case.variant == "intact":
        rim = -(d.case.footprint_cells + 1)
        yield "central_rim", d.sheets["central"].nodes[0, :, rim] - 1, {}
        if d.attachment is not None:
            yield "interface_rim", d.attachment.nodes[0, :, 0] - 1, {}


class Balance:
    def __init__(self, m):
        self.m = m
        d = m.d
        self.cells, self.law = {}, {}
        self.elements = defaultdict(list)
        for name in d.deformable:
            block = d.mesh.find(f"Elements[@name='{name}']")
            ids = np.array([e.text.split(",") for e in block], dtype=int) - 1
            self.law[name] = domain_material(d, name)
            self.cells[name] = ids
            for k, nodes in enumerate(ids):
                for node in nodes:
                    self.elements[node].append((name, k))
        self.fixed = np.zeros(d.n, bool)
        self.traction = np.zeros(d.n)
        for ids, *_ in d.supports:
            self.fixed[ids.ravel() - 1] = True
        for ids, _, weight in d.grips:
            self.fixed[ids - 1] = True
            self.traction[ids - 1] = -weight
        self.carriage = set()
        if not d.case.volar:
            for name in ("central", "band_radial", "band_ulnar"):
                self.carriage.update(d.sheets[name].nodes[:, :, 0].ravel() - 1)
        self.accel = generalized_inertia(np.eye(len(d.times)), d.times) if d.case.dynamic else None

    def probe(self, step, selected):
        if self.carriage.intersection(selected):
            raise ValueError("剛体把持端での節点別の反力は保存されていません")
        region = defaultdict(set)
        for node in selected:
            for domain, i in self.elements[node]:
                region[domain].add(i)
        blocks = {name: self.cells[name][sorted(indices)] for name, indices in region.items()}
        ids = np.unique(np.concatenate(list(blocks.values())))
        if len(np.unique(selected)) != len(selected) or not np.isin(selected, ids).all():
            raise ValueError("検査対象の節点に重複または欠落があります")
        m = self.m
        u = m.f["displacement", 0]
        elastic, mass, derivative = np.zeros(3), np.zeros(len(ids)), np.zeros((len(ids), 3, 3))
        fiber, central, interface = np.zeros((3, 3))
        for name, nodes in blocks.items():
            indices = np.searchsorted(ids, nodes)
            start, end, (E, v, ksi, *option) = self.law[name]
            params = (E[sorted(region[name])] if np.ndim(E) else E, v, ksi, *option)
            force, K, M, tensile = projected(
                m.x[nodes], u[step, nodes].astype(float), np.isin(nodes, selected), start, end, params
            )
            elastic += force
            fiber += tensile
            if name == "central":
                central += force
            if name == "interface":
                interface += force
            np.add.at(mass, indices, M)
            np.add.at(derivative, indices, K)
        inertia, sensitivity = np.zeros(3), np.zeros(3)
        if self.accel is not None:
            coeff = self.accel[step]
            frames = np.flatnonzero(coeff)
            history = u[frames[:, None], ids].astype(float)
            inertia = np.einsum("i,iaj,a->j", coeff[frames], history, mass)
            past = np.where(frames == step, 0, coeff[frames])
            sensitivity += np.einsum("i,iaj,a->j", abs(past), half_step(history), mass)
            derivative += (coeff[step] * mass)[:, None, None] * np.eye(3)
        sensitivity += np.einsum("aik,ak->i", abs(derivative), half_step(u[step, ids]))
        contact = m.f["fs front contact", 0][step, selected].astype(float)
        fixed = selected[self.fixed[selected]]
        boundary = -m.f["reaction forces", 0][step, fixed].astype(float)
        weights = self.traction[fixed]
        boundary[weights != 0, 0] = weights[weights != 0] * m.d.forces[step]
        residual = elastic + inertia - contact.sum(0) - boundary.sum(0)
        sensitivity += half_step(contact).sum(0) + half_step(boundary).sum(0)
        vectors = dict(
            elastic=elastic,
            inertia=inertia,
            contact=contact.sum(0),
            boundary=boundary.sum(0),
            residual=residual,
            rounding=sensitivity,
            matrix=elastic - fiber,
            fiber=fiber,
            central=central,
            interface=interface,
        )
        row = dict(nodes=len(selected), elements=sum(map(len, blocks.values())), domains=" ".join(blocks))
        for label, value in vectors.items():
            if not np.isfinite(value).all():
                raise ValueError("節点合力の検算が非有限です")
            row[label + "_N"] = np.linalg.norm(value)
            row.update({f"{label}_{axis}_N": v for axis, v in zip("xyz", value, strict=True)})
        return row


def results(model, steps):
    balance = Balance(model)
    for pose, i in model.frames(steps):
        for key, selected, face in probes(model, i):
            yield dict(
                id=model.d.case.key,
                xplt_sha256=model.info["files"]["solve.xplt"],
                step=i,
                phase="flexion" if pose[0] == "f" else "extension",
                angle_deg=model.d.angles[i],
                probe=key,
                **face,
                **balance.probe(i, selected),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--steps", help="f6,e48 のように指定。省略で全指定角")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))["Frozen"]
    rows = list(results(frozen(args.job), args.steps.split(",") if args.steps else None))
    if not rows:
        raise ValueError("指定した姿勢に検査対象がありません")
    with args.out.open("x", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
