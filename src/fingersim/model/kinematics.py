"""コンパイル済みモデルから運動学の量を取り出す小さな関数（model 層と sim 層の両方が使う）。"""

from __future__ import annotations

import mujoco
import numpy as np


def tendon_jacobian(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """腱ヤコビアン dL/dq を密行列 (ntendon × nv) で返す。ヒンジ列の値がモーメントアーム [m]。

    MuJoCo 4.2 の ``ten_J`` は疎形式（値は data、構造は model.ten_J_*）。
    """
    jac = np.zeros((model.ntendon, model.nv))
    for i in range(model.ntendon):
        adr, nnz = int(model.ten_J_rowadr[i]), int(model.ten_J_rownnz[i])
        jac[i, model.ten_J_colind[adr : adr + nnz]] = data.ten_J[adr : adr + nnz]
    return jac


def node_travel_limits(
    model: mujoco.MjModel, nodes: dict, strings: dict, drums: dict, inside: list[tuple[str, float, str, str]] | None = None,
) -> dict[str, dict[str, tuple[float, str, str]]]:
    """結節点ごとに、レールの外へ出たときにモデルが成り立たなくなる最初の位置を返す。

    結節点はレール端の索（端止め）で止めているだけなので、端止めが負荷に負けて伸びると、レールの範囲を数 mm 越える。
    越えた先には、経路が不連続になる場所が 2 種類ある。

    * ``drum``: 結節点から出た索が巻くドラムの円筒。経由点が円筒の内側に入ると MuJoCo は巻き付けをやめ、腱長が跳ぶ。
    * ``via``: 同じ索の隣の経由点（結節点と同じ骨の上で、レールの延長線上にあるもの）。通り抜けると、その区間の
      長さが 0 を通って折れ、引く向きが反転する。

    戻り値は ``{結節点名: {"lo" | "hi": (位置, 種類, 相手の名前)}}``。位置はレール座標 [m]（``NodeInfo.lo`` / ``hi``
    と同じ座標）で、その側に危険な場所が無ければキーごと省く。ドラムは関節と同軸で、結節点の載る骨はその関節の
    どちらかの骨なので、位置は姿勢によらない（基準姿勢で計算する）。

    レールの範囲の中にそういう場所があると、結節点は普通に動くだけで経路が不連続になる。それは組み立てられない
    配置なので、``inside`` にリストを渡すと ``(結節点名, 位置, 種類, 相手の名前)`` を追記する（組み立て時の検査用）。
    """
    from .builder import JOINT_BONES  # builder はこのモジュールを使わないので、循環は起きない

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    by_site = {info.site: info for info in nodes.values()}
    limits: dict[str, dict[str, tuple[float, str, str]]] = {}

    def offer(node, position: float, kind: str, target: str) -> None:
        if position > node.hi:
            side, better = "hi", lambda new, old: new < old
        elif position < node.lo:
            side, better = "lo", lambda new, old: new > old
        else:  # レールの範囲の中（組み立て時の検査ではじく配置）
            if inside is not None:
                inside.append((node.name, position, kind, target))
            return
        found = limits.setdefault(node.name, {})
        if side not in found or better(position, found[side][0]):
            found[side] = (position, kind, target)

    for string in strings.values():
        if string.structural:
            continue  # 端止めの索そのもの。固定点を通り抜けるときはたるんでいて力が無いので、数えない
        path = list(string.path)
        for index, (kind, target) in enumerate(path):
            if kind != "site" or target not in by_site:
                continue
            node = by_site[target]
            origin = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, node.site)]
            rail = data.xaxis[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, node.joint)]
            here = node.x0 + float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, node.joint)]])
            bone = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, node.bone)
            for neighbour in (index - 1, index + 1):
                if not 0 <= neighbour < len(path):
                    continue
                n_kind, n_target = path[neighbour]
                if n_kind == "spool" and n_target in drums and node.bone in JOINT_BONES[drums[n_target].joint]:
                    drum = drums[n_target]
                    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, drum.geom)
                    axis = data.geom_xmat[gid].reshape(3, 3)[:, 2]
                    rel = origin - data.geom_xpos[gid]
                    rel, along = rel - axis * float(rel @ axis), rail - axis * float(rail @ axis)
                    a, b, c = float(along @ along), float(rel @ along), float(rel @ rel) - float(model.geom_size[gid, 0]) ** 2
                    disc = b * b - a * c
                    if a > 0.0 and disc > 0.0:  # レールの延長線が円筒を横切る（接するだけなら入らない）
                        root = disc**0.5
                        for s in ((-b - root) / a, (-b + root) / a):
                            offer(node, here + s, "drum", drum.name)
                elif n_kind == "site" and n_target not in by_site:
                    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n_target)
                    if model.site_bodyid[sid] != bone:
                        continue
                    rel = data.site_xpos[sid] - origin
                    s = float(rel @ rail)
                    if float(np.linalg.norm(rel - rail * s)) < 1.0e-3:  # レールの延長線上（1 mm 以内）にある経由点
                        offer(node, here + s, "via", n_target)
    return limits
