"""両対角線による四隅の凸包。鞘と屈筋腱の間だけに補助接触を追加する。"""

import ipctk as ip
import numpy as np
import scipy.sparse as sp

from fingersim.fem.pip.sheath import FLEXORS
from fingersim.fem.pip.surfaces import boundary


def subdivide(P, q):
    """双一次面上の4つの子面。力を元の立体節点に戻す補間行列を同時に作る。"""
    edge = np.stack([q, np.roll(q, -1, axis=1)], axis=-1).reshape(-1, 2)
    uniq, inv = np.unique(np.sort(edge, axis=1), axis=0, return_inverse=True)
    center = np.arange(len(q)) + P.shape[0] + len(uniq)
    ends = P.shape[0] + inv.reshape(-1, 4)
    P = sp.vstack(
        [P, (P[uniq[:, 0]] + P[uniq[:, 1]]) * 0.5, (P[q[:, 0]] + P[q[:, 1]] + P[q[:, 2]] + P[q[:, 3]]) * 0.25],
        format="csr",
    )
    q = np.stack([q, ends, np.broadcast_to(center[:, None], q.shape), np.roll(ends, 1, axis=1)], axis=-1).reshape(-1, 4)
    return P, q


def envelope_mesh(s, divide=False):
    faces = []
    groups = []
    for k in ("sheath", *FLEXORS):
        nodes = s.deck.sheets[k].nodes
        used, panel, *_ = boundary(nodes.shape)
        q = nodes.ravel()[used[panel]] - 1
        faces.append(q)
        groups.extend([k == "sheath"] * len(q))
    q = np.vstack(faces)
    # FDS 共通腱と両束が共有する内部面だけを除く。
    _, key, count = np.unique(np.sort(q, axis=1), axis=0, return_inverse=True, return_counts=True)
    keep = count[key.ravel()] == 1
    sh = np.array(groups)[keep]
    nodes, local = np.unique(q[keep], return_inverse=True)
    panels = local.reshape(-1, 4)
    P = sp.csr_matrix((np.ones(len(nodes)), (np.arange(len(nodes)), nodes)), shape=(len(nodes), s.n))
    if divide:
        P, panels = subdivide(P, panels)
        sh = np.repeat(sh, 4)
    a = np.zeros(P.shape[0], np.int32)
    a[panels[sh]] = 1
    if np.any(a[panels[~sh]]):
        raise ValueError("鞘と腱に共有節点があります")
    f = np.vstack([panels[:, ids] for ids in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])]).astype(np.int32)
    e = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(e, axis=1), axis=0)
    m = ip.CollisionMesh(np.asfortranarray(P @ s.x0), edges, f)
    m.can_collide = ip.make_vertex_patches_filter(a)
    m.init_adjacencies()
    return m, P, edges, f, a.astype(bool)
