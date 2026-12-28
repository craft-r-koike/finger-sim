"""Rebuild the right index surfaces from OpenHands 2024-07 (see data/README.md)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

SOURCE = "3b4f1fcfc0ec4a66c741b6b8a3d52f2822c8b50a13dbfa1edf9328b6eb1c2f6b"


def split(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("expected OpenHands version-2024-07/mean_Index.stl")
    stl = np.fromfile(path, offset=84, dtype=[("n", "<3f"), ("p", "<f4", (3, 3)), ("a", "<u2")])
    vertices, faces = np.unique(stl["p"].reshape(-1, 3), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    labels = np.arange(len(vertices))
    while True:
        old = labels.copy()
        np.minimum.at(labels, faces, labels[faces].min(axis=1)[:, None])
        if np.array_equal(labels, old):
            break
    result = {}
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        tri = np.searchsorted(idx, faces[labels[faces[:, 0]] == label])
        result[len(idx)] = (vertices[idx][:, [2, 0, 1]].astype(float), tri)
    return result[2021], result[1227], result[661]


def convert(source, destination):
    (p, fp), (m, fm), (d, fd) = split(source)
    # Sagittal circle fit to the articular part of both condyles, no scaling or mirroring.
    side = abs(p[:, 1])
    sample = p[(side > 1.5) & (side < 4) & (p[:, 0] > 18)][:, [0, 2]]
    a = np.column_stack((2 * sample, np.ones(len(sample))))
    x, z, _ = np.linalg.lstsq(a, (sample**2).sum(axis=1), rcond=None)[0]
    origin = np.round([x, 0, z], 2)
    print("PIP centroid on flexion axis (distal, radial, dorsal), mm", origin)
    np.savez_compressed(
        destination,
        p1=p - origin,
        p1_tri=fp.astype("<i4"),
        p2=m - origin,
        p2_tri=fm.astype("<i4"),
        origin=origin,
        p3=d - origin,
        p3_tri=fd.astype("<i4"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
