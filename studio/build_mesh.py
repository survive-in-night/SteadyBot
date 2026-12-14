"""Bake the SolidWorks STEP assembly into a small render-only mesh."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Iterator
from scipy.spatial.transform import Rotation

from .robot import LEGACY

root = Path(__file__).resolve().parents[1]


def children(shape):
    it = TopoDS_Iterator(shape)
    while it.More():
        yield it.Value()
        it.Next()


def triangles(shape):
    BRepMesh_IncrementalMesh(shape, 0.35, False, 0.25, True)
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        faces.Next()
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            continue
        transform = location.Transformation()
        pts = np.array(
            [
                mesh.Node(i + 1).Transformed(transform).Coord()
                for i in range(mesh.NbNodes())
            ]
        )
        indices = (
            np.array(
                [mesh.Triangle(i + 1).Get() for i in range(mesh.NbTriangles())], int
            ).reshape(-1, 3)
            - 1
        )
        yield pts[
            indices[:, ::-1] if face.Orientation() == TopAbs_REVERSED else indices
        ]


# The CAD has 150 mm links and a wider track. Express each assembly in
# its simulated joint frame; never scale the wheel radius.
def local(points, body):
    p = points[:, :, [0, 2, 1]] * [1, -1, 1]
    if body == 1:
        return p * [0.00071, 0.00053, 0.00068]
    side = 1 if body < 6 else -1
    k = (body - 3) % 4
    p = (
        p
        - [[0, side * 190, 0], [-56.19, side * 190, -139.08], [0, side * 230, -278.16]][
            k
        ]
    )
    if k == 2:
        return p * [0.001, 0.0009, 0.001]
    p = p @ Rotation.from_euler("y", 22 if k == 0 else -22, degrees=True).as_matrix()
    return p * [0.000667, 0.00046, 0.000667]


white = "e2e8e7"
steel = "536574"
black = "202932"
blue = "1672ab"


def color(body, i):
    if body == 1:
        if i not in range(44, 84) and i not in range(101, 108):
            return None
        if i in (44, 45, 46, 51, 63, 64, 69):
            return white
        if i == 101:
            return "dd4624"
        return black if i in (52, 70, 83, 80, 62) or i >= 102 else steel
    k = (body - 3) % 4
    if k == 2:
        return ["191e25", steel, blue, black, black, blue, blue][i]
    if k == 0:
        return (
            blue
            if i in (3, 6, 7, 18, 19, 23, 26, 29, 30, 31)
            else black
            if i > 7 and i not in (21, 28)
            else steel
        )
    return white if i in (5, 6, 8) else blue if i in (2, 4, 10) else black


def main():
    reader = STEPControl_Reader()
    reader.ReadFile(str(root / "cad/SteadyBot/SteadyBot.STEP"))
    reader.TransferRoots()
    parts = list(children(reader.OneShape()))
    buffers = defaultdict(list)
    for index, body in [(0, 1), (4, 3), (6, 4), (7, 5), (9, 7), (11, 8), (12, 9)]:
        for i, shape in enumerate(children(parts[index])):
            rgb = color(body, i)
            if not rgb:
                continue
            points = local(np.vstack(list(triangles(shape))), body)
            normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            values = np.array(list(bytes.fromhex(rgb))) / 255
            buffers[str(body)].append(
                np.c_[
                    points.reshape(-1, 3),
                    normals.repeat(3, 0),
                    np.tile(values, (len(points) * 3, 1)),
                ]
            )
    np.savez_compressed(
        root / "studio/robots/steadybot_v1/geometry.npz",
        **{
            LEGACY[int(body)]: np.vstack(rows).astype("f")
            for body, rows in buffers.items()
        },
    )


if __name__ == "__main__":
    main()
