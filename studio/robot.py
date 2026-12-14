"""Versioned robot profiles. Only named, body-local meshes reach the renderer."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
PROFILES = ROOT / "robots"
DEFAULT = "steadybot_v1"
LEGACY = {
    1: "base",
    3: "left_upper_leg",
    4: "left_lower_leg",
    5: "left_wheel",
    7: "right_upper_leg",
    8: "right_lower_leg",
    9: "right_wheel",
}


def available():
    return sorted(p.parent.name for p in PROFILES.glob("*/robot.json"))


def duplicate(source, version):
    if not version or not all(c.isalnum() or c in "_-" for c in version):
        raise ValueError("Используйте буквы, цифры, дефис или подчёркивание.")
    target = PROFILES / version
    if target.exists():
        raise ValueError("Такая версия уже существует.")
    shutil.copytree(Profile(source).folder, target)
    (target / "parts").mkdir(exist_ok=True)
    return target


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def body_id(model, name):
    for key in ("robot/" + name, name):
        i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, key)
        if i > 0:
            return i
    raise ValueError(f"Нет тела {name!r} в модели MuJoCo")


def color(value):
    rgb = bytes.fromhex(value.removeprefix("#"))
    if len(rgb) != 3:
        raise ValueError(f"Expected #RRGGBB, got {value!r}")
    return np.frombuffer(rgb, dtype=np.uint8) / 255.0


def vertices(mesh, rgb):
    p = mesh.triangles.reshape(-1, 3)
    return np.c_[p, mesh.face_normals.repeat(3, 0), np.tile(rgb, (len(p), 1))].astype(
        "f"
    )


def physical_mesh(m, i):
    x, y, z = m.geom_size[i]
    kind = mj.mjtGeom(m.geom_type[i])
    create = trimesh.creation
    if kind == mj.mjtGeom.mjGEOM_BOX:
        mesh = create.box([2 * x, 2 * y, 2 * z])
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        mesh = create.cylinder(x, 2 * y)
    elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
        mesh = create.capsule(height=2 * y, radius=x)
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        mesh = create.icosphere(radius=x)
    elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = create.icosphere().apply_scale([x, y, z])
    elif kind == mj.mjtGeom.mjGEOM_MESH:
        j = m.geom_dataid[i]
        v, f = m.mesh_vertadr[j], m.mesh_faceadr[j]
        mesh = trimesh.Trimesh(
            m.mesh_vert[v : v + m.mesh_vertnum[j]].copy(),
            m.mesh_face[f : f + m.mesh_facenum[j]].copy(),
            process=False,
        )
    else:
        raise ValueError(f"Unsupported robot geom {kind}")
    T = trimesh.transformations.quaternion_matrix(m.geom_quat[i])
    T[:3, 3] = m.geom_pos[i]
    mesh.apply_transform(T)
    mat = m.geom_matid[i]
    rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[i]
    return vertices(mesh, rgba[:3]) if rgba[3] > 0 else None


def physical_parts(model, base):
    rows = {}
    root = body_id(model, base)
    for i, b in enumerate(model.geom_bodyid):
        if model.body_rootid[b] != root or model.geom_group[i] == 3:
            continue
        name = model.body(b).name.removeprefix("robot/")
        data = physical_mesh(model, i)
        if data is not None:
            rows.setdefault(name, []).append(data)
    return {k: np.vstack(v) for k, v in rows.items()}


def external(folder, part, scale=None):
    path = folder / part["file"]
    step = path.suffix.lower() in {".step", ".stp"}
    if step:
        # Open Cascade returns millimetres. Each file moves with a single body.
        from .build_mesh import STEPControl_Reader, triangles

        reader = STEPControl_Reader()
        reader.ReadFile(str(path))
        if not reader.TransferRoots():
            raise ValueError(f"Cannot load STEP: {path}")
        points = np.vstack(list(triangles(reader.OneShape()))).reshape(-1, 3)
        mesh = trimesh.Trimesh(
            points, np.arange(len(points)).reshape(-1, 3), process=False
        )
    else:
        mesh = trimesh.load_scene(path).to_mesh()
    if scale is None:
        scale = 0.001 if step else 1
    mesh.apply_scale(part.get("scale", scale))
    mesh.apply_transform(
        trimesh.transformations.euler_matrix(
            *np.radians(part.get("rotate_deg", [0, 0, 0]))
        )
    )
    mesh.apply_translation(part.get("offset_m", [0, 0, 0]))
    return vertices(mesh, color(part.get("color", "#cdd6dc")))


@dataclass
class Robot:
    version: str
    base: str
    wheels: list
    meshes: dict

    def bind(self, model):
        if self.base not in self.meshes or len(self.wheels) != 2:
            raise ValueError("Robot needs base geometry and two wheel names")
        base = body_id(model, self.base)
        joint = model.body_jntadr[base]
        if joint < 0 or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("The base must have a free joint")
        for name in [*self.wheels, *self.meshes]:
            body_id(model, name)
        for name, array in self.meshes.items():
            if (
                array.ndim != 2
                or array.shape[1] != 9
                or not len(array)
                or len(array) % 3
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid mesh: {name}")
        return self

    def save(self, folder):
        # Freeze resolved vertices and colors, never external paths or executable code.
        path = folder / "robot"
        path.mkdir()
        np.savez_compressed(path / "geometry.npz", **self.meshes)
        metadata = dict(
            schema=1, version=self.version, base=self.base, wheels=self.wheels
        )
        (path / "robot.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf8"
        )

    @classmethod
    def replay(cls, folder, model):
        path = folder / "robot"
        if not path.exists():
            if (folder / "settings.json").exists() and "robot" in read_json(
                folder / "settings.json"
            ):
                raise ValueError("Missing robot snapshot in this recording")
            with np.load(ROOT / "assets/robot.npz") as data:
                meshes = {name: data[str(i)] for i, name in LEGACY.items()}
            return cls("legacy_v1", "base", ["left_wheel", "right_wheel"], meshes).bind(
                model
            )
        doc = read_json(path / "robot.json")
        if doc["schema"] != 1:
            raise ValueError("Unsupported recording robot schema")
        with np.load(path / "geometry.npz") as data:
            return cls(doc["version"], doc["base"], doc["wheels"], dict(data)).bind(
                model
            )


class Profile:
    def __init__(self, version):
        if version not in available():
            raise ValueError(f"Unknown robot {version}. Available: {available()}")
        self.version = version
        self.folder = PROFILES / version
        self.doc = read_json(self.folder / "robot.json")
        if self.doc.get("schema") != 1:
            raise ValueError("Unsupported robot profile schema")

    def spec(self):
        """Keep the original MJLab task world. Only replace the robot entity."""
        path = self.folder / self.doc["mjcf"]
        xml = ET.parse(path).getroot()
        world = xml.find("worldbody")
        if world is None or world.find("body[@name='base']") is None:
            raise ValueError(f"{path} needs worldbody/body named base")
        for child in list(world):
            if child.tag != "body" or child.get("name") != "base":
                world.remove(child)
        for node in xml.findall("option"):
            xml.remove(node)
        assets = {}
        for node in xml.findall("asset/*[@file]"):
            file = node.get("file")
            assets[file] = (path.parent / file).read_bytes()
        return mj.MjSpec.from_string(
            ET.tostring(xml, encoding="unicode"), assets=assets
        )

    def validate(self):
        model = self.spec().compile()
        expected = ["base_free"] + [
            side + "_" + joint + "_joint"
            for side in ["left", "right"]
            for joint in ["hip_roll", "hip", "knee", "wheel"]
        ]
        if (
            [model.joint(i).name for i in range(model.njnt)] != expected
            or model.nq != 15
            or model.nv != 14
            or model.nu != 7
            or list(model.actuator_trnid[:, 0]) != [2, 3, 4, 1, 6, 7, 8]
        ):
            raise ValueError(
                "Incompatible SteadyBot joints or actuators. Compare with steadybot_v1/robot.xml."
            )
        return model

    def resolve(self, model):
        d = self.doc
        source = d.get("geometry", "mjcf")
        if source == "mjcf":
            meshes = physical_parts(model, d["base"])
        else:
            with np.load(self.folder / source) as data:
                meshes = dict(data)
        # A file named after a body is the simplest override. Explicit JSON
        # entries take precedence for CAD units, offsets and assemblies.
        overrides = {}
        for path in sorted((self.folder / "parts").glob("*")):
            if path.suffix.lower() not in {
                ".stl",
                ".obj",
                ".glb",
                ".ply",
                ".step",
                ".stp",
            }:
                continue
            if path.stem in overrides:
                raise ValueError(f"Duplicate mesh for {path.stem}")
            overrides[path.stem] = {
                "file": str(path.relative_to(self.folder)),
            }
        overrides.update(d.get("parts", {}))
        for name, specs in overrides.items():
            if not isinstance(specs, list):
                specs = [specs]
            meshes[name] = np.vstack(
                [external(self.folder, p, d.get("scale")) for p in specs]
            )
        for name, rgb in d.get("colors", {}).items():
            if name not in meshes:
                raise ValueError(f"Missing geometry for color: {name}")
            meshes[name][:, 6:] = color(rgb)
        return Robot(self.version, d["base"], d["wheels"], meshes).bind(model)


def main():
    parser = argparse.ArgumentParser(description="Copy or validate a Studio robot")
    parser.add_argument("action", choices=["new", "check", "list"])
    parser.add_argument("version", nargs="?", default=DEFAULT)
    parser.add_argument("--from", dest="source", default=DEFAULT)
    parser.add_argument("--preview", type=Path, help="Render the default pose to PNG")
    args = parser.parse_args()
    if args.action == "list":
        print(*available(), sep="\n")
        return
    if args.action == "new":
        duplicate(args.source, args.version)
    profile = Profile(args.version)
    model = profile.validate()
    robot = profile.resolve(model)
    print(profile.folder)
    print("Bodies:", *[model.body(i).name for i in range(1, model.nbody)])
    print("Triangles:", sum(len(v) // 3 for v in robot.meshes.values()))
    if args.preview:
        from .scene import Scene

        scene = Scene(model, (1280, 720), robot)
        state = np.r_[model.qpos0, np.zeros(model.nv)]
        image = scene.frame(state, (0, 0), (-1.04, 0.42, 1.3), 0, (False, False, False))
        with args.preview.open("xb") as file:
            image.save(file, format="PNG")


if __name__ == "__main__":
    main()
