"""Independent training-task templates and physically consistent model banks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from steadybot.training.scenarios import ScenarioName, scenario


SCENE_PARAMETER_NAMES = (
    "base_mass", "com_x", "com_y", "com_z", "joint_damping",
    "wheel_radius", "track_width", "ground_friction", "wheel_friction",
    "restitution", "object_height", "object_length", "object_width",
    "object_x", "object_y", "object_angle", "external_impulse",
)

# Every field here has a native leading nworld dimension in MJX-Warp 3.12.
# mj_setConst recomputes the derived members before they are copied to a bank.
BATCHED_MODEL_FIELDS = (
    "qpos0", "qpos_spring", "body_pos", "body_ipos", "body_mass",
    "body_subtreemass", "body_inertia", "body_invweight0", "dof_damping",
    "dof_armature", "dof_invweight0", "geom_pos", "geom_quat",
    "geom_size", "geom_aabb", "geom_rbound", "geom_friction", "geom_solref",
    "actuator_gear", "actuator_acc0",
)


@dataclass(frozen=True)
class ModelVariantBank:
    fields: dict[str, np.ndarray]
    scene_parameters: np.ndarray

    @property
    def size(self) -> int:
        return int(self.scene_parameters.shape[0])


@dataclass(frozen=True)
class TrainingTask:
    name: ScenarioName
    skill: str
    duration_s: float
    geometry_kind: str
    spawn_kind: str = "upright"

    @property
    def task_id(self) -> int:
        return list(ScenarioName).index(self.name)

    def template_xml(self, base_xml: str | Path) -> str:
        root = ET.parse(base_xml).getroot()
        world = root.find("worldbody")
        if world is None:
            raise ValueError("MJCF has no worldbody")
        for child in list(world):
            if child.tag == "geom" and child.get("name") in {
                "block_low", "block_tall", "jump_ramp"
            }:
                world.remove(child)
        self._add_task_geometry(world)
        return ET.tostring(root, encoding="unicode")

    def topology_hash(self, base_xml: str | Path) -> str:
        return hashlib.sha256(self.template_xml(base_xml).encode()).hexdigest()

    def build_host_model(self, base_xml: str | Path) -> mujoco.MjModel:
        return mujoco.MjModel.from_xml_string(self.template_xml(base_xml))

    def _add_task_geometry(self, world: ET.Element) -> None:
        common = {"rgba": "0.82 0.47 0.12 1", "friction": "1.1 0.004 0.0001"}
        if self.geometry_kind == "obstacle":
            ET.SubElement(world, "geom", name="task_obstacle", type="box",
                          pos="0.8 0.1 0.04", size="0.06 0.16 0.04", **common)
        elif self.geometry_kind == "rough":
            for index in range(12):
                row, column = divmod(index, 3)
                ET.SubElement(
                    world, "geom", name=f"rough_cell_{index}", type="box",
                    pos=f"{0.45+row*0.22} {(column-1)*0.18} 0.015",
                    size="0.10 0.08 0.015", **common,
                )
        elif self.geometry_kind in {"slope", "ramp"}:
            ET.SubElement(world, "geom", name="task_ramp", type="box",
                          pos="0.95 0 0.08", size="0.55 0.40 0.025",
                          euler="0 -8 0", **common)
        elif self.geometry_kind == "edge":
            ET.SubElement(world, "geom", name="task_platform", type="box",
                          pos="0 0 0.30", size="0.65 0.45 0.30", **common)
            ET.SubElement(world, "geom", name="task_landing", type="box",
                          pos="1.25 0 0.02", size="0.60 0.60 0.02", **common)

    def sample_parameters(self, rng: np.random.Generator, ranges: dict) -> dict[str, float]:
        def sample(name: str, fallback: float) -> float:
            item = ranges.get(name)
            if item is None:
                return fallback
            return float(rng.uniform(item.minimum, item.maximum) if item.enabled else item.nominal)

        values = {
            "base_mass": sample("base_mass", 1.05),
            "com_x": sample("com_x", 0.00875),
            "com_y": sample("com_y", 0.0),
            "com_z": sample("com_z", 0.015),
            "joint_damping": sample("joint_damping", 0.02),
            "wheel_radius": sample("wheel_radius", 0.075),
            "track_width": sample("track_width", 0.264),
            "ground_friction": sample("ground_friction", 1.1),
            "wheel_friction": sample("wheel_friction", 1.25),
            "restitution": sample("restitution", 0.0),
            "external_impulse": sample("external_impulse", 0.0),
            "object_height": 0.0, "object_length": 0.0, "object_width": 0.0,
            "object_x": 0.0, "object_y": 0.0, "object_angle": 0.0,
        }
        if self.geometry_kind == "obstacle":
            values.update(object_height=float(rng.uniform(0.025, 0.09)),
                          object_length=float(rng.uniform(0.04, 0.10)),
                          object_width=float(rng.uniform(0.10, 0.22)),
                          object_x=float(rng.uniform(0.55, 1.15)),
                          object_y=float(rng.choice((-1.0, 1.0))*rng.uniform(0.07, 0.14)))
        elif self.geometry_kind == "rough":
            values.update(object_height=float(rng.uniform(0.005, 0.045)),
                          object_length=float(rng.uniform(0.07, 0.13)),
                          object_width=float(rng.uniform(0.06, 0.11)),
                          object_x=float(rng.uniform(0.35, 0.55)))
        elif self.geometry_kind in {"slope", "ramp"}:
            values.update(object_height=float(rng.uniform(0.04, 0.16)),
                          object_length=float(rng.uniform(0.35, 0.75)),
                          object_width=float(rng.uniform(0.30, 0.48)),
                          object_x=float(rng.uniform(0.75, 1.25)),
                          object_angle=float(rng.uniform(4.0, 15.0)))
        elif self.geometry_kind == "edge":
            values.update(object_height=float(rng.uniform(0.18, 0.55)),
                          object_length=float(rng.uniform(0.45, 0.85)),
                          object_width=float(rng.uniform(0.35, 0.60)),
                          object_x=float(rng.uniform(0.35, 0.65)))
        return values

    def apply_parameters(self, model: mujoco.MjModel, values: dict[str, float],
                         *, rough_seed: int = 0) -> None:
        base = model.body("base").id
        nominal_mass = float(model.body_mass[base])
        model.body_mass[base] = values["base_mass"]
        model.body_inertia[base] *= values["base_mass"]/max(nominal_mass, 1e-6)
        model.body_ipos[base] = [values["com_x"], values["com_y"], values["com_z"]]
        model.dof_damping[6:] = values["joint_damping"]
        ground = model.geom("ground").id
        model.geom_friction[ground, 0] = values["ground_friction"]
        model.geom_solref[ground, 1] = max(0.05, 1.0-0.8*values["restitution"])
        for name in ("left_wheel_geom", "right_wheel_geom"):
            geom = model.geom(name).id
            model.geom_size[geom, 0] = values["wheel_radius"]
            model.geom_friction[geom, 0] = values["wheel_friction"]
            model.geom_solref[geom, 1] = max(0.05, 1.0-0.8*values["restitution"])
        half_track_delta = (values["track_width"]-0.264)/2
        model.geom_pos[model.geom("left_wheel_geom").id, 1] += half_track_delta
        model.geom_pos[model.geom("right_wheel_geom").id, 1] -= half_track_delta
        for geom_id in range(model.ngeom):
            name = model.geom(geom_id).name
            if name.startswith("task_") or name.startswith("rough_cell_"):
                model.geom_friction[geom_id, 0] = values["ground_friction"]
                model.geom_solref[geom_id, 1] = max(
                    0.05, 1.0-0.8*values["restitution"])

        if self.geometry_kind == "obstacle":
            geom = model.geom("task_obstacle").id
            model.geom_pos[geom] = [values["object_x"], values["object_y"], values["object_height"]]
            model.geom_size[geom] = [values["object_length"], values["object_width"], values["object_height"]]
        elif self.geometry_kind == "rough":
            local = np.random.default_rng(rough_seed)
            for index in range(12):
                geom = model.geom(f"rough_cell_{index}").id
                row, column = divmod(index, 3)
                height = float(local.uniform(0.004, max(0.005, values["object_height"])))
                model.geom_pos[geom] = [values["object_x"]+row*0.22,
                                        (column-1)*0.18+local.uniform(-0.025, 0.025), height]
                model.geom_size[geom] = [values["object_length"], values["object_width"], height]
        elif self.geometry_kind in {"slope", "ramp"}:
            geom = model.geom("task_ramp").id
            angle = math.radians(values["object_angle"])
            model.geom_pos[geom] = [values["object_x"], 0.0, values["object_height"]]
            model.geom_size[geom] = [values["object_length"], values["object_width"], 0.025]
            model.geom_quat[geom] = [math.cos(angle/2), 0.0, -math.sin(angle/2), 0.0]
        elif self.geometry_kind == "edge":
            platform = model.geom("task_platform").id
            landing = model.geom("task_landing").id
            model.geom_pos[platform] = [0.0, 0.0, values["object_height"]/2]
            model.geom_size[platform] = [values["object_length"], values["object_width"], values["object_height"]/2]
            model.geom_pos[landing, 0] = values["object_x"]+values["object_length"]

    def build_variant_bank(self, model: mujoco.MjModel, ranges: dict,
                           *, seed: int, size: int = 64) -> ModelVariantBank:
        rng = np.random.default_rng(seed)
        data = mujoco.MjData(model)
        originals = {field: np.asarray(getattr(model, field)).copy()
                     for field in BATCHED_MODEL_FIELDS}
        rows = {field: [] for field in BATCHED_MODEL_FIELDS}
        parameters = []
        for variant in range(size):
            for field, value in originals.items():
                getattr(model, field)[:] = value
            sampled = self.sample_parameters(rng, ranges)
            self.apply_parameters(model, sampled, rough_seed=seed+variant)
            mujoco.mj_setConst(model, data)
            for field in BATCHED_MODEL_FIELDS:
                value = np.asarray(getattr(model, field)).copy()
                if field == "geom_aabb":
                    value = value.reshape(model.ngeom, 2, 3)
                rows[field].append(value)
            parameters.append([sampled[name] for name in SCENE_PARAMETER_NAMES])
        for field, value in originals.items():
            getattr(model, field)[:] = value
        mujoco.mj_setConst(model, data)
        return ModelVariantBank(
            {field: np.asarray(values) for field, values in rows.items()},
            np.asarray(parameters, dtype=np.float32),
        )


_GEOMETRY = {
    ScenarioName.STAND: "flat", ScenarioName.PUSH_RECOVERY: "flat",
    ScenarioName.START: "flat", ScenarioName.VELOCITY_TRACKING: "flat",
    ScenarioName.BRAKE_TO_STAND: "flat", ScenarioName.TRAJECTORY: "flat",
    ScenarioName.SINGLE_WHEEL_OBSTACLE: "obstacle",
    ScenarioName.ROUGH_TERRAIN: "rough", ScenarioName.SLOPE: "slope",
    ScenarioName.RAMP: "ramp", ScenarioName.EDGE_LANDING: "edge",
    ScenarioName.JUMP_DRIVE: "flat", ScenarioName.SELF_RIGHTING: "flat",
}


def training_task(name: str | ScenarioName) -> TrainingTask:
    spec = scenario(name)
    spawn = "fallen" if spec.name is ScenarioName.SELF_RIGHTING else (
        "edge" if spec.name is ScenarioName.EDGE_LANDING else "upright"
    )
    return TrainingTask(spec.name, spec.required_skill, spec.duration_s,
                        _GEOMETRY[spec.name], spawn)
