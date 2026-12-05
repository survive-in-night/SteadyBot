"""Experimental per-object physical motion specs; not enabled in scene assembly yet."""
from copy import deepcopy
import xml.etree.ElementTree as ET
import mujoco
from .scenario_dsl import compile_scene_spec, _nominal


def compile_moving_object_spec(program, scenario_id, object_id, *, mass_kg=100.0, cell=None):
    """One floating body and one welded mocap target per moving DSL object.

    The finite mass and weld compliance are explicit prototype parameters. Scene
    assembly must map target IDs and reset both body state and target together.
    """
    import math
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError('moving-object prototype mass must be finite and positive')
    scenario = next(s for s in program.document['scenarios'] if s['id'] == scenario_id)
    obj = next(o for o in scenario['topology'] if o['id'] == object_id)
    if not obj.get('motion'):
        raise ValueError('prototype requires one moving primitive or asset geom')
    name = f'dsl_{scenario_id}_{object_id}'
    if cell is not None:
        name += f'_{cell:02d}'
    # Reuse the existing compiler for asset resolution, shape and friction.
    source = ET.fromstring(compile_scene_spec(program).to_xml())
    geom = deepcopy(source.find(f'.//geom[@name="{name}"]'))
    if geom is None:
        raise ValueError(f'missing compiled geometry {name}')
    geom.set('pos', '0 0 0')
    geom.set('mass', str(mass_kg))
    root = ET.Element('mujoco', model='steadybot_moving_object')
    ET.SubElement(root, 'compiler', angle='degree')
    default = source.find('default')
    if default is not None:
        root.append(deepcopy(default))
    world = ET.SubElement(root, 'worldbody')
    pose = {'pos': ' '.join(str(_nominal(v)) for v in obj.get('position', [0,0,0])),
            'euler': ' '.join(str(_nominal(v)) for v in obj.get('rotation_deg', [0,0,0]))}
    body = ET.SubElement(world, 'body', name='moving_body', gravcomp='1', **pose)
    ET.SubElement(body, 'freejoint', name='moving_joint')
    body.append(geom)
    ET.SubElement(world, 'body', name='motion_target', mocap='true', **pose)
    equality = ET.SubElement(root, 'equality')
    ET.SubElement(equality, 'weld', name='motion_weld', body1='motion_target',
                  body2='moving_body', solref='0.008 1')
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))


from dataclasses import dataclass


@dataclass(frozen=True)
class MovingObjectBinding:
    """Addresses resolved by names after scene assembly, never by body order."""
    mocap_id: int
    qpos_adr: int
    dof_adr: int

    @classmethod
    def from_model(cls, model, prefix=''):
        target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + 'motion_target')
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + 'moving_joint')
        if target < 0 or joint < 0:
            raise ValueError('moving object target/joint not found')
        mocap = int(model.body_mocapid[target])
        if mocap < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('moving object requires mocap target and free joint')
        return cls(mocap, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))


def write_motion_target(data, binding, world_ids, world_pose, *, reset=False):
    """Write absolute world poses; reset only selected worlds and this object.

    Normal updates change the mocap target only: the weld drives physical body
    motion. A reset also clears the body's velocity and solver warm-start state.
    Caller must forward the simulator after a reset before reading contacts.
    """
    if world_pose.shape != (len(world_ids), 7):
        raise ValueError('world_pose must have one position/quaternion per selected world')
    data.mocap_pos[world_ids, binding.mocap_id] = world_pose[:, :3]
    data.mocap_quat[world_ids, binding.mocap_id] = world_pose[:, 3:]
    if reset:
        q, v = binding.qpos_adr, binding.dof_adr
        data.qpos[world_ids, q:q+7] = world_pose
        data.qvel[world_ids, v:v+6] = 0
        data.qacc_warmstart[world_ids, v:v+6] = 0

def motion_entities(document):
    """Stable names used by scene assembly, reset and contact lookup."""
    for scenario in document["scenarios"]:
        for obj in scenario.get("topology", []):
            if obj.get("motion"):
                cells = range(16) if obj["type"] == "rough_grid" else [None]
                for cell in cells:
                    name = f"dsl_{scenario['id']}_{obj['id']}"
                    if cell is not None:
                        name += f"_{cell:02d}"
                    yield name, scenario["id"], obj["id"], cell


def compile_static_objects(program):
    spec = compile_scene_spec(program)
    for name, *_ in motion_entities(program.document):
        spec.delete(spec.geom(name))
    return spec
