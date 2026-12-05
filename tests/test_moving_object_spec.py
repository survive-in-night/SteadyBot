from pathlib import Path
import mujoco
from mjlab.entity import Entity, EntityCfg
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
from steadybot.training.mjlab_pipeline.moving_objects import compile_moving_object_spec


def test_moving_gate_spec_preserves_geom_and_has_independent_physical_body():
    program = load_scenario_program(Path('config/scenarios/examples/moving_contact.json'))
    make = lambda: compile_moving_object_spec(program, 'moving_gate', 'gate')
    entity = Entity(EntityCfg(spec_fn=make))
    assert not entity.is_fixed_base
    model = make().compile()
    assert model.nq == 7 and model.nv == 6 and model.nmocap == 1 and model.neq == 1
    geom = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'dsl_moving_gate_gate')
    body = model.geom_bodyid[geom]
    assert model.body_mocapid[body] == -1
    assert model.body_jntnum[body] == 1
    assert model.geom_size[geom,0] == .04


def test_partial_reset_and_target_update_leave_neighbours_untouched():
    import torch
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.moving_objects import MovingObjectBinding, write_motion_target
    binding = MovingObjectBinding(1, 7, 6)
    data = SimpleNamespace(mocap_pos=torch.ones(3,2,3), mocap_quat=torch.ones(3,2,4),
                           qpos=torch.ones(3,21), qvel=torch.ones(3,18), qacc_warmstart=torch.ones(3,18))
    pose=torch.tensor([[2.,3.,4.,1.,0.,0.,0.]])
    ids=torch.tensor([1])
    write_motion_target(data,binding,ids,pose)
    assert torch.all(data.qpos == 1) and torch.all(data.qvel == 1)
    write_motion_target(data,binding,ids,pose,reset=True)
    torch.testing.assert_close(data.qpos[1,7:14],pose[0])
    assert torch.all(data.qvel[1,6:12] == 0)
    assert torch.all(data.qacc_warmstart[1,6:12] == 0)
    for name in ('qpos','qvel','qacc_warmstart','mocap_pos','mocap_quat'):
        assert torch.all(getattr(data,name)[[0,2]] == 1)
    assert torch.all(data.qvel[1,:6] == 1) and torch.all(data.qvel[1,12:] == 1)
    assert torch.all(data.mocap_pos[1,0] == 1)


def test_binding_resolves_compiled_object_by_name():
    from steadybot.training.mjlab_pipeline.moving_objects import MovingObjectBinding
    program=load_scenario_program(Path('config/scenarios/examples/moving_contact.json'))
    model=compile_moving_object_spec(program,'moving_gate','gate').compile()
    binding=MovingObjectBinding.from_model(model)
    assert binding.qpos_adr == 0 and binding.dof_adr == 0 and binding.mocap_id == 0

def test_scene_platform_carries_payload_stops_and_reverses():
    """Exercise the bodies assembled by the ordinary scenario configuration."""
    from copy import deepcopy
    from dataclasses import replace
    import numpy as np
    from mjlab.tasks.registry import load_env_cfg
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program

    program = load_scenario_program(Path('config/scenarios/examples/moving_contact.json'))
    document = deepcopy(program.document)
    gate = document["scenarios"][0]["topology"][1]
    gate.update(position=[0,0,.2], size=[1,1,.05])
    from steadybot.training.mjlab_pipeline.registration import register_steadybot_tasks
    register_steadybot_tasks()
    cfg = load_env_cfg("Mjlab-Drive-Flat-SteadyBot", play=True)
    apply_scenario_program(cfg, replace(program, document=document))
    spec = cfg.scene.entities["motion_dsl_moving_gate_gate"].spec_fn()
    payload = spec.worldbody.add_body(name="payload", pos=[0,0,.301])
    payload.add_freejoint()
    payload.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.05]*3, mass=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    target = data.mocap_pos[0].copy()
    for speed in (0., .25, 0., -.25):
        contact_steps = 0
        for _ in range(250):
            target[0] += model.opt.timestep * speed
            data.mocap_pos[0] = target
            mujoco.mj_step(model,data)
            contact_steps += int(data.ncon > 0)
        assert contact_steps > 200
        assert np.isclose(data.qvel[6],speed,atol=.02)
