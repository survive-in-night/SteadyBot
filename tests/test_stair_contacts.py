from types import SimpleNamespace as NS

import mujoco as mj
import pytest
import torch

from steadybot.training.mjlab_pipeline.ditch import DECK, add_banks
from steadybot.training.mjlab_pipeline.jump import stair_fall_height, stair_support
from steadybot.training.mjlab_pipeline.terrain import N
from steadybot.training.mjlab_pipeline.universal import ground


@pytest.mark.parametrize("x", [0.01, 0.33])
def test_root_can_overhang_a_high_step_without_masking_a_low_root(x):
    course = NS(step_id=1, active=torch.ones(4, dtype=torch.bool),
                stairs=torch.tensor([True, True, True, False]), tread=.32,
                step_height=torch.tensor([.15, .15, .15, 0.]))
    env = NS(jump=NS(ditch=course), scene=NS(env_origins=torch.zeros(4, 3)),
             ground_grid=torch.zeros(N * N))
    center = torch.tensor([[x, 0.]]).repeat(4, 1)
    wheels = torch.tensor([[x - .1, -.16], [x - .1, .16]]).repeat(4, 1, 1)
    wheels[1, 0, 0] = x
    wheels[2, :, 0] = x
    support = DECK + (.15 if x > .32 else 0.)
    root = torch.tensor([support + .20] * 3 + [DECK + .08])
    local = root - ground(env, center)
    assert local[0].item() == pytest.approx(.05)
    height = stair_fall_height(local, root, ground(env, wheels), course.stairs)
    torch.testing.assert_close(height, torch.tensor([.20, .20, .05, .08]))
    assert (height < .087).tolist() == [False, False, True, True]


@pytest.mark.parametrize("z, supported", [(.505, False), (.474, True)])
def test_physical_wall_impact_vetoes_flight_but_needs_tread_contact_to_support(z, supported):
    spec = mj.MjSpec.from_string(f"""
        <mujoco><worldbody>
          <body name="task_objects"/>
          <body pos="-.074 -.16 {z}">
            <freejoint/>
            <geom name="left" type="cylinder" size=".075 .018" euler="90 0 0"/>
          </body>
          <body pos=".16 .16 .624">
            <freejoint/>
            <geom name="right" type="cylinder" size=".075 .018" euler="90 0 0"/>
          </body>
        </worldbody></mujoco>
    """)
    model = add_banks(spec, dict(fraction=1., tread_m=.32, rise_m=[.15, .15])).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    c = NS(geom=torch.tensor(data.contact.geom), frame=torch.tensor(data.contact.frame),
           worldid=torch.zeros(data.ncon, dtype=torch.int32))
    env = NS(device="cpu", num_envs=1, sim=NS(data=NS(contact=c)))
    course = NS(near_id=model.geom("dsl_near_floor").id, step_id=model.geom("dsl_step_floor").id,
                far_id=model.geom("dsl_far_floor").id, stairs=torch.tensor([True]))
    wheels = [model.geom(name).id for name in ("left", "right")]
    raw = torch.stack([(c.geom == w).any() for w in wheels])[None, :]
    assert raw.all()
    assert ((c.geom == wheels[0]).any(1) & (c.geom == course.step_id).any(1)).any()
    filtered, latched = stair_support(env, wheels, course, raw, torch.ones_like(raw))
    assert (filtered | latched).tolist() == [[supported, True]]
    assert raw.all()


def test_wall_filter_ignores_stale_contacts_and_preserves_non_stair_worlds():
    c = NS(geom=torch.tensor([[3, 5], [6, 4], [3, 6], [3, 5]]),
           frame=torch.zeros(4, 3, 3), worldid=torch.tensor([0, 0, 1, 0]))
    c.frame[:, 0, 2] = torch.tensor([0., 1., 0., -1.])
    env = NS(device="cpu", num_envs=2, sim=NS(data=NS(contact=c, nacon=torch.tensor([3]))))
    course = NS(near_id=5, step_id=6, far_id=7, stairs=torch.tensor([True, False]))
    raw = torch.tensor([[True, True], [True, False]])
    filtered, latched = stair_support(env, [3, 4], course, raw, torch.ones_like(raw))
    assert filtered.tolist() == [[False, True], [True, False]]
    assert latched.tolist() == [[False, False], [True, True]]
