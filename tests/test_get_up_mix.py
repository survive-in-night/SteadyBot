from types import SimpleNamespace
import torch
from steadybot.training.mjlab_pipeline.get_up import score


def init_recovery(j):
    for name in ("rise_start", "rise_lift", "rise_last_support", "rise_attempts",
                 "rise_phase", "rise_grace", "rise_upright", "rise_paid", "rise_clear"):
        setattr(j, name, torch.zeros_like(j.rising, dtype=torch.float))


def test_get_up_requires_continuous_stance_and_leaves_other_rewards_alone():
    z = torch.zeros(3)
    j = SimpleNamespace(actual=z+.2, rising=torch.tensor([True, True, False]),
                        xy_speed=z, yaw_rate=z, vz=z, rise_hold=z.clone(), rise_best=z.clone(),
                        get_up={"hold_s":1.}, fall=z.bool(),
                        terms={k:z+3 for k in ("level","reach","effort","failure")})
    init_recovery(j)
    gravity = torch.tensor([[0.,0.,-1.]]).expand(3,3)
    for i in range(50):
        success = score(j, torch.tensor([False,i==25,False]), gravity, ~z.bool(), .02)
        assert success.tolist() == [i==49, False, False]
    assert all(value[2]==3 for value in j.terms.values())


def test_get_up_only_expands_delayed_hip_targets():
    from steadybot.training.mjlab_pipeline.get_up import encode_hips

    normal = torch.tensor([[-20., 30.]]).deg2rad()
    commands = torch.ones(3, 8)
    commands[:, 0] = -1.
    commands[1, 0], commands[1, 4] = .5, -.5
    original = commands.clone()
    encode_hips(commands, torch.tensor([True, True, False]), normal, 90)
    hips = commands[:, 0::4]
    angles = hips * torch.where(hips < 0, -normal[0, 0], normal[0, 1])
    torch.testing.assert_close(angles.rad2deg(), torch.tensor([[-90., 90.], [45., -45.], [-20., 30.]]))
    assert torch.equal(commands.view(3, 2, 4)[:, :, 1:], original.view(3, 2, 4)[:, :, 1:])


def test_reserved_jump_worlds_keep_commands_across_resets_and_slots():
    from steadybot.training.mjlab_pipeline.jump_mix import jump_groups, sample_task

    weights = [5, 10, 5, 5, 35, 15, 5, 10, 10]
    ids = torch.arange(16384)
    groups = jump_groups(ids, len(ids), weights, .2)
    assert (groups == 4).sum() == 4588
    assert (groups == 5).sum() == 1966
    for ordinary in (False, True):
        for subset in (ids, ids[::7]):
            g = groups[subset]
            task, xyz = sample_task(torch.rand(len(g), 4), weights, 3, ordinary,
                                    groups=g, get_up_fraction=.2)
            assert torch.equal(task[g >= 0], g[g >= 0])
            assert (xyz[g >= 0, 2] > .5).all()
            assert (xyz[g == 4, :2] == 0).all()
            assert (xyz[g == 5, :2].norm(dim=1) > 0).all()
            if ordinary:
                assert (xyz[g < 0, 2] <= .5).all()


def test_get_up_reservation_survives_partial_resets_and_command_changes():
    from steadybot.training.mjlab_pipeline.jump_mix import GET_UP_GROUP, jump_groups, sample_task

    weights = [5, 10, 5, 5, 35, 15, 5, 10, 10]
    ids = torch.arange(16384)
    groups = jump_groups(ids, len(ids), weights, .2, reserve_get_up=True)
    assert [(groups == k).sum().item() for k in (4, 5, GET_UP_GROUP, -1)] == [4588, 1966, 1638, 8192]
    for subset in (ids, ids[::5]):
        g = groups[subset]
        for ordinary in (False, True):
            task, xyz = sample_task(torch.rand(len(g), 4), weights, 3, ordinary, groups=g)
            assert (task[g == GET_UP_GROUP] == 0).all()
            assert (xyz[g == GET_UP_GROUP] == torch.tensor([0., 0., .2])).all()
            assert torch.equal((task == 4) | (task == 5), g >= 0)


def test_recovery_teacher_and_limiter():
    from steadybot.training.mjlab_pipeline.get_up import guide_rise, limit_sweep
    from steadybot.training.mjlab_pipeline.jump_imitation import losses
    j = SimpleNamespace(rising=torch.tensor([True, True, True, False]), manual=False,
                        age=torch.ones(4), support=torch.zeros(4,2,dtype=torch.bool), rise_up=torch.zeros(4), rise_side=torch.tensor([1.,-1.,1.,1.]),
                        get_up=dict(hip_limit_deg=135, slew_deg_s=200))
    g = SimpleNamespace(slots=[0,1,4,5], off=False, strength=torch.zeros(4), rise_factor=.8)
    a = torch.zeros(4,8)
    guide_rise(j, g, a, torch.tensor([False,False,True,False]))
    assert a[0,0] > 0 and a[1,0] < 0 and not a[2:].any()
    a[3] = 1
    limit_sweep(j, a, torch.zeros_like(a), .02)
    assert a[:3,0].abs().max() <= 4/135 and (a[3] == 1).all()
    ref, gain = g.rise_demo
    target = torch.zeros(4,23)
    target[:,14:18], target[:,22] = ref, gain
    x = torch.zeros_like(a,requires_grad=True)
    losses(x,target,torch.ones(2,4),.14,True,{}).sum().backward()
    assert x.grad[0,0] < 0 < x.grad[1,0] and not x.grad[2:].any()
    g.off = True
    guide_rise(j, g, a, torch.zeros(4,dtype=torch.bool))
    assert not g.strength.any()


def test_get_up_gate_and_new_mix():
    from steadybot.training.mjlab_pipeline.jump_probe import advance
    from steadybot.training.mjlab_pipeline.jump_mix import jump_groups, GET_UP_GROUP
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    from pathlib import Path
    cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    up = cfg["universal"]["get_up"]
    groups = jump_groups(torch.arange(16384),16384,cfg["mix"]["percent"],up["jump_fraction"],True,up["world_fraction"])
    assert [(groups==k).sum().item() for k in (4,5,GET_UP_GROUP,-1)] == [5734,2458,1392,6800]
    no = dict(trials=128,lift=0,landed=0)
    good = dict(trials=128,stood=77)
    report = dict(stationary=no,moving=no,supine=good,prone=good)
    gate = advance({},100,report)
    assert advance(gate,200,dict(report,prone=dict(good,stood=76)))["rise_level"] == 4
    for i in range(200,801,100):
        gate = advance(gate,i,report)
    assert gate["level"] == 4 and gate["rise_level"] == 0


def test_recovery_clearance_and_folded_knee_spawn():
    import mujoco as mj
    import numpy as np
    from steadybot.training.mjlab_pipeline.jump import centered_spec
    from steadybot.training.mjlab_pipeline.grounded_spawn import WheelKinematics

    parent = mj.MjSpec()
    parent.attach(centered_spec(.14,.2,True,"planar_v4",100,4.8,2.5),
                  prefix="robot/",frame=parent.worldbody.add_frame())
    model = parent.compile()
    data = mj.MjData(model)
    fk = WheelKinematics(model,"cpu")
    q = torch.tensor(np.tile(model.qpos0,(2,1)),dtype=torch.float32)
    q[:,3:7] = torch.tensor([[1.,0.,-1.,0.],[1.,0.,1.,0.]]) / np.sqrt(2)
    bottom = fk.recovery_floor(q,torch.arange(2),q[:,3:7],.017)
    assert abs(bottom[0].item() + .14*np.sin(np.deg2rad(50)) + .017) < 1e-5
    assert bottom[1] > -.11
    for side in ("left","right"):
        def geom(name):
            return model.geom("robot/"+side+"_"+name).id
        upper, lower, wheel = map(geom,("upper_link_geom","lower_link_geom","wheel_geom"))
        shell = model.geom("robot/base_collision").id
        for hip in range(-135,136,15):
            for knee in (-62,0,100):
                for roll in (-10,0,10):
                    for name, angle in zip(("hip","knee","hip_roll"),(hip,knee,roll)):
                        data.joint(f"robot/{side}_{name}_joint").qpos[0] = np.deg2rad(angle)
                    mj.mj_fwdPosition(model,data)
                    for a,b in ((shell,upper),(shell,lower),(shell,wheel),(upper,wheel)):
                        assert mj.mj_geomDistance(model,data,a,b,.4,None) > 0


def test_recovery_switches_only_selected_worlds_to_analytic_floor():
    import mujoco as mj
    from steadybot.training.mjlab_pipeline.get_up import select_floor
    from steadybot.training.mjlab_pipeline.terrain import terrain_spec

    parent = mj.MjSpec()
    parent.attach(terrain_spec(42, universal=True, flat=True, recovery=True),
                  prefix="task_objects/", frame=parent.worldbody.add_frame())
    model = parent.compile()
    terrain = model.geom("task_objects/dsl_jump_floor").id
    plane = model.geom("task_objects/dsl_recovery_floor").id
    assert model.geom_type[plane] == mj.mjtGeom.mjGEOM_PLANE
    assert model.geom_type[terrain] == mj.mjtGeom.mjGEOM_HFIELD
    assert model.geom_priority[plane] == model.geom_priority[terrain]
    assert (model.geom_solref[plane] == model.geom_solref[terrain]).all()
    assert (model.geom_solimp[plane] == model.geom_solimp[terrain]).all()
    fields = SimpleNamespace(geom_pos=torch.tensor(model.geom_pos).float().repeat(3,1,1),
                             geom_friction=torch.tensor(model.geom_friction).float().repeat(3,1,1))
    env = SimpleNamespace(sim=SimpleNamespace(mj_model=model,model=fields))
    fields.geom_friction[1,terrain,0] = .65
    select_floor(env,torch.arange(3),torch.tensor([False,True,True]))
    assert fields.geom_pos[:,plane,2].tolist() == [-32.,0.,0.]
    assert fields.geom_pos[:,terrain,2].tolist() == [0.,-32.,-32.]
    torch.testing.assert_close(fields.geom_friction[1,plane],fields.geom_friction[1,terrain])
    select_floor(env,torch.tensor([2]),torch.tensor([False]))
    assert fields.geom_pos[:,plane,2].tolist() == [-32.,0.,-32.]
    assert fields.geom_pos[:,terrain,2].tolist() == [0.,-32.,0.]


def test_get_up_direction_is_per_hip_and_fades_without_affecting_other_actions():
    from steadybot.training.mjlab_pipeline.jump_imitation import losses

    target = torch.zeros(6,23)
    target[:,4] = .05
    target[:,14] = target[:,16] = torch.tensor([.8,-.4,.8,.8,0.,.8])
    target[:,22] = torch.tensor([.8,.8,.4,0.,.8,.8])
    actions = torch.zeros(6,8)
    actions[:,0] = torch.tensor([-.6,.6,-.6,-.6,-.6,.02])
    actions[:,4] = torch.tensor([.6,-.6,.6,-.6,-.6,.6])
    x = actions.atanh().requires_grad_()

    def loss(weight):
        return losses(x,target,torch.ones(2,4),.14,True,{},hip_direction_loss=weight)

    delta = loss(2.) - loss(0.)
    assert delta[3] > 0 and torch.count_nonzero(delta) == 1
    delta.sum().backward()
    assert x.grad[0,0] < 0 < x.grad[1,0]
    assert x.grad[5,0] < 0
    torch.testing.assert_close(x.grad[2,0],x.grad[0,0]/2)
    assert not x.grad[3:5].any() and not x.grad[:,1:].any()
    target[:,22].zero_()
    torch.testing.assert_close(loss(2.),loss(0.))


def test_recovery_phases_and_solo_isolation():
    from steadybot.training.mjlab_pipeline.get_up import guide_rise
    from steadybot.training.mjlab_pipeline.jump_imitation import losses
    age = torch.tensor([.2,.55,1.1,2.,.55,.55])
    z = torch.zeros_like(age)
    robot = SimpleNamespace(projected_gravity_b=torch.zeros(6,3), root_link_ang_vel_b=torch.zeros(6,3),
                            root_link_lin_vel_b=torch.zeros(6,3))
    robot.projected_gravity_b[3,0] = -.1
    j = SimpleNamespace(age=age, rise_robot=robot, rising=torch.arange(6)<5, manual=False,
                        rise_side=z-1, rise_up=torch.tensor([0.,0.,.2,1.,0.,0.]),
                        rise_table=torch.tensor([[.9,1.],[1.,1.2],[1.,1.5],[.95,1.2]]),
                        support=torch.ones(6,2,dtype=torch.bool),get_up=dict(hip_limit_deg=135))
    g = SimpleNamespace(off=False,strength=z.clone(),rise_factor=.8)
    init_recovery(j)
    j.rise_clear.fill_(1)
    j.actual = z+.2
    action = torch.full((6,8),.1)
    guide_rise(j,g,action,torch.arange(6)==4)
    assert (action[4:]==.1).all()
    assert g.rise_extra[:4,0].tolist()==[0,1,2,3]
    torch.testing.assert_close(g.strength,torch.tensor([.72,.8,.8,.76,0.,0.]))
    assert g.rise_extra[1,1]>0 and g.rise_extra[3,1]<0
    target = torch.zeros(6,26)
    target[:,14:18],target[:,22] = g.rise_demo
    target[:,23:] = g.rise_extra
    def objective(x,t):
        return losses(x,t,torch.ones(2,4),.14,True,{},2.)[3]
    x = torch.zeros_like(action,requires_grad=True)
    total = objective(x,target)
    total.backward()
    assert not x.grad[4:].any() and x.grad[1,2]<0 and x.grad[3,6]>0
    for i in range(4):
        ids = [0,1,2,3]+[i]*10
        torch.testing.assert_close(objective(x[ids],target[ids]),total)
    g.off=True
    before=action.clone()
    guide_rise(j,g,action,torch.zeros(6,dtype=torch.bool))
    torch.testing.assert_close(action,before)
    assert not g.strength.any()


def test_repeated_partial_rises_cannot_profit_on_timeout():
    z = torch.zeros(1)
    j = SimpleNamespace(actual=z+.2, rising=~z.bool(), xy_speed=z, yaw_rate=z, vz=z,
                        rise_hold=z.clone(), rise_best=z.clone(), rise_best_hold=z.clone(),
                        get_up={"hold_s":1.}, fall=z.bool(), age=z+.1, rise_up=z.clone(),
                        terms={k:z.clone() for k in ("level","reach","failure")})
    init_recovery(j)
    total = 0.
    for i in range(500):
        j.fall.fill_(i == 499)
        grounded = torch.tensor([i % 50 == 49])
        assert not score(j, grounded, torch.tensor([[0.,0.,-1.]]), ~z.bool(), .02, z[:,None])
        total += sum(j.terms.values()).item() * .02
    assert total < 0 and j.rise_paid.item() == 1
    assert .97 < j.rise_best_hold.item() < 1.


def test_single_knee_pad_support_and_material():
    import mujoco as mj
    import numpy as np
    from steadybot.training.mjlab_pipeline.hardware import BASE, LEGS, WHEELS
    from steadybot.training.mjlab_pipeline.jump import centered_spec

    spec = centered_spec(.14, .2, True, "planar_v4", 100)
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .1], priority=2, friction=[1., .004, .0001])
    model = spec.compile()
    data = mj.MjData(model)
    data.qpos[3:7] = np.array([1., 0., -1., 0.]) / np.sqrt(2)
    mj.mj_forward(model, data)
    data.qpos[2] += .0169 - data.geom("left_knee_pad").xpos[2]
    mj.mj_forward(model, data)
    contacts = [c for c in data.contact if model.geom("floor").id in c.geom]
    assert len(contacts) == 2
    for side in ("left", "right"):
        pad = model.geom(side + "_knee_pad")
        contact, = [c for c in contacts if pad.id in c.geom]
        assert np.isclose(contact.friction[0], .4)
        assert np.allclose(data.geom(pad.name).xpos, data.joint(side + "_knee_joint").xanchor)
    # Knee pads add contact geometry without changing the configured masses.
    expected = BASE["mass_kg"] + 2 * (LEGS["upper_mass_kg"] + LEGS["lower_mass_kg"] + WHEELS["mass_kg"])
    assert np.isclose(model.body_mass.sum(), expected, atol=1e-5)


def test_retry_reclassifies_pose_and_never_balances_on_timeout_alone():
    from steadybot.training.mjlab_pipeline.get_up import guide_rise, limit_sweep
    z = torch.zeros(3)
    robot = SimpleNamespace(projected_gravity_b=torch.tensor([[-1.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
                            root_link_ang_vel_b=torch.zeros(3,3), root_link_lin_vel_b=torch.zeros(3,3))
    j = SimpleNamespace(age=z+4, rise_robot=robot, rising=~z.bool(), manual=False,
                        rise_side=torch.tensor([-1.,1.,1.]), rise_up=z.clone(),
                        rise_table=torch.ones(4,2), support=torch.zeros(3,2,dtype=torch.bool),
                        get_up=dict(hip_limit_deg=135, slew_deg_s=200))
    init_recovery(j)
    j.guide = SimpleNamespace(off=False,strength=z.clone(),rise_factor=.8)
    action = torch.zeros(3,8)
    guide_rise(j,j.guide,action,z.bool())
    assert j.rise_side.tolist() == [1.,-1.,-1.]
    assert (j.rise_attempts == 1).all() and not j.rise_phase.any()
    j.age += .55
    guide_rise(j,j.guide,action,z.bool())
    limit_sweep(j,action,torch.zeros_like(action),.02)
    assert j.guide.rise_demo[0][:,0].abs().max() <= 4/135
    assert not action[:,2::4].any()
    j.rise_up.fill_(1)
    j.rise_clear.fill_(1)
    j.support[0] = True
    guide_rise(j,j.guide,action,z.bool())
    assert j.rise_phase.tolist() == [3.,0.,0.]
    j.support.zero_()
    j.rise_up.zero_()
    guide_rise(j,j.guide,action,z.bool())
    assert j.rise_attempts.tolist() == [2.,1.,1.]
    assert not j.rise_phase.any()


def test_rise_hold_grace_pauses_without_counting_or_repaying():
    z = torch.zeros(1)
    j = SimpleNamespace(actual=z+.2, rising=~z.bool(), xy_speed=z.clone(), yaw_rate=z,
                        vz=z, rise_hold=z.clone(), rise_best=z.clone(), rise_best_hold=z.clone(),
                        get_up={"hold_s":1.}, fall=z.bool(), age=z+.1, rise_up=z.clone(),
                        terms={k:z.clone() for k in ("level","reach","failure")})
    init_recovery(j)

    def tick(speed):
        j.xy_speed.fill_(speed)
        return score(j, z.bool(), torch.tensor([[0.,0.,-1.]]), ~z.bool(), .02, z[:,None])
    for _ in range(25):
        tick(0.)
    assert j.rise_paid.item() == 1
    for _ in range(5):
        tick(.12)
    torch.testing.assert_close(j.rise_hold, z+.5)
    tick(.12)
    assert not j.rise_hold.any()
    for _ in range(49):
        assert not tick(0.)
        assert j.terms["level"].item() < 1
    assert tick(0.)
    assert j.terms["reach"].item() * .02 == 10
