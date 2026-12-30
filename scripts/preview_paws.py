"""Render the spring feet with and without support, using the training geometry.

Run with PYTHONPATH=src in the training environment. The vertical test fixture
locks the driven joints, leaving the six passive hinges and gravity active.
"""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from steadybot.training.mjlab_pipeline.paw_model import make_spec


def fixture():
    spec = make_spec(feet=True, floor=True)
    for node in list(spec.sensors) + list(spec.actuators):
        spec.delete(node)
    for joint in list(spec.joints):
        if "_toe_" not in joint.name:
            spec.delete(joint)
    spec.body("base").add_joint(name="lift", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    spec.worldbody.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[1.6, -.75, 1.6], dir=[-1.6, .75, -1.6],
        diffuse=[.55, .55, .5], specular=[.1, .1, .1], castshadow=True,
    )
    spec.visual.headlight.diffuse = [.46, .48, .54]
    spec.visual.headlight.ambient = [.25, .28, .32]
    spec.visual.quality.offsamples = 4
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.shadowclip = 1.15
    spec.visual.global_.offwidth = 1040
    spec.visual.global_.offheight = 900
    spec.visual.global_.fovy = 28
    model = spec.compile()
    # Hide the opposite leg only in the two cutaway views.
    for i, body_id in enumerate(model.geom_bodyid):
        if model.body(body_id).name.startswith("left_"):
            model.geom_group[i] = 4
    return model


def simulate(model):
    data = mj.MjData(model)
    data.qpos[0] = .155
    data.qfrc_applied[0] = -model.opt.gravity[2] * model.body_mass.sum()
    mj.mj_step(model, data, nstep=300)
    mj.mj_forward(model, data)
    assert data.ncon == 0
    yield data
    data.qfrc_applied[0] = 0
    mj.mj_step(model, data, nstep=700)
    mj.mj_forward(model, data)
    assert grounded_pads(model, data) == 6
    assert np.abs(data.qvel).max() < .001
    yield data


def grounded_pads(model, data):
    # One flat pad can contribute up to four MuJoCo contact points.
    floor = model.geom("floor").id
    return len({g for pair in data.contact.geom if floor in pair for g in pair
                if "_toe_" in model.geom(g).name and model.geom(g).name.endswith("_pad")})


def render(model, data, detail):
    camera = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[4] = not detail
    opt.sitegroup[:] = False
    if detail:
        size = (660, 358)
        camera.azimuth, camera.elevation, camera.distance = 157, -26, .30
        camera.lookat[:] = data.geom("right_paw_hub").xpos + [.014, -.004, -.011]
    else:
        size = (980, 814)
        camera.azimuth, camera.elevation, camera.distance = 134, -21, 1.02
        camera.lookat[:] = [0, 0, .16]
    with mj.Renderer(model, width=size[0], height=size[1]) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=opt)
        return Image.fromarray(renderer.render())


def font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def main():
    model = fixture()
    board = Image.new("RGB", (1720, 986), "#101922")
    text = ImageDraw.Draw(board).text
    text((30, 21), "SteadyBot   /   Spring paws", font=font(48, True), fill="#f3f6f9")
    text((34, 89), "Body IMU    ·    Six leg motors    ·    Three independent springs per paw",
         font=font(24), fill="#a2c2d6")
    for step, data in enumerate(simulate(model)):
        angle = np.rad2deg(data.joint("right_toe_front_joint").qpos[0])
        label = "Loaded" if step else "Suspended"
        y = 64 + 456 * step
        text((1028, y), label, font=font(35, True), fill="#fbfcfd")
        text((1684, y+16), f"{angle:.1f}°   /   {grounded_pads(model, data)} of 6 pads down",
             font=font(25), fill="#72dfca", anchor="rt")
        board.paste(render(model, data, detail=True), (1028, y+76))
        if step:
            board.paste(render(model, data, detail=False), (26, 140))
    output = Path(__file__).resolve().parents[1] / "docs/images/spring-paws.png"
    board.save(output)
    print(output)


if __name__ == "__main__":
    main()
