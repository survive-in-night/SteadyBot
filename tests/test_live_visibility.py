"""Mirrored robot links need independent visibility in the Viser tree."""


def test_identical_links_have_separate_handles():
    import mujoco
    import viser
    from steadybot.training.mjlab_pipeline.live_viewer import _body_scene

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="robot/left_upper_leg" pos="0 .1 0">
            <joint/><geom type="sphere" size=".02"/>
          </body>
          <body name="robot/right_upper_leg" pos="0 -.1 0">
            <joint/><geom type="sphere" size=".02"/>
          </body>
        </worldbody></mujoco>
    """)
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        scene = _body_scene(server, model, 2)
        handles = {group.handle.name: group.handle for group in scene._mesh_groups}
        left = handles["/bodies/robot/left_upper_leg/group0"]
        right = handles["/bodies/robot/right_upper_leg/group0"]
        left.visible = False
        assert right.visible
        assert len(right.batched_positions) == 2
    finally:
        server.stop()
