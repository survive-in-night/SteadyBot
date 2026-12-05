# One interactive physics timestep

```text
MuJoCo state and sensors
        │
        │ read only
        ▼
    RobotState
        │
        ▼
 Python controllers
        │
        │ six torques
        ▼
 ActuatorCommand
        │
        ▼
    data.ctrl
        │
        ▼
mujoco.mj_step()
        │
        ├── gravity
        ├── contacts
        ├── inertia
        ├── joint constraints
        └── actuator forces
        │
        ▼
 new qpos / qvel
```

There is no controller output such as:

```text
body_pitch
body_quaternion
body_position
```

during interactive simulation.
