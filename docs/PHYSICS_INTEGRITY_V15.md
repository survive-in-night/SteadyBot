# Physics integrity — v15

## Interactive simulation cannot rotate the body directly

The viewer uses:

```python
MujocoInteractiveRobotPlant
```

That class does **not** expose a method for changing chassis pose.

The controller can output only six motor torques:

```text
left hip torque
left knee torque
left wheel torque
right hip torque
right knee torque
right wheel torque
```

They are written only into:

```python
data.ctrl
```

After that, pose and velocity evolve through:

```python
mujoco.mj_step(model, data)
```

## Runtime audit

After each legal physics step or explicit Reset, the interactive plant stores
copies of:

```text
qpos
qvel
simulation time
```

Before reading sensors, writing actuators, or taking the next physics step it
verifies that nobody changed these values directly.

If Python code edits qpos/qvel between physics steps, the program raises:

```text
PhysicsIntegrityError
```

`apply_actuators()` also snapshots qpos/qvel immediately before writing motor
torques and verifies that they remain unchanged afterward.

## Why does direct qpos modification still exist in the project?

Only this class has it:

```python
MujocoPerturbableRobotPlant
```

It is used by headless bootstrap/auto-tuning to create an **initial condition**:

```text
set test start to +3 degrees
stop touching qpos
run normal MuJoCo physics
measure recovery
```

`set_base_pitch()` is forbidden after the first `mj_step()`.

The interactive viewer never receives the perturbable plant.
