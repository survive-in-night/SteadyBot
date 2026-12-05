# Front camera and dual lidar

## Frames and rates

- Chassis `+X` is forward, `+Y` is left, `+Z` is up.
- `front_camera` looks along chassis `+X`; image up is chassis `+Z`.
- Left lidar covers `0…+90°`, right lidar covers `−90…0°`.
- Each fan has 61 rays, 0.05…6.0 m range, and is sampled at 15 Hz.
- The independent camera window renders 640×480 at 30 FPS.

`LidarScan.angles_rad` and `ranges_m` are ordinary portable sensor arrays. A
range of `max_range_m` with `hit_mask=False` represents no return. The balance
controller does not consume the scan. A future navigation process can replace
`MujocoDualLidar` with a hardware adapter without changing the data contract.

## Physics boundary

`mj_ray` performs read-only intersection tests against scene geometry. It does
not create contacts, forces, or constraints and never writes `qpos`, `qvel`, or
`data.ctrl`. Ray lines are appended only to `MjvScene` and can be toggled with
`L`; hiding them does not stop scanning.

## Interactive controls

```text
steadybot-sim                    open main viewer + camera window
steadybot-sim --no-camera-window
steadybot-sim --show-lidar-rays  start with diagnostic rays visible
L                           toggle rays in both rendered views
```

Closing the camera window leaves the main simulation running. Closing the main
viewer shuts down the camera window and telemetry cleanly.
