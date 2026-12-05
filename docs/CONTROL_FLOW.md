# Один timestep — v19

```text
1. CommandSource.current_command()
        -> UserCommand

2. RobotPlant.read_state()
        -> RobotState

3. BalanceDriveController
        pitch ref = 0
        pitch + gyro -> wheel common torque

        zero user speed:
            position error -> desired speed

4. LegBalanceController
        pitch + gyro -> small attitude axle correction
        speed error  -> translation axle correction

5. TwoLinkLegKinematics
        target axle X
        + neutral axle Z
        -> exact HIP/KNEE targets

6. LegPositionController
        HIP/KNEE target + joint state
        -> joint motor torque

7. CompositeRobotController
        -> ActuatorCommand (6 torques)

8. RobotPlant.apply_actuators()
        -> data.ctrl only

9. RobotPlant.step()
        -> mujoco.mj_step()

10. TelemetrySink.publish()

11. Viewer.sync()
```

Если робот должен остановиться, в v19 **нет отдельного stop-mode PID**.
Команда просто становится:

```text
requested speed = 0
```

Тогда обычная формула

```text
speed error = desired - measured
```

сама меняет знак и заставляет HIP/Knee создать тормозящее смещение оси.
