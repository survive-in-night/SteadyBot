# С чего начать — v21

Если MuJoCo/NumPy/архитектура проекта пока незнакомы, читать лучше так:

```text
1. docs/LIBRARIES_FOR_BEGINNERS.md
2. docs/ARCHITECTURE.md
3. docs/V20_LOG_DIAGNOSIS_V21.md
4. docs/STATE_FEEDBACK_V21.md
5. docs/TUNING_V21.md
6. src/steadybot/domain/model.py
7. src/steadybot/control/config.py
8. src/steadybot/control/longitudinal_reference.py
9. src/steadybot/control/balance_drive.py
10. src/steadybot/control/leg_balance.py
11. src/steadybot/control/robot_controller.py
12. src/steadybot/infrastructure/mujoco/plant.py
13. src/steadybot/application/tuning/service.py
```

Главное правило слоёв:

```text
control/application -> generic interfaces
infrastructure      -> MuJoCo / keyboard / JSON / telemetry
entrypoints          -> соединяют concrete implementations
```

Главное физическое правило interactive simulation:

```text
controller outputs torque only
        -> data.ctrl
        -> mujoco.mj_step()
        -> qpos/qvel evolve from physics
```
