# SteadyBot

Neural policy-bank control, MJLab/MuJoCo-Warp/rsl_rl PPO training and Raspberry Pi ONNX deployment
are documented in [`docs/NEURAL_CONTROL.md`](docs/NEURAL_CONTROL.md). The
existing PID/LQI controller remains available as an independent motion handler.

V29 — модельный LQI для ground balance/velocity/STOP, мягкое task-space
управление HIP/Knee и защёлкиваемый безопасный режим FALLEN.

Главная идея: **pitch, pitch-rate, скорость и ошибка удержания точки влияют на
один общий момент колёс как связанные состояния**, а HIP/Knee помогают
геометрией опоры. Скорость больше не превращается в target pitch.

## Установка

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Запуск

Для первой проверки новой архитектуры:

```bash
steadybot-sim --config config/soft_pid.json
```

Полный подбор:

```bash
steadybot-tune --full
```

Детерминированные STOP, ±10° slope и fall scenarios:

```bash
steadybot-validate --suite all
```

Архитектура, единицы и физическое обоснование описаны в
[`docs/CONTROLLER_V29.md`](docs/CONTROLLER_V29.md).

После успешного final validation:

```bash
steadybot-sim
```

## Управление

```text
↑ / ↓       изменить requested forward speed
← / →       изменить requested yaw rate
Space       speed = 0; зафиксировать расчётную точку остановки и держать её
U / J       ручной HIP offset + / -
I / K       ручной KNEE offset + / -
C           убрать ручные offsets ног
R           reset
L           показать / скрыть лучи двух лидаров
```

## Камера и лидары

При обычном запуске рядом с главным MuJoCo viewer открывается отдельное окно
`SteadyBot — front camera` размером 640×480. Оно показывает физически закреплённую
камеру с частотой 30 FPS. Для headless/remote запуска окно можно отключить:

```bash
steadybot-sim --no-camera-window
```

На нижних передних углах корпуса установлены два плоских лидара. Каждый даёт
61 измерение в секторе 90° на дистанции 0.05…6 м с частотой 15 Гц; вместе они
закрывают переднюю полусферу 180°. Сканирование работает постоянно, а линии
являются только диагностической визуализацией. Их можно включить клавишей `L`
или сразу при старте:

```bash
steadybot-sim --show-lidar-rays
```

Portable данные находятся в `domain.perception.LidarScan`, MuJoCo ray casting —
в infrastructure adapter и не передаётся скрытым входом в balance controller.
Корпус имеет внешнюю оболочку 220×180×180 мм; масса и инерция оставлены
явными прежними значениями до появления новых CAD/измерений.

## Что было сломано в v20

Три разные проблемы нельзя было исправить одной настройкой коэффициентов:

1. Продольный wheel torque был маленьким feed-forward, которому доставался
   только остаток после pitch controller.
2. Position reference ограничивался leash вокруг текущего робота, поэтому при
   runaway цель могла ехать вместе с роботом.
3. Продольная position coordinate вычислялась проекцией world position на
   **текущий heading**. При повороте сама координата меняла смысл.

Подробный разбор:

```text
docs/V20_LOG_DIAGNOSIS_V21.md
```

## Управление v23

### 1. Высокоприоритетный common wheel state feedback

```text
body pitch reference = 0

common wheel torque =
      pitch feedback
    + pitch-rate feedback
    + velocity-error feedback
    + fixed-hold-position feedback
```

После суммирования выполняется **одна** saturation по пределу wheel actuator.
Продольному feedback больше не выделяется крошечный "остаток момента".

Это намеренно прозрачная state-feedback схема. В проекте она не называется
полноценным LQR: коэффициенты пока подбираются staged headless tuning.

### 2. Продольная координата

World X/Y больше не превращаются в `position = dot(world_xy, heading_axis)`.

Вместо этого:

```text
s[k+1] = s[k] + v_forward * dt
```

То есть `s` — signed travelled distance вдоль движения робота. Поворот на месте
не меняет эту координату.

### 3. Остановка

При переходе от ненулевой команды к нулю вычисляется достижимая точка:

```text
d_stop = v * |v| / (2 * a_stop)
s_hold = s + d_stop
```

После этого `s_hold` **фиксируется**. Если робот проедет дальше, target не
последует за ним.

Ограничивается только ошибка, подаваемая в feedback, чтобы момент не стал
бесконечным.

### 4. HIP / Knee

HIP/Knee получают две составляющие:

```text
pitch error/rate -> небольшой axle correction

reference acceleration
+ velocity error
+ hold position error
        -> ZMP-style axle correction
```

После этого точная two-link IK сохраняет neutral axle height и выдаёт HIP/Knee
targets. Joint PD превращает их в реальные torque commands.

### 5. Task priority

Продольный feedback уменьшается, если абсолютный pitch или pitch-rate становятся
опасными. Pitch stabilization остаётся активной.

Yaw получает только симметричный запас после common wheel torque, чтобы поворот
не отнял момент у продольной/балансной задачи.

## Новый auto-tuner

`steadybot-tune --full` настраивает физические задачи по этапам:

```text
1. wheel pitch PD + sign
2. HIP/Knee pitch assist P/D + sign
3. wheel pitch re-bootstrap
4. wheel velocity feedback Kv + sign
5. fixed hold-position feedback Kx + stop prediction
6. ZMP leg feed-forward
7. accel/decel reference envelope
8. coupled refinement: Kpitch, KpitchRate, Kv, Kx
9. yaw + HIP/Knee joint tracking
10. strict stop validation
```

Final validation отдельно требует малую остаточную скорость и ошибку удержания,
а не только "robot did not fall".

## Что смотреть в CSV

Особенно полезны:

```text
odometry_s_m
hold_position_s_m
hold_active
predicted_stop_distance_m
velocity_reference_m_s
velocity_error_m_s
velocity_feedback_torque_nm
hold_position_error_m
position_feedback_torque_nm
attitude_wheel_torque_nm
common_wheel_torque_nm
translation_priority
pitch_rad
pitch_rate_rad_s
leg_accel_command_m_s2
zmp_feedforward_axle_shift_m
leg_total_axle_shift_m
```

При нормальной остановке:

```text
velocity_reference -> 0
velocity_feedback_torque меняет знак на тормозной
hold_position_s остаётся постоянным
odometry_s сходится к hold_position_s
velocity -> 0
pitch reference всё время 0
```

## Архитектура

```text
src/steadybot/
├── domain/          dataclass + Protocol interfaces
├── control/         algorithms; no MuJoCo imports
├── application/     simulation/tuning use-cases; no MuJoCo imports
├── infrastructure/  MuJoCo, JSON, keyboard, telemetry
└── entrypoints/     composition roots
```

Interactive MuJoCo physics protection из v15 сохранена:

```text
controller -> six motor torques -> data.ctrl -> mujoco.mj_step()
```

`MujocoInteractiveRobotPlant` не имеет API для изменения base pose, а qpos/qvel
проверяются на прямые записи между physics steps.

## Чтение кода

Начните с:

```text
docs/START_HERE.md
docs/STATE_FEEDBACK_V21.md
docs/TUNING_V21.md
src/steadybot/control/balance_drive.py
src/steadybot/control/longitudinal_reference.py
src/steadybot/control/leg_balance.py
```


## v23 — reversed knee + staged commissioning + coordinated stop

See `docs/V22_DIAGNOSIS_AND_CONTROL.md` and `docs/MODEL_FIXES_V22.md`.


### v23 knee participation correction

The longitudinal support task now constrains axle X only. HIP/Knee redundancy
is distributed with explicit joint-motion weights, so Knee is a real motion
channel instead of a tiny by-product of constant-height IK. The support tuner
also searches the HIP motion cost (and therefore the HIP/Knee participation
ratio).


## v23 — physical acceleration + leg load feed-forward

Key changes:

```text
velocity trajectory -> desired acceleration
                       |
                       +-> F=m*a -> wheel torque
                       +-> -h*a/g -> HIP/Knee support

HIP/Knee torque = PD + J^T/load/gravity feed-forward
```

A physical 8-degree jump ramp is present near x=3.0 m.
See `docs/WHY_V22_DID_NOT_STOP.md` and `docs/REAL_ROBOT_CONTROL_V23.md`.


## v24 — support-first control and fast commissioning

v24 fixes the exact failure seen in the uploaded v23 tuned profile:

```text
support_shift_scale = 0
```

is no longer a valid automatically tuned result.

Longitudinal acceleration is now gated by measured HIP/Knee support tracking.
The tuner also requires actual speed tracking before a stop test can pass.

Default tuning is a short four-stage commissioning procedure, not the v23
Cartesian-product search.

Read:

```text
docs/V23_LOG_DIAGNOSIS_V24.md
docs/SUPPORT_FIRST_CONTROL_V24.md
```


## v25 — brake first, capture the real stop point, then hold

The v24 commissioning output showed that the robot already reached about
`0.043 m/s` final speed but still had a large stale hold-position error.

v25 therefore separates longitudinal control into:

```text
DRIVE -> BRAKE -> HOLD
```

The position controller is completely disabled during BRAKE.  Once the robot
has physically settled near zero velocity, the current encoder odometry is
captured as the fixed HOLD point.

The tuner is also dependency-correct and now has five small stages:
attitude, joints, velocity, braking, hold.

See:

```text
docs/V24_TUNER_DIAGNOSIS_V25.md
docs/BRAKE_CAPTURE_HOLD_V25.md
```


## v26 — soft torque-limited legs + clear jump approach

HIP/Knee now use a real-robot-oriented torque hierarchy:

```text
soft PD + load FF
 -> requested torque
 -> normal torque limit
 -> torque slew limit
 -> hard max possible torque
```

The normal torque envelope is intentionally much smaller than the actuator's
4 Nm physical maximum.

The jump ramp now has a completely clear approach lane.  Other scene obstacles
are after the ramp and laterally outside the centerline.

See:

```text
docs/SOFT_LEG_TORQUE_CONTROL_V26.md
docs/CLEAR_RAMP_SCENE_V26.md
```


## v27 — Cartesian suspension + slip-aware velocity observer

The latest v26 CSV showed that the long stable episode crossed the ramp before
the failure. The first broken state occurs during a deceleration/support
reversal: HIP/Knee support geometry overshoots, and only then the old rolling
encoder estimator explodes.

v27 therefore replaces automatic joint-angle IK tracking with Cartesian X/Z
impedance and replaces the raw rolling estimator with a bounded
predictor/corrector.

The four local commissioning stages are:

```text
1. moderate wheel attitude
2. Cartesian suspension damping on the exact reversal scenario
3. velocity / traction
4. braking envelope
```

`--full` adds only a few local candidates plus one long ramp validation.

See:

```text
docs/V26_FAILURE_DIAGNOSIS_V27.md
docs/CARTESIAN_SUSPENSION_V27.md
docs/SLIP_AWARE_VELOCITY_V27.md
```


## v28 — GROUND / AIRBORNE / LANDING

The uploaded v27 CSV showed that the robot climbed the full 8-degree ramp
cleanly.  Failure started after the 153 mm high edge, where the scene creates a
real ballistic jump followed by landing impact.

v28 therefore adds an explicit hybrid contact state:

```text
GROUND -> AIRBORNE -> LANDING -> GROUND
```

Runtime contact estimation uses only IMU acceleration and HIP/Knee encoder
geometry.  There is no MuJoCo contact-force feedback.

During AIRBORNE:

```text
wheel traction = 0
wheel odometry correction = 0
ground load feed-forward = 0
legs retract for landing travel
bounded reaction-wheel pitch control only
```

During LANDING, vertical damping is increased and ground authority is restored
gradually.

The velocity observer now predicts with gravity-corrected IMU acceleration;
rolling wheel kinematics are a contact-gated correction.

The tuner also fails immediately if an entire stage has no feasible candidate,
and `--full` validates a physical jump near 0.90 m/s.

See:

```text
docs/V27_RAMP_FAILURE_DIAGNOSIS_V28.md
docs/CONTACT_PHASE_CONTROL_V28.md
```
