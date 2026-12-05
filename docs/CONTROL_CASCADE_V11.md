# Control cascade v11

```text
position error
    |
    v
POSITION P
    |
    v
vehicle speed target
    |
    v
VEHICLE SPEED P
    |
    v
target pitch
    |
    v
PITCH PD
    |
    v
common target wheel MOTOR speed [rad/s]
    |
    +---- yaw/heading differential wheel-speed target
    |
    v
LEFT / RIGHT WHEEL SPEED PI
    |
    v
motor torque [N*m]
```

## Почему появился wheel-speed PI

В прошлой версии pitch PD сразу выдавал torque. В v11 pitch controller выдаёт
желаемую скорость моторов колёс, а отдельный PI заставляет каждый wheel motor
следовать этой скорости.

Это разделяет:

```text
robot stabilization policy
```

и:

```text
actuator servo
```

что ближе к реальным балансирующим платформам.

## Нулевые PID terms в стартовой конфигурации

```text
position:       P
vehicle speed:  P
pitch:          PD
wheel speed:    PI
heading:        P
yaw rate:       P
hip/knee:       PD
```

То есть Ki/Kd включены только там, где они действительно нужны в базовой схеме.
