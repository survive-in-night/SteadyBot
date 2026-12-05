# Upright stop — v18

## Что было в v17

Даже когда пользователь просил:

```text
speed = 0
```

работал старый каскад:

```text
position P
    -> speed target
    -> speed P
    -> TARGET PITCH
    -> pitch PD
```

То есть для торможения controller намеренно наклонял весь корпус.

В присланных логах при нулевой команде встречалось:

```text
measured speed ≈ +0.32 m/s
target pitch   ≈ -1.7 deg
actual pitch   ≈ -1.5 deg
```

А автоматический leg axle shift был почти нулевым.

Это не соответствовало требуемой стратегии.

## Что делает Space в v18

Space создаёт:

```python
UserCommand(
    forward_speed_m_s=0,
    yaw_rate_rad_s=0,
    upright_stop=True,
)
```

И target pitch принудительно:

```text
0 deg
```

Независимо от ошибки скорости.

## Новый каскад торможения

```text
position hold P
      |
      | small desired speed
      v
STOP SPEED P
      |
      | desired horizontal axle shift
      v
HIP/Knee 2-link Jacobian
      |
      v
joint angle targets
      |
      v
HIP/Knee joint PD
      |
      v
real motor torques
```

Одновременно:

```text
target pitch = 0
      |
pitch gyro-PD
      |
wheel torque
```

держит корпус вертикально.

## Почему stop-speed controller — P, а не PID

Для этой каскадной структуры:

```text
position P -> speed target -> speed P -> axle shift
```

интегратор на внутреннем brake loop на старте не нужен и может создавать
лишний wind-up при ограниченных углах HIP/Knee.

Поэтому seed:

```text
Kp = 0.040
Ki = 0
Kd = 0
```

Auto-tuner также оставляет Ki/Kd нулевыми.

## Telemetry

Во время Space терминал должен писать:

```text
[STOP-UPRIGHT]
pitch*=+0.00°
leg posture=...
stop=...
total=...
hipΔ=...
kneeΔ=...
```

Ключевая проверка:

```text
STOP-UPRIGHT => pitch* всегда 0°
```
