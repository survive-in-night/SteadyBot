# Почему робот мог устремляться вперёд даже при `speed = 0`

Главная ошибка была не только в коэффициентах PID.

Старая оценка делала:

```text
vehicle_position ~= wheel_joint_angle * R
vehicle_speed    ~= wheel_joint_speed * R
```

Но `wheel_joint_*` — это вращение колеса **относительно нижнего звена ноги**.
Когда корпус балансирует и звенья вращаются, моторный энкодер может изменяться,
даже если само шасси почти не перемещается по полу.

Для простого жёсткого inverted-pendulum robot опубликованная модель EduBal
использует:

```text
p = r * (phi + theta)
```

где `phi` — wheel rotation относительно корпуса, а `theta` — pitch корпуса.
У нашего wheel-leg робота добавляются ещё hip/knee углы, поэтому формула только
по `phi` ещё менее корректна.

## v11

Domain теперь содержит:

```text
BaseMotionState
    position_world_m
    linear_velocity_world_m_s
```

MuJoCo adapter получает их через:

```xml
<framepos .../>
<framelinvel .../>
```

А wheel joint encoders используются там, где они действительно нужны:
для внутреннего motor-speed PI и диагностики.

На настоящем роботе `BaseMotionState` нужно будет получать из отдельного
encoder+IMU odometry/state estimator.
