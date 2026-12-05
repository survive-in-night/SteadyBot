# Input architecture v10

## Зачем отдельный адаптер

Плохой вариант:

```python
if keycode == 265:
    speed += ...
```

прямо внутри control/input state.

Тогда код привязан к GLFW.

v10:

```text
GLFW keycode
    |
    v
MujocoKeyboardAdapter
    |
    v
RobotInputAction
    |
    v
KeyboardCommandSource
    |
    v
UserCommand
```

## Стрелки

GLFW использует:

```text
RIGHT = 262
LEFT  = 263
DOWN  = 264
UP    = 265
```

Но эти числа существуют только в `mujoco/key_adapter.py`.

Остальная программа видит:

```text
DRIVE_FASTER
DRIVE_SLOWER
TURN_LEFT
TURN_RIGHT
STOP_DRIVE
```

## Почему это полезно

Позже можно создать:

```text
GamepadInputAdapter
WebInputAdapter
ROSInputAdapter
```

и передавать те же `RobotInputAction` или напрямую `UserCommand`, не меняя
PID и simulation loop.
