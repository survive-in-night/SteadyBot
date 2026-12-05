# State feedback v21

## Это не четыре независимых PID

У двухколёсной balancing platform pitch и поступательное движение связаны
физикой: wheel torque одновременно меняет движение основания и момент вокруг
центра массы.

Поэтому v21 использует один common wheel law:

```text
tau =
      attitude(pitch, pitch_rate)
    + Kv * (v_ref - v)
    + Kx * (s_hold - s)
```

`Kx` включён только в hold mode.

В текущем коде `attitude(...)` реализован через понятный PD class, а Kv/Kx —
явные state-feedback gains. Это сделано для читаемости.

## Почему не называется LQR

LQR вычисляет gain matrix K из линейной модели `(A, B)` и cost matrices `(Q,R)`.
В v21 K пока подбирается deterministic staged search по headless MuJoCo
rollouts.

Поэтому корректное название текущей реализации:

```text
coupled state feedback
```

а не "готовый LQR".

## Почему feedback складывается до saturation

Неверный вариант:

```text
pitch controller -> saturate / reserve torque
remaining torque -> velocity controller
```

Тогда velocity loop может практически потерять actuator authority.

v21:

```text
requested_common =
    attitude_torque
  + velocity_torque
  + position_torque

common = clip(requested_common, wheel_limit)
```

Все longitudinal states влияют на один физический actuator до saturation.

## Task priority всё равно есть

При опасном pitch / pitch-rate `translation_priority` плавно падает к нулю.

То есть velocity/position terms уменьшаются, но attitude term остаётся.

Это простой явный safety priority вместо скрытого "кто первый занял torque
headroom".

## HIP/Knee

Leg task не заменяет wheel state feedback.

HIP/Knee используются для shape/support geometry:

```text
pitch/rate -> small axle correction
reference acceleration + tracking errors -> ZMP correction
sum -> exact IK -> HIP/Knee target -> joint PD torque
```

Таким образом wheels и articulated legs решают одну общую задачу, но не
пытаются независимо заставить robot ехать с одной и той же скоростью.
