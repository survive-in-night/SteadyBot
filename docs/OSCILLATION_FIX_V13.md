# Почему v12 болтало вперёд-назад

По присланным CSV в первые примерно 1.6 секунды:

```text
pitch crossings: 13
max |pitch|:      ~28.7 deg
balance torque saturation: ~65%
```

Это уже не мягкое затухающее покачивание. Контроллер фактически работал
похожим на bang-bang образом:

```text
+Tmax
  |
  |      +Tmax
--+--------+---------- upright
  | -Tmax
  |
```

## Вторая проблема: torque slew limiter

v12 ограничивал изменение wheel torque примерно:

```text
40 N*m/s
```

Чтобы перейти:

```text
-1.25 N*m -> +1.25 N*m
```

нужно минимум:

```text
2.5 / 40 = 0.0625 s
```

То есть 62.5 ms.

При полупериоде observed rocking порядка 0.08...0.12 s такая задержка огромна.
Она добавляет фазовый лаг именно в самый быстрый balance loop.

В v13 этот limiter из balance path удалён.

## Новый внутренний каскад

```text
target pitch
     |
     v
PITCH ANGLE P
     |
     | target pitch rate
     v
PITCH RATE P <----- gyro Y
     |
     | torque
     v
wheels
```

Главное преимущество — explicit target pitch-rate limit.

Даже если angle error большой, внешний angle P не может попросить мгновенную
огромную скорость вращения корпуса.

## Начальные коэффициенты

```text
pitch angle:
    P = 8.0
    I = 0
    D = 0

pitch rate:
    P = 0.28
    I = 0
    D = 0
```

Не надо стремиться сделать все P/I/D ненулевыми. Здесь два P-loop образуют
понятный каскад по состояниям `pitch` и `pitch_rate`.
