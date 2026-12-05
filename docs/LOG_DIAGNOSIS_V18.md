# Диагностика присланных v17 логов

Из двух CSV видно два симптома.

## 1. Нулевая команда не означала вертикальный корпус

При:

```text
speed_request = 0
outer gain ~= 1
```

controller продолжал формировать ненулевой `pitch_target`.

В одном из прогонов типичное состояние:

```text
speed measured ≈ +0.32 m/s
pitch target   ≈ -1.7 deg
pitch actual   ≈ -1.5 deg
```

В другом при переходе через нулевую команду:

```text
speed measured ≈ -0.466 m/s
pitch target   = +2.0 deg
```

То есть наклон был не побочным эффектом физики — его действительно просил
speed-to-pitch controller.

## 2. HIP/Knee почти не использовались для торможения

В тот же момент leg shift часто был практически нулевым.

Причина: leg controller следовал `target_pitch`.

Если speed loop говорил:

```text
"наклони корпус на -1.7 deg"
```

а корпус уже был около -1.5 deg, leg posture controller видел маленькую
ошибку и закономерно почти ничего не делал.

v18 отделяет:

```text
posture axle shift
```

от:

```text
stop/brake axle shift
```

поэтому HIP/Knee могут активно тормозить даже когда `pitch error` почти нулевой.
