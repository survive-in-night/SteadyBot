# Разбор `sim_20260818_143810.csv` и почему v20 не надо дотюнивать

Эта версия v21 появилась не из-за вкуса к другой архитектуре. В v20 log есть
несколько наблюдений, которые нельзя нормально исправить только gains.

## Episode 2: нулевая команда, но runaway

В episode 2:

```text
speed_request_m_s = 0 весь episode
final measured speed ≈ +0.691 m/s
max |speed| ≈ 0.701 m/s
старый scalar position ≈ +1.012 m к концу
```

То есть это не плохой steady-state tracking небольшой величины. Система
систематически продолжает движение при нулевой команде.

## Продольный torque был почти без власти

Для episode 2:

```text
mean |attitude wheel torque| ≈ 1.031 Nm
mean |applied motion torque| ≈ 0.0356 Nm
ratio ≈ 28.9x

max |motion torque| ≈ 0.0447 Nm
wheel saturation ≈ 12.7%
pitch-rate RMS ≈ 1.10 rad/s
```

Velocity loop мог требовать сильного торможения, но его physical action был на
порядок меньше fast pitch action и затем ещё зависел от оставшегося headroom.

v21 не разделяет wheel torque на "главный pitch" и "маленький остаточный
motion". Feedback terms складываются до одной saturation.

## Moving reference leash

В старом controller position reference ограничивался вокруг текущей position:

```text
measured_position - leash
<= position_reference <=
measured_position + leash
```

В episode 2 `|position_error|` находился точно на `0.22 m` примерно 71% времени.

Это означает, что при продолжающемся движении reference может ехать за роботом.
Для station keeping это неверно: target должен оставаться fixed, а saturate
нужно control effort или feedback error.

v21:

```text
s_hold = fixed
feedback_error = clip(s_hold - s)
```

## Ошибка продольной position coordinate при yaw

v20 вычислял scalar position как проекцию world XY на **текущий** forward axis:

```text
position = dot(world_xy, [cos(yaw), sin(yaw)])
```

Это не travelled distance.

Если world position не изменился, но yaw изменился, scalar result всё равно
может измениться. Поэтому position loop может увидеть ложное движение во время
поворота.

v21 вообще не использует world position для продольного odometry state:

```text
s += v_forward * dt
```

где forward speed всё ещё получается из world linear velocity, спроецированной
на текущую body-forward axis.

## Почему tuning v20 мог выбрать странный знак

Если evaluator получает неверный position state и reference, который двигается
за robot, он оптимизирует уже не то поведение, которое пользователь хочет
видеть в interactive simulation.

Поэтому v21 сначала чинит states/reference/control allocation и только потом
занимается gain search.
