# Почему лог раньше "прерывался" после Reset

MuJoCo reset делает:

```text
time_s: 3.6 -> 0.0
```

Старый logger хранил:

```text
_last = 3.6
```

и проверял:

```text
time_s - _last < period
```

После reset результат долго оставался отрицательным, поэтому новые строки
пропускались.

v13 определяет rewind времени:

```text
new_time < previous_time
```

и создаёт новый `episode`.

CSV теперь содержит:

```text
episode
wall_elapsed_s
time_s
...
```

Один файл продолжает записываться через любое число Reset.
