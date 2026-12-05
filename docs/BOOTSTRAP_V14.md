# Automatic inner-balance bootstrap

При обычном:

```bash
steadybot-sim
```

viewer теперь НЕ открывается сразу.

Сначала создаются отдельные headless MuJoCo simulations и проверяются:

```text
Kp
Kd
torque sign +1/-1
```

на начальных наклонах:

```text
+1 deg
-1 deg
+3 deg
-3 deg
```

Ищется не "идеальный" полный controller, а только рабочее быстрое ядро balance.

Slow loops во время bootstrap отключены:

```text
position = OFF
speed    = OFF
yaw      = OFF
```

Hip/knee PD остаются включены, потому что именно так будет работать настоящая
interactive simulation.

Если ни один вариант не стабилизирует модель, viewer НЕ запускается. Вместо
ещё одного падения программа печатает bootstrap report. Это намного полезнее
для диагностики.

Отключить проверку вручную:

```bash
steadybot-sim --no-bootstrap --config config/soft_pid.json
```

Используйте это только для экспериментов.
