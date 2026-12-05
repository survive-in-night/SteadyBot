# Почему v16 остановился после score ≈ 45

Пример вывода:

```text
Selected inner balance:
  Kp = 9.72
  Kd = 0.7
  score = 45.014
  validation = FAILED
```

после чего:

```text
RuntimeError:
No stabilizing wheel+leg inner balance was found.
```

Эти две строки противоречили друг другу.

Низкий конечный score означал, что кандидат был сравнительно хорошо
упорядочен в continuous cost. Но boolean `feasible` был слишком строгим для
первого этапа.

v17 больше не превращает:

```text
"не прошёл финальный damping threshold"
```

в:

```text
"никакого стабилизирующего controller нет"
```

Теперь bootstrap печатает конкретные worst metrics:

```text
maxPitch
maxSpeed
cross
wheelSat
legSat
```

и причину отказа по каждому rollout.
