# Новый алгоритм автоматической настройки PID

Старый алгоритм делал случайные multiplicative mutations вокруг текущего PID.
Это заменено на deterministic safety-aware pattern search.

## Что изменилось

1. Никакого random seed и случайных gain jumps.
2. Поиск идёт coarse -> fine множителями.
3. PI/PD параметры пробуются как отдельно, так и совместно.
4. Нулевые I/D остаются строго нулевыми.
5. Каждый candidate проверяется на нескольких initial pitch disturbances.
6. Score использует worst-case, а не только среднее.
7. Candidate немедленно отвергается, если при нулевой команде:

```text
|speed| > 0.45 m/s
```

или:

```text
|position error| > 0.22 m
```

после стартового settling window.

## Порядок настройки

```text
wheel-speed PI
pitch PD
wheel-speed PI ещё раз
pitch PD ещё раз
vehicle-speed P
position-hold P
yaw-rate P
heading P
hip PD
knee PD
```

Внутренние взаимосвязанные loop'ы специально настраиваются повторно до внешних.

Результат сохраняется в:

```text
config/tuned_pid_v11.json
```

Старый `config/tuned_pid.json` намеренно игнорируется.
