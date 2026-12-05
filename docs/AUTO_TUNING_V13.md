# Auto tuning v13

Главное изменение: balance gains теперь ищутся ПАРОЙ.

```text
pitch-angle Kp
       x
pitch-rate Kp
```

Сначала absolute 2D grid, затем локальное уточнение.

Это лучше последовательного поиска, потому что два gain тесно связаны.

## Что теперь штрафуется

Кроме обычной ошибки:

```text
pitch
pitch rate
speed
position
torque
torque slew
```

добавлены:

```text
pitch crossings
balance torque saturation fraction
```

Поэтому кандидат, который быстро дёргается через вертикаль и постоянно
упирается в ±Tmax, теперь получает плохую оценку даже до падения.

## Quick

```bash
steadybot-tune --quick
```

## Full

```bash
steadybot-tune --full
```

Файл считается пригодным только после final validation:

```text
config/tuned_pid_v13.json
```

Не прошёл validation:

```text
config/tuning_failed_v13.json
```

Такой файл simulator автоматически не использует.
