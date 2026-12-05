# Auto tuning — v19

Запуск:

```bash
steadybot-tune --quick
```

или более широкий поиск:

```bash
steadybot-tune --full
```

Структура:

```text
AutoTuneService
  |
  +-- scenarios.py       какие команды проверять
  +-- evaluator.py       как измерять качество
  +-- bootstrap.py       широкий поиск wheel pitch PD
  +-- optimizer.py       поиск leg/speed/slow-loop коэффициентов
```

Порядок настройки соответствует приоритетам управления:

```text
1. wheel attitude PD
2. HIP/Knee attitude assist P/D/sign
3. wheel attitude re-bootstrap
4. unified speed -> axle P/sign
5. position hold P
6. yaw loops
7. HIP/Knee tracking PD
8. strict validation
```

Ключевой regression-check в каждом сценарии:

```text
body_pitch_reference_rad == 0
```

То есть тюнер не имеет права получить хорошую оценку, снова превратив скорость
в желаемый наклон корпуса.

Результаты:

```text
config/tuned_pid_v19.json        # только если strict validation пройдена
config/tuning_failed_v19.json    # лучший, но НЕ доверенный кандидат
```

`steadybot-sim` автоматически использует только validated `tuned_pid_v19.json`.
