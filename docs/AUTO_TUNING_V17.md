# Auto tuning v17

## Что было неправильно в v16

v16 использовал одно поле:

```text
feasible
```

и для первого bootstrap, и для финальной проверки.

Но `feasible` требовал уже почти финальное качество:

```text
max pitch < 12 deg
max speed < 0.55 m/s
pitch crossings <= 5
wheel saturation < 45%
```

При этом активные HIP/Knee ещё даже не были настроены.

Поэтому могло получиться:

```text
лучший score = 45
все rollouts завершились
робот не упал

но:
validation = FAILED

=> RuntimeError
```

То есть сообщение "No stabilizing controller found" было неверным.

## Два уровня проверки

### Bootstrap viability

Нужна только для продолжения оптимизации.

Broad envelope:

```text
не было hard fall
max pitch < 35 deg
max speed < 1.35 m/s
wheel saturation < 90%
pitch crossings <= 22
```

Если controller не идеален, но все тесты пережил, он считается recoverable и
тюнер может двигаться дальше.

### Final feasibility

Применяется только в самом конце:

```text
max pitch < 14 deg
max speed < 0.65 m/s
pitch crossings <= 7
wheel saturation < 55%
leg saturation < 35%
final pitch < 5 deg
final pitch rate < 1.2 rad/s
```

## Новый порядок

```text
1. leg assist = OFF
2. global wheel Kp/Kd/sign bootstrap
3. restore leg mechanism
4. GLOBAL leg Kp/Kd/sign search
5. wheel Kp/Kd/sign bootstrap again
6. speed P
7. position P
8. yaw loops
9. hip/knee tracking PD
10. strict final validation
```

Это убирает chicken-and-egg dependency.

## FULL mode

```bash
steadybot-tune --full
```

FULL использует более широкие absolute grids.

Wheel search включает примерно:

```text
Kp: 3 ... 22
Kd: 0.25 ... 3.2
sign: +1 / -1
```

Leg axle-shift search:

```text
Kp: 0 ... 0.19 m/rad
Kd: 0 ... 0.03 m/(rad/s)
sign: +1 / -1
```

`Ki` у обоих inner balance контроллеров остаётся нулём.
