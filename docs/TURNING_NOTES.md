# Что изменено в повороте (v6)

## Проблема v5

В v5 поворот был слишком слабым:

```text
common_torque = balance
left  = common - small_yaw_pid
right = common + small_yaw_pid
```

На практике балансный общий момент часто был значительно сильнее yaw-компоненты,
поэтому визуально робот почти не поворачивал.

## Что обычно делают в похожих проектах

Для differential-drive роботов используют идею:

```text
v       = (v_left + v_right) / 2
yawdot  = (v_right - v_left) / track_width
```

То есть:
- средняя скорость двух колёс задаёт движение вперёд;
- разность скоростей колёс задаёт поворот.

Для балансирующего робота общий принцип тот же, только поворот добавляется как
`differential torque`, а баланс как `common torque`.

## Схема v6

```text
speed command
   -> speed PID
   -> target pitch
   -> pitch PID
   -> common wheel torque

turn command
   -> filter
   -> yaw feedforward + yaw PID
   -> differential wheel torque
```

Итоговое смешивание:

```text
left_torque  = common_torque - differential_torque
right_torque = common_torque + differential_torque
```

## Почему добавлен feedforward

Если робот стоит на месте и вы только что нажали "A" или "D", ошибка yaw-rate
ещё может быть почти нулевой. Тогда один только feedback PID стартует вяло.

Небольшой `yaw_feedforward_nm_per_rad_s` сразу создаёт разницу моментов между
левым и правым колесом, и поворот начинается заметно увереннее.

## Почему используется смешанная оценка yaw-rate

Есть два источника:

1. `imu.gyro[2]`
2. `(v_right - v_left) / track_width`

Первый отражает реальное вращение корпуса.
Второй следует стандартной кинематике differential drive.

Смешивание двух оценок даёт более понятное и устойчивое поведение.
