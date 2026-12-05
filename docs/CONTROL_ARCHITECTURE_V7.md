# Контроллер стабилизации v7

## Почему одного PID по углу недостаточно

Двухколёсный робот — перевёрнутый маятник. Для удержания не только вертикали,
но и места важны примерно четыре продольных состояния:

```text
x          положение колёс/тележки
x_dot      скорость
pitch      наклон корпуса
pitch_dot  скорость наклона
```

Вместо LQR v7 реализует эти связи понятными каскадными PID-family контурами.

## Продольный каскад

```text
hold position
      |
      v
POSITION P
      |
      | speed correction
      v
requested speed + correction
      |
      v
SPEED PI
      |
      | target pitch
      v
PITCH PD  <--- IMU gyro Y используется как D
      |
      | common wheel torque
      v
left + right wheels
```

### Position P

Только `Kp`. `Ki=0`, `Kd=0`.

Нужен, чтобы робот не мог медленно уехать на метр, оставаясь формально с
нулевой средней скоростью в конце движения.

### Speed PI

`Kp + Ki`, `Kd=0`.

Выход — не torque, а небольшой желаемый pitch.

### Pitch PD

`Kp + Kd`, `Ki=0`.

Это самый быстрый robot-level loop. D берётся из настоящего gyro Y, а не из
шумной численной производной угла.

## Поворот

```text
user yaw-rate
     |
     +-------------------+
     |                   |
     v                   v
integrate          direct rate command
     |                   |
target heading            |
     |                   |
HEADING P                 |
     | yaw correction     |
     +---------+----------+
               v
       effective yaw rate
               |
          YAW-RATE PI
               |
       differential torque
          /           \
         v             v
      left -         right +
```

Когда A/D отпущены, target heading перестаёт двигаться и P-контур пытается
удерживать направление.

## Почему нет отдельного torque PID в MuJoCo

Наш MJCF `<motor>` уже принимает команду момента непосредственно через
`data.ctrl`. Следующий PID не имел бы отдельного измеряемого объекта управления.

На реальном BLDC/PMSM приводе ниже этого уровня обычно есть быстрый внутренний
контур тока/torque, а поверх него более медленный speed loop. В симуляции этот
низкоуровневый current loop считается идеальным actuator'ом.

## Сколько контроллеров реально создано

```text
1  position P
1  speed PI
1  pitch PD
1  heading P
1  yaw-rate PI
2  hip PD
2  knee PD
----------------
9 PID-family instances
```

## Мягкий запуск

После reset все выходы сначала используют только часть gain:

```text
45% -> ... -> 100% за 0.8 s
```

Это предотвращает мгновенный жёсткий удар моторными моментами.
