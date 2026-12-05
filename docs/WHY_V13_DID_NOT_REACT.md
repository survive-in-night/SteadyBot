# Почему v13 выглядел так, будто вообще не реагирует

Это была ошибка стартовых коэффициентов.

v13:

```text
pitch-angle P = 8.0
pitch-rate  P = 0.28
```

Для малых углов каскад примерно эквивалентен:

```text
effective angle gain = 8.0 * 0.28 = 2.24 N*m/rad
effective rate gain  = 0.28 N*m/(rad/s)
```

То есть я после слишком резкой v12 слишком сильно ушёл в другую сторону и
фактически ослабил стабилизатор.

## Вторая ошибка

В v13 leg gains на старте были только:

```text
35%
```

Но hip/knee являются частью механики перевёрнутого маятника. Пока балансирующий
контроллер считает, что геометрия почти фиксирована, мягкие ноги могут сами
двигать COM.

v14 включает hip/knee PD на 100% с первого timestep.

## Что используется теперь

```text
speed error -> small target pitch

target pitch
      |
      v
PITCH PD
  P = pitch error
  D = gyro Y
      |
      v
direct common wheel torque
```

Integral для balance отсутствует.
Torque slew limiter отсутствует.
