# Библиотеки для начинающего

## MuJoCo

### `MjModel`

```python
model = mujoco.MjModel.from_xml_path("robot.xml")
```

Скомпилированный чертёж мира:

```text
bodies, joints, masses, geoms, actuators, sensors, solver settings
```

### `MjData`

```python
data = mujoco.MjData(model)
```

Текущее состояние одного экземпляра мира:

```text
time, positions, velocities, sensor values, ctrl, contacts
```

Коротко:

```text
MjModel = правила/чертёж
MjData  = текущее состояние
```

### `data.ctrl`

Массив входных команд actuators. В проекте прямой доступ к нему есть только в:

```text
infrastructure/mujoco/plant.py
```

### `mj_step`

```python
mujoco.mj_step(model, data)
```

Один шаг:

```text
ctrl -> forces -> contacts -> integration -> new state/sensors
```

### `mj_forward`

Пересчитывает кинематику/sensors для уже заданного состояния, но не двигает
время вперёд. Полезно сразу после reset или ручного изменения qpos.

### `launch_passive`

Создаёт 3D-окно, но physics loop остаётся нашим:

```text
our code: mj_step()
viewer:   sync()
```

## NumPy

### `np.array`

Числовой вектор/массив.

### `np.clip(x, min, max)`

Ограничивает число диапазоном. Используется для PID saturation.

### `np.mean`

Среднее значение. Автотюнер применяет его к векторам моментов.

## dataclass

Вместо неявного словаря:

```python
{"hip": ..., "gyro": ...}
```

используется объект с известными полями:

```python
RobotState(...)
```

IDE понимает его структуру и помогает автодополнением.

## Protocol

Интерфейс без жёсткой привязки к реализации.

Application видит:

```python
plant: RobotPlant
```

а конкретно сегодня ему передаётся:

```python
MujocoRobotPlant
```

Позже можно написать:

```text
SerialRobotPlant / CanRobotPlant
```

не переписывая PID.
