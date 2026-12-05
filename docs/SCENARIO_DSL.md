# Конструктор сценариев PPO

Сценарий остаётся data-only JSON: он не исполняет Python-код и принимает только
операторы из проверяемого каталога. Полный пример находится в
`config/scenarios/examples/moving_contact.json`.

Новый проверяемый шаблон можно создать командой:

```powershell
.\scripts\steadybot-scenario.cmd init config\scenarios\my_scene.json --family drive
.\scripts\steadybot-scenario.cmd validate config\scenarios\my_scene.json
.\scripts\steadybot-scenario.cmd preview config\scenarios\my_scene.json
```

`init` никогда не перезаписывает существующий файл. Шаблон уже содержит пол,
движущееся препятствие и контактный счётчик для корпуса.

## Движущиеся элементы

Любой объект `topology` может иметь детерминированный motion controller. Старый
`oscillate` остаётся совместимым:

```json
"motion": {
  "operator": "oscillate",
  "axis": [0, 1, 0],
  "amplitude": 0.25,
  "period_s": 2.0,
  "phase_deg": 0
}
```

Положение вычисляется от сохранённой начальной точки и времени эпизода, поэтому
объект не накапливает численную ошибку и после reset возвращается в свою сцену.

Другие контроллеры:

```json
{"operator":"linear", "axis":[1,0,0], "speed":0.15,
 "start_delay_s":0.5}

{"operator":"waypoints", "points":[[0,0,0],[0.5,0,0],[0.5,0.3,0]],
 "speed":0.2, "loop":"ping_pong",
 "activation":{"operator":"counter","counter":"checkpoint","min":1}}

{"operator":"rotate", "axis":[0,0,1], "angular_speed_deg_s":45}
```

Для waypoints доступны `once`, `loop`, `ping_pong`. Параметры движения
принимают seeded distributions. Triggered motion запоминает момент первого
выполнения `activation` и начинает траекторию с нулевой фазы.

## Именованные PPO-счётчики и контактные триггеры

```json
"counters": [{
  "id": "base_gate_hits",
  "when": {
    "operator": "contact",
    "robot_parts": ["base"],
    "objects": ["gate"]
  },
  "mode": "rising_edge",
  "increment": 1,
  "reward": -5,
  "maximum": 10
}]
```

`robot_parts` принимает имена geom или body робота, а `objects` — `id` объектов
из `topology`. Режимы: `per_step` начисляет каждый шаг контакта (`persists`),
`rising_edge` — при начале контакта/входе в зону, `falling_edge` — при окончании
контакта/выходе из зоны, `once` — один раз за выбранный reset scope.
`cooldown_s`, `debounce_s` и `max_triggers` подавляют дребезг и ограничивают
число начислений. `aggregation` принимает `sum`, `count`, `last`, `min`, `max`,
а `reset` — `episode`, `phase`, `never`. Значение доступно в логах как
`counter_<id>` и может использоваться в
условиях фаз, успеха и остановки:

```json
{"operator": "counter", "counter": "base_gate_hits", "min": 3}
```

Условия также включают `zone`/`position` (literal `center` + `size`/`radius`
или AABB объекта через `objects`), `distance_traveled`, `airborne`, `landing`,
`fallen`, `timer`; композиция поддерживает `all`, `any`, `not`. Вход, выход и
нахождение в зоне задаются одним условием и соответствующим edge-mode счётчика.

Положительные веса устойчивости корпуса: `camera_horizon`,
`angular_stability`, `vertical_stability`, `planar_drift` и `leg_symmetry`.
Для сохранения градиента при большой ошибке доступны квадратичные штрафы
`attitude_l2`, `angular_motion_l2`, `vertical_motion_l2`,
`planar_motion_l2` и `leg_asymmetry_l2`; им задают отрицательные веса.

Для `jump_land` и `get_up` ограничения высоты (`vertical_stability`,
`vertical_motion_l2`) и неподвижности в плоскости действуют только в фазах
`settle`, `stand`, `drive` и `hold`. Выравнивание горизонта, подавление
roll/pitch-вращения и симметрия ног остаются активны во всех фазах.

`distance_traveled` измеряет накопленный горизонтальный путь, а не удаление
от старта. Движение на метр вперёд и назад даёт два метра; reset эпизода
обнуляет путь без учёта телепортации.

Экспериментальный reward `stationary_support` связывает положительную награду
за опору с малой линейной скоростью и вертикальным положением корпуса. Он
активен только при нулевой команде движения. Масштабы 0.05 м/с и 2° взяты
из текущих порогов Stand для этой морфологии. Это проверяемая гипотеза reward
design, а не подтверждённая устойчивая policy; стандартные presets её не включают.
