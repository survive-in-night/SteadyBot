# Чекпойнты SteadyBot Studio

## Этапы обучения с управлением по моменту

В [ветке torque](https://github.com/survive-in-night/SteadyBot/tree/torque/checkpoints/torque) хранится по одному последнему чекпойнту каждого доступного этапа цепочки XYZ QAT → Reach A → Terrain A. В `main` из этой цепочки включены веса 2725. Сценарии и настройки этапов доступны в обеих ветках.

| Этап | Последняя сохранённая итерация | Сценарий |
|---|---:|---|
| Стойка | [1275](https://github.com/survive-in-night/SteadyBot/tree/torque/checkpoints/torque/stand/1275) | [stand](torque/stand/1275/scenario.json) |
| Движение к цели | [5998](https://github.com/survive-in-night/SteadyBot/tree/torque/checkpoints/torque/reach_point/5998) | [reach_point](torque/reach_point/5998/scenario.json) |
| Движение к цели по рельефу | [2725](https://github.com/survive-in-night/SteadyBot/tree/torque/checkpoints/torque/reach_point_terrain/2725) | [reach_point_terrain](torque/reach_point_terrain/2725/scenario.json) |
| Преследование на рельефе | Чекпойнт не найден | [follow_point_terrain](../modes/follow_point_terrain/scenario.json) |

Обучение на рельефе началось с итерации 5499 этапа Reach A. Для архива выбрана более поздняя 5998. Стойка 1275 относится к запуску `steadybot_stand_flat_xyz_qat`. У более старого эксперимента spatial128 есть свой файл с тем же номером.

В [сценариях Studio](../studio/scenarios/) задаются движения и камера. В [modes](../modes/) и [config/scenarios](../config/scenarios/) находятся программы обучения и конфигурации площадок.

## Запуск

В [torque/reach_point_terrain/2725](torque/reach_point_terrain/2725/) лежит модель из демонстрационного ролика. Она управляет роботом по вектору направления. Это экспериментальная политика для симуляции. Параметры приводов для реального робота не откалиброваны.

Каталог устроен по схеме `checkpoints/<управление>/<этап>/<итерация>/`. Здесь `torque` означает управление моментом. Берите настройки из папки конкретной итерации.

- `model_2725.pt` — полный чекпойнт PPO, из которого Studio загружает актор.
- `training.json` и `scenario.json` — сохранённые настройки симуляции, политики и сценария.
- `manifest.json` — исходный путь, SHA-256, задача и сведения о предыдущем чекпойнте. Для запуска достаточно текущего комплекта.
- `policy_status.json` — статус модели и идентификатор конструкции.

Откройте **SteadyBot Studio.cmd** или выполните из корня проекта в окружении обучения

```powershell
python -m studio --live --checkpoint checkpoints/torque/reach_point_terrain/2725/model_2725.pt
```

Для нового комплекта создайте отдельную папку итерации и скопируйте туда доверенный файл весов вместе с его настройками. Перезапустите Studio, чтобы обновить список. Дополнительные каталоги итераций по умолчанию остаются локальными. Рабочие логи обучения находятся отдельно в `logs`.
