# Что использовано из похожих wheel-legged проектов

v19 не является копией одного конкретного робота. Я использовал несколько
идей из исследовательских контроллеров и оставил реализацию специально проще,
чтобы её можно было читать и настраивать вручную.

## 1. Ascento: баланс и поступательное движение связаны динамикой

Работа:

```text
V. Klemm et al.
LQR-Assisted Whole-Body Control of a Wheeled Bipedal Robot with Kinematic Loops
IEEE RA-L, 2020 / arXiv:2005.11431
```

Авторы отдельно отмечают non-minimum-phase характер балансировки и в
упрощённой модели одновременно используют:

```text
pitch
pitch rate
average wheel-hub velocity
```

в одном state-space/LQR motion task.

Практический вывод для нашего проекта: нельзя считать независимыми

```text
"PID угла"
"PID скорости"
```

и просто передавать output одного в target другого без понимания физического
смысла. Именно это было одной из проблем ранних версий.

## 2. Li / Ma / Nguyen: разделение balancing и rolling control

Работа:

```text
Balancing Control and Pose Optimization for Wheel-legged Robots Navigating
High Obstacles
arXiv:2109.09934
```

В их архитектуре балансирующий controller воздействует через leg torques,
wheel torque относится к rolling controller, а желаемые joint angles
отслеживаются joint-PD. При этом wheel dynamics входят в общую модель, то есть
разделение задач не означает, что физика колёс игнорируется.

Практический вывод для v19: положение HIP/Knee должно быть реальным каналом
управления корпусом и движением, а не декоративной коррекцией около уже
заданного speed->pitch target.

## 3. Whole-Body MPC: оптимизировать связанные движения совместно

Работа ETH Zurich / IROS 2021:

```text
Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots
```

Там wheel and torso motions оптимизируются совместно в одной модели. Это ещё
один аргумент против набора независимых PID, которые меняют setpoint друг
друга без task priority.

## Почему v19 всё ещё PID, а не LQR/QP/MPC

Для исследовательского/реального робота следующим серьёзным шагом был бы
полный state-space LQR или WBC/QP/MPC с mass matrix, contact constraints,
friction и joint limits.

Но цель этого симулятора сейчас — получить понятную архитектуру, которую можно
отлаживать по логам. Поэтому v19 делает упрощённую hierarchy:

```text
HIGH PRIORITY
    fixed pitch=0 -> wheel PD
    fixed pitch=0 -> leg attitude PD

LOWER PRIORITY
    position P -> speed reference
    speed P -> axle shift
    exact leg IK -> joint targets
    joint PD -> torques
```

Это не утверждение, что каскад PID эквивалентен WBC. Это читаемая промежуточная
архитектура, в которой уже исправлены две принципиальные ошибки:

```text
1. скорость больше не является target pitch;
2. translation не имеет права вытеснить posture task.
```
