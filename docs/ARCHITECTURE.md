# Архитектура v5

Упрощённая Ports-and-Adapters / Clean Architecture:

```text
ENTRYPOINTS
    |
    v
APPLICATION -------------- uses abstract PORTS
    |                              ^
    v                              |
DOMAIN: model + ports              |
    ^                              |
    |                              |
CONTROL                    INFRASTRUCTURE
PID algorithms             MuJoCo / JSON / keyboard / console
```

Главное правило зависимости:

```text
control       НЕ импортирует mujoco
application   НЕ импортирует mujoco
domain        НЕ импортирует mujoco
```

MuJoCo является деталью инфраструктуры.

## Зачем

Можно независимо заменить:

```text
MuJoCo -> другое железо/симулятор
JSON   -> база/GUI config
console -> графики
keyboard -> автономный planner
```

не меняя всю систему одновременно.

## Composition Root

Конкретные классы соединяются в одном месте:

```text
src/steadybot/entrypoints/run_sim.py
```

Это лучший файл, чтобы увидеть "кто с кем соединён".
