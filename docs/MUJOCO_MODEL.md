# Как читать MJCF

Основная цепочка каждой стороны:

```text
base
  -> hip joint
      -> upper link
          -> knee joint
              -> lower link
                  -> wheel joint
                      -> wheel
```

`body` — звено дерева.
`joint` — разрешённая степень свободы.
`geom` — collision/visual geometry.
`actuator` — привод, который получает `data.ctrl`.
`sensor` — явно именованное измерение.

Python-связь с этими именами собрана в:

```text
src/steadybot/infrastructure/mujoco/plant.py
```
