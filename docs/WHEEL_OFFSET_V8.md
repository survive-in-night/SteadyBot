# Что именно раздвинуто в v8

В v6/v7 была ошибка интерпретации запроса: наружу были перенесены точки hip,
поэтому разъехалась вся конструкция ноги.

В v8:

```text
left hip mechanism  y = +0.112 m
right hip mechanism y = -0.112 m
```

как раньше.

Но сами колёса имеют дополнительный offset:

```text
left wheel  +0.020 m outward
right wheel -0.020 m outward
```

Поэтому центры колёс находятся примерно:

```text
+0.132 m / -0.132 m
```

и track width остаётся 0.264 m.

То есть визуально и физически получается:

```text
body -- leg -- small axle spacer -- WHEEL
```

а не:

```text
body -------- whole leg moved outward -------- wheel
```
