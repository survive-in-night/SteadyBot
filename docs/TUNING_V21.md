# Настройка v21

## Почему не random search всех gains сразу

Если одновременно менять 15 коэффициентов, optimizer легко находит комбинацию,
которая случайно хорошо проходит один rollout, но невозможно понять физический
смысл результата.

v21 использует commissioning-like порядок.

## Stage 1 — wheel attitude

Автоматические motion/leg-shift terms временно выключаются.

Search:

```text
wheel torque sign
pitch Kp
pitch Kd
Ki = 0
```

Цель — получить recoverable upright plant.

## Stage 2 — HIP/Knee attitude assist

Search:

```text
leg pitch sign
leg pitch Kp
leg pitch Kd
```

После этого wheel pitch gains подбираются ещё раз.

## Stage 3 — velocity feedback

Position feedback = 0.

Search:

```text
wheel motion sign
Kv
```

Так physical drive/brake sign определяется по реальной скорости, а не по
position metric.

## Stage 4 — fixed hold position

Когда direction/Kv уже понятны:

```text
Kx
stop prediction deceleration
```

Hold target не двигается вслед за robot.

## Stage 5 — ZMP / HIP-Knee feed-forward

Search:

```text
ZMP sign
ZMP scale
leg velocity-acceleration feedback
```

Эти параметры влияют на articulated geometry, а не добавляют отдельный tiny
wheel force feed-forward.

## Stage 6 — reference envelope

Проверяются несколько accel/decel pairs. Слишком агрессивная reference может
быть математически красивой, но физически невыполнимой при заданном torque
limit.

## Stage 7 — coupled refinement

После того как signs определены, jointly уточняются:

```text
pitch Kp
pitch Kd
Kv
Kx
```

Это важно: все четыре terms суммируются в один common wheel torque, значит
после независимых стадий их нужно ещё раз согласовать.

## Stage 8 — yaw + joint tracking

Только после longitudinal control:

```text
yaw rate P
heading P
HIP tracking PD
Knee tracking PD
```

## Final validation

Final result не сохраняется как tuned config, если он только "не упал".

Для zero-command ending проверяются, среди прочего:

```text
final |speed| < 0.045 m/s
stop speed RMS < 0.085 m/s
final |hold error| < 0.075 m
pitch-rate RMS < 0.75 rad/s
wheel saturation < 45%
```

Если strict validation не проходит, лучший candidate пишется в
`tuning_failed_v21.json`, а `tuned_pid_v21.json` не перезаписывается.
