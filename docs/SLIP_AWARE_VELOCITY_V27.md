# Slip-aware forward velocity observer — v27

A wheel encoder measures wheel rotation.  It becomes chassis velocity only
while the rolling/contact assumption is good.

v27 keeps the same real-robot-available inputs but changes their role.

Prediction:

```text
v_pred = v_hat + a_applied_previous * dt
```

Encoder rolling measurement:

```text
v_enc = average(left rolling estimate, right rolling estimate)
innovation = v_enc - v_pred
```

Confidence is reduced by:
- large innovation;
- large left/right rolling disagreement.

Correction:

```text
v_hat = v_pred + bounded(confidence * innovation)
```

The correction is bounded in acceleration units, so a wheel-spin spike cannot
change the chassis estimate by several metres per second in one control step.

MuJoCo base velocity is still logged as a diagnostic and can be used by the
OFFLINE evaluator to detect observer divergence. It is never fed into the
runtime controller.
