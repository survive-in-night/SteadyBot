# Get Up contact trials

Active policy evaluation with model_6200.pt, seed 742, 1,536 matched starts on the recovery plane, alternating batches of 128 supine and prone poses. The starting state, command, target and gain hash matched across runs. Only the first episode per world counts, up to 10 seconds at 50 Hz. The guided cohort used a phase-dependent residual with a global factor of 0.8.

| Metric | Original | Pad + power caps | Softer pad + same caps |
|---|---:|---:|---:|
| Assisted stands / 1,149 | 403 | 323 | 307 |
| Solo stands / 387 | 0 | 0 | 0 |
| Knee approaches | 2,899 | 3,078 | 2,973 |
| Worlds with three or more approaches | 430 | 468 | 435 |
| Upward reversals | 904 | 1,141 | 1,149 |
| Displacement beyond 5 m | 25 | 33 | 31 |

A knee approach means the lower of the two knee clearances crossed from above 3 mm to below 1 mm in one sample after the first 0.2 s. An upward reversal requires negative COM vertical velocity one sample before and over +0.1 m/s two samples after. These are geometric proxies and may include simultaneous wheel or shell impacts.

Both new variants used 0.4 sliding friction, a 6 mm capsule inset, and per-motor shaft power caps of 40/40/80/4 W in hip/knee/wheel/roll order. The selected contact uses solref (0.008, 1) versus (0.010, 2) for the softer variant. It preserved more assisted stands. Both underperformed the original physics on this policy. Reassess after adaptation before drawing conclusions about training outcomes.
