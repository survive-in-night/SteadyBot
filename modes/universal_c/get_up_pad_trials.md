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


## Recovery retries on the pad model

Model 6275, seed 742, 10 seconds, one episode per world. Matched starting states across versions. Each orientation had 128 guided starts (global guide factor 0.8 multiplied by the phase gain) and 128 separate unassisted starts.

| Start | Original guided | State-based guided | Of these, after a retry | Original solo | State-based solo |
|---|---:|---:|---:|---:|---:|
| Supine | 26 | 31 | 9 | 0 | 0 |
| Prone | 29 | 48 | 16 | 0 | 0 |

The new score allows up to 100 ms of mild deviations per streak. These samples pause the one-second hold. Ground contact by the legs or chassis immediately clears it. Both the controller and scoring changed, so the comparison cannot isolate the effect of retries or predict learning gains.

Retries keep the original deadline and one-time rewards. The first 120 ms upright on both wheels pays two points, reclaimed on timeout. Full success pays ten points. The clock costs 0.05 points per second. Viser reports the attempt, current phase, hold blockers and step rewards.
