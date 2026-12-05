# Controller v30 — constrained posture and posture-scheduled LQI

V30 keeps the wheel and leg actuators in torque mode. A preferred HIP request
is jerk/acceleration limited, while Knee is solved analytically to preserve the
balance support X. Safety limits have priority over support, support over HIP,
and HIP over the optional soft Knee bias. The resulting Cartesian X/Z target
is still controlled by compliant `J^T F`; there is no joint position servo.

The linkage planes move from Y=±0.086 m to ±0.094 m. Wheel offsets move from
±0.046 m to ±0.038 m, preserving the 0.264 m track. This provides 2 mm real
lateral clearance from the base without a collision exclusion.

The ground LQI remains referenced to pitch=0. Its SI model is scheduled from
HIP/Knee encoders at HIP nodes −16, −8, 0, 8, 16, 24 and 28 degrees. Each node
is designed by DARE and all nodes/midpoints are checked for stable poles.
Posture-dependent COM height determines acceleration and constant-disturbance
support shifts. A slow bounded IMU pitch integral moves the compliant support;
it never creates a non-zero pitch target.

Configuration units are SI: angles rad, angular rates rad/s and rad/s²,
Cartesian stiffness N/m, damping N·s/m, support distances m and rates m/s,
joint/wheel torque N·m, torque slew N·m/s, masses kg, inertias kg·m².
