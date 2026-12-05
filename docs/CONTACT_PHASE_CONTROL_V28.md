# v28 hybrid contact-phase control

The ramp edge is a change of dynamics, not merely a larger PID disturbance.

v28 explicitly estimates:

```text
GROUND -> AIRBORNE -> LANDING -> GROUND
```

No MuJoCo contact force is read by the runtime controller.

## Real-robot-transferable contact cues

### IMU specific-force magnitude

A supported accelerometer measures approximately one g of specific force.
During ideal ballistic free flight that magnitude approaches zero.

### HIP/Knee extension

Joint encoders provide the Cartesian wheel position relative to the chassis.
Downward extension lowers contact confidence, but extension **alone** is not
allowed to declare AIRBORNE; this avoids false transitions on uneven ground.

## GROUND

Normal v27 support-first control is active:

```text
velocity controller
  -> desired acceleration
  -> physical support target
  -> Cartesian HIP/Knee suspension
  -> allowed wheel traction
```

## AIRBORNE

Ground equations are disabled:

```text
longitudinal traction torque = 0
yaw traction control         = 0
support/ZMP automatic target -> neutral
wheel encoder correction     = 0
ground load feed-forward     = 0
```

The legs retract approximately 12 mm toward the body, leaving compression
travel for touchdown.

A separate bounded reaction-wheel pitch PD may use the wheels only for body
angular-momentum exchange.  It is limited both by torque and by wheel speed.

## LANDING

First contact does not instantly switch the entire ground controller back on.
For a short landing interval:

```text
vertical Cartesian damping is increased
traction authority ramps 0 -> 1
wheel-encoder trust ramps 0 -> 1
ground-reaction feed-forward ramps 0 -> 1
flight retraction returns gradually to neutral
```

If contact confidence collapses again during bounce, the state returns to
AIRBORNE.

## Velocity observer

v28 uses IMU prediction:

```text
accelerometer
 -> orientation/gravity compensation
 -> horizontal forward acceleration
 -> velocity prediction
```

Wheel/leg rolling kinematics are only the correction term:

```text
wheel rolling measurement
      * contact confidence
      * innovation confidence
      * left/right agreement
             |
             v
       bounded correction
```

Therefore wheel spin after a landing cannot directly teleport the chassis
velocity estimate.

MuJoCo base velocity remains an offline diagnostic/evaluator signal only.
