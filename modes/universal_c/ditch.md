# Ditch crossing and stopping

Both `ditch.json` and `mopd.json` set the heading range, edge limits and stop criteria under `jump.universal.ditch`. The start yaw spans the full circle. The command points towards the opposite bank in robot coordinates. Reducing the absolute heading error before the jump earns turn credit.

A jump must start on the near bank. A wheel landing up to 6 cm short of the far bank can recover for 0.30 s, with up to 4 cm of wheel drop. The deadline runs once per episode. A fall still ends the episode immediately. Both wheel centres must reach the far bank with normal clearance before the controller receives the standing command.

After crossing, the driving reward gives way to braking credit, a motion cost and uninterrupted hold credit. A stable landing followed by 0.50 s on both wheels at up to 0.20 m/s and 0.40 rad/s completes the task. The timeout is 12 s. Older crossing-only scores and these stop-required scores measure different outcomes.

## MOPD

With 16,384 worlds and 256 mini-batches, each replay batch contains 16 ditch trajectories and 48 Jump Mix trajectories. The same indices select recurrent state, actions, advantages and teacher scores. The actor learns the old tasks from Jump Mix and receives clipped PPO gradients on the ditch trajectories. Ditch teacher supervision pauses when heading error exceeds 0.35 rad or the robot has crossed. The teacher never trained on these new turn and stop requirements.

The 128-world training window reports performance without assistance at the current width. It still includes exploration. For checkpoint comparisons use deterministic actions on identical starts and keep the task definition fixed.

### Policy stability during distillation

Teachers are frozen. Each one records the mean and standard deviation of its eight independent Gaussian action channels on the student's current observations. The distillation term is `log1p(KL(student || teacher) / 8)`. It integrates over the action distribution and keeps the recurrent rollout on-policy. The loss also includes `trust * KL(student || rollout)` and the weighted clipped PPO loss on ditch worlds. A disabled teacher contributes zero distillation gradient. PPO and the rollout anchor remain active.

The policy KL in the training log measures `KL(rollout || student)` summed over motors. The first mini-batch provides `replay_initial_kl` before Adam updates. The optimizer averages gradients over 32 shuffled mini-batches and rejects a window if its mean policy KL exceeds 1.5 times the configured target. The remaining windows in that rollout are then skipped. Check `mopd_batches`, `optimizer_steps` and `mopd_kl_stop` together. After a single warm-up update at 2e-8, the MOPD schedule peaks near 2e-7 and decays to 8e-8. These settings only apply during distillation.
