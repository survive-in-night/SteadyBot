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

## Two-stage transfer

From the repository root, with the training environment active, run

```powershell
python -m steadybot.entrypoints.ditch_queue --mix-teacher <path-to-model_10999.pt> --ditch-teacher <path-to-model_12999.pt>
```

Keep each teacher beside its original training and scenario files. The queue also runs both stages automatically after a new ditch run. The two teacher files stay untouched. The queue writes a separate student checkpoint numbered 12999 to place its next update at 13000. It inherits the Jump Mix actor and critic, clears Adam moments and sets the ditch level to 45 cm.

Expert collection uses deterministic actions, seed 1742 and first attempts only. Failed episodes are discarded. Holdout splits use whole episodes. Each batch assigns one quarter of its windows to the ditch and balances the rest across skills with successful demonstrations. The actor replays up to 528 preceding observations before scoring 96 steps. Active jump phases receive triple weight. All eight action channels participate. The checkpoint with the lowest held-out weighted action MSE initializes MOPD.

During MOPD, the first accepted gradient window of each rollout includes a clipped demonstration gradient with weight 0.2. The log reports `bc_replay_mse`. Every 50 updates the queue runs independent solo evaluations with seed 742 and 128 starts per task. Check `evaluations/<updates>/` for Jump Mix, Get Up, multiple jump heights and the original ditch task. A run with a straight crossing teacher measures crossing separately from the training task with randomized heading and a mandatory stop.
