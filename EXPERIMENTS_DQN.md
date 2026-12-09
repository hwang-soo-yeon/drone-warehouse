# Experiment log

Record the question, settings, and results of each training run here. The
run configurations are in `runs/` and can be committed. Generated models and
TensorBoard logs are ignored by Git and need separate backup if needed.

## Shared setup

- Environment: tiny warehouse, centralized vanilla Stable-Baselines3 DQN.
- Actions: seven per drone; no action masking.
- Episode: target K = 3 deliveries, maximum N = 500 steps.
- Rewards: individual rewards summed for the team, including action costs.
- Seed: 42. Checkpoint evaluation uses five fixed seeds starting at 10042,
  every 10,000 training steps.
- Versions for the runs below: Stable-Baselines3 2.7.1, PyTorch 2.8.0.

## Two-drone baseline

- Run: `runs/first-dqn`; two drones, two active requests, 200,000 steps.
- Question: Can unmasked DQN learn deliveries with two drones?
- Result: The recorded training and evaluation delivery averages stayed at
  zero. The last evaluation average reward was -10 and success rate was 0%.
- Observation: In a replay, a drone picked up an unrequested box and turned.
  Another evaluation remained in the same cells throughout the episode.

## One-drone baseline

- Run: `runs/one-drone-dqn`; one drone, two active requests, 200,000 steps.
- Question: Does removing coordination between drones help DQN learn deliveries?
- Result: The recorded training and evaluation delivery averages stayed at
  zero. The last evaluation average reward was -5 and success rate was 0%.

## One-drone longer run

- Run: `runs/one-drone-long`; one drone, two active requests, 1,000,000 steps.
- Question: Does allowing more training and exploration help the drone deliver?
- Final result: At 1,000,000 steps, the five evaluation episodes averaged zero
  deliveries, a 0% success rate, a reward of -5, and 500 steps per episode.
  Evaluation delivery averages stayed at zero throughout training.
- Training observation: A recorded training delivery average reached 0.25
  in at least one logging interval, indicating at least one delivery during
  training. The final logged training delivery average was zero.
- Conclusion: This run occasionally delivered during training, but the final
  policy did not learn to deliver in the five evaluation scenarios.

## One-drone longer exploration

- Run: `runs/one-drone-long-exploration`; one drone, two active requests,
  1,000,000 steps.
- Question: Does decreasing exploration over 50% of training instead of 10%
  help the drone learn deliveries?
- Settings: exploration starts at 100% and decreases to 5% over 500,000 steps;
  other settings match the one-drone longer run above.
- Result: The five evaluation episodes at the final checkpoint averaged zero
  deliveries, a 0% success rate, and reward -5.12. All recorded evaluation
  delivery averages were zero. At least one delivery occurred in each of seven
  training logging intervals; the final training delivery average was zero.
- Conclusion: With this seed and evaluation set, the longer exploration
  schedule did not produce successful evaluation deliveries. The comparable
  10% schedule also had zero evaluation deliveries at its final checkpoint.

## One-drone normalized observations

- Run: `runs/one-drone-dqn-normalized`; one drone, two active requests,
  K = 3, N = 500, 200,000 steps, seed 42, cost scale 1, `--normalize-obs`
  (options described in [EXPERIMENTS_REINFORCE.md](EXPERIMENTS_REINFORCE.md)).
- Question: Does scaling each observation entry to [0, 1] help DQN deliver?
- Settings changed from the one-drone baseline: `--normalize-obs`; gamma 0.99
  now recorded explicitly. Versions: Stable-Baselines3 2.9.2, PyTorch 2.14.1
  (CPU), Python 3.10.10.
- Result: No delivery in any of the 400 training episodes. All 20
  evaluations averaged zero deliveries, reward -5.00, 500 steps, 0% success.
  A requested shelf was picked up in 11 of 400 training episodes (2.8%).
  Training took 174 s.

## One-drone normalized observations with shaping

- Run: `runs/one-drone-dqn-normalized-shaping`; as above with
  `--shaping-scale 1`.
- Question: Does the potential-based shaping toward requested shelves and
  goal cells lead DQN, which receives the shaping term at every step, to
  deliveries?
- Settings changed from the one-drone baseline: `--normalize-obs
  --shaping-scale 1`.
- Result: No delivery in any of the 400 training episodes. All 20
  evaluations averaged zero deliveries, unshaped reward -5.00, 500 steps, 0%
  success. Requested pickups in training: 12 of 400 episodes (3.0%), with no
  upward trend (0-8% per 50 episodes); none in the last five evaluations.
  Training took 291 s.
- Observation: At scale 1 one cell closer raises the potential by
  1/20 = 0.05, the same as the forward cost. Net per-step reward, unloaded,
  with d-hat the scaled distance: forward toward the target +0.0015 (d-hat
  0.2) to +0.0095 (d-hat 1); turning or waiting -0.008 to 0. A path that
  needs turns therefore gains almost nothing over standing still, and the
  greedy policy stood still.
- Conclusion: With costs at their default and scale 1, the shaping is too
  weak relative to the action costs to lead to deliveries; normalization
  alone does not help either.

## One drone, K = 1, N = 100, normalized, shaping 2 and 5

- Runs: `runs/one-drone-dqn-k1-n100-shaping2`, `runs/one-drone-dqn-k1-n100-shaping5`;
  one drone, K = 1, N = 100, 200,000 steps (2,000 episodes), seed 42, cost
  scale 1, `--normalize-obs`, `--shaping-scale 2` or `5`. Exploration and
  all other DQN settings are the library defaults as before.
- Question: With the action-count distance (turns included, d_max = 22),
  one action closer is worth 0.091 (scale 2) or 0.227 (scale 5), more than
  the forward cost 0.05. Does DQN then learn to deliver?
- Result (both scales): No delivery in any training episode or evaluation.
  A final evaluation of the final and best models on 20 episodes (seeds
  10042-10061) also gave 0 of 20 deliveries, reward -1.00, 100 steps.
  Requested pickups in training: 26 of 2,000 episodes (1.3%) for both scales,
  with no upward trend (0.4-3.6% per 250 episodes). Training took 216 s and
  214 s.
- Per action (training episodes, undiscounted): mean shaping +0.0048
  (scale 2) and +0.0118 (scale 5), mean cost 0.054 in the first 10% of
  episodes (exploration) and 0.014 in the last 10%.
- Observation: The greedy first action raised the potential in only 2 of 20
  (scale 2) and 1 of 20 (scale 5) evaluation start states. In the start
  state of seed 10043 the drone stands on the requested shelf: picking it up
  pays about +3 to +4 shaping at scale 5 in one step, yet
  Q(TOGGLE_LOAD) = 0.22 < Q(LEFT) = 0.31; the values are nearly flat
  (0.1-0.5 across actions). Correction (see the next run): this is not a
  failure to fit the one-step reward. With potential-based shaping the
  shaped Q(s, a) equals the unshaped Q(s, a) - Phi(s), so the gap between
  actions in a state is unchanged; the immediate shaping for a pickup is
  offset by the lower potential-adjusted value of the next state unless a
  delivery follows.
- Verdict: failure (no delivery in training or evaluation) for both scales.

## One drone, K = 1, N = 100, shaping 2, faster DQN updates

- Run: `runs/one-drone-dqn-k1-n100-shaping2-fast-updates`; as the shaping 2
  run above (K = 1, N = 100, `--normalize-obs`, `--shaping-scale 2`, cost
  scale 1, 200,000 steps, seed 42), with `--target-update-interval 1000`
  (library default 10,000) and `--train-freq 1` (default 4). Learning rate
  and exploration unchanged. This was the last tuning step of the one-drone
  stage.
- Question: Do more frequent gradient and target-network updates let DQN
  learn from the shaping?
- Result: No delivery in any of the 2,000 training episodes or in any
  evaluation; the final evaluation of the final and best models on 20
  episodes (seeds 10042-10061) gave 0 of 20 deliveries, reward -1.00, 100
  steps. Requested pickups in training: 42 of 2,000 episodes (2.1%; 1.2-2.8%
  per 250 episodes, no trend). Training took 420 s (216 s with the default
  updates).
- Per action (training episodes): mean shaping +0.0046 to +0.0047, mean cost
  0.055 (first 10% of episodes) and 0.014 (last 10%).
- TOGGLE_LOAD check: in the natural start state of seed 10043 (on a
  requested shelf) the greedy action is NOOP (Q 0.25) and Q(TOGGLE_LOAD) =
  0.24, not the highest. With the drone placed on a requested shelf in each
  of the 20 evaluation seeds and 4 directions, TOGGLE_LOAD had the highest Q
  in 13 of 80 states, mean Q(TOGGLE_LOAD) - best other -0.005 (default
  updates: 7 of 80, -0.026). By the shaping property above, these values are
  consistent with a policy that never delivers: a pickup is worth more only
  once deliveries after it are in the replay data, and none were.
- Verdict: failure (no delivery in training or evaluation).

## Final setting, seeds 42, 43, 44

- Runs: `runs/one-drone-dqn-k1-n100-shaping2` (seed 42, reused),
  `runs/one-drone-dqn-k1-n100-shaping2-seed43`,
  `runs/one-drone-dqn-k1-n100-shaping2-seed44`. One drone, K = 1, N = 100,
  `--normalize-obs`, `--shaping-scale 2`, cost scale 1, 200,000 steps,
  default DQN settings (target update interval 10,000, train frequency 4; the
  seed 42 config predates these options and used the same defaults).
- Question: Is the outcome of the final setting the same across seeds?
- Evaluation: final and best models, greedy, 20 episodes on seeds
  10042-10061 for every run (the checkpoint evaluations during training use
  seed + 10,000 as before). A training episode counts as a requested pickup
  when the drone carried a requested shelf at the end of any step.

| Seed | Evaluation deliveries, final / best model (of 20) | Training deliveries (2,000 episodes) | Episodes with a requested pickup | Training time |
|---|---|---|---|---|
| 42 | 0 / 0 | 0 | 26 (1.30%) | 216 s |
| 43 | 0 / 0 | 0 | 35 (1.75%) | 321 s |
| 44 | 0 / 0 | 0 | 38 (1.90%) | 319 s |
| Mean ± std (n = 3) | 0 ± 0 | 0 ± 0 | 1.65% ± 0.31 | |

- Result: every evaluation episode of every model: reward -1.00, 100 steps,
  no blocked move (a NOOP or turn at 0.01 per step). Seeds 43 and 44 ran in
  parallel with three other trainings, so their times are not comparable
  with seed 42. The standard deviation is the sample standard deviation.
- Verdict: failure for all three seeds (no delivery in training or
  evaluation). The seed 42 result is not an outlier.

## Rule-based reference policy

- Runs: `runs/rule-one-drone-k1-n100`, `runs/rule-one-drone-k3-n500`,
  `runs/rule-two-drones-k3-n500`; `rule_policy.py`, no training.
- Policy: each drone goes to the nearest requested shelf that no drone
  carries and picks it up, carries it to the nearest goal cell (the delivery
  happens on arrival), then puts the delivered shelf down in the nearest
  empty storage cell (not a highway, no stationary shelf), because a drone
  must be empty to pick up the next request. Distances and paths come from
  the same fewest-actions search as the shaping (forward moves, quarter
  turns, layer changes; a loaded drone cannot enter a shelf cell at ground
  level); among the actions that shorten the path by one, the cheapest is
  taken. With two drones, decisions are made in drone order: a shelf, goal
  or storage cell chosen by drone 1 is not chosen by drone 2, and a move of
  drone 2 into drone 1's next cell, or a swap with drone 1, becomes NOOP.
- Evaluation: same environment and episode statistics as the RL runs, cost
  scale 1, no shaping, no observation change; 20 episodes, seeds
  10042-10061. Reward is the environment reward. Steps per delivery count
  from the episode start or the previous delivery.

| Setting | Deliveries | Successful episodes | Steps to first delivery | Steps per delivery | Episode length | Reward (mean ± std) | Blocked moves per episode |
|---|---|---|---|---|---|---|---|
| 1 drone, K = 1, N = 100 | 20 of 20 | 20 of 20 | 18.2 | 18.2 | 18.2 | 9.20 ± 0.22 | 0 |
| 1 drone, K = 3, N = 500 | 60 of 60 | 20 of 20 | 18.2 | 26.6 | 79.7 | 26.47 ± 0.67 | 0 |
| 2 drones, K = 3, N = 500 | 55 of 60 | 18 of 20 | 15.3 | 14.7 | 89.9 | 11.06 ± 44.85 | 49.2 |

- Observation (two drones): the 18 successful episodes took 44.3 steps on
  average with reward 25.99 ± 0.62. The other two (seeds 10046 and 10049)
  are deadlocks: the drones meet head-on in adjacent cells on the same
  layer, each heading for the other's cell. Drone 2 waits by the priority
  rule, so drone 1's move is blocked on every remaining step (498 and 484
  blocked moves; 0 and 1 deliveries; reward -129.6 and -117.1). The rule as
  defined has no way out of this state; a sidestep or layer change for the
  waiting drone would be a change to the policy.
- Comparison: with one drone, K = 1, N = 100, the rule policy delivers in
  every evaluation episode within about 18 steps; no RL run in this log
  delivered in that setting (see the seed repetitions above).

## Template for the next run

```text
Run / output folder:
Question:
Settings changed from the baseline:
Training steps and seed:
Evaluation results (deliveries, success rate, reward):
Observations and next question:
```
