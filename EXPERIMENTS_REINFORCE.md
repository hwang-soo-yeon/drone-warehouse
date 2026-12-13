# REINFORCE experiment log

Record the idea, settings, and results of each REINFORCE training run here.
The run configurations are in `runs/` and can be committed. Generated models,
CSV logs and TensorBoard logs are ignored by Git and need separate backup if
needed. DQN runs are logged in [EXPERIMENTS_DQN.md](EXPERIMENTS_DQN.md).

## Shared setup

- Environment: tiny warehouse, centralized policy over joint actions
  (`train_reinforce.py`); the environment and wrappers are imported from
  `train.py`, so they match the DQN runs.
- Actions: seven per drone; no action masking.
- Episode: target K = 3 deliveries, maximum N = 500 steps, two active requests.
- Rewards: individual rewards summed for the team, including action costs
  (0.01 for no-op, turning and loading, 0.05 forward, 0.15 ascend/descend,
  0.20 extra per blocked move, +10 per delivery). `--cost-scale` (in both
  `train.py` and `train_reinforce.py`, stored as `cost_scale`) multiplies the
  action and blocked-move costs; 1 is the environment default, 0 leaves only
  the delivery reward. The environment code is unchanged.
- Optional inputs and rewards (both scripts, wrappers in `training_wrappers.py`,
  stored in `config.json`; off unless stated):
  - `--normalize-obs`: each observation entry is divided by its own upper
    bound (layout maps 1; x and y by grid width/height - 1; z 1; direction 3;
    shelf ID by the shelf count; carrier ID by the drone count; step counter by
    N; delivery counter by K). The observation space declares one shared bound
    (500) for all entries, which would squeeze positions into 0-0.02, so it is
    not used directly. Entries equal to -1 mean "limit switched off" (here the
    inactivity counter); they are constant in a run and are kept at -1.
  - `--shaping-scale c`: potential-based shaping F = gamma Phi(s') - Phi(s)
    with the training gamma, summed over drones; Phi(s') = 0 on termination,
    the real next state on truncation. Per drone, with d-hat = BFS distance /
    d_max (d_max = (rows - 1) + (cols - 1) + 1 = 20 on the tiny map, clipped
    to 1): unloaded, Phi = c (0 - d-hat to the nearest requested shelf);
    carrying a requested shelf, Phi = c (1 - d-hat to the nearest goal cell);
    carrying an unrequested shelf, Phi = -c. The BFS counts cell moves and
    layer changes and follows the movement rules (a loaded drone cannot enter
    a stationary shelf's cell at ground level; layer changes only where no
    stationary shelf stands). Evaluation `reward` excludes shaping;
    `shaped_reward` includes it.
- Shaping distance (from these runs on): d is the fewest actions to the
  target over states (x, y, layer, direction): forward moves, quarter turns
  and layer changes each count one; the ground detour and shelf-cell rules
  are unchanged. d_max = 22, the largest such distance from any state to any
  ground cell on the shelf-free tiny map (loaded paths with all shelves in
  place reach at most 17, so clipping is rare). One action closer raises Phi
  by c / 22; staying in place changes the shaped reward by
  (gamma - 1) Phi = +0.01 c d-hat for an unloaded drone (Phi <= 0).
- Policy: MLP with two hidden layers of 64 ReLU units and a softmax over the
  joint actions; Adam, learning rate 0.001.
- Update: one update per finished episode with
  loss = -sum_t gamma^t (G_t - b_t) log pi(a_t|s_t), gamma = 0.99.
  b_t is a per-time-step exponential moving average of earlier episodes'
  returns (rate 0.05), held constant in the loss. When the step budget ends
  mid-episode, that partial episode is not used for an update.
- Seed: 42. Checkpoint evaluation uses five fixed seeds starting at 10042,
  every 10,000 environment steps, as for DQN. The evaluation policy
  (`greedy` = most probable action, `sample` = drawn from the policy, reseeded
  per episode) is stored as `eval_policy` in each `config.json`.
- Logs: `episodes.csv` (every training episode), `evaluations.csv` (every
  checkpoint: reward, length, deliveries, blocked moves, success, training
  seconds) and TensorBoard, all indexed by environment steps. From the K = 1
  runs on, both files also record `requested_pickup` (a drone carried a
  requested shelf during the episode), and `episodes.csv` records the shaping
  share of the returns: `shaping_G0` and `env_G0` (G^F_0 and G^E_0, where
  G^F_t is the discounted return of the shaping terms alone and
  G^E_t = G_t - G^F_t), their mean absolute values over the episode, and
  `shaping_end_term` = gamma^T Phi(s_T), the only action-dependent part of the
  shaping in the loss.
- Versions for the runs below: PyTorch 2.14.1 (CPU), Python 3.10.10. The DQN
  runs used PyTorch 2.8.0; each `config.json` records `torch_version` (and,
  from the 200,000-step baseline on, `python_version` and `gamma`).

## One-drone short run

- Run: `runs/one-drone-reinforce-short`; one drone, 50,000 steps (100
  episodes), greedy evaluation.
- Idea: Before a full 200,000-step run, check whether REINFORCE produces any
  delivery at all with one drone.
- Settings changed from the shared setup: training steps 50,000 instead of the
  DQN default 200,000.
- Result: No delivery in any of the 100 training episodes or in any
  evaluation. Every greedy evaluation averaged reward -5.00, 500 steps, zero
  blocked moves, 0% success; training took 23 s. Re-evaluating the final
  policy with sampled actions on the same seeds also gave zero deliveries
  (reward -5.00 to -5.12).
- Observation: The training return rose from -12.4 (first episode, 17
  blocked moves) to about -5, and the mean policy entropy fell from 1.18 to
  about 0.8 (uniform: 1.95). The greedy policy turns LEFT in place every step,
  the cheapest way to spend 500 steps. For comparison, a uniform random policy
  delivered in 1 of 100 episodes of 500 steps (93 of them picked up a shelf),
  so with episodes as the update unit a delivery is rarely seen before the
  policy settles on cheap actions.
- Next question: to be decided (e.g. a longer run, a lower learning rate, or an
  entropy bonus to keep exploring).

## One-drone baseline (DQN conditions)

- Run: `runs/one-drone-reinforce`; one drone, K = 3, N = 500, 200,000 steps
  (400 episodes), seed 42, greedy evaluation, cost scale 1.
- Idea: Record REINFORCE under the same conditions as the DQN one-drone
  baseline (`runs/one-drone-dqn`) with the current settings.
- Settings changed from the shared setup: none.
- Result: All 20 evaluations averaged zero deliveries, 0% success, reward
  -5.00, zero blocked moves and 500 steps. No delivery in any of the 400
  training episodes. Training took 92 s. Sampled re-evaluation of the final
  policy on seeds 10042-10046 also gave zero deliveries and reward -5.00.
- Observation: Blocked moves per training episode fell from 3.5 (episodes
  1-50) to 0.0 (episodes 351-400) and the return from -6.48 to -5.00. The
  policy entropy stayed near 0.66-0.80, but only among actions costing 0.01:
  the drone stays at its start cell (0, 7) for the whole episode. DQN under
  the same conditions also had zero evaluation deliveries (final reward -5).
- Next question: Is the cost design the reason, or are deliveries too rare to
  be found? Repeat with all costs set to zero.

## One-drone diagnostic without costs

- Run: `runs/one-drone-reinforce-no-cost`; one drone, K = 3, N = 500,
  200,000 steps (400 episodes), seed 42, greedy evaluation, cost scale 0.
- Idea: Separate the two possible causes of the baseline failure: the action
  costs push the policy to stand still, or deliveries are too rare to be found
  at all. With every cost at zero the only reward is +10 per delivery, so
  standing still is no longer preferred.
- Settings changed from the shared setup: `--cost-scale 0` (action and
  blocked-move costs zero; delivery reward +10 unchanged).
- Result: No delivery in any of the 400 training episodes, so the number of
  training deliveries did not increase. All 20 evaluations averaged reward 0,
  zero deliveries, zero blocked moves and 500 steps; 0% success. Training took
  121 s.
- Observation: Every return was 0, so G_t - b_t = 0 and every loss was
  exactly 0; the final weights are identical to the initial ones and the
  entropy stayed at 1.30. Blocked moves stayed at about 16 per training
  episode, so the drone did move around. The initial policy is not uniform:
  the elapsed-step input (0-499, unnormalized, as for DQN) dominates the
  logits, and NOOP rises from 0.19 at step 0 to 0.82 at step 499 while
  FORWARD falls from 0.13 to 0.00. A uniform random policy delivered in 2 of
  400 episodes (0.5%) with the same budget.
- Conclusion: Removing the costs does not help, because no delivery is ever
  sampled and REINFORCE then has no learning signal at all. The cost design
  makes the baseline settle on standing still, but the underlying cause is
  that a first delivery is too rare under the initial policy.
- Next question: to be decided.

## One-drone baseline with normalized observations

- Run: `runs/one-drone-reinforce-normalized`; baseline conditions (one drone,
  K = 3, N = 500, 200,000 steps, seed 42, cost scale 1, greedy evaluation)
  with `--normalize-obs`.
- Idea: Remove the bias of the untrained policy toward NOOP late in the
  episode, caused by the unnormalized elapsed-step input.
- Settings changed from the shared setup: `--normalize-obs`.
- Initial policy (seed 42 initialization, evaluation seeds 10042-10044):
  unnormalized, step 0 NOOP 0.19 / FORWARD 0.13 (entropy 1.93) and step 499
  NOOP 0.82 / FORWARD 0.00 (entropy 0.65); normalized, every action
  0.13-0.17 at both step 0 and step 499 (entropy 1.94; uniform 1.95).
- Result: No delivery in any of the 400 training episodes; all 20
  evaluations averaged reward -5.00, zero deliveries, zero blocked moves, 500
  steps, 0% success. Training took 98 s.
- Observation: Exploration lasted longer than in the unnormalized baseline:
  episodes 1-50 had entropy 1.73 (baseline 0.73) and 50.1 blocked moves per
  episode (baseline 3.5). The policy still converged to standing still
  (episodes 351-400: entropy 0.70, return -5.02, no blocked moves).
- Conclusion: Normalization fixes the input bias but not the lack of a
  delivery signal.

## One-drone baseline with normalization and shaping

- Run: `runs/one-drone-reinforce-normalized-shaping`; baseline conditions
  with `--normalize-obs --shaping-scale 1`.
- Idea: Give a dense signal toward requested shelves and goal cells without
  changing which policy is optimal (potential-based shaping), so that
  REINFORCE learns to approach a delivery before ever completing one.
- Settings changed from the shared setup: `--normalize-obs`,
  `--shaping-scale 1`.
- Result: No delivery in any of the 400 training episodes, so training
  deliveries did not increase. All 20 evaluations averaged unshaped reward
  -5.00, zero deliveries, zero blocked moves, 500 steps, 0% success. Training
  took 183 s (the BFS adds about 85 s).
- Observation: As with normalization alone, exploration was high at first
  (episodes 1-50: entropy 1.76, 53 blocked moves) and then the policy
  settled (episodes 351-400: entropy 0.49, unshaped return about -5.2, shaped
  return about -4.2). Sampling 20 episodes, the policy picked up a requested
  shelf in 2 episodes at initialization and in 1 after training.
- Explanation: With Monte Carlo returns, shaping telescopes:
  sum_k gamma^(k-t) F_k = gamma^(T-t) Phi(s_T) - Phi(s_t). The -Phi(s_t)
  term does not depend on the action, so it adds variance but no expected
  gradient. The remaining term, multiplied by the gamma^t weight of the loss,
  is gamma^T Phi(s_T) for every t, and gamma^T = 0.99^500 = 0.0066. Under the
  current loss and N = 500, potential-based shaping therefore gives REINFORCE
  almost no directional signal. A bootstrapped method such as DQN receives
  F at each step instead.
- Next question: Does shortening the episode bring the shaping signal back?

## One drone, K = 1, N = 100, normalized

- Run: `runs/one-drone-reinforce-k1-n100`; one drone, K = 1, N = 100,
  200,000 steps (2,000 episodes), seed 42, cost scale 1, `--normalize-obs`,
  greedy evaluation.
- Idea: Shorter episodes give five times more updates for the same step
  budget, and with N = 100 gamma^N = 0.37 instead of 0.0066, so shaping (next
  run) can contribute. This run is the reference without shaping.
- Settings changed from the shared setup: K = 1, N = 100, `--normalize-obs`.
- Result: No delivery in any of the 2,000 training episodes. All 20
  evaluations averaged zero deliveries, reward -1.00, 100 steps, 0% success.
  Requested pickups in training: 33 of 2,000 episodes (1.7%), falling from
  3.2% in the first 250 episodes to 0.4-1.2% later. Training took 102 s.
- Observation: The policy became nearly deterministic (entropy 0.99 in the
  first 250 episodes, 0.09 at the end) and stands still (return -1.00 =
  100 x 0.01).

## One drone, K = 1, N = 100, normalized, shaping

- Run: `runs/one-drone-reinforce-k1-n100-shaping`; as above with
  `--shaping-scale 1`.
- Idea: Check whether the shaping signal reaches the policy update when the
  episode is short.
- Settings changed from the shared setup: K = 1, N = 100, `--normalize-obs`,
  `--shaping-scale 1`.
- Result: No delivery in any of the 2,000 training episodes; all 20
  evaluations averaged zero deliveries, unshaped reward -1.00, 100 steps, 0%
  success. Requested pickups in training: 11 of 2,000 episodes (0.5%): 2.4%
  in the first 250 episodes, 0% after 75,000 steps. Training took 209 s.
- Shaping share of the return (means per 25,000 steps): mean |G^F_t| was
  0.20 in the first 25,000 steps and 0.09-0.10 later, against mean |G^E_t|
  0.68 and then 0.37 (about 25-30% of the unshaped return's size). The
  action-dependent end term gamma^T Phi(s_T) averaged -0.15 at first and
  about -0.09 later (N = 500: at most 0.0066 in size). The signal is
  therefore present with N = 100. G^F_0 settled at about +0.16, which is
  (gamma^100 - 1) Phi(s_0) for a drone that does not move.
- Observation: Entropy fell faster than without shaping (0.01 after 50,000
  steps, against 0.17) and the policy stood still. At scale 1 one cell
  closer raises the potential by 0.05, the same as the forward cost, so
  approaching a shelf earns at most about +0.01 per step over standing
  still, while the turns it needs cost the same as waiting (see the DQN shaping
  run in [EXPERIMENTS_DQN.md](EXPERIMENTS_DQN.md)).
- Uniform random policy with the same 200,000-step budget (one drone):
  episodes with a delivery 2 of 2,000 (K = 1, N = 100), 3 of 1,000
  (K = 1, N = 200), 4 of 400 (K = 1, N = 500), 4 of 400 (K = 3, N = 500);
  requested pickups 4.5%, 7.1%, 9.5% and 7.0% of episodes. The number of
  deliveries reached by chance per step budget hardly depends on N.
- Next question: to be decided (final K and N for the DQN/REINFORCE
  comparison).

## One drone, K = 1, N = 100, normalized, shaping 2 and 5

- Runs: `runs/one-drone-reinforce-k1-n100-shaping2`,
  `runs/one-drone-reinforce-k1-n100-shaping5`; one drone, K = 1, N = 100,
  200,000 steps (2,000 episodes), seed 42, cost scale 1, `--normalize-obs`,
  `--shaping-scale 2` or `5`, greedy evaluation. K = 1, N = 100 is the
  comparison condition for the one-drone stage.
- Idea: With the action-count distance (turns included), one action closer
  is worth 0.091 (scale 2) or 0.227 (scale 5), more than the forward cost
  0.05; at N = 100 the shaping reaches the update (gamma^N = 0.37).
- Result (both scales): No delivery in any training episode or evaluation.
  A final evaluation of the final and best models on 20 episodes (seeds
  10042-10061) gave 0 of 20 deliveries, reward -1.00, 100 steps. Requested
  pickups in training: 27 of 2,000 episodes (1.4%, up to 5.2% between
  50,000 and 75,000 steps, then 0%) for scale 2 and 8 of 2,000 (0.4%, 0%
  after 25,000 steps) for scale 5. Training took 151 s and 150 s.
- Shaping share of the return: scale 2, mean |G^F_t| 0.41 falling to 0.21
  against mean |G^E_t| 0.68 then 0.37; end term gamma^T Phi(s_T) about -0.3
  then -0.2. Scale 5, mean |G^F_t| 0.92 falling to 0.55 (larger than the
  unshaped part, 0.37); end term about -0.8 then -0.5.
- Per action (training episodes, undiscounted): mean shaping +0.0052
  (scale 2) and +0.012 to +0.014 (scale 5), mean cost 0.020 (first 10% of
  episodes) and 0.010 (last 10%, NOOP or turns only).
- Observation: The policies became deterministic (entropy 0.00 after
  100,000 steps for scale 2, 0.01 for scale 5) and stand still. Standing
  still is paid by the shaping itself: with Phi <= 0 for an unloaded drone,
  each step in place adds (gamma - 1) Phi = +0.01 c d-hat, which at scale 5
  and d-hat above 0.2 exceeds the 0.01 action cost; the positive mean
  shaping per action in the last 10% of episodes is this term. In the
  discounted return it telescopes, but it also makes the -Phi(s_t) part of
  every return larger, and the time-step baseline does not remove this
  state-dependent part.
- Verdict: failure (no delivery in training or evaluation) for both scales.
- Next question: Does a state-value baseline remove the state-dependent
  variance?

## One drone, K = 1, N = 100, shaping 2, state-value baseline

- Run: `runs/one-drone-reinforce-k1-n100-shaping2-value`; as the shaping 2
  run above (K = 1, N = 100, `--normalize-obs`, `--shaping-scale 2`, cost
  scale 1, 200,000 steps, seed 42, greedy evaluation) with
  `--baseline value`: b(s_t) from an MLP (two hidden layers of 64 ReLU
  units) fitted to G_t by mean squared error, one Adam step per episode with
  the policy's learning rate, held constant in the policy loss (Sutton &
  Barto 2018, section 13.4). The moving-average baseline remains the default
  (`--baseline moving-average`). This was the last tuning step of the
  one-drone stage.
- Idea: A state-dependent baseline can absorb the -Phi(s_t) part of the
  shaped returns that the time-step baseline leaves in.
- Result: No delivery in any of the 2,000 training episodes or in any
  evaluation; the final evaluation of the final and best models on 20
  episodes (seeds 10042-10061) gave 0 of 20 deliveries, reward -1.00, 100
  steps. Requested pickups in training: 9 of 2,000 episodes (0.4%; 2.4% in
  the first 250 episodes, then 0-0.8%). Training took 152 s.
- Shaping share of the return: mean |G^F_t| 0.35 then about 0.21, against
  mean |G^E_t| 0.98 then 0.37; end term gamma^T Phi(s_T) -0.34 then about
  -0.21. Per action: mean shaping +0.0044 to +0.0053, mean cost 0.030 (first
  10% of episodes) and 0.010 (last 10%).
- Observation: The policy became deterministic faster than with the
  moving-average baseline (entropy 0.02 after 50,000 steps, against 0.41) and
  stands still. Without a delivery in the data, the value network only
  learns the returns of not delivering, so the baseline cannot reward the
  rare approach toward a shelf.
- Verdict: failure (no delivery in training or evaluation).

## Final setting, seeds 42, 43, 44

- Runs: `runs/one-drone-reinforce-k1-n100-shaping2` (seed 42, reused),
  `runs/one-drone-reinforce-k1-n100-shaping2-seed43`,
  `runs/one-drone-reinforce-k1-n100-shaping2-seed44`. One drone, K = 1,
  N = 100, `--normalize-obs`, `--shaping-scale 2`, cost scale 1, 200,000
  steps, moving-average baseline (the seed 42 config predates `--baseline`
  and used the same default), greedy evaluation.
- Question: Is the outcome of the final setting the same across seeds?
- Evaluation: final and best models, 20 episodes on seeds 10042-10061 for
  every run (the checkpoint evaluations during training use seed + 10,000 as
  before). A training episode counts as a requested pickup when the drone
  carried a requested shelf at the end of any step.

| Seed | Evaluation deliveries, final / best model (of 20) | Training deliveries (2,000 episodes) | Episodes with a requested pickup | Final entropy | Training time |
|---|---|---|---|---|---|
| 42 | 0 / 0 | 0 | 27 (1.35%) | 0.0003 | 151 s |
| 43 | 0 / 0 | 0 | 36 (1.80%) | 0.0002 | 194 s |
| 44 | 0 / 0 | 0 | 7 (0.35%) | 0.0002 | 196 s |
| Mean ± std (n = 3) | 0 ± 0 | 0 ± 0 | 1.17% ± 0.74 | | |

- Result: every evaluation episode of every model: reward -1.00, 100 steps,
  no blocked move. All three policies became deterministic and stand still,
  as described for seed 42 above; requested pickups in the last 10% of
  training episodes were 0%, 2% and 0%. Seeds 43 and 44 ran in parallel with
  three other trainings, so their times are not comparable with seed 42.
  The standard deviation is the sample standard deviation.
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

## Uniform random policy with and without action masking

- Script: `random_policy.py`; results in `runs/random-policy/*.json`.
- Question: How much does action masking alone change how often a delivery
  happens by chance? This is the exploration that `train_reinforce.py
  --action-mask` starts from (equal logits = uniform over valid actions).
- Policy: off = uniform over all joint actions (7 per drone); on = uniform
  over the joint actions that `CentralizedWarehouse.action_masks()` marks
  valid (row-major product of the per-drone masks). Environment as for the RL
  runs: cost scale 1, no shaping, no observation change. Episode i uses
  reset seed 42 + i; actions come from a NumPy generator seeded with 42. The
  earlier uniform-random numbers above used unrecorded seeds, so only the
  rates are comparable, not individual episodes.
- Budget: about 200,000 steps per setting, as before; K = 1, N = 100 also
  with 20,000 episodes, because counts of 1-3 cannot separate the two.
  Intervals are 95% Wilson intervals of the share of episodes with at least
  one delivery; total deliveries count every delivery (they differ only when
  an episode has more than one, which happened once: two drones, mask on).

| Setting | Episodes | Mask | Episodes with ≥ 1 delivery | Total deliveries | Rate of episodes with ≥ 1 delivery (95% CI) | Requested pickup | Blocked moves per episode | Invalid actions drawn | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| 1 drone, K = 1, N = 100 | 2,000 | off | 1 | 1 | 0.05% (0.01-0.28) | 4.1% | 19.9 | 32.6% | -9.53 |
| 1 drone, K = 1, N = 100 | 2,000 | on | 3 | 3 | 0.15% (0.05-0.44) | 5.0% | 0.0 | 0% | -4.09 |
| 1 drone, K = 1, N = 100 | 20,000 | off | 11 | 11 | 0.06% (0.03-0.10) | 4.3% | 19.8 | 32.6% | -9.52 |
| 1 drone, K = 1, N = 100 | 20,000 | on | 28 | 28 | 0.14% (0.10-0.20) | 5.1% | 0.0 | 0% | -4.07 |
| 1 drone, K = 1, N = 200 | 1,000 | off | 3 | 3 | 0.30% (0.10-0.88) | 6.7% | 39.7 | 33.0% | -19.03 |
| 1 drone, K = 1, N = 200 | 1,000 | on | 5 | 5 | 0.50% (0.21-1.17) | 8.4% | 0.0 | 0% | -8.20 |
| 1 drone, K = 1, N = 500 | 400 | off | 4 | 4 | 1.00% (0.39-2.54) | 9.8% | 99.0 | 33.5% | -47.41 |
| 1 drone, K = 1, N = 500 | 400 | on | 5 | 5 | 1.25% (0.54-2.89) | 11.5% | 0.0 | 0% | -20.59 |
| 1 drone, K = 3, N = 500 | 400 | off | 6 | 6 | 1.50% (0.69-3.23) | 11.8% | 100.3 | 33.6% | -47.77 |
| 1 drone, K = 3, N = 500 | 400 | on | 6 | 6 | 1.50% (0.69-3.23) | 10.2% | 0.0 | 0% | -20.61 |
| 2 drones, K = 3, N = 500 | 400 | off | 12 | 12 | 3.00% (1.72-5.17) | 17.5% | 199.6 | 55.5% | -95.41 |
| 2 drones, K = 3, N = 500 | 400 | on | 13 | 14 | 3.25% (1.91-5.48) | 22.0% | 1.8 | 0% | -41.76 |

- Result: no episode with K = 3 reached all three deliveries; with K = 1 a
  delivery episode is a success. The unmasked rates match the earlier
  measurement (2 of 2,000, 3 of 1,000, 4 of 400, 4 of 400). With the same
  budget the masked and unmasked intervals overlap in every setting. With
  20,000 episodes (K = 1, N = 100) masking raises the delivery rate from
  0.06% to 0.14% (11 vs 28; two-proportion z = 2.72, p = 0.006), about 2.5
  times, which is still about one delivery per 700 episodes.
- Observation: with one drone, masking removes every blocked move (the mask
  covers all single-drone blocking causes); with two drones 1.8 per episode
  remain, from drone-drone conflicts that the mask leaves to the
  environment. About a third of uniform single-drone actions (55% of joint
  two-drone actions) are invalid, so masking more than halves the costs (mean
  reward -4.1 instead of -9.5 at N = 100).
- Conclusion: masking makes random exploration cheaper and somewhat more
  productive, but chance deliveries stay rare (well under 1% of episodes at
  K = 1, N = 100), so on its own it is unlikely to give REINFORCE a learning
  signal; it is a complement to shaping rather than a substitute.

## Final setting with action masking, seeds 42, 43, 44

- Runs: `runs/one-drone-reinforce-k1-n100-shaping2-mask-seed42`,
  `-seed43`, `-seed44`. Same as the final setting above (one drone, K = 1,
  N = 100, `--normalize-obs`, `--shaping-scale 2`, cost scale 1, 200,000
  steps, moving-average baseline, greedy evaluation) plus `--action-mask`.
- Question: Does masking alone let REINFORCE find a delivery in the final
  setting? (Random policy: masking raises the chance delivery rate from
  0.06% to 0.14% of episodes, see above.)
- Evaluation: final and best models, 20 episodes on seeds 10042-10061, with
  the mask applied, as for the unmasked seeds.

| Seed | Evaluation deliveries, final / best model (of 20) | Training deliveries (2,000 episodes) | Episodes with a requested pickup | Final entropy | Training time |
|---|---|---|---|---|---|
| 42 | 0 / 0 | 0 | 30 (1.50%) | 0.0051 | 334 s |
| 43 | 0 / 0 | 0 | 10 (0.50%) | 0.0031 | 336 s |
| 44 | 0 / 0 | 0 | 40 (2.00%) | 0.0000 | 327 s |
| Mean ± std (n = 3) | 0 ± 0 | 0 ± 0 | 1.33% ± 0.76 | | |

- Result: every evaluation episode of every model: reward -1.00, 100 steps,
  no blocked move. The policies became deterministic and stand still, as
  without masking (unmasked: 1.17% ± 0.74 requested pickups). Requested
  pickups were 5-5.5% of episodes in the first tenth of training and 0% in
  the last tenth for all seeds. The three runs trained in parallel with each
  other and with other jobs, so the times are not comparable with earlier
  runs.
- Verdict: failure for all three seeds (no delivery in training or
  evaluation). Masking does not change the outcome of the final setting.

## Smaller layout: random policy with and without masking

- Layout: the warehouse can be made smaller with the constructor alone. Of
  the layout arguments only `column_height` (shelves per storage column,
  default 8) shrinks it: `shelf_rows` is already at its minimum of 1, and
  `shelf_columns` must be odd and with 1 every storage cell becomes part of
  the delivery queue (reset fails with no shelves). No change to `rware/`;
  `train.make_env` passes `column_height` when a config sets it (older
  configs build the same tiny layout), and `train_reinforce.py` and
  `random_policy.py` gained `--column-height`.

| `column_height` | Grid (rows x columns) | Shelves | Observation size |
|---|---|---|---|
| 8 (tiny, current) | 11 x 10 | 32 | 357 |
| 4 | 7 x 10 | 16 | 213 |
| 2 | 5 x 10 | 8 | 141 |

- Measurement: as in the random-policy section above: one drone, K = 1,
  N = 100, 2,000 episodes (about 200,000 steps), reset seeds 42 + i, action
  seed 42; results in `runs/random-policy/ch*.json`. The current-layout rows
  are repeated from above.

| Layout | Mask | Episodes with ≥ 1 delivery | Total deliveries | Rate of episodes with ≥ 1 delivery (95% CI) | Requested pickup | Blocked moves per episode | Mean reward |
|---|---|---|---|---|---|---|---|
| `column_height` 8, 20,000 episodes | off | 11 | 11 | 0.06% (0.03-0.10) | 4.3% | 19.8 | -9.52 |
| `column_height` 8, 20,000 episodes | on | 28 | 28 | 0.14% (0.10-0.20) | 5.1% | 0.0 | -4.07 |
| `column_height` 4 | off | 5 | 5 | 0.25% (0.11-0.58) | 7.0% | 19.6 | -9.47 |
| `column_height` 4 | on | 9 | 9 | 0.45% (0.24-0.85) | 9.6% | 0.0 | -4.15 |
| `column_height` 2 | off | 6 | 6 | 0.30% (0.14-0.65) | 9.0% | 19.2 | -9.38 |
| `column_height` 2 | on | 27 | 27 | 1.35% (0.93-1.96) | 12.7% | 0.0 | -4.17 |

- Result: with masking, `column_height` 2 delivers in 1.35% of episodes,
  about ten times the current layout (0.14%); the intervals do not overlap.
  `column_height` 4 with masking (0.45%) is above the current layout's
  20,000-episode interval but overlaps its 2,000-episode interval
  (0.05-0.44%). Without masking the smaller layouts are also higher
  (0.25-0.30% against 0.06%), but by less.
- Decision: `column_height` 2 is clearly higher, so masked REINFORCE was
  trained there (next section).

## Smaller layout (`column_height` 2) with action masking, seeds 42, 43, 44

- Runs: `runs/one-drone-reinforce-ch2-k1-n100-shaping2-mask-seed42`,
  `-seed43`, `-seed44`. Final setting (one drone, K = 1, N = 100,
  `--normalize-obs`, `--shaping-scale 2`, cost scale 1, 200,000 steps,
  moving-average baseline, greedy evaluation) with `--action-mask` and
  `--column-height 2`.
- Question: With deliveries about ten times as frequent by chance, does
  masked REINFORCE learn to deliver?
- Evaluation: final and best models, 20 episodes on seeds 10042-10061, mask
  applied.

| Seed | Evaluation deliveries, final / best model (of 20) | Training deliveries | Episodes with a requested pickup | Final entropy | Training time |
|---|---|---|---|---|---|
| 42 | 0 / 0 | 12 of 2,005 | 204 (10.17%) | 0.0336 | 270 s |
| 43 | 0 / 0 | 0 of 2,000 | 16 (0.80%) | 0.0326 | 271 s |
| 44 | 0 / 0 | 1 of 2,000 | 16 (0.80%) | 0.0260 | 271 s |
| Mean ± std (n = 3) | 0 ± 0 | 0.22% ± 0.33 of episodes | 3.92% ± 5.41 | | |

- Result: every evaluation episode of every model: reward -1.00, 100 steps,
  no blocked move. Seed 42 delivered in 12 training episodes, the first in
  episode 7, all in the first 30% of training (2.5%, 2.5%, 1.0% of episodes
  per tenth, then 0); its requested pickups peaked at 28.9% of episodes in
  the second tenth and fell to 3.5% in the last. Seed 44 delivered once
  (episode 52), seed 43 never. Entropy fell to about 0.03 for all seeds.
  The runs trained in parallel with each other and with other jobs.
- Observation: the smaller layout raised requested pickups and gave seed 42
  some deliveries early in training, but they did not grow: the policy
  still settled on standing still before deliveries became frequent. The
  training delivery rate of the first tenth (2.5% for seed 42) is close to
  the masked random policy's 1.35%, and the policy left that regime within
  a few hundred episodes.
- Verdict: failure for all three seeds in evaluation (no delivery). A
  smaller layout with masking is not enough for the current REINFORCE setup.

## Code base: merge with OSKAR's dqn-training branch

- From here on, runs use the branch `compass-movement`: OSKAR's
  `upstream/dqn-training` (compass actions, `--layout demo`, request
  features, uniform costs, masked DQN) with this branch merged in. The
  environment (`rware/`) is OSKAR's version, unchanged.
- `train_reinforce.py`, `random_policy.py` and `rule_policy.py` take the same
  environment options as `train.py` (`--layout`, `--action-mode`,
  `--action-cost-mode`, `--request-features`, `--start-mode`, plus
  `--cost-scale`, `--normalize-obs`, `--shaping-scale`, `--column-height`).
  The shaping distances and the rule policy have a compass mode (four direct
  moves, no turns).
- As in OSKAR's masked DQN, masking (`--action-mask`) also turns off the
  environment's extra 0.20 invalid-action penalty. The REINFORCE policy reads
  the mask from `action_masks()`; it is not part of its input (the masked DQN
  appends it to the observation and its feature extractor removes it again,
  so both networks see the same input).
- With the default options (rotation actions, tiny layout, standard costs)
  REINFORCE, DQN, random-policy and rule-policy outputs are identical to
  those before the merge for the same seeds. Masked runs with two drones
  would now report rewards without the 0.20 penalty for drone-drone blocked
  moves (the masked random policy above: 1.8 per episode).

## OSKAR's demo setting: random and rule-based reference

- Setting (as `runs/one-drone-demo-request-features` in
  [EXPERIMENTS_DQN.md](EXPERIMENTS_DQN.md), the DQN run with 80% success):
  `--layout demo` (3×3: two boxes in the top corners, one goal at the bottom
  centre, one active request), `--action-mode compass`,
  `--action-cost-mode uniform` (0.01 per action, +10 per delivery),
  `--request-features`, one drone, random starts, K = 1, N = 500.
- Random policy: `random_policy.py`, 2,000 episodes (reset seeds 42 + i,
  action seed 42); results in `runs/random-policy/demo-*.json`. Mask on also
  turns off the invalid-action penalty, as in the masked runs.
- Rule policy: `rule_policy.py --action-masking`, 20 episodes, seeds
  10042-10061, `runs/rule-demo-compass-uniform-k1-n500`; every chosen action
  was valid under the mask.

| Policy | Episodes | Episodes with ≥ 1 delivery | Rate (95% CI) | Steps | Mean length | Requested pickup | Blocked moves per episode | Invalid actions drawn | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| Random, mask off | 2,000 | 1,072 | 53.6% (51.4-55.8) | 687,445 | 343.7 | 70.5% | 108.2 | 42.9% | -27.58 |
| Random, mask on | 2,000 | 1,403 | 70.2% (68.1-72.1) | 546,367 | 273.2 | 84.0% | 0.0 | 0% | 4.28 |
| Rule-based | 20 | 20 | 100% | 117 | 5.85 | 100% | 0.0 | 0% | 9.94 |

- Result: on this map a delivery within 500 steps is common even by chance:
  the masked random policy delivers in 70% of episodes. The rule policy
  needs 5.85 steps on average (at most 4 moves to a box, one load, 3 moves
  to the goal).

## OSKAR's demo setting with REINFORCE, seeds 42, 43, 44

- Runs: `runs/one-drone-reinforce-demo-request-features-seed42`, `-seed43`,
  `-seed44`.
- Question: Does REINFORCE reach the DQN result (final model 4 of 5 on the
  checkpoint seeds) in exactly the same environment?
- Settings: environment as in the previous section with `--action-mask`;
  200,000 steps; evaluation every 5,000 steps on 5 episodes (seeds
  seed + 10,000 onwards, greedy), best model by mean evaluation reward, as for
  DQN. No shaping, no observation normalization, cost scale 1. REINFORCE as
  before: MLP 64-64, Adam 0.001, moving-average baseline, one update per
  episode.
- Evaluation: final and best models, greedy, with the mask: (a) seeds
  10042-10046, the checkpoint seeds of the DQN run (the REINFORCE runs with
  seeds 43 and 44 used 10043-10047 and 10044-10048 during training); (b) 20
  fresh seeds 100000-100019 with box 1 (top left) and box 2 (top right) as
  the initial request, as in OSKAR's fresh-seed evaluation.

| Seed | Seeds 10042-10046, final / best (of 5) | Best checkpoint | Fresh seeds, best model: box 1 / box 2 (of 20) | Fresh seeds, final model | Training episodes with a delivery | Final entropy | Training time |
|---|---|---|---|---|---|---|---|
| 42 | 0 / 3 | 175,000 steps | 20 / 0 | 0 / 0 | 264 of 639 (41.3%) | 0.17 | 312 s |
| 43 | 0 / 0 | 5,000 steps (no success at any checkpoint) | 0 / 0 | 0 / 0 | 299 of 670 (44.6%) | 1.07 | 311 s |
| 44 | 0 / 3 | 25,000 steps (5 of 5 on its seeds 10044-10048) | 20 / 0 | 0 / 0 | 242 of 619 (39.1%) | 0.15 | 308 s |
| DQN, seed 42 (OSKAR) | 4 / not reported | | | | | | |

- Result: no REINFORCE final model delivers on any evaluation seed. The best
  models of seeds 42 and 44 deliver whenever box 1 is requested (20 of 20,
  12.8-20.6 steps) and never when box 2 is requested, so they go to box 1
  regardless of the request; 3 of the 5 checkpoint seeds request box 1.
  Seed 43 never delivered in a checkpoint evaluation. Evaluation success over
  the 40 checkpoints: seed 42 at most 60% (5 checkpoints above 0, from
  165,000 steps), seed 44 100% once (25,000 steps, then at most 40%), seed 43
  always 0%.
- Observation: training episodes delivered in 39-45% of cases (per tenth of
  training: 10-64%), below the masked random policy's 70%, so the sampled
  policy did not improve over chance. In the last tenth of training the
  successful episodes took 27-30 steps on average; the others ran to the
  500-step limit. The greedy policy is worse than the sampled one: the final
  model of seed 42, for example, alternates WEST and EAST on the bottom row
  until the limit. The checkpoint seeds request box 2, 2, 1, 1, 1; the request
  flag and offset are in the input, but the best policies ignore them.
- Comparison with DQN: same environment, mask, evaluation seeds and budget;
  the DQN final model delivered on 4 of 5 seeds, REINFORCE final models on 0
  of 5 for all three seeds. See the table below for the remaining
  differences, which are all in the learning algorithm.
- Verdict: failure for all three seeds (final models), partial for the best
  checkpoints of seeds 42 and 44 (box 1 only).

| | DQN (OSKAR, `runs/one-drone-demo-request-features`) | REINFORCE (these runs) |
|---|---|---|
| Algorithm | Stable-Baselines3 masked DQN | REINFORCE, per-time-step moving-average baseline (PyTorch) |
| Updates | every 4 steps, batch 32 from a 1,000,000-step replay buffer, from step 100; target network every 10,000 steps | one Adam step per finished episode; the unfinished last episode is not used |
| Learning rate | 0.0001 (library default) | 0.001 |
| Exploration | ε-greedy, ε from 1.0 to 0.05 over the first 20,000 steps; random actions drawn from the valid ones | samples from the masked softmax policy throughout |
| Mask | Q-values of invalid actions -inf for greedy choice and learning target; mask appended to the observation and removed by the feature extractor | logits of invalid actions -inf for sampling, log π and entropy; mask not in the observation |
| Network | MLP 64-64 ReLU | MLP 64-64 ReLU |
| γ | 0.99 | 0.99 |
| Seeds | 42 | 42, 43, 44 |
| Versions | Stable-Baselines3 2.7.1, PyTorch 2.8.0 | PyTorch 2.14.1 |
| Same in both | demo layout, compass, uniform costs, no invalid-action penalty, request features, one drone, random starts, one request, K = 1, N = 500, 200,000 steps, evaluation every 5,000 steps on 5 greedy episodes from seed + 10,000, best model by mean evaluation reward; no shaping, no observation normalization, cost scale 1 | |

## OSKAR's K = 3 setting: random and rule-based reference

- Setting as `runs/one-drone-demo-request-features-k3-long` in
  [EXPERIMENTS_DQN.md](EXPERIMENTS_DQN.md) (the DQN run whose best model
  completed all three deliveries in 20 of 20 fresh-seed episodes per initial
  request box): `--layout demo`, `--action-mode compass`,
  `--action-cost-mode uniform`, masking, `--request-features`, one drone,
  random starts, one active request, K = 3, N = 500, 500,000 steps. OSKAR's
  5×5 run is not pushed yet; the comparison will be repeated on it.
- Random policy: `random_policy.py`, 2,000 episodes (about 1,000,000 steps),
  reset seeds 42 + i, action seed 42; `runs/random-policy/demo-*-k3-*.json`.
- Rule policy: `rule_policy.py --action-masking --request-boxes 1 2
  --episodes 20 --seed 100000` (the episodes of `train.py evaluate
  --request-boxes 1 2 --episodes 20 --seed 100000`; the option sets the first
  request as the evaluation does); `runs/rule-demo-compass-uniform-k3-n500-boxes`.

| Policy | Episodes | Episodes with ≥ 1 delivery | Episodes with all K = 3 deliveries | Deliveries per episode | Mean length | Blocked moves per episode | Mean reward |
|---|---|---|---|---|---|---|---|
| Random, mask off | 2,000 | 1,105 (55.2%, 95% CI 53.1-57.4) | 11 (0.55%, 0.31-0.98) | 0.65 | 499.6 | 156.6 | -41.27 |
| Random, mask on | 2,000 | 1,418 (70.9%, 68.9-72.8) | 72 (3.60%, 2.87-4.51) | 0.98 | 496.4 | 0.0 | 4.86 |
| Rule-based, box 1 / box 2 first | 20 / 20 | 20 / 20 | 20 / 20 | 3.0 | 25.9 | 0.0 | 29.74 |
| DQN best model (OSKAR), box 1 / box 2 first | 20 / 20 | 20 / 20 | **20 / 20** | 3.0 | 25-28 (on the checkpoint seeds) | | |

- Result: with masking a random policy delivers at least once in 71% of
  episodes but completes all three deliveries in only 3.6%; without masking
  0.55%. The DQN best model completes them in every evaluation episode
  (95% CI of 40 of 40: 91-100%), at least 25 times the masked random rate and
  as fast as the rule policy. The K = 3 completion rate, not "≥ 1 delivery",
  separates learned behaviour from chance on this map.

## OSKAR's K = 3 setting with REINFORCE: learning rate, entropy bonus, batch-mean baseline

- Runs (seed 42, each adds one change to the previous one):
  - A `runs/one-drone-reinforce-demo-k3-long-A-lr1e-4`: `--learning-rate
    0.0001` (as DQN; earlier runs used 0.001);
  - B `runs/one-drone-reinforce-demo-k3-long-B-lr1e-4-ent0.01`: A plus
    `--entropy-coef 0.01`;
  - C `runs/one-drone-reinforce-demo-k3-long-C-lr1e-4-ent0.01-batch8`: B plus
    `--baseline batch-mean --batch-episodes 8`.
- New options (`train_reinforce.py`): `--entropy-coef c` subtracts
  c · Σ_t H(π(·|s_t)) from each episode's loss (default 0: no bonus).
  `--batch-episodes n` collects n finished episodes per update and takes the
  mean of their losses (default 1: one update per episode, as before).
  `--baseline batch-mean` sets b_t to the mean of G_t over the batch's
  episodes that reached step t (n ≥ 2). With the defaults, training output
  and weights are identical to before (checked on three settings).
- Settings otherwise: environment as in the previous section, 500,000 steps,
  moving-average baseline in A and B, evaluation every 5,000 steps on 5
  greedy episodes, best model by mean evaluation reward.
- Evaluation as for DQN: `train_reinforce.py evaluate RUN --model best
  --request-boxes 1 2 --episodes 20 --seed 100000` (greedy, mask applied;
  `train.py evaluate` loads only DQN models). In addition, the final models
  with `--policy sample` on the same seeds (the policy as it acts in
  training), and for each episode the first box picked up.

| Run | Greedy, best model: K = 3 box 1 / box 2 (of 20) | Greedy, best model: deliveries per episode, box 1 / box 2 | Best checkpoint | Sampled, final model: K = 3 box 1 / box 2 (of 20) | Sampled, final: deliveries per episode | Training: ≥ 1 delivery, whole run / last tenth | Training: K = 3, whole run / last tenth | Entropy, first / last tenth (max) | Time |
|---|---|---|---|---|---|---|---|---|---|
| A: lr 0.0001 | 0 / 0 | 0 / 0 | 5,000 steps | 6 / 2 | 1.50 / 1.20 | 77.8% / 89.0% | 24.7% / 28.4% | 0.91 / 1.06 (1.09) | 675 s |
| B: A + entropy 0.01 | 0 / 0 | 1.0 / 0 | 135,000 steps | 8 / 9 | 2.05 / 2.15 | 78.3% / 95.3% | 24.0% / 35.8% | 1.15 / 1.31 (1.43) | 697 s |
| C: B + batch-mean, 8 episodes | 0 / 0 | 0 / 0 | 5,000 steps | 9 / 7 | 2.20 / 1.80 | 50.7% / 89.2% | 8.2% / 33.3% | 1.04 / 1.37 (1.38) | 650 s |
| Masked random policy | | | | | 0.98 | 70.9% | 3.6% | | |
| DQN best model (OSKAR) | 20 / 20 | 3.0 / 3.0 | 390,000 steps | | | | | | |

- Result (greedy, as evaluated for DQN): no run completed K = 3 in any of
  the 40 episodes. Every checkpoint evaluation of every run had 0% success;
  the highest mean was 0.6 deliveries (B at 135,000 steps). For A and C the
  best model is the first checkpoint (all checkpoints scored about -5).
- Result (training and sampled policy): the policy did learn. In the last
  tenth of training, 28-36% of episodes completed all three deliveries,
  8-10 times the masked random policy (3.6%), and 89-95% delivered at least
  once (random: 71%). Sampled from the final models, 8 (A), 17 (B) and 16 (C)
  of 40 evaluation episodes completed K = 3, but slowly: 309-332 steps on
  average, against 25-28 for DQN and the rule policy.
- Entropy: with learning rate 0.0001 the policy no longer collapses (most
  earlier runs at 0.001 ended below 0.2); A stays at 0.9-1.1 per tenth. The
  entropy bonus keeps it higher (B, C: about 1.3-1.4 in the second half).
- Same box regardless of the request: mostly yes. Greedy final models of B
  and C pick up box 1 first in 20 of 20 episodes for both initial requests
  (A: box 1 in 12 and 14 of 20). Greedy best models: B box 1 first in 18 and
  20 of 20, A and C pick up nothing or box 1. The greedy final models of A
  and B then repeat TOGGLE_LOAD on a box cell (pick up, put down) until the
  limit: 4,487-4,981 loads in 20 episodes of 500 steps (C: 1,631-2,130).
  The sampled policies also ignore the request
  for the first choice: box 1 first in 65-75% of episodes, with the same
  split for both requests (A 15/5, B 13/7, C 14/6). The request flag and
  offset are in the input but do not decide which box the policy goes to.
- Effect of each change (one seed each, so a first indication only):
  - lower learning rate (A): removes the entropy collapse and gives a
    sampled policy far above chance, but its most probable action is a
    loop;
  - entropy bonus (B): more completions late in training (35.8% against
    28.4%) and twice as many sampled completions (17 against 8 of 40); the
    greedy best model delivers once when box 1 is requested;
  - batch-mean baseline (C): slower start (no K = 3 completion before 60% of
    training, since 8 episodes give one update), then similar to B (33.3% in
    the last tenth, 16 of 40 sampled); no gain over B within 500,000 steps.
- Verdict: failure against the DQN evaluation (0 of 40 for all runs). The
  gap is between the sampled policy, which learned to deliver, and its
  argmax, which does not: REINFORCE optimizes the stochastic policy, and here
  its most probable action at each state is not a path to the requested box.
  Next question: evaluate the sampled policy as the main measure, or find
  why the greedy one loops (for example, which states make TOGGLE_LOAD the
  most probable action).

## OSKAR's K = 3 setting with REINFORCE: setting B for 1,000,000 steps, seeds 42, 43, 44

- Evaluation standard from here on: for REINFORCE the main measure is the
  sampled policy (`--policy sample`, the policy as it is trained); greedy
  results are always reported next to it. DQN stays greedy.
- New option: `train_reinforce.py --best-by sample` keeps as best model the
  checkpoint with the highest mean reward of the sampled policy, evaluated
  on `--sample-eval-episodes` episodes (default 20; seeds seed + 10000 + i,
  the same as the greedy checkpoint evaluation). Results go to
  `evaluations_sample.csv`. The default (`--best-by eval`) keeps the old
  behaviour; training is identical either way (tested).
- Why 1,000,000 steps: the 500,000-step run B was still improving at the
  end. Over the second half, the K = 3 rate rose by 3.5 percentage points
  per 100 episodes (linear fit on 100-episode windows, p = 0.007); third
  quarter 28.8%, last quarter 35.2% (p = 0.12). The mean length of
  successful episodes stayed at 355-378 steps, and entropy fell slightly.
- Runs: `runs/one-drone-reinforce-demo-k3-1m-B-seed{42,43,44}`, arguments in
  `runs/k3-1m-args.txt`: environment as before, `--learning-rate 0.0001
  --entropy-coef 0.01 --best-by sample --sample-eval-episodes 20`,
  1,000,000 steps, moving-average baseline.
- Evaluation: `train_reinforce.py evaluate RUN --model best --request-boxes
  1 2 --episodes 20 --seed 100000`, with `--policy sample` and greedy
  (logs `runs/eval-k3-1m-seed*-best-*.log`). Per episode I also recorded
  the first box picked up and the actions taken.

| Seed | Sampled, best: K = 3 box 1 / box 2 (of 20) | Sampled: deliveries per episode, box 1 / box 2 | Sampled: first pickup is the requested box, box 1 / box 2 (of 20) | Sampled: mean length of successful episodes, box 1 / box 2 | Greedy, best: K = 3 box 1 / box 2 | Greedy: first box picked up | Best checkpoint (sampled checkpoint success) |
|---|---|---|---|---|---|---|---|
| 42 | **10 / 13** | 2.30 / 2.40 | 14 / 6 | 307 / 353 | 0 / 0 | box 1 in 40 of 40 | 485,000 (80%) |
| 43 | **3 / 5** | 1.55 / 1.80 | 8 / 8 | 251 / 397 | 0 / 0 | box 1 or 2, 9/11 and 5/15 | 410,000 (40%) |
| 44 | **11 / 12** | 2.20 / 2.55 | 9 / 11 | 313 / 272 | 0 / 0 | box 2 in 40 of 40 | 790,000 (85%) |
| All | **54 / 120 (45%)** | | 37 / 120 | | 0 / 120 | | |
| B, 500,000 steps (final, sampled) | 8 / 9 | 2.05 / 2.15 | | 309-332 | 0 / 0 (best) | | |
| Masked random policy | 3.6% | 0.98 | | | | | |
| DQN best model (OSKAR) | | | | | 20 / 20 | | 390,000 |

Training curves (tenths of training):

| Seed | K = 3 rate, tenths 1 → 10 | Mean length of K = 3 episodes, tenths 3 → 10 | Entropy, tenths 1 → 10 |
|---|---|---|---|
| 42 | 3 23 26 31 42 32 32 28 39 43% | 355 363 368 363 352 338 358 336 | 1.19 1.41 1.36 1.34 1.31 1.33 1.30 1.34 1.35 1.33 |
| 43 | 1 8 14 11 17 29 32 22 12 14% | 406 402 385 367 374 359 351 370 | 1.23 1.46 1.44 1.45 1.37 1.37 1.42 1.43 1.45 1.46 |
| 44 | 0 0 22 42 48 43 47 53 53 56% | 344 345 320 313 320 334 314 308 | 0.90 1.05 1.22 1.14 1.11 1.08 1.09 1.08 1.09 1.10 |

- Result (sampled, main measure): the best models complete all three
  deliveries in 54 of 120 evaluation episodes (45%; seeds 42 and 44:
  23 of 40 each, seed 43: 8 of 40). That is about 12 times the masked
  random policy (3.6%), but still far from DQN (40 of 40) and slow: a
  successful episode takes 250-400 steps, against 25-28 for DQN and the rule
  policy.
- Result (greedy): 0 of 120. The greedy best models repeat TOGGLE_LOAD
  on one box cell for almost the whole episode: 8,576-9,968 of the 10,000
  actions in 20 episodes.
- The request still does not decide the first pickup. Sampled, the first
  box picked up is the requested one in 37 of 120 episodes (31%, below the
  50% of a random choice between the two boxes). The split hardly depends on
  the request: seed 42 takes box 1 first in 14 of 20 episodes for both
  requests. Greedy, seeds 42 and 44 always go to the same box (1 and 2).
- Curves: seed 44 kept improving to the end (K = 3 rate 56% in the last
  tenth, successful episodes 344 → 308 steps). Seed 42 has been flat at
  30-43% since the middle. Seed 43 peaked at 32% and fell back to 14%.
  Entropy stays at 1.1-1.5 (log 8 ≈ 2.08): the policy remains broad, which
  explains both the slow sampled episodes and the gap to its argmax.
- Verdict: twice as many training steps improved the sampled policy
  (seeds 42 and 44: 23 of 40, against 17 of 40 after 500,000 steps), but
  it varies a lot between seeds and the greedy policy still fails. The
  policy completes deliveries largely by trial and error, without using the
  request. This is the setting used for the barrier layout below.

## Barrier layout (two full shelf rows): random and rule-based reference

- Layout proposed by OSKAR, not in upstream yet, built with the
  environment's `layout` argument only (new `--layout-string`; environment
  code unchanged):

  ```text
  XXX    row 0: shelves 1-3
  ...    row 1
  XXX    row 2: shelves 4-6
  ...    row 3
  .g.    row 4: goal at (1, 4)
  ```

  Shelf rows 0 and 2 span the whole width. A loaded drone cannot enter a
  shelf cell at ground level, so a shelf from row 0 reaches the goal only by
  ASCEND, flying over row 2 at z = 1, and DESCEND. Shelves in row 2 can be
  carried straight down.
- Settings as the 3×3 K = 3 runs: `--action-mode compass`,
  `--action-cost-mode uniform`, masking, `--request-features`, one drone,
  random starts, one active request, K = 3, N = 500
  (`runs/barrier-env-args.txt`).
- New options: `rule_policy.py --ground-only` plans without ASCEND/DESCEND
  (the drone waits when no ground path exists). Each episode records its
  requests with the shelf's row at request time, because delivered shelves
  are put back in another free storage cell (rows 0 and 2 only) and an ID
  does not fix the row (`requests_by_row` in the summaries;
  `random_policy.py --by-request`). Defaults are unchanged: the earlier
  random and rule outputs reproduce exactly.
- Random policy: 2,000 episodes, seeds as before;
  `runs/random-policy/barrier-*.json`. Rule policy: `--request-boxes 1 2 3 4
  5 6 --episodes 20 --seed 100000`; `runs/rule-barrier-*-boxes`.

| Policy | Episodes | Episodes with ≥ 1 delivery | Episodes with all K = 3 deliveries | Deliveries per episode | Mean length | Blocked moves per episode | Mean reward |
|---|---|---|---|---|---|---|---|
| Random, mask off | 2,000 | 367 (18.4%, 95% CI 16.7-20.1) | 0 (0%) | 0.19 | 500.0 | 160.3 | -46.58 |
| Random, mask on | 2,000 | 512 (25.6%, 23.7-27.6) | 1 (0.05%) | 0.28 | 500.0 | 0.0 | -2.22 |
| Rule-based, first request box 1 / 2 / 3 (row 0) | 20 each | 20 each | 20 each | 3.0 | 37.7 / 35.1 / 37.7 | 0.0 | 29.6 |
| Rule-based, first request box 4 / 5 / 6 (row 2) | 20 each | 20 each | 20 each | 3.0 | 30.7 / 28.2 / 30.6 | 0.0 | 29.7 |
| Rule-based ground only, first request box 1-3 (row 0) | 60 | 0 | 0 | 0.0 | 500 | 0.0 | -5.00 |
| Rule-based ground only, first request box 4-6 (row 2) | 60 | 60 | 21 (7 per box) | 1.85 | 333 | 0.0 | 15.17 |

Requests by the row of the requested shelf (all requests of the episodes,
including the one made after the last delivery, which is never served):

| Policy | Row 0 requested / delivered | Row 2 requested / delivered |
|---|---|---|
| Random, mask off | 1,195 / 140 (11.7%) | 1,188 / 243 (20.5%) |
| Random, mask on | 1,308 / 231 (17.7%) | 1,247 / 324 (26.0%) |
| Rule-based | 222 / 150 | 258 / 210 |
| Rule-based ground only | 117 / **0** | 114 / 111 |

- Result: the ground-only rule policy never delivers a row-0 shelf (0 of
  117 requests); every row-2 request it reaches is delivered (the 3 open
  ones are requests made after the third delivery). Each of its 99 failed
  episodes ends waiting on a row-0 request; it completes K = 3 only when the
  three requests happen to be in row 2 (21 of 60 episodes starting with a
  row-2 request). The full rule policy completes every episode, with about
  7 more steps when the first request is in row 0 (the layer changes and the
  longer path). So the map does require flying over a shelf row.
- Chance is much lower than on the 3×3 map: with masking a random policy
  delivers at least once in 25.6% of episodes (3×3: 70.9%) and completes
  K = 3 once in 2,000 (3×3: 3.6%). It also delivers row-0 shelves less
  often than row-2 shelves (17.7% against 26.0% with masking).

## Barrier layout with K = 1: random and rule-based reference

- Same layout and settings as above, but K = 1 (`--target-deliveries 1`,
  `runs/barrier-k1-env-args.txt`): an episode succeeds with one delivery of
  the requested shelf, so a learner sees many more successful episodes.
- Random policy: 2,000 episodes as before,
  `runs/random-policy/barrier-compass-uniform-k1-*.json`. Rule policy:
  `--request-boxes 1 2 3 4 5 6 --episodes 20 --seed 100000`,
  `runs/rule-barrier-*-k1-n500-boxes`. Rows are those of the first (and
  only served) request. (`random_policy.py` now records a custom layout and
  adds `first_request_by_row` with `--by-request`; before, the summary said
  layout "tiny". The K = 3 numbers above are unchanged by the rerun.)

| Policy | Success, first request in row 0 (shelves 1-3) | Success, first request in row 2 (shelves 4-6) | Success, all | Mean length | Mean reward |
|---|---|---|---|---|---|
| Random, mask off | 138 / 1,012 (13.6%, 95% CI 11.7-15.9) | 220 / 988 (22.3%, 19.8-25.0) | 358 / 2,000 (17.9%) | 451 | -41.88 |
| Random, mask on | 187 / 1,012 (18.5%, 16.2-21.0) | 320 / 988 (32.4%, 29.5-35.4) | 507 / 2,000 (25.4%) | 429 | -1.75 |
| Rule-based | 60 / 60 (10.9, 9.5, 11.2 steps for boxes 1, 2, 3) | 60 / 60 (6.0, 4.6, 6.3 steps) | 120 / 120 | 8.1 | 9.92 |
| Rule-based ground only | **0 / 60** | 60 / 60 (as above) | 60 / 120 | 253 | 2.47 |

- Result: one delivery takes the rule policy about 5 more steps when the
  shelf is in row 0 (up, over row 2, down). Ground only, it never delivers a
  row-0 shelf and is unchanged on row 2. A random policy with masking
  succeeds in 18.5% of the row-0 episodes, so ASCEND-over-the-row paths do
  occur by chance, a little over half as often as row-2 deliveries.

## Barrier layout with REINFORCE, K = 3: setting B, 1,000,000 steps, seed 42

- Run `runs/one-drone-reinforce-barrier-k3-1m-B-seed42`: environment as in
  the barrier K = 3 reference (`runs/barrier-env-args.txt`), training as
  setting B above (`--learning-rate 0.0001 --entropy-coef 0.01 --best-by
  sample --sample-eval-episodes 20`), 1,000,000 steps.
- Evaluation: `train_reinforce.py evaluate RUN --model best --request-boxes
  1 2 3 4 5 6 --episodes 20 --seed 100000`, sampled and greedy (all six
  boxes instead of 1 and 2, so both shelf rows are covered; logs
  `runs/eval-barrier-k3-1m-best-*.log`). From the action records: ASCEND
  while carrying a shelf, steps carrying a shelf at z = 1 above a
  stationary shelf ("flyover steps"), and crossings, where a carried shelf
  goes from row ≤ 1 over row 2 to row ≥ 3, the move a row-0 delivery needs.

| Policy | K = 3, first request in row 0 / row 2 (of 60) | Deliveries per episode, row 0 / row 2 | Loaded ASCEND | Flyover steps | Crossings (episodes) |
|---|---|---|---|---|---|
| Sampled, best (675,000 steps) | 0 / 0 | 0.30 / 0.17 | 6,079 | 6,481 | 468 (119 of 120) |
| Greedy, best | 0 / 0 | 0 / 0 | 7,456 | 15 | 10 (10) |
| Masked random policy (2,000 episodes) | 0 / 1 of 2,000 | 0.28 overall | | | |

- Training: 2,000 episodes, 2 with all three deliveries; at least one
  delivery in 24.4% (last half 29-35% per tenth), 0.26 deliveries per
  episode. The masked random policy: 25.6% and 0.28. Entropy rose from 1.26
  to about 1.49 and stayed there. Sampled checkpoint evaluations never
  completed K = 3.
- Result: failure. The policy is no better than a random one with masking.
  It flies a carried shelf over row 2 often (the sampled policy crosses in
  119 of 120 episodes), but not as part of a delivery sequence: 0.2-0.3
  deliveries per episode. Three deliveries in a row on this map are too rare
  by chance (1 in 2,000) to give REINFORCE a learning signal. Next: K = 1.

## Barrier layout with REINFORCE, K = 1: setting B, 500,000 and 1,000,000 steps, seed 42

- Runs: `runs/one-drone-reinforce-barrier-k1-500k-B-seed42` and
  `runs/one-drone-reinforce-barrier-k1-1m-B-seed42`, environment
  `runs/barrier-k1-env-args.txt`, training as setting B. Both were started
  together. With one update per episode, the first 500,000 steps of the
  1,000,000-step run are the 500,000-step run (episodes.csv identical
  except for time over all 1,163 episodes of the shorter run), so the 1M
  run is its continuation.
- Why continue: at 500,000 steps the success rate was still rising over the
  second half (+2.3 percentage points per 100 episodes, p = 0.04), though
  the last 40% alone was flat (p = 0.65).
- Evaluation and action measures as for K = 3 (boxes 1-6, 20 episodes each,
  seed 100000; logs `runs/eval-barrier-k1-*-best-*.log`).

| Model | Success, first request in row 0 (of 60) | Success, row 2 (of 60) | Success per box 1-6 | Mean length of successful episodes | Loaded ASCEND | Flyover steps | Crossings (episodes) | Successes with a crossing |
|---|---|---|---|---|---|---|---|---|
| 500k, best (445,000), sampled | 13 (21.7%) | 17 (28.3%) | 3 5 5 7 5 5 | 149-275 | 4,245 | 6,100 | 480 (115) | 26 |
| 500k, best, greedy | **7** (11.7%) | 2 (3.3%) | 1 6 0 2 0 0 | 12-210 | 6,036 | 40 | 40 (40) | 7 |
| 1M, best (755,000), sampled | 11 (18.3%) | 24 (40.0%) | 4 3 4 7 6 11 | 126-258 | 3,670 | 7,364 | 710 (114) | 29 |
| 1M, best, greedy | 0 | 9 (15.0%) | 0 0 0 2 7 0 | 10-62 | 7,929 | 494 | 13 (11) | 0 |
| Masked random policy (2,000 episodes) | 18.5% | 32.4% | | | | | | |
| Rule-based | 100% | 100% | | 4.6-11.2 | | | | |

Training (tenths, 1M run): success 8.9 15.7 17.4 29.7 30.5 24.6 26.3 27.1
27.1 26.7%; mean length of successful episodes 125 → 156-211 steps; entropy
1.30 → 1.49-1.51. Sampled checkpoint success 24-37% per tenth.

- Result: the sampled policy is not better than the masked random policy.
  At 500,000 steps: 30 of 120 (random 25.4%, p = 0.93). At 1,000,000: 35
  of 120 (p = 0.34). Row 0: 11 of 60 against random 18.5%. Training
  success has been flat at 25-30% since 40% of the run, which is the random
  rate. Successful episodes got longer, not shorter.
- ASCEND and flying over shelves: yes, but mostly undirected. The sampled
  policies carry a shelf over row 2 in about 95% of episodes (114-115 of
  120). Every row-0 success includes such a crossing (it is the only way
  to the goal: 13 of 13 at 500k, 11 of 11 at 1M). Greedy, the 500,000-step model delivered a row-0 shelf in
  7 of 60 episodes, each with a crossing. The 1M greedy model delivered
  none; of its 55,693 actions, 13,173 are TOGGLE_LOAD and 27,117
  ASCEND or DESCEND (going up and down in place).
- The request does not decide where the drone goes: the distribution of
  the first box picked up is about the same for every requested box (1M
  sampled: box 6 or 4 first in 12-13 of 20 for every request).
- Example for the presentation: the shortest successful row-0 episode of
  the 500k best model, greedy (box 2 requested, seed 100006; full CSV
  `runs/one-drone-reinforce-barrier-k1-500k-B-seed42/trace-top-row-best-greedy.csv`;
  a 69-step sampled example of the 1M model is in that run's
  `trace-top-row-best-sample.csv`). The goal is (1, 4); shelf 5 stands at
  (1, 2).

| Step | Action | x | y | z | Carrying | Above shelf |
|---|---|---|---|---|---|---|
| 0 | (start) | 1 | 1 | 0 | | |
| 1 | NORTH | 1 | 0 | 0 | | |
| 2 | TOGGLE_LOAD | 1 | 0 | 0 | 2 | |
| 3 | TOGGLE_LOAD | 1 | 0 | 0 | | |
| 4 | TOGGLE_LOAD | 1 | 0 | 0 | 2 | |
| 5 | TOGGLE_LOAD | 1 | 0 | 0 | | |
| 6 | TOGGLE_LOAD | 1 | 0 | 0 | 2 | |
| 7 | ASCEND | 1 | 0 | 1 | 2 | |
| 8 | SOUTH | 1 | 1 | 1 | 2 | |
| 9 | SOUTH | 1 | 2 | 1 | 2 | 5 |
| 10 | SOUTH | 1 | 3 | 1 | 2 | |
| 11 | SOUTH | 1 | 4 | 1 | 2 | |
| 12 | DESCEND | 1 | 4 | 0 | 2 | (delivered) |

  The drone picks up shelf 2, puts it down and picks it up again twice
  (steps 2-6, the TOGGLE_LOAD habit seen on the 3×3 map), then ascends,
  flies over shelf 5 and descends onto the goal. The rule policy needs 8
  steps for this trip.
- Verdict: on this map REINFORCE (setting B) learns no more than masking
  gives a random policy, at K = 1 as at K = 3. The flight over the shelf row
  occurs, but by chance rather than as a learned plan.

## Why REINFORCE failed on the 3×3 map: implementation check and setting

OSKAR pointed out that on a map as simple as 3×3, ignoring the request and
a greedy success of 0 more likely mean an implementation or setting problem
than a limit of REINFORCE. Steps of the check:

1. **Implementation (CartPole-v1).** `checks/cartpole_reinforce.py` runs the
   same `PolicyNetwork`, sampling call, `discounted_returns`, baselines,
   `episode_loss` and update order on CartPole-v1. With the defaults
   (learning rate 0.001, moving-average baseline, one update per episode)
   the mean return over 100 episodes passed 450 after 394, 403 and 395
   episodes (seeds 42, 43, 44) and stayed near 500. Without the γ^t
   factor in the loss: 294-347 episodes. With learning rate 0.0001 and
   entropy 0.01 (setting B), it did not reach 450 within 2,000 episodes
   (best 376-392). No bug in the REINFORCE code.
2. **Inputs, no training (`checks/request_input_check.py`).** Same seed,
   request box 1 or 2: the start position is the same, and the
   observation differs in three entries: both shelves' request flags (by
   1) and the request offset dx (by 1). So the request reaches the policy.
   Without `--normalize-obs`, which these runs left off as the DQN does,
   the elapsed-step counter enters as 0-500 (mean about 220). Its share of
   the first layer (mean |x| times weight-column norm) is 165-200, against
   0.1-0.45 for the request entries. The first-layer weight columns had a
   norm of about 0.7 for every input, the level at initialization (about
   0.75), so the first layer had barely changed. Changing only the request
   moved the best models' action distribution by a KL of 0.0001-0.0003 at
   the start state and 0.00004-0.001 along trajectories (0.4-1.8% of the
   probability mass).
3. **Setting against DQN.**

| | DQN (OSKAR, 3×3 K = 3) | REINFORCE (setting B) |
|---|---|---|
| γ | 0.99 | 0.99 |
| Network | MLP 38-64-64-8, ReLU (SB3 default) | MLP 38-64-64-8, ReLU, softmax (same) |
| Observation | raw (no normalization) | raw (same) |
| Optimizer | Adam 0.0001, gradient clipping 10 | Adam 0.0001, no clipping |
| Updates in 500,000 steps | about 125,000 (every 4 steps, batches of 32) | 1,068 (one per episode) |
| Uses of each transition | about 8 (replay buffer) | 1 |
| Loss | Huber TD error | -Σ_t γ^t (G_t - b_t) log π, summed over steps |

   REINFORCE made about 117 times fewer updates, and the γ^t factor gives
   steps after t = 300 less than 5% weight.
4. **Easiest version: 3×3, K = 1, request fixed to box 1** (new
   `--request-box`), 200,000 steps, seed 42, greedy evaluation on box 1:

| Variant | Best model, greedy | Final model, greedy | End of training |
|---|---|---|---|
| a: setting B | 20 / 20 | 0 / 20 | sampled 81-90% success, entropy 1.35; holding the shelf, the argmax is TOGGLE_LOAD (p = 0.24), so it drops it again |
| b: learning rate 0.001 | 20 / 20 | 0 / 20 | learned the 6-step path, collapsed at 181,000 steps to TOGGLE_LOAD with probability 1.0; entropy 0, no recovery |
| c: 0.001, entropy 0.01, normalized advantages, no γ^t | 20 / 20 | 0 / 20 | slow and unstable (43% in the last tenth) |
| d: c + `--normalize-obs` | 20 / 20 | **20 / 20** | 99-100% from the first tenth, 6.2 steps; greedy 100% at 32 of 40 checkpoints |

5. **3×3, K = 3 again (seed 42, 500,000 steps), greedy evaluation as for
   DQN** (`--request-boxes 1 2 --episodes 20 --seed 100000`). New options:
   `--normalize-advantages` standardizes G_t - b_t over each update batch;
   `--no-discount-weight` drops γ^t from the loss (defaults unchanged:
   identical CSVs and weights).

| Run | Learning rate | Entropy | Normalized advantages | Normalized observation | γ^t in loss | Greedy K = 3, box 1 / box 2 (best; final) | Greedy length | First pickup is the requested box (greedy) | Training K = 3, last tenth |
|---|---|---|---|---|---|---|---|---|---|
| 5a `runs/rf-3x3-k3-5a-lr1e-3-ent-normadv` (discarded setting) | 0.001 | 0.01 | yes | no | yes | 0 / 0; 0 / 0 | | 24 of 40 | 14.7% |
| B + normalized obs `runs/rf-3x3-k3-B-normobs` | 0.0001 | 0.01 | no | yes | yes | 0 / 0; 0 / 0 | | | 20.4% |
| lr + normalized obs `runs/rf-3x3-k3-lr1e-3-normobs` (the final setting, see below) | 0.001 | 0 | no | yes | yes | **20 / 20; 20 / 20** | 26.2 / 25.6 | 40 of 40 | 100% |
| 5b `runs/rf-3x3-k3-5b-normobs` (seed 42; discarded setting) | 0.001 | 0.01 | yes | yes | yes | **20 / 20; 20 / 20** | 26.2 / 25.6 | 40 of 40 | 100% |
| 5b, seed 43 `runs/rf-3x3-k3-5b-normobs-seed43` (discarded setting) | 0.001 | 0.01 | yes | yes | yes | **20 / 20; 20 / 20** | 26.2 / 25.6 | 40 of 40 | 97.1% |
| 5b, seed 44 `runs/rf-3x3-k3-5b-normobs-seed44` (discarded setting) | 0.001 | 0.01 | yes | yes | yes | **20 / 20; 20 / 20** | 26.2 / 25.6 | 40 of 40 | 100% |
| 5c `runs/rf-3x3-k3-5c-normobs-nodw` (discarded setting) | 0.001 | 0.01 | yes | yes | no | **20 / 20; 20 / 20** | 26.2 / 25.6 | 40 of 40 | 100% |
| DQN best model (OSKAR) | | | | | | 20 / 20 | 25-28 | | |
| Rule-based | | | | | | 20 / 20 | 25.9 | | |

- **Discarded setting: `--normalize-advantages` with one episode per
  update** (5a, 5b, 5c above). With `--batch-episodes 1` the option
  standardizes G_t - b_t within a single episode, so every episode gets
  mean advantage 0 and the signal whether the episode as a whole went well
  or badly is removed; only the ordering of steps inside the episode is
  left. It happened not to matter on the 3×3 map (the run without it
  succeeds as well), but on the barrier map it stops learning (see the
  barrier section below). The runs are kept for the record; the results and
  the figure below use the final setting (learning rate 0.001, normalized
  observations, no entropy bonus, no advantage normalization).
- Result: with normalized observations and learning rate 0.001, REINFORCE
  solves the 3×3 K = 3 task as DQN does: greedy 40 of 40 for both best and
  final models, on three seeds, about 26 steps (the rule policy's 25.9),
  and the first box picked up is always the requested one (all 60
  pickups per initial request are requested boxes for seed 42). Training
  completes K = 3 in 69-89% of the episodes of the first tenth and in
  97-100% from the second tenth on. These are tenths of the episodes, not
  of the steps: failing episodes last 500 steps and successful ones about 26,
  so the first tenth of the episodes covers the first 174,000-247,000 steps.
  Counted in 10,000-step bins, every bin is at 95% or more from 110,000-
  220,000 steps on (5b seeds: 180,000, 220,000, 180,000). Entropy falls to
  0.01-0.06. The sampled policy also succeeds in 40 of 40 (33-46 steps).
- Both changes are needed. Learning rate 0.001 without normalization (5a)
  fails; normalization with learning rate 0.0001 (B) fails (entropy stays
  at 1.52, the policy hardly moves in 1,030 updates). Entropy bonus and
  normalized advantages are not needed here (the run without both
  succeeds too), and dropping γ^t makes no difference (5c).
- Cause: not a code bug. The raw observation includes counters up to 500
  next to 0/1 flags. With one update per episode (about 1,000 in 500,000
  steps) a policy gradient does not learn to use the small inputs; DQN,
  with about 125,000 updates on replayed data, does. Normalizing every
  entry to [-1, 1] (the existing `--normalize-obs`, used in all tiny-map
  runs before the merge) removes this.
- Earlier results affected: every REINFORCE run since the merge with
  OSKAR's branch, where `--normalize-obs` was switched off to match the DQN
  settings: "OSKAR's demo setting with REINFORCE" (K = 1, seeds 42-44),
  the K = 3 runs A, B and C, setting B for 1,000,000 steps (seeds 42-44),
  and both barrier-layout runs (K = 3 and K = 1). Their conclusions
  ("greedy fails", "the request does not decide the first pickup",
  "no better than random on the barrier map") describe that setting, not
  REINFORCE. Not affected: the tiny-map runs before the merge (normalized
  observations, learning rate 0.001), and the random and rule-based
  references. Next: rerun the barrier layout with normalized observations
  and learning rate 0.001.

## Learning curves on the 3×3 K = 3 map: REINFORCE against DQN

- OSKAR's DQN runs are in the repository as `config.json` only (no
  `episodes.csv`, `evaluations.csv` or TensorBoard logs), so their curves
  cannot be overlaid directly. I reran his command
  (`train.py train --layout demo ... --total-timesteps 500000
  --exploration-fraction 0.04 --eval-freq 5000 --record-every 25`, as in
  EXPERIMENTS_DQN.md) with seeds 42, 43 and 44:
  `runs/dqn-repro-demo-k3-long-seed{42,43,44}`.
- Reproduction check (best model, `train.py evaluate --request-boxes 1 2
  --episodes 20 --seed 100000`): seed 42: 20 / 20 and 20 / 20, best
  checkpoint at 445,000 steps (OSKAR: 390,000, also 20 / 20 and 20 / 20;
  SB3 runs are not bit-identical across machines). Seed 43: 20 / 20 and
  20 / 20 (best at 265,000). Seed 44: 0 / 20 and 0 / 20; none of its 100
  checkpoint evaluations reached 100%.
- Figure `figures/k3-3x3-reinforce-vs-dqn.png` (script
  `checks/plot_k3_curves.py`), x-axis environment steps for both:
  REINFORCE with the final setting (`runs/rf-final-3x3-k3-seed{42,43,44}`,
  see "Final REINFORCE setting" below) and the DQN reruns. Top: share of
  training episodes that completed K = 3, per 10,000-step bin (REINFORCE
  samples its policy, DQN acts ε-greedily with ε = 0.05 after 20,000
  steps). Bottom: greedy checkpoint evaluations, 5 episodes every 5,000
  steps.

![REINFORCE against DQN on the 3×3 K = 3 map](figures/k3-3x3-reinforce-vs-dqn.png)

- Result: the first greedy checkpoint with 5 of 5 successes comes at
  175,000-250,000 steps for REINFORCE and 225,000-235,000 for DQN (DQN seed
  44 never reaches one). REINFORCE seeds 42 and 43 then stay at 95-100% in
  training until the end; seed 44 collapses at about 315,000 steps (its last
  successful training episode) and does not recover, as the K = 1 run with
  learning rate 0.001 did. Greedy checkpoints at 100%: REINFORCE 64, 46 and
  19 of 100; DQN 22, 30 and 0 of 100.

## OSKAR's barrier layout (`--layout barrier`, rear requests): settings and references

- Our barrier runs above used `--layout-string "XXX\n...\nXXX\n...\n.g."`
  (six boxes, any box requestable). OSKAR's pushed layout differs, so the
  REINFORCE runs below use his settings, taken from his `config.json` and
  EXPERIMENTS_DQN.md ("Longer barrier run"):

| | Ours (before) | OSKAR's (used below) |
|---|---|---|
| Map | `XXX / ... / XXX / ... / .g.`, 6 boxes | `X.X / ... / XXX / ... / .g.`, 5 boxes (`--layout barrier`) |
| Requests | any box | `--request-pool 1 2`: only the two rear boxes, the next request is the other rear box |
| Drones, K, N | 1, 3, 500 | 1, 3, 500 |
| Starts, actions, costs | random, compass, uniform | same |
| Masking, request features | on, on | on, on (`--task-target-features` off) |
| DQN training | | 1,000,000 steps, exploration fraction 0.02, seed 42 |

- Evaluation: requesting a box outside the pool raises an error, so the
  evaluation uses boxes 1 and 2 only (`--request-boxes 1 2 --episodes 20
  --seed 100000`, greedy), not boxes 1-6. Both boxes are in the top row.
- References, 2,000 episodes for random (seed 42), 40 for the rule policy
  (boxes 1 and 2, 20 each):

| Policy | K = 1 success | K = 3 success | Length of successes |
|---|---|---|---|
| Random, no mask | 16.4% | 0 of 2,000 | |
| Random, masked | 23.3% | 0 of 2,000 | |
| Rule-based | 40 / 40 | 40 / 40 | 11.1 (K = 1), 47.1 (K = 3) |
| Rule-based, `--ground-only` | 0 / 40 | 0 / 40 | |

  With boxes in all of row 2, a drone that never flies cannot deliver: every
  success needs to carry a box over the middle row.

## OSKAR's barrier layout with REINFORCE, K = 1: which setting

- 500,000 steps, seed 42, all with normalized observations; greedy
  evaluation of best and final models on boxes 1 and 2 (20 episodes each).
  Run folders `runs/rf-oskar-barrier-k1-v{1..7}-*`.

| Variant | Learning rate | Entropy | Normalized advantages | Episodes per update | Best, box 1 / box 2 | Final, box 1 / box 2 | Best checkpoint | Checkpoints at 100% |
|---|---|---|---|---|---|---|---|---|
| v1 | 0.001 | 0 | no | 1 | **20 / 20** (11.1 steps) | 0 / 20 | 325,000 | 29 of 100 |
| v2 (discarded setting) | 0.001 | 0 | yes | 1 | 0 / 0 | 0 / 0 | | 0 |
| v3 (discarded setting) | 0.001 | 0.001 | yes | 1 | 0 / 0 | 0 / 0 | | 0 |
| v4 | 0.001 | 0.01 | no | 1 | 20 / 20 (58.5 steps) | 0 / 0 | 430,000 | 1 |
| v5 | 0.0003 | 0 | no | 1 | 0 / 0 | 0 / 0 | | 0 |
| v6 | 0.001 | 0 | yes | 8 | 20 / 0 | 0 / 0 | 390,000 | 0 |
| v7 | 0.001 | 0.01 | yes | 8 | 0 / 14 | 0 / 0 | 445,000 | 0 |

- v2 and v3 deliver only by chance in training (228 of 1,146 and 106 of 1,072
  episodes, 20% and 10%, against 23% for the masked random policy) and never in greedy evaluation; v2's entropy stays at 1.40-1.53
  per tenth (uniform over the valid actions), v3's dips to 0.73 and returns
  to 1.43. With one episode per update, `--normalize-advantages`
  gives every episode mean advantage 0, and on this map, where almost all
  early episodes fail with the same return, nothing is left to learn from.
  This is why the option is marked as a discarded setting everywhere.
  With 8 episodes per update (v6, v7) it standardizes across episodes and
  learns something, but no checkpoint reaches 5 of 5 and the best models
  succeed for one of the two boxes only.
- Learning rate 0.0003 does not learn in 500,000 steps; the entropy bonus
  (v4) gives longer paths and does not prevent the late collapse.
- v1 is the setting kept: the same as the final 3×3 setting (learning rate
  0.001, normalized observations, no entropy bonus, no advantage
  normalization).

## OSKAR's barrier layout with REINFORCE, K = 3: final setting, seeds 42, 43, 44

```sh
.venv/Scripts/python.exe train_reinforce.py train --layout barrier --request-pool 1 2 \
  --action-mode compass --action-cost-mode uniform --action-mask --request-features \
  --drones 1 --start-mode random --target-deliveries 3 --max-steps 500 \
  --normalize-obs --learning-rate 0.001 --total-timesteps 1000000 --seed 42 \
  --eval-freq 5000 --eval-episodes 5 --output-dir runs/rf-oskar-barrier-k3-lr-normobs-seed42
```

- Greedy, boxes 1 and 2, 20 episodes each (`--seed 100000`):

| Seed | Best, box 1 / box 2 | Best, length | Final, box 1 / box 2 | Final, length | Best checkpoint | Checkpoints at 100% |
|---|---|---|---|---|---|---|
| 42 | 20 / 20 | 49.0 | 0 / 0 | | 680,000 | 14 of 200 |
| 43 | 20 / 20 | 47.0 | 20 / 20 | 47.0 | 645,000 | 71 of 200 |
| 44 | 20 / 20 | 49.0 | 20 / 20 | 49.0 | 735,000 | 55 of 200 |
| Rule-based | 20 / 20 | 47.1 | | | | |

- Training completes K = 3 in 24-59% of the episodes of the first tenth and
  in 99.5-100% from the second tenth on (seed 42 until its collapse: 36% in
  the last tenth); entropy falls from 1.2-1.4 to 0.03-0.06. Seed 42's last
  successful training episode ends at 761,189 steps: it collapses to an east-west loop
  on the ground (final model: 500 steps of WEST/EAST, no pickup) and does
  not recover, as the 3×3 seed 44 and the K = 1 run v1 did.
- Behaviour of the best models (greedy, 40 episodes per seed): all 60
  pickups per box are the requested box, the first pickup is always the
  requested one, and every success crosses the middle row with the box: 3
  loaded crossings from the rear rows to the goal side per episode, 5 loaded
  ASCEND actions per episode (3 towards the goal, 2 to return a delivered
  box), and 100-120 steps flying over row 2 per 20 episodes. Requests are
  always in row 0 (the pool has only rear boxes), so there is no other row to
  compare.
- Seed 43 is as short as the rule policy (46.9 / 47.2 against 47.1).
- Trace of one greedy success near the mean length (seed 43 best model,
  box 1, seed 100002, 47 steps = mean 47.0;
  `runs/rf-oskar-barrier-k3-lr-normobs-seed43/trace-best-greedy-mean.csv`).
  x is the column (0-2), y the row (0 = rear, 4 = goal row, goal at (1, 4)),
  z the height:

| Steps | Actions | Position (x, y, z) | Carrying | Request |
|---|---|---|---|---|
| 1-3 | NORTH ×3 | (0, 3, 0) → (0, 0, 0) | | 1 |
| 4 | TOGGLE_LOAD | (0, 0, 0) | 1 | 1 |
| 5-6 | SOUTH, ASCEND | (0, 1, 1) | 1 | 1 |
| 7-9 | SOUTH ×3 (over box 3 at step 7) | (0, 4, 1) | 1 | 1 |
| 10-11 | DESCEND, EAST: delivery 1 | (1, 4, 0) | 1 | 2 |
| 12-17 | NORTH, ASCEND, NORTH ×3 (over box 4), DESCEND | (1, 0, 0) | 1 | 2 |
| 18-19 | WEST, TOGGLE_LOAD: box 1 back in its cell | (0, 0, 0) | | 2 |
| 20-22 | EAST ×2, TOGGLE_LOAD | (2, 0, 0) | 2 | 2 |
| 23-28 | SOUTH, ASCEND, SOUTH ×3 (over box 5), DESCEND | (2, 4, 0) | 2 | 2 |
| 29 | WEST: delivery 2 | (1, 4, 0) | 2 | 1 |
| 30-37 | NORTH, ASCEND, NORTH ×3, DESCEND, EAST, TOGGLE_LOAD: box 2 back | (2, 0, 0) | | 1 |
| 38-40 | WEST ×2, TOGGLE_LOAD | (0, 0, 0) | 1 | 1 |
| 41-46 | SOUTH, ASCEND, SOUTH ×3 (over box 3), DESCEND | (0, 4, 0) | 1 | 1 |
| 47 | EAST: delivery 3 | (1, 4, 0) | 1 | 2 |

  Each delivered box is carried back over the middle row to its own cell
  before the next request is fetched, the route the rule policy takes.

## Final REINFORCE setting: both layouts, REINFORCE and DQN, best and final

- One REINFORCE setting for both layouts: `--normalize-obs --learning-rate
  0.001`, entropy 0, one episode per update, moving-average baseline, γ^t
  in the loss, no advantage normalization. DQN: OSKAR's commands unchanged
  (raw observations; 3×3: 500,000 steps, exploration fraction 0.04;
  barrier: 1,000,000 steps, 0.02), rerun locally with seeds 42, 43, 44
  (`runs/dqn-repro-demo-k3-long-seed*`, `runs/dqn-repro-barrier-rear-k3-long-seed*`).
  REINFORCE: `runs/rf-final-3x3-k3-seed*` (500,000 steps) and
  `runs/rf-oskar-barrier-k3-lr-normobs-seed*` (1,000,000 steps).
- All results: greedy, requested boxes 1 and 2, 20 episodes each, seeds
  100000-100019 (`evaluate --request-boxes 1 2 --episodes 20 --seed 100000`).
  Length is the mean over successful episodes.

| Map | Algorithm | Seed | Best, box 1 / box 2 | Best, length | Final, box 1 / box 2 | Final, length | Best checkpoint | Checkpoints at 100% |
|---|---|---|---|---|---|---|---|---|
| 3×3 | REINFORCE | 42 | 20 / 20 | 25.9 | 20 / 20 | 25.9 | 175,000 | 64 of 100 |
| 3×3 | REINFORCE | 43 | 20 / 20 | 25.9 | 20 / 20 | 25.9 | 250,000 | 46 of 100 |
| 3×3 | REINFORCE | 44 | 20 / 20 | 26.9 | 0 / 0 | | 210,000 | 19 of 100 |
| 3×3 | DQN | 42 | 20 / 20 | 25.9 | 20 / 20 | 25.9 | 445,000 | 22 of 100 |
| 3×3 | DQN | 43 | 20 / 20 | 25.9 | 20 / 0 | 98.0 | 265,000 | 30 of 100 |
| 3×3 | DQN | 44 | 0 / 0 | | 0 / 0 | | 490,000 | 0 of 100 |
| Barrier | REINFORCE | 42 | 20 / 20 | 49.0 | 0 / 0 | | 680,000 | 14 of 200 |
| Barrier | REINFORCE | 43 | 20 / 20 | 47.0 | 20 / 20 | 47.0 | 645,000 | 71 of 200 |
| Barrier | REINFORCE | 44 | 20 / 20 | 49.0 | 20 / 20 | 49.0 | 735,000 | 55 of 200 |
| Barrier | DQN | 42 | 20 / 20 | 56.3 | 0 / 0 | | 650,000 | 36 of 200 |
| Barrier | DQN | 43 | 20 / 19 | 59.9 | 20 / 20 | 118.9 | 875,000 | 19 of 200 |
| Barrier | DQN | 44 | 20 / 20 | 55.6 | 0 / 0 | | 850,000 | 45 of 200 |
| Barrier | DQN + `--normalize-obs` | 42 | 20 / 20 | 180.8 | 0 / 0 | | 385,000 | 3 of 200 |

  Rule policy: 25.9 steps (3×3), 47.1 (barrier), 40 / 40 on both.
- **Best-model selection is the same for both algorithms** (checked in the
  code and in each run's `config.json`): every 5,000 environment steps
  (`--eval-freq 5000`), the current policy plays 5 greedy episodes
  (`--eval-episodes 5`) with action masking through the same
  `train.run_episode`, on seeds `seed + 10000 + i` (10042-10046 for seed
  42, likewise for 43 and 44), with the request drawn by the environment;
  the model is saved as `best_model` when the mean episode reward is
  strictly greater than the best so far (`train.py` `TrainingCallback`,
  `train_reinforce.py` `evaluate_now`, `--best-by eval`, the default). DQN
  acts greedily with `predict(deterministic=True)`; REINFORCE takes the most
  probable valid action. The selection seeds (10042-10046) are not the
  report seeds (100000-100019). Reward rather than success decides, so among
  100% checkpoints the one with the shortest episodes is kept; in a run with
  no successful checkpoint (3×3 DQN seed 44) "best" is the least costly
  failure.
- Reading the table: both algorithms reach 40 / 40 with the best model in 6
  of 6 REINFORCE runs and 5 of 6 DQN runs; the final model is 40 / 40 in 4
  of 6 REINFORCE runs and 1 of 6 DQN runs. REINFORCE's failures are late
  collapses with learning rate 0.001 (3×3 seed 44 at about 315,000 steps,
  barrier seed 42 at about 760,000): the policy becomes deterministic in a
  loop and the moving-average baseline gives no signal to leave it. Use the
  best model for the presentation for both algorithms. Best-model lengths:
  REINFORCE 47.0-49.0 and DQN 55.6-59.9 on the barrier map (rule 47.1);
  25.9-26.9 for both on 3×3.
- **DQN with normalized observations** (barrier, seed 42; OSKAR's command
  plus `--normalize-obs`, the same `NormalizeObservation` wrapper as
  REINFORCE; `runs/dqn-barrier-rear-k3-long-normobs-seed42`): it learns
  earlier, but is less stable and its routes are much longer. The first
  10,000-step bin with every training episode successful ends at 380,000
  steps (raw: 600,000), and the first greedy 5 of 5 comes at 385,000 (raw:
  580,000). But only 3 of 200 checkpoints reach 100% (385,000, 440,000,
  450,000 steps, with checkpoint lengths 197-415; raw: 36 of 200). Training
  K = 3 success per tenth of the steps is 0, 0, 1, 64, 70, 1, 39, 57, 13
  and 4%. Best model: 40 / 40, but 180.8 steps on average (raw: 56.3,
  rule: 47.1). Final model: 0 / 40, as for the raw run. So normalization
  is not what DQN lacks: with raw observations it finds shorter routes and
  holds them longer. One seed only.
- DQN reruns are not bit-identical with OSKAR's (barrier seed 42: his best
  at 575,000 steps, 47.2 actions, 10 / 10 per box; the rerun's at 650,000,
  56.3 steps, 20 / 20 per box).
- Figure `figures/k3-barrier-reinforce-vs-dqn.png` (same script and panels
  as the 3×3 figure, `--total 1000000`):

![REINFORCE against DQN on OSKAR's barrier map, K = 3](figures/k3-barrier-reinforce-vs-dqn.png)

  The first 10,000-step bin with all training episodes successful ends at
  320,000-440,000 steps for REINFORCE and 600,000-970,000 for DQN. The first
  greedy checkpoint with 5 of 5 comes later for REINFORCE (550,000-720,000
  steps), at about the same time as for DQN (515,000-855,000): REINFORCE's
  sampled policy succeeds about 230,000-280,000 steps before its most
  probable action does, while DQN's ε-greedy training and greedy checkpoints
  improve together.

## Two drones on OSKAR's barrier layout: does it run, and references

- Setting: OSKAR's barrier setting (`--layout barrier --request-pool 1 2`,
  K = 3, N = 500, compass, uniform costs, random starts, request features)
  with `--drones 2`, existing options only, no change under `rware/`.
- It runs: `random_policy.py`, `rule_policy.py`, `train_reinforce.py train`
  and `evaluate --request-boxes 1 2` all accept it (env `rware-tiny-2ag-v2`,
  64 joint actions, joint mask = product of the two drones' masks).
- Limits that come with the existing options:
  - One active request at a time: `environment_config` sets
    `request_queue_size` to 1 for every named layout, and there is no option
    to change it. So the second drone can only help by returning a
    delivered box or by staying out of the way.
  - The action mask does not cover drone-drone conflicts (they depend on
    both drones' actions and are resolved in `step`), so even masked
    policies can make blocked moves.
- Measurement: `checks/multi_drone_baselines.py`. A blocked move is a
  compass move, ASCEND or DESCEND after which the drone's (x, y, z) is
  unchanged. It counts as drone-blocked if the drone's own mask allowed the
  action, map-blocked otherwise. Deadlock: at least 10 consecutive steps
  with no drone moving, no delivery and at least one drone-blocked move per
  step. Random: 2,000 episodes, seed 42. Rule: greedy rule policy, request
  boxes 1 and 2, 20 episodes each, `--seed 100000`. Results in
  `runs/multi-drone/barrier-2drones-k3-*.json`.

| Policy | K = 3 success | At least one delivery | Mean deliveries | Length of successes | Blocked moves per episode | of which drone-blocked | Episodes with a deadlock |
|---|---|---|---|---|---|---|---|
| Random, no mask | 37 / 2,000 (1.8%) | 623 / 2,000 (31.2%) | 0.38 | 330.9 | 315.6 | 13.2 | 0 |
| Random, masked | 80 / 2,000 (4.0%) | 927 / 2,000 (46.4%) | 0.62 | 327.7 | 19.6 | 19.6 | 0 |
| Rule-based | 19 / 40 (box 1: 8 / 20, box 2: 11 / 20) | 19 / 40 | 1.43 | 29.6 | 260.3 | 260.3 | 21 of 40 |
| One drone, random, no mask (reference) | 0 / 2,000 | 340 / 2,000 (17.0%) | 0.17 | | 156.1 | | |
| One drone, random masked (reference) | 0 / 2,000 | 450 / 2,000 (22.5%) | 0.24 | | 0 | | |
| One drone, rule-based (reference) | 40 / 40 | 40 / 40 | 3.0 | 47.1 | 0 | | 0 |

  The rule policy's failed episodes have no delivery at all: the deadlock
  starts before the first delivery.

- Random: two drones make K = 3 possible by chance (one drone: 0 of
  2,000); every episode has some drone-blocked moves, but never 10 frozen
  steps in a row.
- Rule policy: when it succeeds it is faster than one drone (29.6 against
  47.1 steps: one drone fetches the next request while the other puts the
  delivered box away), and it has no blocked move at all. Every one of the
  21 failures is a deadlock that lasts until step 500, and these are the only
  blocked moves. In all of them the idle drone (no free request to fetch,
  so it waits with NOOP) stands on the working drone's shortest path, and
  the working drone keeps trying the same move: e.g. drone 1 at (0, 3)
  moving NORTH into drone 2 at (0, 2), or drone 1 carrying box 1 at
  (0, 1) moving EAST into drone 2 at (1, 1), or drone 1 at flight level over
  the goal trying to DESCEND onto drone 2. The rule policy gives the
  lower-numbered drone priority but never moves a waiting drone out of the
  way, so this is a limit of the rule policy, not of the environment.

## Two drones on OSKAR's barrier layout with REINFORCE: final setting, seed 42

```sh
.venv/Scripts/python.exe train_reinforce.py train --layout barrier --request-pool 1 2 \
  --action-mode compass --action-cost-mode uniform --action-mask --request-features \
  --drones 2 --start-mode random --target-deliveries 3 --max-steps 500 \
  --normalize-obs --learning-rate 0.001 --total-timesteps 1000000 --seed 42 \
  --eval-freq 5000 --eval-episodes 5 --output-dir runs/rf-barrier-2drones-k3-seed42
```

- Greedy, boxes 1 and 2, 20 episodes each (`--seed 100000`): best 0 / 40
  (checkpoint at 710,000 steps), final 0 / 40. No greedy checkpoint
  succeeded (0 of 200).
- Training (2,112 episodes, so 2,112 updates; one drone at 1,000,000 steps:
  7,461-11,901): K = 3 success per tenth of the episodes 4, 7, 6, 4, 4, 10,
  10, 14, 20 and 39%; mean deliveries 0.57 → 1.88; entropy 3.06 → 2.57
  (one drone: 1.2-1.4 → 0.03-0.06). The last successful training episode
  ends at 999,843 steps: no collapse, the sampled policy was still slowly
  improving when the run ended.
- Check as for one drone (best and final models, greedy and sampled, boxes
  1 and 2, 20 episodes each):

| Model, policy | Success | Deliveries | Length of successes | Drone-blocked moves per episode | Episodes frozen ≥ 10 steps | Distinct states per episode |
|---|---|---|---|---|---|---|
| best, greedy | 0 / 40 | 0.15 | | 114.2 | 10 | 14.0 |
| best, sampled | 9 / 40 | 1.40 | 315.2 | 20.1 | 0 | 366.0 |
| final, greedy | 0 / 40 | 0.03 | | 351.0 | 21 (median longest freeze 474 steps) | 11.8 |
| final, sampled | 17 / 40 | 1.98 | 241.2 | 22.9 | 0 | 271.4 |

  Map-blocked moves: 0 everywhere (masking).
- **Loops (greedy).** The greedy policies visit only 12-14 distinct
  states (positions, carried boxes, request) per 500-step episode. Best
  model: drone 2 repeats TOGGLE_LOAD (46% of its actions) and drone 1
  mostly waits (NOOP 43%) or moves east-west.
- **Drones blocking each other (greedy).** Final model: in 21 of 40
  episodes both drones stand still for 10 or more steps while one keeps
  trying to move into the other (median longest freeze 474 steps, 351
  drone-blocked moves per episode). Typical end states: both drones in
  column 2 next to or above each other near the goal row.
- **Request ignored (sampled).** Only 117-160 of about 685 pickups (17-23%)
  are the requested box; the first box picked up is mostly a middle-row box
  (3, 4, 5) or the other rear box (the first pickup is the requested box in
  5 of 40 episodes for the best model, 8 of 40 for the final model). The masked random policy with one drone picks the
  requested box first in 43% of episodes. The deliveries that happen come
  from moving many boxes around, hence 240-315 steps per success against
  29.6 for the two-drone rule policy.
- Reading: with two drones this setting has not learned in 1,000,000
  steps. It is undertrained rather than collapsed: entropy is still high,
  and training success was rising (39% in the last tenth). There are three
  reasons. First, about 2,100 updates instead of 7,000-12,000, because
  failed episodes run the full 500 steps. Second, 64 joint actions instead
  of 8. Third, one shared return for both drones, so a drone's action is
  credited with what the other did. The greedy policy shows the two
  failure modes seen before, a loop and (new with two drones) a mutual
  block that the mask cannot prevent. Seeds 43 and 44 were not run, since
  seed 42 failed.

### Input check with two drones (no training)

- `checks/request_input_check.py` now works for any layout and number of
  drones. It takes the input names from the wrapper, gives KL for the joint
  action and for each drone's marginal, and reports the largest |x| per
  input. It also had a bug for normalized runs: the observation with the
  other request was built raw and compared with the scaled one the policy
  sees. It is now scaled as well. Every result logged above used raw-
  observation runs, so none is affected; on one of them (`runs/one-drone-
  reinforce-demo-k3-1m-B-seed42`) the new version gives the same numbers as
  before. States compared along trajectories are now those where the request
  is box 1 or 2 and no drone carries box 1 or 2 (before: the drone carries
  nothing; the same on the 3×3 map).
- Normalization with two drones is correct. Each drone's request features
  (dx, dy, carrying a requested box) are in the observation and scaled by
  1, as for one drone. Every input stays within |x| ≤ 1 over the visited
  states. Mean |x| of drone 1's request features is 0.12-0.42, of drone 2's
  0.12-0.43, and of the other inputs 0.07-0.83 (constants aside). Changing
  the request (box 1 → 2, same seed) changes `shelf1_requested`,
  `shelf2_requested`, `d1_req_dx` and `d2_req_dx` by 1, as expected (both
  boxes are in row 0, so dy does not change). Nothing to fix.
- The trained policy hardly uses the request. Best models, request box 1
  against 2 on the same state:

| Model | States compared | KL, joint action (mean / max) | KL per drone, mean (drone 1 / drone 2) | Total variation, mean | Most probable action changes |
|---|---|---|---|---|---|
| Two drones, `runs/rf-barrier-2drones-k3-seed42` | 3,659 | 0.007 / 0.054 | 0.0024 / 0.0031 | 4.2% | 408 of 3,659 (11%) |
| One drone, `runs/rf-oskar-barrier-k3-lr-normobs-seed42` | 206 | 4.11 / 10.1 | | 76.7% | 165 of 206 (80%) |

  At the start state: KL 0.014 (two drones; per drone 0.005 / 0.008)
  against 0.32 (one drone, which in most start states first moves the same
  way for either request). The first-layer weight norms of the request
  inputs are 0.61-0.95 for two drones, about the same as for the other
  inputs (0.50-0.90) and near the level at initialization. For one drone
  they are 0.96-3.11 (`d1_req_carrying` 3.11, the largest). So the inputs
  arrive at the right scale, but 1,000,000 steps with two drones were not
  enough for the policy to learn to use them.

### Two drones, 3,000,000 steps, seed 42

- Same command with `--total-timesteps 3000000`
  (`runs/rf-barrier-2drones-k3-3m-seed42`). The first 1,000,000 steps are
  the same run as above (2,112 episodes).
- Greedy, boxes 1 and 2, 20 episodes each (`--seed 100000`): **best 40 / 40,
  19.9 steps** (checkpoint at 2,295,000 steps); **final 20 / 0** (box 1:
  20 / 20, 19.2 steps; box 2: 0 / 20). Greedy checkpoints at 100%: 302 of
  600, the first with any success at 1,295,000 steps.
- Training per 300,000 steps: K = 3 success 5, 6, 15, 69, 98, then 99.9-100%;
  entropy 3.06 → 0.80 (at 1.2-1.5 M) → 0.003; length of all episodes
  492 → 21; drone-blocked moves per episode 19 → 0.1-0.7.
- **The 19.9 steps use an environment fallback, not three real deliveries.**
  Trace of a greedy success near the mean (box 1, seed 100005, 20 steps;
  `trace-best-greedy-mean.csv` in the run folder). In steps 1-9 drone 2
  picks up box 1 and drone 1 picks up box 2. Both carry their box to the
  goal row (drone 2 flying over box 3, drone 1 over box 5). At step 16
  drone 2 enters the goal (1, 4) with box 1: delivery 1, and the new request
  is box 2, which drone 1 holds. At step 17 drone 2 steps off and drone 1
  steps on with box 2: delivery 2. Both requestable boxes are now carried, so
  `warehouse.py` falls back to "any shelf not in the queue" and requests box
  1 again, still held by drone 2. Drone 2 steps back onto the goal at
  step 20: delivery 3. In all 40 greedy successes the third delivery is such
  a re-delivery of a box that was never put down after its first delivery,
  and every new request is a box a drone already holds. The one-drone policy
  never does this (0 of 120 deliveries): one drone cannot hold both rear
  boxes. The two-drone rule policy does not either, since it puts delivered
  boxes away.
- The policy ignores the request completely. Request input check on the
  3,000,000-step best model: KL 0 at the start state and at most 0.0002
  along trajectories, no most-probable action changes. It fetches both
  rear boxes whatever is requested, which is optimal under this rule. The
  first-layer weights of the request inputs did grow (`d1_req_carrying`
  3.3, `d2_req_carrying` 3.6, `d1_req_dy` 2.2), so they are used, but not
  to tell box 1 from box 2.
- Final model, box 2 requested: after two deliveries the drones stay at
  the goal row with boxes 2 and 1 and loop (drone 1 ASCEND/DESCEND, drone 2
  EAST into the occupied goal or NOOP; 121 drone-blocked moves per episode)
  instead of stepping back onto the goal.
- So with two drones and `--request-pool 1 2`, K = 3 can be met by holding
  both pool boxes and stepping on and off the goal. Results with this
  setting are not comparable to one drone or to the rule policy.
  Changing it (a larger pool, putting delivered boxes away before they can
  be requested again, or counting only distinct deliveries) changes the
  environment or the setting, which is left for the alignment with OSKAR.
  Seeds 43 and 44 were not run for that reason.

### Where the re-delivery comes from, and the default request draw (no training)

- Code: `rware/warehouse.py`, `Warehouse.step`, the delivery loop over
  `self.goals` (lines 1182-1206). A box on a goal counts as a delivery when it
  is in `request_queue` (line 1190); being carried does not matter. The new
  request is drawn at lines 1199-1205:
  - lines 1199-1201: candidates are `self._requestable_shelves` minus the
    queue minus every box a drone carries. This is the exclusion added in the
    early review (test `test_carried_container_is_never_drawn_as_new_request`
    in `tests/test_review.py`).
  - lines 1202-1204: if that leaves nothing, the fallback ("tiny custom
    layouts") draws from `self._requestable_shelves` minus the queue, which
    lets carried boxes back in.
- `self._requestable_shelves` is set in `Warehouse.reset` (lines 1007-1008):
  all shelves without `request_pool`, only the pool boxes with it. So the
  exclusion is applied on the `--request-pool` path too, but with pool
  {1, 2}, queue size 1 and two drones it is empty after every delivery where
  both pool boxes are held: the delivered box is still held by its drone, the
  other by the other drone. The fallback then requests a held box.
- Exact condition. At the draw, let R be the requestable boxes, Q the queue
  (q boxes, all in R, and still containing the box just delivered) and H the
  boxes held at that moment. The fallback runs if and only if every box in
  R \ Q is held: |R| - q ≤ |H \ Q|. The delivering drone holds a box of Q,
  so with n drones |H \ Q| ≤ n - 1, and the fallback needs
  |R| ≤ q + n - 1 (necessary, not sufficient: the other drones must also hold
  all the remaining requestable boxes).
  - One drone: |R| ≤ q. `Warehouse.__init__` rejects a pool with no more
    boxes than the queue (line 376), and without a pool R is every shelf, so
    the fallback cannot run with one drone.
  - Two drones, pool {1, 2}, q = 1: 2 ≤ 1 + 1. It runs whenever the other
    drone holds the other pool box.
  - Two drones, default draw on the barrier map: 5 ≤ 1 + 1 is false.
- Default request draw (no `--request-pool`) on the barrier map: 5
  requestable boxes, queue size 1, at most 2 held, so at least 2 candidates
  are always left and the fallback cannot run. A held box can then only be
  requested if it was put down and picked up again, which is a real pickup.
- Rollouts, greedy for the models (boxes 1 and 2, 20 episodes each, seed
  100000), masked random 1,000 per box; same config apart from the pool
  (`checks/request_redelivery_check.py`; commands below). "Re-delivery": a
  box delivered again without being put down since its last delivery.

  | Policy | Request draw | K = 3 success | Deliveries | Fallback used | New request already held | Re-deliveries |
  |---|---|---|---|---|---|---|
  | 3M best | pool {1, 2} | 40 / 40 | 120 | 120 | 120 | 40 |
  | 3M final | pool {1, 2} | 20 / 40 | 80 | 80 | 80 | 20 |
  | Random, masked | pool {1, 2} | 91 / 2,000 | 1,266 | 335 | 335 | 63 |
  | 3M best | default | 0 / 40 | 40 | 0 | 0 | 0 |
  | 3M final | default | 0 / 40 | 40 | 0 | 0 | 0 |
  | Random, masked | default | 32 / 2,000 | 1,184 | 0 | 0 | 0 |

  The masked random reference with the pool is also inflated: 63 of its
  episodes contain a re-delivery. The 3M models deliver once with the
  default draw: after that a box outside {1, 2} is requested, which they
  never learned.
- `tests/test_request_redelivery.py` reproduces the case without training:
  drone A holds box 1 on the goal and drone B holds box 2 next to it; A
  delivers, B steps on and delivers, A steps back on. The test asserts that
  box 1 is not delivered again. With the default draw it passes; with pool
  {1, 2} it is marked `xfail(strict=True)` and fails at that assertion
  (seeds 0-4). Once the environment is fixed it XPASSes, which strict mode
  reports as a failure, so the marker must be removed then.
- One-drone barrier results (pool {1, 2}, K = 3) are not affected: the
  fallback is never used and no box is delivered twice without being put
  down. Best models greedy, boxes 1 and 2, 20 episodes each, seed 100000;
  random 1,000 per box.

  | Run | K = 3 success | Deliveries | Fallback used | New request already held | Re-deliveries |
  |---|---|---|---|---|---|
  | REINFORCE seed 42 best | 40 / 40 | 120 | 0 | 0 | 0 |
  | REINFORCE seed 43 best | 40 / 40 | 120 | 0 | 0 | 0 |
  | REINFORCE seed 44 best | 40 / 40 | 120 | 0 | 0 | 0 |
  | DQN seed 42 best | 40 / 40 | 120 | 0 | 0 | 0 |
  | DQN seed 43 best | 39 / 40 | 119 | 0 | 0 | 0 |
  | DQN seed 44 best | 40 / 40 | 120 | 0 | 0 | 0 |
  | DQN seed 42 + `--normalize-obs` best | 40 / 40 | 120 | 0 | 0 | 0 |
  | Random, no mask | 0 / 2,000 | 328 | 0 | 0 | 0 |
  | Random, masked | 1 / 2,000 | 481 | 0 | 0 | 0 |

  Runs: `runs/rf-oskar-barrier-k3-lr-normobs-seed4{2,3,4}`,
  `runs/dqn-repro-barrier-rear-k3-long-seed4{2,3,4}`,
  `runs/dqn-barrier-rear-k3-long-normobs-seed42`; the random rows use the
  REINFORCE seed 42 config.
- Commands for both tables (the script reproduces the two-drone numbers
  above exactly):

  ```
  python checks/request_redelivery_check.py runs/rf-oskar-barrier-k3-lr-normobs-seed4{2,3,4} \
      runs/dqn-repro-barrier-rear-k3-long-seed4{2,3,4} runs/dqn-barrier-rear-k3-long-normobs-seed42
  python checks/request_redelivery_check.py runs/rf-oskar-barrier-k3-lr-normobs-seed42 --policy random --episodes 1000
  python checks/request_redelivery_check.py runs/rf-oskar-barrier-k3-lr-normobs-seed42 --policy random-mask --episodes 1000
  python checks/request_redelivery_check.py runs/rf-barrier-2drones-k3-3m-seed42 --policy best|final --pool keep|none
  python checks/request_redelivery_check.py runs/rf-barrier-2drones-k3-3m-seed42 --policy random-mask --pool keep|none --episodes 1000
  ```

## Two drones on the barrier layout with all five boxes requestable: references

- Setting: as above, but `--request-pool 1 2 3 4 5` (as in OSKAR's
  one-drone run `runs/one-drone-barrier-all-boxes-k3`, merged from
  `upstream/dqn-training` at 45415ee). K = 3, N = 500, compass, uniform
  costs, random starts, request features, `--drones 2`. The environment is
  unchanged: the fallback is still in `rware/warehouse.py`, and
  `tests/test_request_redelivery.py` still xfails for pool {1, 2}. With five
  requestable boxes it cannot run: 5 ≤ q + n - 1 = 2 is false.
- Same measurement as for pool {1, 2} (`checks/multi_drone_baselines.py`):
  random 2,000 episodes on seeds 42.., the environment draws the request;
  rule policy greedy, request boxes 1-5, 20 episodes each, `--seed 100000`.
  Results in `runs/multi-drone/barrier-{2drones,1drone}-pool5-k3-*.json`.

| Policy | K = 3 success | At least one delivery | Mean deliveries | Length of successes | Blocked moves per episode | of which drone-blocked | Episodes with a deadlock |
|---|---|---|---|---|---|---|---|
| Random, no mask | 10 / 2,000 (0.5%) | 775 (38.8%) | 0.45 | 394.6 | 316.9 | 13.2 | 0 |
| Random, masked | 36 / 2,000 (1.8%) | 1,079 (54.0%) | 0.70 | 392.2 | 20.1 | 20.1 | 0 |
| Rule-based | 41 / 100 | 56 / 100 | 1.43 | 24.1 | 291.7 | 291.6 | 59 of 100 |
| One drone, random, no mask | 0 / 2,000 | 427 (21.4%) | 0.23 | | 156.1 | | |
| One drone, random masked | 1 / 2,000 | 568 (28.4%) | 0.31 | 403.0 | 0 | | |
| One drone, rule-based | 100 / 100 | 100 / 100 | 3.0 | 32.2 | 0 | | 0 |

- Rule policy per first requested box (two drones): 7, 10, 9, 5 and 10
  of 20 for boxes 1-5 (successes 20.9-27.3 steps); one drone: 20 / 20 each,
  37.4 and 37.8 steps for the rear boxes 1 and 2, 27.0-29.7 for the
  barrier-row boxes 3-5. As with pool {1, 2}, every two-drone failure is a
  deadlock that lasts until step 500 (59 of 59): the idle drone waits on the
  working drone's path.
- Masked random success drops from 4.0% (pool {1, 2}) to 1.8%. With pool
  {1, 2}, 63 of 2,000 masked random episodes contained a re-delivery; with
  five boxes there is none.
- `checks/request_redelivery_check.py runs/rf-barrier-2drones-k3-3m-seed42
  --pool 1,2,3,4,5 --request-boxes 1 2 3 4 5` (same config, pool replaced):
  the fallback is never used, no new request is a held box, no
  re-delivery.

  | Policy | Episodes | K = 3 success | Deliveries | Fallback used | New request already held | Re-deliveries |
  |---|---|---|---|---|---|---|
  | Rule-based (20 per box) | 100 | 41 | 143 | 0 | 0 | 0 |
  | Random, no mask (400 per box) | 2,000 | 5 | 935 | 0 | 0 | 0 |
  | Random, masked (400 per box) | 2,000 | 42 | 1,412 | 0 | 0 | 0 |

  The random counts differ from the table above because this script seeds
  the episodes as `evaluate` does (first request fixed, seeds 100000..).

## Barrier, all five boxes requestable, REINFORCE final setting: one and two drones, seed 42

```sh
.venv/Scripts/python.exe train_reinforce.py train --layout barrier --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-mask --request-features \
  --start-mode random --target-deliveries 3 --max-steps 500 \
  --normalize-obs --learning-rate 0.001 --seed 42 --eval-freq 5000 --eval-episodes 5 \
  --drones 1 --total-timesteps 1000000 --output-dir runs/rf-barrier-pool5-k3-1m-seed42
# two drones: --drones 2 --total-timesteps 3000000 --output-dir runs/rf-barrier-2drones-pool5-k3-3m-seed42
```

- One drone uses the setting of OSKAR's DQN run `one-drone-barrier-all-boxes-k3`
  (1,000,000 steps, seed 42); only the algorithm differs.
- Evaluation: requested boxes 1-5, 20 episodes each, `--seed 100000`.
  Greedy as in all tables; sampled (the training policy, generator reseeded
  per episode) added because greedy fails here.

| Run | Model | Greedy success, boxes 1-5 | Greedy deliveries | Sampled success, boxes 1-5 | Re-deliveries |
|---|---|---|---|---|---|
| One drone, 1M | best (975k) | 0, 0, 0, 0, 1 of 20 (1 / 100, 22 steps) | 0.73 | 20 each (100 / 100) | 0 |
| One drone, 1M | final | 0 / 100 | 0.45 | 17, 19, 17, 19, 19 (91 / 100) | 0 |
| Two drones, 3M | best (2,885k) | 0 / 100 | 0.09 | 5, 10, 10, 13, 12 (50 / 100) | 0 |
| Two drones, 3M | final | 0 / 100 | 0.13 | 3, 6, 13, 10, 7 (39 / 100) | 0 |
| OSKAR's DQN, one drone (reported) | best (925k) | 10 / 10 each (seeds 100000-100009), 20-54 steps | | | |

- Re-deliveries, fallback use and held new requests are 0 for all four
  models (`checks/request_redelivery_check.py RUN --policy best|final
  --request-boxes 1 2 3 4 5`).
- No greedy checkpoint reached 100% (0 of 200 for one drone, 0 of 600 for
  two); the highest mean greedy deliveries at a checkpoint is 0.8 in both
  runs.
- One drone: training learns the task. Per tenth of the 3,643 episodes,
  K = 3 success 0, 1, 7, 45, 88, 96, 99, 99, 98 and 99%; length 500 → 81.
  But entropy is still 0.67 at the end (pool {1, 2}, seed 42: 0.06), and
  the greedy policy loops: 10.0 distinct (positions, carried box, request)
  states per episode for best (sampled: 40.5). Same pattern as the greedy
  lag in the one-drone pool {1, 2} runs, but here no greedy checkpoint
  catches up within 1,000,000 steps.
- Two drones: training is slow. K = 3 success per tenth of the 6,204
  episodes 3, 5, 4, 7, 3, 5, 9, 10, 14 and 46%; length 496 → 419; entropy
  3.05 → 2.33 (not monotone). The sampled best model succeeds 50 / 100
  with 319 distinct states per episode; greedy loops in 9.1. Its first
  pickup is the requested box in 25 of 100 episodes (one drone: 76-83).
- So with five requestable boxes the hole is gone, and neither run gives a
  usable greedy policy at this length. The one-drone run is not yet
  comparable to OSKAR's DQN (greedy 50 / 50); the two-drone run had
  only started to improve at 3,000,000 steps.

### Longer: one drone 3,000,000 steps, two drones 6,000,000 steps

- Same commands with `--total-timesteps 3000000` (one drone,
  `runs/rf-barrier-pool5-k3-3m-seed42`) and `6000000` (two drones,
  `runs/rf-barrier-2drones-pool5-k3-6m-seed42`), run in parallel.
- Not resumed: `train_reinforce.py` saves only the policy weights (and the
  config). The Adam state, the moving-average baseline, the random
  generators, the episode counter and the best evaluation reward are not
  saved, so a resumed run would differ from an uninterrupted one. Both runs
  were started again from seed 42. This gives the same result as resuming
  without interruption: the learning rate is constant (1e-3, no
  schedule), nothing depends on `--total-timesteps`, and the runs repeat the
  shorter ones exactly (the first 3,643 episodes of the one-drone run and
  the first 6,204 of the two-drone run are identical in every logged
  column). Best selection is over the whole run (greedy, every 5,000 steps,
  5 episodes, strictly greater mean reward).
- Evaluation: `checks/greedy_sample_eval.py RUN` (boxes 1-5, 20 episodes
  each, `--seed 100000`, greedy and sampled; reproduces the 1M numbers
  above) and `checks/request_redelivery_check.py RUN --policy best|final
  --request-boxes 1 2 3 4 5`.

| Run | Model | Greedy, boxes 1-5 | Greedy length | Sampled, boxes 1-5 | Sampled length | First pickup = request (greedy / sampled) | Re-deliveries |
|---|---|---|---|---|---|---|---|
| One drone, 3M | best (1,450k) | 20 each (100 / 100) | 32.2 | 20 each (100 / 100) | 34.7 | 100 / 98 | 0 |
| One drone, 3M | final | 20 each (100 / 100) | 32.2 | 20 each (100 / 100) | 32.3 | 100 / 99 | 0 |
| Two drones, 6M | best (5,990k) | 12, 14, 15, 16, 12 (69 / 100) | 50.1 | 20 each (100 / 100) | 57.6 | 63 / 54 | 0 |
| Two drones, 6M | final | 13, 11, 20, 18, 17 (79 / 100) | 73.5 | 20 each (100 / 100) | 52.5 | 71 / 66 | 0 |

- References on this setting: rule policy one drone 100 / 100, 32.2 steps;
  two drones 41 / 100, 24.1 steps. OSKAR's DQN, one drone: 10 / 10 per box.
- One drone: greedy and sampled both 100 / 100, as fast as the rule
  policy. Entropy per tenth of the 46,974 episodes 0.92, 0.37, 0.21, 0.13,
  0.11, 0.09, 0.08, 0.09, 0.06, 0.06; K = 3 success 71, 99, 99, 100, 100,
  100, 100, 89, 100, 100% (one dip, recovered). First greedy 100% checkpoint
  at 1,300,000 steps, 194 of 600 at 100%. The greedy loop of the 1M models
  is gone (30.6 distinct states per episode, 1M best: 10.0).
- Two drones: the task is learned between 2.4 and 3.6 M steps. Per 600,000
  steps, training K = 3 success 4, 6, 4, 9, 28, 91, 97, 100, 95, 91%;
  entropy 2.74, 2.06, 2.98, 2.36, 2.27, 1.36, 0.80, 0.56, 0.49, 0.37;
  length 496 → 69 (4.2-4.8 M) → 92; blocked moves per episode (with
  masking all are drone conflicts) 19.6 → 4.5-6.1. First greedy 100%
  checkpoint at 4,480,000 steps, 33 of 1,200 at 100%.
- Two drones, sampled: 100 / 100 for both models, but slower than the rule
  policy's successes (52.5-57.6 against 24.1 steps) and than one drone
  (32.2). Greedy still fails 21-31 of 100: best's failures end with 2 (13),
  1 (9) or 0 (9) deliveries, 13 of them frozen at least 10 steps with a
  drone-blocked move (the drones block each other), the median failure
  visits 2 distinct states in its last 100 steps. Final's 21 failures end
  mostly with 2 deliveries (15), none frozen, median 4 distinct states in
  the last 100 steps: a loop.
- "First pickup = request" counts the first pickup by either drone. With two
  drones the other drone may pick up an unrequested box first (to clear a
  path, or as a guess at the next request), so it is less telling than for
  one drone, where it is 98-100%. Whether the two-drone policy uses the
  request was not checked with `checks/request_input_check.py` here.

### Status of the five-box runs above (64-64, earlier results)

- All REINFORCE runs above use the 64-64 policy network: **64-64, earlier
  results**. They are kept; the comparison with OSKAR's DQN below uses
  256-256 only.
- The two-drone runs on `--layout barrier` (one goal, one active request)
  are **two drones, queue 1, before the comparison criteria**: the criteria
  use two drones on `barrier-two-goals` with two active requests (next
  section). Seeds 43 and 44 of the 6,000,000-step two-drone run
  (`runs/rf-barrier-2drones-pool5-k3-6m-seed{43,44}`) were stopped at about
  2,300,000 steps for this reason and were not evaluated (best models only,
  no final model); at that point their greedy checkpoints had reached at
  most 1.0 mean deliveries and no K = 3 success.
- The one-drone 3,000,000-step runs with seeds 43 and 44, 64-64
  (`runs/rf-barrier-pool5-k3-3m-seed{43,44}`), were stopped at about
  970,000 steps when the network size changed to 256-256, and not
  evaluated.

## Comparison with OSKAR's DQN: criteria, settings and references

Criteria agreed with OSKAR (summary):

| Item | One drone | Two drones |
|---|---|---|
| Layout | `barrier` (`X.X / ... / XXX / ... / .g.`) | `barrier-two-goals` (`... / g.g`), as OSKAR's `runs/two-drone-barrier-k3` |
| K, N | 3, 500 | 3, 500 |
| Request queue, pool | 1, boxes 1-5 | 2, boxes 1-5 |
| Actions, costs | compass, uniform (-0.01 per action), +10 per delivery | same |
| Starts, shaping | random, off | same |
| Masking, request features | on, on | on, on |
| Observation scaling | REINFORCE on, DQN off (stated on the slide) | same |
| Network | DQN 256-256 (two drones: 71 → 256 → 256 → 64); REINFORCE 64-64, its final setting (256-256 collapsed, see below; stated on the slide) | same |
| Seeds, budget | 42, 43, 44; 1M steps (main), REINFORCE also 3M ("longer training") | 42, 43, 44; 1M (main), REINFORCE also 6M |
| Model selection | best by greedy test every 5,000 steps (5 episodes), final reported too | same |
| Evaluation | seeds 100000-100099, no forced first box; greedy (REINFORCE sampled as an extra row); success rate, mean deliveries, mean steps of successes, re-delivery check; random (masked) and rule policy on the same seeds | same |

- The criteria first named `barrier` for two drones as well; OSKAR's
  two-drone runs use `barrier-two-goals`, and his `train.py` gives two
  requests only on that layout, so the two-drone comparison follows his
  run. All other entries of his `runs/two-drone-barrier-k3/config.json`
  match the criteria (env `rware-tiny-2ag-v2`, compass, uniform, random
  starts, queue 2, pool 1-5, K = 3, N = 500, masking, request features on,
  task-target features off, no invalid-action penalty, eval every 5,000
  steps on 5 episodes).
- Code: `train.py` gained the layout `barrier-two-goals` with OSKAR's rule
  (two active requests on random starts for that layout only; every other
  layout unchanged). `train_reinforce.py` gained `--hidden` (hidden layer
  sizes, default 64 64: earlier runs reproduce bit for bit) and
  `--snapshot-steps N`, which saves the policy at step N as
  `final_model_N.pt` and the best model so far as `best_model_N.pt`. With
  one episode per update these are the final and best models of a run
  stopped at N steps (checked: snapshots at 20,000 and 40,000 steps of a
  60,000-step run equal separately trained 20,000- and 40,000-step runs,
  weights identical), so the 1M models come from the longer runs.
- Evaluation: `checks/greedy_sample_eval.py RUN --free-request --episodes
  100 [--models ...] [--references random-mask rule]` (environment draws
  every request; masked random policy seeded with the episode seed).
- Re-delivery cannot happen in either setting: one drone, |R| = 5 > q = 1;
  two drones, 5 > q + n - 1 = 3.

References, two drones, `barrier-two-goals`, queue 2
(`runs/refs-barrier-two-goals-2drones-q2`, config only):

| Policy | Seeds | Success | Mean deliveries | Mean steps of successes | Re-deliveries |
|---|---|---|---|---|---|
| Random, masked | 100000-100099 | 14 / 100 | 1.49 | 393.1 | 0 |
| Rule-based | 100000-100099 | 66 / 100 | 2.40 | 16.2 | 0 |
| Random, masked | 100000-100019 | 3 / 20 | 1.60 | 414.3 | 0 |
| Rule-based | 100000-100019 | 16 / 20 | 2.70 | 16.4 | 0 |

- Rule policy on the two-goal map, checked before measuring: every episode
  has two distinct requests; deliveries happen at both goals (151 at
  (0, 4), 100 at (2, 4)) and by both drones (148 and 103). The 34 failures
  are deadlocks (at least 10 frozen steps with a drone-blocked move), as on
  the one-goal map. In 3 of 100 episodes it chose a masked action once:
  DESCEND onto a cell where the other drone holds a box at ground level;
  the environment treats it as a blocked move (no invalid-action penalty
  with masking). This is a limit of the rule policy (it does not check the
  other drone's carried box), not of the map.

### 256-256 policy, one drone, seed 42: collapses (stopped)

Summary: with the network four times wider, the same learning rate
collapses to NOOP.

- Run `runs/rf256-barrier-pool5-k3-3m-seed42`: one-drone criteria setting,
  final REINFORCE setting (`--normalize-obs --learning-rate 0.001`, entropy
  0, one episode per update) with `--hidden 256 256`, 3,000,000 steps
  planned with `--snapshot-steps 1000000`. Started alone as the check
  before the other comparison runs; stopped at 1,030,000 steps.
- Result: no learning. Entropy 1.53 at the start, 1.44 at episode 50, 0.23
  at episode 100, 0.05 from 200,000 steps on. 39 of 1,937 training
  episodes had a delivery (17 deliveries in the first 50 episodes), none
  completed K = 3, no greedy checkpoint delivered. The 1M final model is
  NOOP in 99% of its sampled actions.
- Free-request evaluation (seeds 100000-100099), 1M snapshot: best greedy
  0 / 100 (0 deliveries), sampled 1 / 100 (0.41 deliveries); final greedy
  and sampled 0 / 100, 0 deliveries.
- Same seed with 64-64 (`runs/rf-barrier-pool5-k3-1m-seed42`): entropy
  1.52 → 0.75 over 1,000,000 steps, training K = 3 success 0, 0, 15, 76 and
  98% per 200,000 steps. The first updates of the 256-256 run have loss
  magnitudes of 160-320 (sum over 500 steps). Likely cause, not tested:
  with four times wider hidden layers the same learning rate moves the
  logits further per update, and the policy settles on NOOP (the cheapest action) before deliveries
  become frequent, as the early tiny-map runs did. One seed only.
- Decision (with OSKAR): REINFORCE comparison runs keep the final
  setting's 64-64 policy; the network-size difference to OSKAR's DQN
  (256-256) is stated on the slide. A single 256-256 run with learning
  rate 3e-4 (one drone, seed 42, 1M) is run after the comparison runs as a
  check only; it is not in the comparison table.

### Comparison runs (64-64): settings

- Queue `runs/logs/compare_queue.sh`, two runs at a time, each with
  `--snapshot-steps 1000000` and the criteria setting above:
  - two drones, `barrier-two-goals`, request queue 2: seeds 42, 43, 44,
    6,000,000 steps (`runs/rf-2goals-2drones-q2-k3-6m-seed{42,43,44}`);
  - one drone, `barrier`: seeds 43, 44, 3,000,000 steps
    (`runs/rf-barrier-pool5-k3-3m-snap-seed{43,44}`).
- The one-drone 1M results for seeds 43 and 44 are the 1M snapshots of the
  3M runs (`final_model_1000000`, `best_model_1000000`). With one episode
  per update a snapshot equals a run stopped at that step (checked at
  20,000 and 40,000 steps), so no separate 1M runs. Seed 42's 1M run is
  `runs/rf-barrier-pool5-k3-1m-seed42`, its 3M run
  `runs/rf-barrier-pool5-k3-3m-seed42`.
- The earlier `rf-barrier-pool5-k3-3m-seed{43,44}` folders are the stopped
  64-64 runs (about 970,000 steps, not evaluated).
- Each model is evaluated with `checks/greedy_sample_eval.py --free-request`
  on seeds 100000-100099 and on the first 20 of them.

### Comparison runs (64-64): results

Greedy rows are the main metric; sampled rows are the extra REINFORCE
row. 1M rows are the 1M snapshots (seed 42, one drone: the separate 1M
run); 3M / 6M rows are labelled "longer training". "best" is the best
greedy test (every 5,000 steps, 5 episodes) up to that budget. References
are the same seeds, one evaluation each (deterministic for the rule
policy, seeded per episode for the random policy).
One drone, `barrier`, queue 1, seeds 100000-100099:

| Budget | Model | Mode | Seed | Success | Mean deliveries | Mean steps of successes | Re-deliveries |
|---|---|---|---|---|---|---|---|
| 1M | best | **greedy** | 42 | 0 / 100 | 0.70 | - | 0 |
| 1M | best | **greedy** | 43 | 26 / 100 | 1.44 | 29.7 | 0 |
| 1M | best | **greedy** | 44 | 0 / 100 | 0.09 | - | 0 |
| 1M | best | **greedy** | **mean** | **8.7 / 100** | | | |
| 1M | best | sampled (extra) | 42 | 100 / 100 | 3.00 | 74.6 | 0 |
| 1M | best | sampled (extra) | 43 | 100 / 100 | 3.00 | 51.1 | 0 |
| 1M | best | sampled (extra) | 44 | 37 / 100 | 1.95 | 345.9 | 0 |
| 1M | best | sampled (extra) | **mean** | **79.0 / 100** | | | |
| 1M | final | **greedy** | 42 | 0 / 100 | 0.53 | - | 0 |
| 1M | final | **greedy** | 43 | 42 / 100 | 1.81 | 110.5 | 0 |
| 1M | final | **greedy** | 44 | 0 / 100 | 0.24 | - | 0 |
| 1M | final | **greedy** | **mean** | **14.0 / 100** | | | |
| 1M | final | sampled (extra) | 42 | 94 / 100 | 2.92 | 88.6 | 0 |
| 1M | final | sampled (extra) | 43 | 100 / 100 | 3.00 | 49.3 | 0 |
| 1M | final | sampled (extra) | 44 | 88 / 100 | 2.84 | 181.5 | 0 |
| 1M | final | sampled (extra) | **mean** | **94.0 / 100** | | | |
| 3M (longer training) | best | **greedy** | 42 | 100 / 100 | 3.00 | 34.9 | 0 |
| 3M (longer training) | best | **greedy** | 43 | 100 / 100 | 3.00 | 55.6 | 0 |
| 3M (longer training) | best | **greedy** | 44 | 100 / 100 | 3.00 | 34.9 | 0 |
| 3M (longer training) | best | **greedy** | **mean** | **100.0 / 100** | | | |
| 3M (longer training) | best | sampled (extra) | 42 | 99 / 100 | 2.99 | 37.8 | 0 |
| 3M (longer training) | best | sampled (extra) | 43 | 100 / 100 | 3.00 | 39.6 | 0 |
| 3M (longer training) | best | sampled (extra) | 44 | 100 / 100 | 3.00 | 36.7 | 0 |
| 3M (longer training) | best | sampled (extra) | **mean** | **99.7 / 100** | | | |
| 3M (longer training) | final | **greedy** | 42 | 100 / 100 | 3.00 | 34.9 | 0 |
| 3M (longer training) | final | **greedy** | 43 | 0 / 100 | 0.00 | - | 0 |
| 3M (longer training) | final | **greedy** | 44 | 0 / 100 | 0.00 | - | 0 |
| 3M (longer training) | final | **greedy** | **mean** | **33.3 / 100** | | | |
| 3M (longer training) | final | sampled (extra) | 42 | 100 / 100 | 3.00 | 35.1 | 0 |
| 3M (longer training) | final | sampled (extra) | 43 | 0 / 100 | 0.00 | - | 0 |
| 3M (longer training) | final | sampled (extra) | 44 | 0 / 100 | 0.00 | - | 0 |
| 3M (longer training) | final | sampled (extra) | **mean** | **33.3 / 100** | | | |
| - | random, masked | reference | - | 0 / 100 | 0.34 | - | 0 |
| - | rule-based | reference | - | 100 / 100 | 3.00 | 34.9 | 0 |

One drone, `barrier`, queue 1, seeds 100000-100019 (first 20):

| Budget | Model | Mode | Seed | Success | Mean deliveries | Mean steps of successes | Re-deliveries |
|---|---|---|---|---|---|---|---|
| 1M | best | **greedy** | 42 | 0 / 20 | 0.40 | - | 0 |
| 1M | best | **greedy** | 43 | 3 / 20 | 0.90 | 28.3 | 0 |
| 1M | best | **greedy** | 44 | 0 / 20 | 0.10 | - | 0 |
| 1M | best | **greedy** | **mean** | **1.0 / 20** | | | |
| 1M | best | sampled (extra) | 42 | 20 / 20 | 3.00 | 73.0 | 0 |
| 1M | best | sampled (extra) | 43 | 20 / 20 | 3.00 | 52.5 | 0 |
| 1M | best | sampled (extra) | 44 | 4 / 20 | 1.75 | 349.2 | 0 |
| 1M | best | sampled (extra) | **mean** | **14.7 / 20** | | | |
| 1M | final | **greedy** | 42 | 0 / 20 | 0.75 | - | 0 |
| 1M | final | **greedy** | 43 | 10 / 20 | 1.85 | 175.0 | 0 |
| 1M | final | **greedy** | 44 | 0 / 20 | 0.10 | - | 0 |
| 1M | final | **greedy** | **mean** | **3.3 / 20** | | | |
| 1M | final | sampled (extra) | 42 | 19 / 20 | 2.95 | 78.4 | 0 |
| 1M | final | sampled (extra) | 43 | 20 / 20 | 3.00 | 51.4 | 0 |
| 1M | final | sampled (extra) | 44 | 16 / 20 | 2.70 | 189.4 | 0 |
| 1M | final | sampled (extra) | **mean** | **18.3 / 20** | | | |
| 3M (longer training) | best | **greedy** | 42 | 20 / 20 | 3.00 | 34.9 | 0 |
| 3M (longer training) | best | **greedy** | 43 | 20 / 20 | 3.00 | 80.4 | 0 |
| 3M (longer training) | best | **greedy** | 44 | 20 / 20 | 3.00 | 34.9 | 0 |
| 3M (longer training) | best | **greedy** | **mean** | **20.0 / 20** | | | |
| 3M (longer training) | best | sampled (extra) | 42 | 20 / 20 | 3.00 | 38.4 | 0 |
| 3M (longer training) | best | sampled (extra) | 43 | 20 / 20 | 3.00 | 39.7 | 0 |
| 3M (longer training) | best | sampled (extra) | 44 | 20 / 20 | 3.00 | 37.3 | 0 |
| 3M (longer training) | best | sampled (extra) | **mean** | **20.0 / 20** | | | |
| 3M (longer training) | final | **greedy** | 42 | 20 / 20 | 3.00 | 34.9 | 0 |
| 3M (longer training) | final | **greedy** | 43 | 0 / 20 | 0.00 | - | 0 |
| 3M (longer training) | final | **greedy** | 44 | 0 / 20 | 0.00 | - | 0 |
| 3M (longer training) | final | **greedy** | **mean** | **6.7 / 20** | | | |
| 3M (longer training) | final | sampled (extra) | 42 | 20 / 20 | 3.00 | 35.0 | 0 |
| 3M (longer training) | final | sampled (extra) | 43 | 0 / 20 | 0.00 | - | 0 |
| 3M (longer training) | final | sampled (extra) | 44 | 0 / 20 | 0.00 | - | 0 |
| 3M (longer training) | final | sampled (extra) | **mean** | **6.7 / 20** | | | |
| - | random, masked | reference | - | 0 / 20 | 0.10 | - | 0 |
| - | rule-based | reference | - | 20 / 20 | 3.00 | 34.9 | 0 |

Two drones, `barrier-two-goals`, queue 2, seeds 100000-100099:

| Budget | Model | Mode | Seed | Success | Mean deliveries | Mean steps of successes | Re-deliveries |
|---|---|---|---|---|---|---|---|
| 1M | best | **greedy** | 42 | 0 / 100 | 0.25 | - | 0 |
| 1M | best | **greedy** | 43 | 2 / 100 | 0.66 | 51.5 | 0 |
| 1M | best | **greedy** | 44 | 0 / 100 | 0.05 | - | 0 |
| 1M | best | **greedy** | **mean** | **0.7 / 100** | | | |
| 1M | best | sampled (extra) | 42 | 28 / 100 | 1.72 | 353.4 | 0 |
| 1M | best | sampled (extra) | 43 | 77 / 100 | 2.67 | 230.2 | 0 |
| 1M | best | sampled (extra) | 44 | 27 / 100 | 1.71 | 362.4 | 0 |
| 1M | best | sampled (extra) | **mean** | **44.0 / 100** | | | |
| 1M | final | **greedy** | 42 | 0 / 100 | 0.25 | - | 0 |
| 1M | final | **greedy** | 43 | 1 / 100 | 0.64 | 55.0 | 0 |
| 1M | final | **greedy** | 44 | 0 / 100 | 0.02 | - | 0 |
| 1M | final | **greedy** | **mean** | **0.3 / 100** | | | |
| 1M | final | sampled (extra) | 42 | 56 / 100 | 2.31 | 287.9 | 0 |
| 1M | final | sampled (extra) | 43 | 85 / 100 | 2.80 | 256.6 | 0 |
| 1M | final | sampled (extra) | 44 | 40 / 100 | 1.99 | 312.1 | 0 |
| 1M | final | sampled (extra) | **mean** | **60.3 / 100** | | | |
| 6M (longer training) | best | **greedy** | 42 | 94 / 100 | 2.83 | 38.1 | 0 |
| 6M (longer training) | best | **greedy** | 43 | 95 / 100 | 2.88 | 28.8 | 0 |
| 6M (longer training) | best | **greedy** | 44 | 73 / 100 | 2.46 | 37.7 | 0 |
| 6M (longer training) | best | **greedy** | **mean** | **87.3 / 100** | | | |
| 6M (longer training) | best | sampled (extra) | 42 | 100 / 100 | 3.00 | 33.6 | 0 |
| 6M (longer training) | best | sampled (extra) | 43 | 100 / 100 | 3.00 | 28.5 | 0 |
| 6M (longer training) | best | sampled (extra) | 44 | 100 / 100 | 3.00 | 37.0 | 0 |
| 6M (longer training) | best | sampled (extra) | **mean** | **100.0 / 100** | | | |
| 6M (longer training) | final | **greedy** | 42 | 5 / 100 | 0.96 | 55.0 | 0 |
| 6M (longer training) | final | **greedy** | 43 | 91 / 100 | 2.89 | 40.4 | 0 |
| 6M (longer training) | final | **greedy** | 44 | 73 / 100 | 2.51 | 40.8 | 0 |
| 6M (longer training) | final | **greedy** | **mean** | **56.3 / 100** | | | |
| 6M (longer training) | final | sampled (extra) | 42 | 21 / 100 | 1.77 | 221.3 | 0 |
| 6M (longer training) | final | sampled (extra) | 43 | 100 / 100 | 3.00 | 32.3 | 0 |
| 6M (longer training) | final | sampled (extra) | 44 | 100 / 100 | 3.00 | 38.4 | 0 |
| 6M (longer training) | final | sampled (extra) | **mean** | **73.7 / 100** | | | |
| - | random, masked | reference | - | 14 / 100 | 1.49 | 393.1 | 0 |
| - | rule-based | reference | - | 66 / 100 | 2.40 | 16.2 | 0 |

Two drones, `barrier-two-goals`, queue 2, seeds 100000-100019 (first 20):

| Budget | Model | Mode | Seed | Success | Mean deliveries | Mean steps of successes | Re-deliveries |
|---|---|---|---|---|---|---|---|
| 1M | best | **greedy** | 42 | 0 / 20 | 0.35 | - | 0 |
| 1M | best | **greedy** | 43 | 0 / 20 | 0.40 | - | 0 |
| 1M | best | **greedy** | 44 | 0 / 20 | 0.05 | - | 0 |
| 1M | best | **greedy** | **mean** | **0.0 / 20** | | | |
| 1M | best | sampled (extra) | 42 | 9 / 20 | 2.05 | 379.2 | 0 |
| 1M | best | sampled (extra) | 43 | 17 / 20 | 2.75 | 230.9 | 0 |
| 1M | best | sampled (extra) | 44 | 8 / 20 | 2.15 | 371.1 | 0 |
| 1M | best | sampled (extra) | **mean** | **11.3 / 20** | | | |
| 1M | final | **greedy** | 42 | 0 / 20 | 0.25 | - | 0 |
| 1M | final | **greedy** | 43 | 0 / 20 | 0.40 | - | 0 |
| 1M | final | **greedy** | 44 | 0 / 20 | 0.00 | - | 0 |
| 1M | final | **greedy** | **mean** | **0.0 / 20** | | | |
| 1M | final | sampled (extra) | 42 | 11 / 20 | 2.30 | 269.9 | 0 |
| 1M | final | sampled (extra) | 43 | 17 / 20 | 2.85 | 274.8 | 0 |
| 1M | final | sampled (extra) | 44 | 8 / 20 | 1.95 | 282.4 | 0 |
| 1M | final | sampled (extra) | **mean** | **12.0 / 20** | | | |
| 6M (longer training) | best | **greedy** | 42 | 20 / 20 | 3.00 | 45.0 | 0 |
| 6M (longer training) | best | **greedy** | 43 | 19 / 20 | 2.90 | 41.6 | 0 |
| 6M (longer training) | best | **greedy** | 44 | 14 / 20 | 2.30 | 49.4 | 0 |
| 6M (longer training) | best | **greedy** | **mean** | **17.7 / 20** | | | |
| 6M (longer training) | best | sampled (extra) | 42 | 20 / 20 | 3.00 | 31.0 | 0 |
| 6M (longer training) | best | sampled (extra) | 43 | 20 / 20 | 3.00 | 31.2 | 0 |
| 6M (longer training) | best | sampled (extra) | 44 | 20 / 20 | 3.00 | 38.3 | 0 |
| 6M (longer training) | best | sampled (extra) | **mean** | **20.0 / 20** | | | |
| 6M (longer training) | final | **greedy** | 42 | 0 / 20 | 0.75 | - | 0 |
| 6M (longer training) | final | **greedy** | 43 | 17 / 20 | 2.80 | 29.5 | 0 |
| 6M (longer training) | final | **greedy** | 44 | 12 / 20 | 2.30 | 44.8 | 0 |
| 6M (longer training) | final | **greedy** | **mean** | **9.7 / 20** | | | |
| 6M (longer training) | final | sampled (extra) | 42 | 6 / 20 | 1.85 | 237.0 | 0 |
| 6M (longer training) | final | sampled (extra) | 43 | 20 / 20 | 3.00 | 39.4 | 0 |
| 6M (longer training) | final | sampled (extra) | 44 | 20 / 20 | 3.00 | 46.2 | 0 |
| 6M (longer training) | final | sampled (extra) | **mean** | **15.3 / 20** | | | |
| - | random, masked | reference | - | 3 / 20 | 1.60 | 414.3 | 0 |
| - | rule-based | reference | - | 16 / 20 | 2.70 | 16.4 | 0 |

Training (per interval: K = 3 success rate of the training episodes,
sampled actions):

| Run | 0-1M | 1-2M | 2-3M | 3-4M | 4-5M | 5-6M |
|---|---|---|---|---|---|---|
| One drone, seed 42 | 0.00 → 0.98 | 0.99 → 1.00 | 0.99, 0.32 (2.25-2.5M), 1.00 | | | |
| One drone, seed 43 | 0.01 → 0.99 | 1.00 | 1.00 → 0.60 (2.75-3M) | | | |
| One drone, seed 44 | 0.00 → 0.58 | 0.95 → 1.00 | 1.00 → 0.94 → 0.00 (2.75-3M) | | | |
| Two drones, seed 42 | 0.23 → 0.41 | 0.82 → 0.98 | 1.00 | 0.99 → 0.98 | 0.01 → 0.00 | 0.02 → 0.17 |
| Two drones, seed 43 | 0.27 → 0.58 | 0.96 → 1.00 | 0.99 → 1.00 | 1.00 | 1.00 | 1.00 |
| Two drones, seed 44 | 0.26 → 0.37 | 0.73 → 0.98 | 0.99 | 1.00 | 1.00 | 1.00 |

(One-drone intervals are 250,000 steps, two-drone 500,000 steps, shown as
first → last of the intervals in that million.)

- At the 1M main budget REINFORCE is not yet greedy-usable: one drone
  8.7 / 100 (best) and 14.0 / 100 (final) mean greedy success, two drones
  0.7 / 100 and 0.3 / 100. The sampled policy already delivers: one drone
  79.0 / 100 (best) and 94.0 / 100 (final), two drones 44.0 / 100 and
  60.3 / 100, with long episodes (50-360 steps per success). The
  greedy-sampled gap is the same as in the earlier runs: before the
  entropy is low, the argmax action is often a blocked or idle move.
- Longer training: the best model reaches greedy 100 / 100 for all three
  one-drone seeds (34.9, 55.6, 34.9 steps; the rule policy needs 34.9),
  and 94, 95 and 73 / 100 for two drones (38.1, 28.8, 37.7 steps). The
  rule policy reaches 66 / 100 with two drones (its failures are
  deadlocks), so the two-drone best models beat it on success and are
  slower per success (16.2 steps for the rule policy's successes).
- Late collapse: the final 3M model of one-drone seeds 43 and 44 delivers
  nothing, greedy or sampled. Training success was 100% from about 1.75M
  steps with entropy falling to 0.04-0.08; seed 44 dropped to 0% in the
  last 250,000 steps, seed 43 to 60% (its final policy: 0 deliveries).
  Seed 42 had the same dip at 2.25-2.5M (32%) and recovered. Two drones,
  seed 42, collapsed at about 4M (training success 0.98 → 0.01) and was
  recovering slowly at 6M (17%); its final model: greedy 5 / 100. Not
  tested why; with entropy near 0 and no entropy bonus, one bad update
  can make a near-deterministic policy loop, and with no deliveries in an
  episode the moving-average baseline makes every action look bad. The
  best-by-test model is not affected, which is why the criteria report
  both.
- Re-deliveries: 0 in every row, as expected (see above).

### 256-256 policy, learning rate 3e-4, one drone, seed 42 (check only, not in the comparison)

- Run `runs/rf256-lr3e-4-barrier-pool5-k3-1m-seed42`: as the collapsed
  256-256 run above with `--learning-rate 0.0003`, 1,000,000 steps.
- It learns: 4,668 episodes in 1M steps (64-64 at 1e-3, same seed: 3,643;
  256-256 at 1e-3: about 1,900, NOOP). Free-request evaluation, seeds
  100000-100099: best greedy 15 / 100 (1.17 deliveries, 196.0 steps),
  sampled 100 / 100 (86.5 steps); final greedy 3 / 100, sampled 98 / 100
  (62.5 steps). The 64-64 1M run of the same seed: best greedy 0 / 100,
  sampled 100 / 100 (74.6 steps); final greedy 0 / 100, sampled 94 / 100.
- One seed, 1M only: the 256-256 network trains with the lower learning
  rate, about as far as 64-64 at 1M. Whether it reaches greedy 100 / 100
  by 3M is not tested.

## Additional experiment (not part of the comparison): linear learning-rate decay, two drones, seed 42

Not in the comparison tables above; the criteria setting keeps a fixed
learning rate.

- Question: does decaying the learning rate remove the collapse of the
  fixed-rate two-drone run of seed 42 at about 4M steps
  (`runs/rf-2goals-2drones-q2-k3-6m-seed42`)?
- Code: `train_reinforce.py --lr-decay linear` sets the policy's learning
  rate before each update to `learning_rate + (lr_final - learning_rate) *
  steps / total_timesteps` (`--lr-final`, default 1e-4). The default
  `--lr-decay none` keeps the fixed rate and adds nothing to the config;
  checked on a 30,000-step two-drone run against the previous code:
  config, weights, `episodes.csv` and `evaluations.csv` identical except
  the wall-clock column. Tests: 393 passed, 5 xfailed.
- Run `runs/rf-2goals-2drones-q2-k3-6m-lrdecay-seed42`: criteria setting
  for two drones (`barrier-two-goals`, queue 2, pool 1-5, K = 3, N = 500,
  compass, uniform costs, masking, request features, random starts,
  `--normalize-obs`, 64-64, entropy 0, one episode per update, eval every
  5,000 steps on 5 episodes), seed 42, 6,000,000 steps, learning rate
  1e-3 → 1e-4 linearly. 131,436 episodes, 5,935 s.

Free-request evaluation, seeds 100000-100099 (re-deliveries 0 in every row):

| Run | Model | Mode | Success | Mean deliveries | Mean steps of successes |
|---|---|---|---|---|---|
| Fixed 1e-3 | best (3,265,000) | **greedy** | 94 / 100 | 2.83 | 38.1 |
| Fixed 1e-3 | final | **greedy** | 5 / 100 | 0.96 | 55.0 |
| Linear 1e-3 → 1e-4 | best (4,985,000) | **greedy** | 89 / 100 | 2.82 | 37.3 |
| Linear 1e-3 → 1e-4 | final | **greedy** | 96 / 100 | 2.96 | 31.0 |
| Fixed 1e-3 | best | sampled | 100 / 100 | 3.00 | 33.6 |
| Fixed 1e-3 | final | sampled | 21 / 100 | 1.77 | 221.3 |
| Linear 1e-3 → 1e-4 | best | sampled | 99 / 100 | 2.99 | 31.2 |
| Linear 1e-3 → 1e-4 | final | sampled | 100 / 100 | 3.00 | 27.3 |

Training, per 500,000 steps (K = 3 success of the training episodes,
mean entropy):

| Steps | Fixed: success | Fixed: entropy | Linear: success | Linear: entropy |
|---|---|---|---|---|
| 0-0.5M | 0.23 | 2.63 | 0.24 | 3.01 |
| 0.5-1M | 0.41 | 1.80 | 0.45 | 2.22 |
| 1-1.5M | 0.82 | 1.35 | 0.94 | 1.26 |
| 1.5-2M | 0.98 | 0.94 | 0.99 | 0.79 |
| 2-2.5M | 1.00 | 0.46 | 1.00 | 0.54 |
| 2.5-3M | 1.00 | 0.30 | 1.00 | 0.43 |
| 3-3.5M | 0.99 | 0.20 | 1.00 | 0.35 |
| 3.5-4M | 0.98 | 0.19 | 1.00 | 0.34 |
| 4-4.5M | 0.01 | 0.19 | 1.00 | 0.31 |
| 4.5-5M | 0.00 | 0.17 | 1.00 | 0.31 |
| 5-5.5M | 0.02 | 0.28 | 1.00 | 0.29 |
| 5.5-6M | 0.17 | 0.54 | 1.00 | 0.27 |

- The collapse is gone in this run: from 2M steps on, every 250,000-step
  window has at least 99.7% training success (fixed rate: down to 0.4%
  at 4.75-5M). Episodes keep getting shorter (mean length 27 in the last
  500,000 steps, fixed rate 41-45 before its collapse).
- The final model is the best of the two runs here (greedy 96 / 100,
  31.0 steps); the best-by-test model (89 / 100) is chosen on 5 test
  episodes and is slightly worse than the final one on 100.
- The two runs differ from the first update on (the rate is below 1e-3
  from step 1), so they are different trajectories, not the same run
  with a smaller late step size. Entropy stays higher with the decay
  (0.34 vs 0.19 at 3.5-4M). One seed only: whether the decay prevents
  the collapse in general, or this trajectory simply did not meet it, is
  not tested. The 1M snapshot was saved but not evaluated (its learning
  rate at 1M is 8.5e-4, so it is not the criteria 1M model).

### Additional experiment: linear learning-rate decay, one drone, seeds 43 and 44

Not in the comparison tables; continues the check above on the two
one-drone runs whose fixed-rate final model collapsed.

- Runs `runs/rf-barrier-pool5-k3-3m-lrdecay-seed{43,44}`: criteria setting
  for one drone (`barrier`, queue 1, pool 1-5, K = 3, N = 500, compass,
  uniform costs, masking, request features, random starts,
  `--normalize-obs`, 64-64, entropy 0, one episode per update, eval every
  5,000 steps on 5 episodes), 3,000,000 steps, `--lr-decay linear`
  1e-3 → 1e-4. Run together; 46,017 and 43,056 episodes, 2,557 s and
  2,606 s. Compared with the fixed-rate runs
  `runs/rf-barrier-pool5-k3-3m-snap-seed{43,44}`.

Free-request evaluation, seeds 100000-100099 (re-deliveries 0 in every row):

| Seed | Run | Model | Greedy success | Greedy steps of successes | Sampled success | Sampled steps of successes |
|---|---|---|---|---|---|---|
| 43 | Fixed 1e-3 | best (1,230,000) | 100 / 100 | 55.6 | 100 / 100 | 39.6 |
| 43 | Fixed 1e-3 | final | 0 / 100 (0 deliveries) | - | 0 / 100 (0 deliveries) | - |
| 43 | Linear | best (2,175,000) | 100 / 100 | 34.9 | 100 / 100 | 37.9 |
| 43 | Linear | final | 100 / 100 | 35.1 | 100 / 100 | 35.9 |
| 44 | Fixed 1e-3 | best (1,810,000) | 100 / 100 | 34.9 | 100 / 100 | 36.7 |
| 44 | Fixed 1e-3 | final | 0 / 100 (0 deliveries) | - | 0 / 100 (0 deliveries) | - |
| 44 | Linear | best (2,085,000) | 100 / 100 | 34.9 | 100 / 100 | 41.5 |
| 44 | Linear | final | 88 / 100 (2.82 deliveries) | 35.9 | 100 / 100 | 36.7 |

Training, per 250,000 steps: K = 3 success of the training episodes /
mean entropy:

| Steps | Seed 43 fixed | Seed 43 linear | Seed 44 fixed | Seed 44 linear |
|---|---|---|---|---|
| 0-0.25M | 0.01 / 1.40 | 0.01 / 1.36 | 0.00 / 1.40 | 0.00 / 1.52 |
| 0.25-0.5M | 0.25 / 1.24 | 0.00 / 1.20 | 0.00 / 1.33 | 0.03 / 1.40 |
| 0.5-0.75M | 0.72 / 0.88 | 0.04 / 0.75 | 0.07 / 1.28 | 0.17 / 1.15 |
| 0.75-1M | 0.99 / 0.62 | 0.45 / 0.97 | 0.58 / 1.16 | 0.54 / 1.04 |
| 1-1.25M | 1.00 / 0.30 | 0.97 / 0.85 | 0.95 / 0.69 | 0.86 / 0.92 |
| 1.25-1.5M | 0.99 / 0.17 | 1.00 / 0.56 | 0.95 / 0.44 | 0.98 / 0.68 |
| 1.5-1.75M | 1.00 / 0.12 | 1.00 / 0.36 | 0.99 / 0.27 | 1.00 / 0.41 |
| 1.75-2M | 1.00 / 0.08 | 1.00 / 0.25 | 1.00 / 0.16 | 1.00 / 0.29 |
| 2-2.25M | 1.00 / 0.06 | 1.00 / 0.19 | 1.00 / 0.10 | 1.00 / 0.21 |
| 2.25-2.5M | 1.00 / 0.05 | 1.00 / 0.15 | 1.00 / 0.09 | 1.00 / 0.14 |
| 2.5-2.75M | 1.00 / 0.04 | 1.00 / 0.14 | 0.94 / 0.08 | 1.00 / 0.13 |
| 2.75-3M | **0.60** / 0.16 | 1.00 / 0.13 | **0.00** / 0.17 | 1.00 / 0.11 |

- The end-of-run collapse is gone in both seeds: from 1.8M steps on,
  every 50,000-step window of the decay runs has at least 99.4% training
  success (fixed rate: 0% windows from 2.8M (seed 43) and 2.65M (seed 44)).
  Their last checkpoint tests are 5 / 5; the fixed-rate runs' are 0 / 5.
- Entropy falls more slowly with the decay and ends at 0.11-0.13; the
  fixed-rate runs went down to 0.04-0.08 before collapsing.
- Final models: seed 43 greedy 100 / 100 (35.1 steps); seed 44 greedy
  88 / 100 although its training success is 100% (sampled 100 / 100), the
  same greedy-sampled gap as before. Best models: 100 / 100, 34.9 steps,
  the rule policy's length, for both seeds.
- Cost: the decay learns slower early in seed 43 (training success 0.45
  at 0.75-1M, fixed 0.99); seed 44 is about the same. The decay rate
  depends on the total budget, so a 3M decay run is not a 1M run at its
  1M point (rate 7e-4); the 1M snapshots were saved but not evaluated.
- With the two-drone seed 42 run above, the decay removed the collapse in
  all three runs where the fixed rate had it. Three runs, and the decay
  changes the whole trajectory, so what stops the collapse (the smaller
  late step size or the higher entropy) is not separated.

## Template for the next run

```text
Run / output folder:
Idea:
Settings changed from the shared setup:
Training steps and seed, evaluation policy:
Evaluation results (deliveries, blocked moves, length, success, reward, training time):
Observations and next question:
```
