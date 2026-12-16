## REINFORCE models

Trained REINFORCE policies (64-64 MLP, PyTorch) for the drone warehouse.
Setup as in the main README, with the training extras:
`python -m pip install -e '.[training]'`. Run the commands from the
repository root.

Each folder in `models/reinforce/` holds one policy (`<name>.pt`) and the
`config.json` of the run that trained it. Each policy is the run's best
checkpoint: the one with the highest mean reward in the greedy test run
every 5,000 steps (5 episodes) during training.

| File | Drones, layout | Training steps | Seed | Best checkpoint at | Greedy success, seeds 100000-100099 |
|---|---|---|---|---|---|
| `reinforce_1drone_3m_seed42/reinforce_1drone_3m_seed42.pt` | 1, `barrier` | 3,000,000 | 42 | 1,450,000 | 100 / 100 |
| `reinforce_1drone_3m_seed43/reinforce_1drone_3m_seed43.pt` | 1, `barrier` | 3,000,000 | 43 | 1,230,000 | 100 / 100 |
| `reinforce_1drone_3m_seed44/reinforce_1drone_3m_seed44.pt` | 1, `barrier` | 3,000,000 | 44 | 1,810,000 | 100 / 100 |
| `reinforce_2drones_6m_seed42/reinforce_2drones_6m_seed42.pt` | 2, `barrier-two-goals` | 6,000,000 | 42 | 3,265,000 | 94 / 100 |
| `reinforce_2drones_6m_seed43/reinforce_2drones_6m_seed43.pt` | 2, `barrier-two-goals` | 6,000,000 | 43 | 4,915,000 | 95 / 100 |
| `reinforce_2drones_6m_seed44/reinforce_2drones_6m_seed44.pt` | 2, `barrier-two-goals` | 6,000,000 | 44 | 5,065,000 | 73 / 100 |

Common setting: K = 3 deliveries, at most 500 steps, requests drawn from
boxes 1-5 (one active request with one drone, two with two drones), compass
actions, uniform action cost, action masking, request features, random
starts, scaled observations, learning rate 0.001.

### Evaluate

100 episodes on seeds 100000-100099, the environment drawing every request.
The script prints one JSON line per mode; the `"mode": "greedy"` line is
the result (the `"sample"` line is the sampled policy).

```bash
python checks/greedy_sample_eval.py models/reinforce/reinforce_1drone_3m_seed42 \
  --free-request --episodes 100 --seed 100000 --models reinforce_1drone_3m_seed42
```

For another model, replace both names with that folder's name.

### Train again

One drone (`--seed 42`, `43` or `44`):

```bash
python train_reinforce.py train --layout barrier --drones 1 \
  --request-pool 1 2 3 4 5 --action-mode compass --action-cost-mode uniform \
  --action-mask --request-features --start-mode random --target-deliveries 3 \
  --max-steps 500 --normalize-obs --learning-rate 0.001 \
  --eval-freq 5000 --eval-episodes 5 --total-timesteps 3000000 \
  --seed 42 --output-dir runs/reinforce-1drone-seed42
```

Two drones:

```bash
python train_reinforce.py train --layout barrier-two-goals --drones 2 \
  --request-pool 1 2 3 4 5 --action-mode compass --action-cost-mode uniform \
  --action-mask --request-features --start-mode random --target-deliveries 3 \
  --max-steps 500 --normalize-obs --learning-rate 0.001 \
  --eval-freq 5000 --eval-episodes 5 --total-timesteps 6000000 \
  --seed 42 --output-dir runs/reinforce-2drones-seed42
```

The run folder gets `best_model.pt` (the best checkpoint, as above) and
`final_model.pt` (the weights at the last step).
