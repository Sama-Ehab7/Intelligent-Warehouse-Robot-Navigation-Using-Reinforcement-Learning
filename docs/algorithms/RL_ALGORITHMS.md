# Tabular RL interfaces

The shared environment action order is defined by `environment.actions.Action`.
State keys come from `WarehouseState.to_key()`.

## Q-Learning

`agents/q_learning.py` is the existing Q-Learning implementation and remains
owned by Person 2. It uses `choose_action(state, training=True)`,
`get_q_values(state)`, and `update(state, action, reward, next_state, done)`.

## SARSA

`agents/sarsa.py` implements tabular on-policy SARSA. Its update consumes the
sampled `next_action` for non-terminal transitions and uses only `reward` for
terminal transitions. Defaults are alpha 0.1, gamma 0.95, epsilon 1.0, decay
0.995 and minimum epsilon 0.01. Pass `seed` for a reproducible agent RNG.

Train from the repository root:

```powershell
python -m training.train_sarsa --episodes 5000 --seed 7 --difficulty medium
```

Default outputs are `models/sarsa.pkl` and `logs/sarsa.csv`. Existing output
paths are protected: training fails rather than overwriting them. Pass custom
paths for additional runs. Models are versioned pickle payloads; only load
trusted pickle files.

## Expected SARSA

Expected SARSA belongs to Person 4. No implementation is currently present.
Do not substitute another algorithm for it.
