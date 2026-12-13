# Evaluation and comparison

`evaluation/evaluate_agents.py` evaluates an existing agent greedily through
`get_q_values(state)` and does not invoke its update or epsilon-decay methods.
It restores a tabular agent's Q-table and epsilon afterward. Metrics are mean
episode reward, success rate, mean steps, and failure rate; success is a
`goal_reached` termination and failure is every other terminal reason.

`evaluation/compare_algorithms.py` compares only agents supplied by the caller
using an `env_factory`, so each agent receives a fresh, equivalent environment.
Unavailable agents are returned as unavailable, not as fabricated zero rows.
CSV output uses exclusive creation to protect prior results.

Run the loader CLI with `python -m evaluation.compare_algorithms --episodes 100
--seed 7 --difficulty medium`. It attempts the existing Q-Learning and SARSA
model paths and reports Expected SARSA unavailable until Person 4 supplies its
implementation and model. Use `--output` for a new result path; existing CSVs
are never replaced.

`evaluation/learning_curves.py` reads real episode CSV logs and can write
learning curves, reward comparison, and success-rate comparison plots. The
suggested repository outputs are `results/plots/learning_curves.png`,
`results/plots/reward_comparison.png`, and
`results/plots/success_rate.png`.

Generate plots with `python -m evaluation.learning_curves
--learning-log SARSA=logs/sarsa.csv --comparison-csv
results/comparison_results.csv`. Existing plot files are protected from
replacement; select another `--output-dir` for a new run.

Example comparison is best assembled by the project owner after Person 4
provides Expected SARSA and a trained model. The evaluation functions accept
already loaded agent instances; evaluation does not load untrusted pickle
files or train/retrain agents.
