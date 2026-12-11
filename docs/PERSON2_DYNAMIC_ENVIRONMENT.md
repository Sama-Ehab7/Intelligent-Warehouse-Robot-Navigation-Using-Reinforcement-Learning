# Person 2 - Dynamic Environment Layer

Full details: `docs/DYNAMIC_ENVIRONMENT_CONTRACT.md`.

Modules: `environment/battery.py`, `charging_station.py`, `moving_obstacles.py`, `random_events.py`, `adaptive_difficulty.py`; integrated in `state.py`, `transition.py` (multi-robot helper) and `warehouse_env.py`. Configuration (battery, station, paths, blockage settings, reward values, difficulty levels) is in `environment/config.py`.

Run the tests with `python -m pytest` from the project root.
