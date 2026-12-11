# Intelligent Warehouse Robot Navigation Using Reinforcement Learning

Course: Supervised and Unsupervised Learning.

* Core environment (Person 1) and dynamic layer (Person 2): `environment/`
* Environment contract for the team: `docs/DYNAMIC_ENVIRONMENT_CONTRACT.md`
* Tests: `python -m pytest` (run from this folder)

```python
from environment.warehouse_env import WarehouseEnv
env = WarehouseEnv()                      # or difficulty="hard" / adaptive_difficulty=True
state = env.reset()
state, reward, done, info = env.step(3)   # RIGHT
env.render()
```
