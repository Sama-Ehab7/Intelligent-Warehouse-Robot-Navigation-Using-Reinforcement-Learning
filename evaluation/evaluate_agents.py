
"""Non-training evaluation for agents implementing the shared Q-value API."""

import copy
import random

import numpy as np

from environment.actions import Action
from environment.config import DIFFICULTY_NAMES


def evaluate_agent(agent, env, episodes=20, seed=None, max_steps=None):
    """Evaluate agents with reproducible random tie-breaking."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")

    if not callable(getattr(agent, "get_q_values", None)):
        raise TypeError("agent must implement get_q_values(state)")

    original_table_object = getattr(agent, "q_table", None)
    original_table = (
        copy.deepcopy(original_table_object)
        if original_table_object is not None else None
    )
    original_epsilon = getattr(agent, "epsilon", None)

    blockage_rng = getattr(
        getattr(env, "blockage_manager", None), "random", None
    )
    original_rng_state = (
        blockage_rng.getstate() if blockage_rng is not None else None
    )
    controller = getattr(env, "difficulty_controller", None)
    original_controller_state = (
        copy.deepcopy(controller.__dict__) if controller is not None else None
    )
    original_current_difficulty = getattr(env, "current_difficulty", None)

    limit = max_steps if max_steps is not None else getattr(env, "max_steps", 200)

    if limit <= 0:
        raise ValueError("max_steps must be positive")

    # Independent seeded RNG for fair, reproducible tie-breaking.
    tie_rng = random.Random(seed)

    rows = []

    try:
        for episode in range(episodes):

            if seed is not None and blockage_rng is not None:
                blockage_rng.seed(int(seed) + episode)

            state = env.reset()
            total_reward = 0.0
            done = False
            steps = 0
            info = {}

            while not done and steps < limit:

                values = np.asarray(
                    agent.get_q_values(state), dtype=float
                )

                if (
                    values.shape != (len(Action),)
                    or not np.all(np.isfinite(values))
                ):
                    raise ValueError(
                        "agent returned invalid Q-values during evaluation"
                    )

                best_actions = np.flatnonzero(
                    values == np.max(values)
                )

                action_index = tie_rng.choice(best_actions.tolist())
                action = Action(int(action_index))

                state, reward, done, info = env.step(action)

                total_reward += float(reward)
                steps += 1

            if not done:
                raise RuntimeError(
                    "Environment did not terminate within the evaluation step limit"
                )

            reason = info.get("termination_reason")
            success = (
                reason == "goal_reached"
                or getattr(
                    state, "is_goal_reached", lambda: False
                )()
            )

            rows.append({
                "episode": episode + 1,
                "total_reward": total_reward,
                "steps": steps,
                "success": bool(success),
                "terminal_reason": reason,
                "battery_level": info.get("battery_level"),
            })

    finally:
        if original_table is not None:
            original_table_object.clear()
            original_table_object.update(original_table)
            agent.q_table = original_table_object

        if original_epsilon is not None:
            agent.epsilon = original_epsilon

        if original_rng_state is not None:
            blockage_rng.setstate(original_rng_state)

        if original_controller_state is not None and controller is not None:
            controller.__dict__.clear()
            controller.__dict__.update(original_controller_state)
            if hasattr(env, "_apply_difficulty") and original_current_difficulty is not None:
                env._apply_difficulty(original_current_difficulty)

    from evaluation.metrics import summarize_episodes

    result = summarize_episodes(rows)

    level = getattr(env, "current_difficulty", None)
    difficulty = (
        DIFFICULTY_NAMES[level]
        if isinstance(level, int)
        and 0 <= level < len(DIFFICULTY_NAMES)
        else ("medium" if level is None else level)
    )

    result.update({
        "difficulty": difficulty,
        "seed": seed,
        "episodes": episodes,
    })

    return result
