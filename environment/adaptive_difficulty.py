"""
Performance-based difficulty controller (Bonus Challenge 4: Adaptive Environment).

Levels: 0 = Easy, 1 = Medium, 2 = Hard (parameters live in environment/config.py).
After every `window_size` COMPLETED episodes the controller looks at the
success rate and the average reward of that window:
  * success_rate >= success_threshold AND average_reward >= reward_up_threshold
      -> level + 1 (harder)
  * success_rate <  low_success_threshold OR average_reward < reward_down_threshold
      -> level - 1 (easier)
  * otherwise the level stays the same.
After a change the window is cleared, so the new level is judged only on
episodes played at that level. Difficulty never changes inside an episode.
"""
from environment.config import (
    DIFFICULTY_LEVELS, DIFFICULTY_NAMES, ADAPTIVE_WINDOW_SIZE, ADAPTIVE_SUCCESS_UP,
    ADAPTIVE_SUCCESS_DOWN, ADAPTIVE_REWARD_UP, ADAPTIVE_REWARD_DOWN)


def level_from_name(name):
    """'easy' / 'medium' / 'hard' (or an int level 0-2) -> level number."""
    if isinstance(name, int):
        level = name
    else:
        try:
            level = DIFFICULTY_NAMES.index(str(name).lower())
        except ValueError:
            raise ValueError(f'Unknown difficulty: {name}')
    if level not in DIFFICULTY_LEVELS:
        raise ValueError(f'Unknown difficulty level: {level}')
    return level


def get_difficulty_settings(level):
    """Return a copy of the parameter dict of a difficulty level."""
    return dict(DIFFICULTY_LEVELS[level_from_name(level)])


class AdaptiveDifficultyController:
    def __init__(self, success_threshold=ADAPTIVE_SUCCESS_UP,
                 low_success_threshold=ADAPTIVE_SUCCESS_DOWN,
                 window_size=ADAPTIVE_WINDOW_SIZE, min_level=0,
                 max_level=len(DIFFICULTY_LEVELS) - 1, initial_level=0,
                 reward_up_threshold=ADAPTIVE_REWARD_UP,
                 reward_down_threshold=ADAPTIVE_REWARD_DOWN):
        if not 0 <= low_success_threshold < success_threshold <= 1:
            raise ValueError('Success thresholds must satisfy 0 <= low < high <= 1.')
        if window_size <= 0 or not min_level <= initial_level <= max_level:
            raise ValueError('Invalid window size or level range.')
        self.success_threshold = success_threshold
        self.low_success_threshold = low_success_threshold
        self.reward_up_threshold = reward_up_threshold
        self.reward_down_threshold = reward_down_threshold
        self.window_size = window_size
        self.min_level, self.max_level = min_level, max_level
        self.initial_level = initial_level
        self.level = initial_level
        self.rewards, self.successes = [], []
        self.episode_count = 0
        self.history = []

    def reset(self):
        self.level = self.initial_level
        self.rewards.clear()
        self.successes.clear()
        self.episode_count = 0
        self.history.clear()

    @property
    def transition_history(self):
        return list(self.history)

    @property
    def level_name(self):
        return DIFFICULTY_LEVELS[self.level]['name']

    def record_episode(self, total_reward, success):
        """Store one finished episode and (if the window is full) adapt. Returns the level."""
        self.episode_count += 1
        self.rewards.append(float(total_reward))
        self.successes.append(bool(success))
        self.rewards = self.rewards[-self.window_size:]
        self.successes = self.successes[-self.window_size:]
        if len(self.successes) < self.window_size:
            return self.level
        rate, avg = self.success_rate, self.average_reward
        new_level = self.level
        if rate >= self.success_threshold and avg >= self.reward_up_threshold:
            new_level = min(self.max_level, self.level + 1)
        elif rate < self.low_success_threshold or avg < self.reward_down_threshold:
            new_level = max(self.min_level, self.level - 1)
        if new_level != self.level:
            old_level = self.level
            self.level = new_level
            self.history.append({
                "episode": self.episode_count,
                "from_level": old_level,
                "to_level": new_level,
                "from_name": DIFFICULTY_LEVELS[old_level]["name"],
                "to_name": DIFFICULTY_LEVELS[new_level]["name"],
                "average_reward": avg,
                "success_rate": rate,
            })
            # judge the new level only on new episodes
            self.rewards.clear()
            self.successes.clear()
        return self.level

    @property
    def average_reward(self):
        return sum(self.rewards) / len(self.rewards) if self.rewards else 0.0

    @property
    def success_rate(self):
        return sum(self.successes) / len(self.successes) if self.successes else 0.0
