import pytest
from environment.adaptive_difficulty import AdaptiveDifficultyController, get_difficulty_settings
from environment.warehouse_env import WarehouseEnv
from environment.actions import Action


def play(ctrl, n, reward, success):
    for _ in range(n): ctrl.record_episode(reward, success)


def test_three_levels_defined():
    assert [get_difficulty_settings(i)['name'] for i in range(3)] == ['easy', 'medium', 'hard']


@pytest.mark.parametrize('name,obstacles,battery', [('easy', 0, 100), ('medium', 1, 100), ('hard', 3, 60)])
def test_each_fixed_difficulty_works(name, obstacles, battery):
    env = WarehouseEnv(difficulty=name, seed=1)
    state = env.reset()
    assert len(env.moving_obstacles.obstacles) == obstacles
    assert state.battery_level == battery
    for _ in range(30):                      # runs without errors
        if env.done: env.reset()
        env.step(Action.WAIT)


def test_fixed_difficulty_never_changes():
    env = WarehouseEnv(difficulty='hard')
    for _ in range(3):
        env.reset()
        env.max_steps = 1; env.step(Action.WAIT)
    assert env.current_difficulty == 2 and env.difficulty_controller is None


def test_good_performance_raises_difficulty():
    c = AdaptiveDifficultyController(window_size=5)
    play(c, 5, 80, True);  assert c.level == 1
    play(c, 5, 80, True);  assert c.level == 2
    play(c, 5, 80, True);  assert c.level == 2          # capped at Hard


def test_poor_performance_lowers_difficulty():
    c = AdaptiveDifficultyController(window_size=5, initial_level=2)
    play(c, 5, -150, False); assert c.level == 1
    play(c, 5, -150, False); assert c.level == 0
    play(c, 5, -150, False); assert c.level == 0        # floored at Easy


def test_middle_performance_keeps_difficulty():
    c = AdaptiveDifficultyController(window_size=10, initial_level=1)
    for i in range(10): c.record_episode(0, i < 6)      # 60% success
    assert c.level == 1


def test_no_change_before_window_full_and_window_resets_after_change():
    c = AdaptiveDifficultyController(window_size=5)
    play(c, 4, 80, True); assert c.level == 0
    c.record_episode(80, True); assert c.level == 1
    assert c.success_rate == 0.0 and len(c.successes) == 0   # new level judged on new episodes


def test_statistics_tracked():
    c = AdaptiveDifficultyController(window_size=4)
    c.record_episode(10, True); c.record_episode(20, False)
    assert c.average_reward == 15 and c.success_rate == 0.5


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        AdaptiveDifficultyController(success_threshold=0.3, low_success_threshold=0.5)


def test_env_moves_between_levels_based_on_performance():
    env = WarehouseEnv(adaptive_difficulty=True, enable_dynamics=True, seed=2)
    env.difficulty_controller.window_size = 2
    seen = []
    def episode(win):
        env.reset(); seen.append(env.current_difficulty)
        if win:
            env.robot_position = (10, 11); env.step(Action.RIGHT)
        else:
            env.max_steps = 1; env.step(Action.WAIT); env.max_steps = 200
    for _ in range(2): episode(True)     # Easy -> Medium
    for _ in range(2): episode(True)     # Medium -> Hard
    episode(True)
    assert seen[-1] == 2
    for _ in range(4): episode(False)    # Hard -> Medium -> Easy
    env.reset()
    assert env.current_difficulty == 0
    assert len(env.difficulty_controller.transition_history) == 4
    assert env.difficulty_controller.transition_history[0]["to_name"] == "medium"
    assert env.difficulty_controller.transition_history[-1]["to_name"] == "easy"
