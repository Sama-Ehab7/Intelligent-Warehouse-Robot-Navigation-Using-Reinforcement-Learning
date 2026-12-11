
from environment.terminal_conditions import (
    check_termination,
    TerminationReason
)


def test_goal_reached():
    done, reason = check_termination(
        (11, 11), (11, 11), 10
    )

    assert done is True
    assert reason == TerminationReason.GOAL_REACHED


def test_max_steps_reached():
    done, reason = check_termination(
        (5, 5), (11, 11), 200
    )

    assert done is True
    assert reason == TerminationReason.MAX_STEPS_REACHED


def test_episode_not_finished():
    done, reason = check_termination(
        (5, 5), (11, 11), 50
    )

    assert done is False
    assert reason is None


def test_battery_depleted():
    done, reason = check_termination(
        (5, 5), (11, 11), 50,
        battery_depleted=True
    )

    assert done is True
    assert reason == TerminationReason.BATTERY_DEPLETED


def test_goal_has_priority():
    done, reason = check_termination(
        (11, 11), (11, 11), 200,
        battery_depleted=True
    )

    assert done is True
    assert reason == TerminationReason.GOAL_REACHED


def test_custom_max_steps():
    done, reason = check_termination(
        (5, 5), (11, 11), 100,
        max_steps=100
    )

    assert done is True
    assert reason == TerminationReason.MAX_STEPS_REACHED
