
import pytest

from environment.actions import (
    Action,
    get_action_delta,
    get_all_actions,
    get_action_count
)


def test_action_ids():
    assert Action.UP == 0
    assert Action.DOWN == 1
    assert Action.LEFT == 2
    assert Action.RIGHT == 3
    assert Action.WAIT == 4
    assert Action.RECHARGE == 5


def test_action_count():
    assert get_action_count() == 6


def test_all_actions():
    assert len(get_all_actions()) == 6


@pytest.mark.parametrize(
    "action, expected",
    [
        (Action.UP, (0, -1)),
        (Action.DOWN, (0, 1)),
        (Action.LEFT, (-1, 0)),
        (Action.RIGHT, (1, 0)),
        (Action.WAIT, (0, 0)),
        (Action.RECHARGE, (0, 0)),
    ]
)
def test_action_delta(action, expected):
    assert get_action_delta(action) == expected


def test_invalid_action():
    with pytest.raises(ValueError):
        get_action_delta(10)
