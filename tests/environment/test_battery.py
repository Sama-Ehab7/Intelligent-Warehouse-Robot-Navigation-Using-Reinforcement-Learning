import pytest
from environment.battery import BatterySystem
from environment.warehouse_env import WarehouseEnv
from environment.actions import Action


def test_battery_initializes_full():
    assert BatterySystem(max_battery=50).level == 50
    env = WarehouseEnv()
    assert env.reset().battery_level == env.battery.max_battery


def test_battery_decreases_after_movement():
    env = WarehouseEnv(enable_dynamics=False); env.reset()
    _, _, _, info = env.step(Action.RIGHT)
    assert info['battery_level'] == env.battery.max_battery - 1


def test_wait_consumes_and_recharge_action_does_not():
    b = BatterySystem(max_battery=10, movement_cost=2, wait_cost=1)
    b.consume('WAIT'); assert b.level == 9
    b.consume('RECHARGE'); assert b.level == 9


def test_blocked_move_still_costs_energy():
    env = WarehouseEnv(enable_dynamics=False); env.reset()
    env.step(Action.UP)  # boundary
    assert env.battery.level == env.battery.max_battery - 1


def test_battery_never_negative():
    b = BatterySystem(max_battery=3, movement_cost=2)
    for _ in range(5): b.consume('UP')
    assert b.level == 0 and b.is_depleted


def test_battery_never_exceeds_max():
    b = BatterySystem(max_battery=10); b.level = 9
    b.recharge(); assert b.level == 10
    b.recharge(); assert b.level == 10


def test_invalid_config():
    with pytest.raises(ValueError):
        BatterySystem(max_battery=0)
