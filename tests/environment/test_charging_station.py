from environment.warehouse_env import WarehouseEnv
from environment.actions import Action
from environment.charging_station import ChargingStation
from environment.battery import BatterySystem
from environment.config import INVALID_RECHARGE_PENALTY, WAIT_PENALTY


def make_env():
    env = WarehouseEnv(enable_dynamics=False); env.reset(); return env


def test_recharge_at_station_restores_full_battery():
    env = make_env()
    env.robot_position = env.charging_station.position
    env.battery.level = 20
    _, reward, _, info = env.step(Action.RECHARGE)
    assert env.battery.level == env.battery.max_battery
    assert reward == 0 and info['battery_level'] == env.battery.max_battery


def test_cannot_recharge_elsewhere():
    env = make_env(); env.battery.level = 20
    _, reward, _, _ = env.step(Action.RECHARGE)   # robot is at (0, 0)
    assert env.battery.level == 20
    assert reward == INVALID_RECHARGE_PENALTY


def test_recharge_does_not_move_robot():
    env = make_env()
    for pos in [(0, 0), env.charging_station.position]:
        env.reset(); env.robot_position = pos
        next_state, _, _, info = env.step(Action.RECHARGE)
        assert next_state.robot_position == pos and info['moved'] is False


def test_full_battery_recharge_is_a_wasted_action():
    env = make_env(); env.robot_position = env.charging_station.position
    _, reward, _, _ = env.step(Action.RECHARGE)
    assert reward == WAIT_PENALTY


def test_station_helper_and_visible_in_state_and_render(capsys):
    c = ChargingStation((1, 1)); b = BatterySystem(10); b.level = 1
    assert not c.recharge((0, 0), b) and b.level == 1
    assert c.recharge((1, 1), b) and b.level == 10
    env = make_env()
    cx, cy = env.charging_station.position
    assert env.reset().grid[cy, cx] == 5   # CHARGING_STATION cell id
    env.render(); assert 'C' in capsys.readouterr().out
