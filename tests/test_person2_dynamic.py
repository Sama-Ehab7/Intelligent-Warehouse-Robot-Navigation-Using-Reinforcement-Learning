from environment.warehouse_env import WarehouseEnv
from environment.actions import Action
from environment.battery import BatterySystem
from environment.charging_station import ChargingStation
from environment.adaptive_difficulty import AdaptiveDifficultyController

def test_battery_consumption_and_recharge():
    b=BatterySystem(max_battery=10,movement_cost=2,wait_cost=1)
    b.consume('RIGHT'); assert b.level == 8
    b.recharge(); assert b.level == 10

def test_charging_only_at_station():
    b=BatterySystem(max_battery=10); b.level=3; c=ChargingStation((1,1))
    assert not c.recharge((0,0),b); assert b.level == 3
    assert c.recharge((1,1),b); assert b.level == 10

def test_state_key_contains_dynamic_fields():
    env=WarehouseEnv(enable_dynamics=False); s=env.reset()
    assert len(s.to_key()) == 6

def test_env_api_and_battery_integration():
    env=WarehouseEnv(enable_dynamics=False); s=env.reset()
    ns,r,done,info=env.step(Action.RIGHT)
    assert ns.battery_level == 99 and info['battery_level'] == 99
    assert isinstance(done,bool)

def test_recharge_action_only_at_station():
    env=WarehouseEnv(enable_dynamics=False); env.reset()
    env.robot_position=(0,1); env.battery.level=50
    _,_,_,_=env.step(Action.RECHARGE)
    assert env.battery.level == 100

def test_adaptive_difficulty_controller():
    c=AdaptiveDifficultyController(window_size=2)
    c.record_episode(80,True); c.record_episode(90,True)
    assert c.level == 1

def test_environment_exposes_dynamic_features():
    env = WarehouseEnv(enable_dynamics=True)
    state = env.reset()
    assert state.battery_level == env.battery.max_battery
    assert state.charging_station == env.charging_station.position
    assert isinstance(state.moving_obstacles, frozenset)
    assert isinstance(state.temporary_blockages, frozenset)

def test_adaptive_environment_is_connected():
    env = WarehouseEnv(enable_dynamics=False, adaptive_difficulty=True)
    assert env.difficulty_controller is not None
    assert env.blockage_manager.probability >= 0
