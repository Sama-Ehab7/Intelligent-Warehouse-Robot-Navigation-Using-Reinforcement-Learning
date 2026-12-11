class BatterySystem:
    """
    Simple battery system for the warehouse robot.

    The battery decreases when the robot acts and is fully restored
    when the robot recharges at the charging station.
    """

    def __init__(
        self,
        max_battery=100,
        movement_cost=1,
        wait_cost=1,
        recharge_amount=None
    ):

        if max_battery <= 0:
            raise ValueError("Battery capacity must be positive.")

        if movement_cost < 0 or wait_cost < 0:
            raise ValueError("Battery costs cannot be negative.")

        self.max_battery = int(max_battery)
        self.movement_cost = int(movement_cost)
        self.wait_cost = int(wait_cost)

        # None means: recharge restores the full battery
        self.recharge_amount = recharge_amount

        self.level = self.max_battery

    def reset(self):
        """Fill the battery."""

        self.level = self.max_battery

    def consume(self, action_name):
        """
        Decrease the battery according to the action name.

        UP / DOWN / LEFT / RIGHT -> movement_cost
        WAIT                     -> wait_cost
        RECHARGE                 -> 0
        """

        if action_name in ("UP", "DOWN", "LEFT", "RIGHT"):
            cost = self.movement_cost

        elif action_name == "WAIT":
            cost = self.wait_cost

        else:
            cost = 0

        # The battery can never become negative
        self.level = max(0, self.level - cost)

        return self.level

    def recharge(self):
        """
        Recharge the battery (never above max_battery).

        Returns:
            int: Amount of energy added.
        """

        old_level = self.level

        if self.recharge_amount is None:
            amount = self.max_battery
        else:
            amount = self.recharge_amount

        self.level = min(self.max_battery, self.level + amount)

        return self.level - old_level

    @property
    def is_depleted(self):
        return self.level <= 0

    @property
    def is_full(self):
        return self.level >= self.max_battery
