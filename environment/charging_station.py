class ChargingStation:
    """
    Charging station inside the warehouse.

    The robot can recharge only while standing on the station.
    """

    def __init__(self, position=(0, 1)):
        self.position = tuple(position)

    def is_robot_at_station(self, robot_position):
        """Check whether the robot is on the charging station."""

        return tuple(robot_position) == self.position

    def recharge(self, robot_position, battery):
        """
        Recharge the battery if the robot is on the station.

        Returns:
            bool: True if the battery was recharged.
        """

        if not self.is_robot_at_station(robot_position):
            return False

        battery.recharge()

        return True
