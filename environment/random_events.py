import random


class TemporaryBlockageManager:
    """
    Randomly closes warehouse cells for a few steps.
    """

    def __init__(
        self,
        duration=5,
        probability=0.05,
        eligible_positions=None,
        seed=None
    ):

        if duration <= 0:
            raise ValueError("Blockage duration must be positive.")

        if not 0 <= probability <= 1:
            raise ValueError("Blockage probability must be between 0 and 1.")

        self.duration = int(duration)
        self.probability = float(probability)

        # Cells that are allowed to be blocked
        self.eligible_positions = [
            tuple(cell) for cell in (eligible_positions or [])
        ]

        self.random = random.Random(seed)

        # cell -> remaining steps
        self.blockages = {}

    def reset(self):
        self.blockages.clear()

    def update(self, occupied_positions, moving_obstacles=None):
        """
        Called once per environment step.

        1. Count down active blockages and reopen expired ones.
        2. With the configured probability, block one new cell.

        A cell is never blocked if it is in occupied_positions
        (robot, goal, charging station, static cells, ...), holds a
        moving obstacle, or is already blocked.
        A new blockage stays active for `duration` states (the state
        returned by the step that created it is the first one).
        """

        # Count down and reopen cells
        expired = []

        for cell in self.blockages:
            self.blockages[cell] -= 1

            if self.blockages[cell] <= 0:
                expired.append(cell)

        for cell in expired:
            del self.blockages[cell]

        # Maybe create a new blockage
        if self.random.random() < self.probability:

            occupied = set(map(tuple, occupied_positions))
            occupied |= set(map(tuple, moving_obstacles or []))

            available = [
                cell for cell in self.eligible_positions
                if cell not in occupied and cell not in self.blockages
            ]

            if available:
                cell = self.random.choice(available)
                self.blockages[cell] = self.duration

    def get_positions(self):
        """Return the set of currently blocked cells."""

        return set(self.blockages)

    def is_blocked(self, position):
        return tuple(position) in self.blockages
