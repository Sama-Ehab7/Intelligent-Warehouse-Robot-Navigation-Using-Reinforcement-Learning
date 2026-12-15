import tkinter as tk


class RobotVisual(tk.Canvas):
    """Draws a robot inside a warehouse cell."""

    def __init__(self, parent, size=36):
        super().__init__(
            parent,
            width=size,
            height=size,
            highlightthickness=0,
            background="#F4F6F8"
        )
        self.size = size
        self.draw_robot()

    def draw_robot(self):
        self.delete("all")

        center = self.size / 2
        radius = self.size * 0.35

        self.create_oval(
            center - radius,
            center - radius,
            center + radius,
            center + radius,
            fill="#2563EB",
            outline="#FFFFFF",
            width=2
        )

        self.create_text(
            center,
            center,
            text="R",
            fill="white",
            font=("Arial", 12, "bold")
        )