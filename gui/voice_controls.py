import tkinter as tk


class VoiceControls(tk.LabelFrame):
    """Voice command controls for the warehouse simulation."""

    def __init__(self, parent, on_start=None, on_stop=None):
        super().__init__(
            parent,
            text="Voice Controls",
            padx=12,
            pady=10,
            font=("Arial", 11, "bold")
        )

        self.on_start = on_start
        self.on_stop = on_stop

        self.status = tk.Label(
            self,
            text="Voice system: Inactive",
            font=("Arial", 10)
        )
        self.status.pack(anchor="w", pady=5)

        self.start_button = tk.Button(
            self,
            text="Start Listening",
            command=self._start
        )
        self.start_button.pack(fill="x", pady=3)

        self.stop_button = tk.Button(
            self,
            text="Stop Listening",
            command=self._stop,
            state="disabled"
        )
        self.stop_button.pack(fill="x", pady=3)

    def _start(self):
        if self.on_start:
            self.on_start()

        self.set_listening(True)

    def _stop(self):
        if self.on_stop:
            self.on_stop()

        self.set_listening(False)

    def set_listening(self, listening):
        if listening:
            self.status.config(text="Voice system: Listening")
            self.start_button.config(state="disabled")
            self.stop_button.config(state="normal")
        else:
            self.status.config(text="Voice system: Inactive")
            self.start_button.config(state="normal")