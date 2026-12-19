"""Event-driven Text-to-Speech (TTS) spoken feedback manager (Bonus Challenge 1)."""

from __future__ import annotations

import ctypes
import queue
import sys
import threading


class SpeechFeedbackManager:
    """Non-blocking TTS engine generating spoken feedback from live simulation events.

    Uses a dedicated worker thread with `pyttsx3` (Windows SAPI5 / system TTS)
    so speech synthesis never blocks the RL simulation or PySide6 GUI.
    Falls back cleanly to logging/history when audio hardware or TTS is unavailable.
    """

    def __init__(self, enabled=True, speak_audio=True, rate=175, on_message=None):
        self.enabled = bool(enabled)
        self.speak_audio = bool(speak_audio)
        self.rate = int(rate)
        self.on_message = on_message
        self.spoken_history = []
        self._queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = None
        self._tts_available = False

        if self.speak_audio:
            self._start_worker()

    def _start_worker(self):
        self._worker = threading.Thread(target=self._run_loop, name="VoiceTTSWorker", daemon=True)
        self._worker.start()

    def _run_loop(self):
        sapi_voice = None
        engine = None
        com_initialized = False

        if sys.platform == "win32":
            try:
                ctypes.windll.ole32.CoInitialize(None)
                com_initialized = True
                import win32com.client

                sapi_voice = win32com.client.Dispatch("SAPI.SpVoice")
                sapi_voice.Rate = max(-10, min(10, int(round((self.rate - 175) / 15.0))))
                sapi_voice.Volume = 100
                self._tts_available = True
            except Exception:
                sapi_voice = None

        if sapi_voice is None:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                self._tts_available = True
            except Exception:
                engine = None
                self._tts_available = False

        try:
            while not self._stop_event.is_set():
                try:
                    text = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if text is None:
                    break

                if sapi_voice is not None:
                    try:
                        # Flag 0 = synchronous speak on this worker thread (never blocks GUI)
                        sapi_voice.Speak(text, 0)
                    except Exception:
                        pass
                elif engine is not None:
                    try:
                        engine.say(text)
                        engine.runAndWait()
                    except Exception:
                        pass
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if com_initialized:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)

    def speak(self, message: str, force=False):
        """Queue a spoken message asynchronously and record it in spoken_history."""
        if not message:
            return None
        if not self.enabled and not force:
            return None

        text = str(message).strip()
        self.spoken_history.append(text)
        if callable(self.on_message):
            try:
                self.on_message(text)
            except Exception:
                pass
        if self.speak_audio and self._worker is not None and self._worker.is_alive():
            # Keep queue bounded during fast autonomous stepping while preferring newest messages
            while self._queue.qsize() >= 3:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._queue.put(text)
        return text

    def announce_command(self, command: str, recognized: bool = True):
        if not recognized or command == "unknown":
            return self.speak("Command not recognized. Please repeat a valid command.")
        readable = command.replace("_", " ")
        return self.speak(f"Command recognized: {readable}.")

    def announce_status(self, state, env, active_agent_name="Manual Control"):
        pos = state.robot_position
        goal = state.goal_position
        battery = env.battery.level
        max_b = env.battery.max_battery
        pct = int(round(100.0 * battery / max(1, max_b)))
        return self.speak(
            f"{active_agent_name} active. Robot at column {pos[0]}, row {pos[1]}, "
            f"heading to {goal[0]}, {goal[1]}. Step {env.step_count}. Battery {pct} percent."
        )

    def announce_battery(self, env):
        battery = env.battery.level
        max_b = env.battery.max_battery
        pct = int(round(100.0 * battery / max(1, max_b)))
        at_station = env.charging_station.is_robot_at_station(env.robot_position)
        extra = " Currently at the charging station." if at_station else ""
        return self.speak(f"Battery is at {battery} out of {max_b}, {pct} percent.{extra}")

    def announce_step_event(self, state, info, reward, done, agent_name=None, prev_blockages=None):
        """Generate event-driven spoken feedback based on actual step transitions and events."""
        messages = []
        action_name = str(info.get("action", "")).lower()
        collision = info.get("collision")
        static_collision = info.get("static_collision", False)
        battery = info.get("battery_level", state.battery_level)
        pos = state.robot_position

        # 1. Terminal delivery / failure announcements take priority
        if done:
            reason = info.get("termination_reason")
            ep_reward = info.get("episode_reward", reward)
            steps = info.get("step_count", 0)
            if reason == "goal_reached":
                messages.append(
                    f"Delivery completed successfully in {steps} steps with total reward {ep_reward:.1f}."
                )
            elif reason == "battery_depleted":
                messages.append(
                    f"Simulation failed. Battery depleted after {steps} steps."
                )
            else:
                messages.append(
                    f"Episode ended: {str(reason).replace('_', ' ')} after {steps} steps."
                )
            return [self.speak(m) for m in messages]

        # 2. Collision & obstacle alerts
        if collision == "moving_obstacle":
            messages.append("Collision avoided: moving obstacle blocking the path.")
        elif collision == "blockage":
            messages.append("Path blocked by a temporary aisle blockage.")
        elif collision == "robot":
            messages.append("Robot collision detected. Yielding position.")
        elif static_collision:
            messages.append("Static obstacle or boundary collision detected.")

        # 3. Charging status
        elif action_name == "recharge":
            if reward >= 0:
                messages.append(f"Recharged at charging station. Battery is now {battery}.")
            else:
                messages.append("Invalid recharge command. Robot is not on the charging station.")

        # 4. Random temporary blockage appearance detection
        current_blockages = set(info.get("temporary_blockages", ()))
        if prev_blockages is not None:
            new_blockages = current_blockages - set(prev_blockages)
            if new_blockages:
                cell = sorted(new_blockages)[0]
                messages.append(f"Random event: temporary blockage appeared at {cell[0]}, {cell[1]}.")

        # 5. Low battery warning
        if battery in (20, 10, 5):
            messages.append(f"Warning: battery low at {battery} units.")

        # 6. Normal movement / decision update (when no higher-priority alert fired)
        if not messages:
            actor = f"{agent_name} chose" if agent_name else "Executed"
            messages.append(f"{actor} {action_name}. Position {pos[0]}, {pos[1]}.")

        return [self.speak(m) for m in messages]

    def shutdown(self):
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
