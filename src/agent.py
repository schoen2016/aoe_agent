# Author: Alexander Schoen
# Date: 06-Dec-2026
# Filename: trainer.py
"""Coordinate continuous vision updates with serialized agent actions."""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from trainer import trainer
from vision.vision import Vision
from vision.data_type import ScreenData


ActionSelector = Callable[[ScreenData], Optional[object]]
ActionExecutor = Callable[[object], object]
ActionAnalyzer = Callable[[object, object, ScreenData, ScreenData], bool]

VISION_POLL_TIMEOUT = 5.0
POST_ACTION_CONTEXT_TIMEOUT = 2.0
TRAINING_INTERVAL_SECONDS = 10.0

# set logging to debug
logging.basicConfig(level=logging.DEBUG)


@dataclass(frozen=True)
class ContextSnapshot:
    """A vision observation and its monotonically increasing version."""

    version: int
    screen_data: ScreenData


class Agent:
    """Run vision continuously and perform at most one action at a time."""

    def __init__(
        self,
        action_selector: Optional[ActionSelector] = None,
        action_executor: Optional[ActionExecutor] = None,
        action_analyzer: Optional[ActionAnalyzer] = None,
        vision: Optional[Vision] = None,
    ) -> None:
        callbacks = (action_selector, action_executor, action_analyzer)
        if any(callback is not None for callback in callbacks) and not all(
            callback is not None for callback in callbacks
        ):
            raise ValueError(
                "Provide action_selector, action_executor, and "
                "action_analyzer together, or omit all three."
            )

        self._vision = vision or Vision()
        self._action_selector = action_selector
        self._action_executor = action_executor
        self._action_analyzer = action_analyzer

        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._latest_context: Optional[ContextSnapshot] = None
        self._agent_error: Optional[Exception] = None
        self._training_error: Optional[Exception] = None
        self._agent_thread: Optional[threading.Thread] = None
        self._training_thread: Optional[threading.Thread] = None

    def _publish_context(self, screen_data: ScreenData) -> None:
        with self._condition:
            version = 1
            if self._latest_context is not None:
                version = self._latest_context.version + 1

            self._latest_context = ContextSnapshot(version, screen_data)
            self._condition.notify_all()

    def _publish_training_error(self, error: Exception) -> None:
        with self._condition:
            self._training_error = error
            self._condition.notify_all()

    def _run_agent_loop(self) -> None:
        try:
            self._agent_loop()
        except Exception as error:
            if not self._stop_event.is_set():
                self._agent_error = error
                self._stop_event.set()

    def _wait_for_context_after(
        self,
        version: int,
        timeout: float,
    ) -> ContextSnapshot:
        deadline = time.monotonic() + timeout

        with self._condition:
            while True:
                if self._stop_event.is_set():
                    raise InterruptedError("The agent is stopping.")
                if self._training_error is not None:
                    raise RuntimeError("The training worker failed.") from (
                        self._training_error
                    )

                if (
                    self._latest_context is not None
                    and self._latest_context.version > version
                ):
                    return self._latest_context

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"No newer vision context arrived within {timeout} "
                        "seconds."
                    )

                self._condition.wait(timeout=remaining)

    @staticmethod
    def _describe_context(snapshot: ContextSnapshot) -> dict:
        data = snapshot.screen_data
        # print(data)
        return {
            "version": snapshot.version,
            "timestamp": data.timestamp,
            "food": data.food,
            "wood": data.wood,
            "gold": data.gold,
            "stone": data.stone,
            "population": data.population,
            "population_limit": data.population_limit,
            "game_time": data.game_time,
        }

    def _agent_loop(self) -> None:
        last_used_version = 0

        if self._action_selector is None:
            logging.info(
                "No action policy configured; running in observation-only mode."
            )

        while not self._stop_event.is_set():
            current = self._wait_for_context_after(
                last_used_version,
                timeout=POST_ACTION_CONTEXT_TIMEOUT,
            )
            logging.debug(
                "Vision context updated: %s",
                self._describe_context(current),
            )

            if self._action_selector is None:
                last_used_version = current.version
                continue

            action = self._action_selector(current.screen_data)
            if action is None:
                last_used_version = current.version
                continue

            # The vision thread continues updating while this call runs.
            action_result = self._action_executor(action)
            after = self._wait_for_context_after(
                current.version,
                timeout=POST_ACTION_CONTEXT_TIMEOUT,
            )

            succeeded = self._action_analyzer(
                action,
                action_result,
                current.screen_data,
                after.screen_data,
            )

            if succeeded:
                logging.info(
                    "Action succeeded: %r; context=%s",
                    action,
                    self._describe_context(after),
                )
            else:
                logging.error(
                    "Action failed: action=%r result=%r before=%s after=%s",
                    action,
                    action_result,
                    self._describe_context(current),
                    self._describe_context(after),
                )

            # The next decision always uses context newer than this action's
            # starting context; no second action is issued while one is active.
            last_used_version = after.version

    def _training_loop(self) -> None:
        """Call the trainer with the latest context at a fixed interval."""

        while not self._stop_event.is_set():
            print("Training...", flush=True)

            with self._condition:
                context = self._latest_context

            if context is None:
                self._publish_training_error(
                    RuntimeError("Training started without a vision context.")
                )
                return

            try:
                trainer(context.screen_data)
            except Exception as error:
                self._publish_training_error(error)
                return

            self._stop_event.wait(timeout=TRAINING_INTERVAL_SECONDS)

    def run(self) -> None:
        """Start capture, then run the context and agent loops."""

        try:
            # Initialize capture and publish an initial observation before the
            # agent starts making decisions.
            initial_context = self._vision.get_screen_data()
            self._publish_context(initial_context)

            self._agent_thread = threading.Thread(
                target=self._run_agent_loop,
                name="agent-loop",
                daemon=True,
            )

            self._training_thread = threading.Thread(
                target=self._training_loop,
                name="training-loop",
                daemon=True,
            )
            self._training_thread.start()
            self._agent_thread.start()

            self._vision.run_live_viewer(
                on_screen_data=self._publish_context,
                should_stop=self._stop_event.is_set,
            )

            # Keep observations flowing after the viewer window is closed.
            while not self._stop_event.is_set():
                try:
                    screen_data = self._vision.get_screen_data(
                        timeout=VISION_POLL_TIMEOUT
                    )
                except TimeoutError:
                    if self._stop_event.is_set():
                        break
                    raise
                self._publish_context(screen_data)
        finally:
            self._stop_event.set()
            with self._condition:
                self._condition.notify_all()

            if self._training_thread is not None:
                self._training_thread.join(timeout=1.0)

            if self._agent_thread is not None:
                self._agent_thread.join(timeout=POST_ACTION_CONTEXT_TIMEOUT + 1.0)

            self._vision.close()

        if self._agent_error is not None:
            raise RuntimeError("The agent worker failed.") from self._agent_error

if __name__ == "__main__":
    try:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )
        Agent().run()
    except KeyboardInterrupt:
        logging.info("Agent stopped by user.")
