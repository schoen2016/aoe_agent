# Author: Alexander Schoen
# Date: 06-Dec-2026
# Filename: vision.py
"""
## Usage:
    vision = Vision()

## Description:
Entry point for vision-related operations.

The Vision class coordinates screen capture and frame processing.
"""

from typing import Callable

from vision.data_type import ScreenData
from vision.module.viewer import Viewer
from vision.module.hud_frames import Frames


class Vision:
    """Manages screen capture and vision-related operations."""
    def __init__(
        self,
        capture_type: str = "window",
        frame_update_interval_ms: int = 16,
        drop_old_frames: bool = True,
    ) -> None:
        self._viewer = Viewer(
            capture_type=capture_type,
            frame_update_interval_ms=frame_update_interval_ms,
            drop_old_frames=drop_old_frames,
        )
        self._frames = Frames(self._viewer)

    def get_screen_data(self, timeout: float = 15) -> ScreenData:
        """Return a processed observation from the current screen."""
        return self._frames.get_screen_data(timeout=timeout)

    def run_live_viewer(
        self,
        on_screen_data: Callable[[ScreenData], None],
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """Display live frames and publish each processed observation."""
        self._viewer.run_live_viewer(
            self.get_screen_data,
            on_screen_data,
            should_stop,
        )

    def close(self) -> None:
        """Release the underlying screen-capture resources."""
        self._viewer.close()
