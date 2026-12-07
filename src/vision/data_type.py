# Author: Alexander Schoen
# Date: 06-Dec-2026
# Filename: data_type.py
"""
## Description:
    Classes defining data type used by the agent
"""

from dataclasses import dataclass

from pathlib import Path
from datetime import datetime
from typing import  Optional
import numpy as np

# ---------------------------------------------------------------------
# Screen data returned to the bot
# ---------------------------------------------------------------------

@dataclass
class ScreenData:
    """
    Holds information extracted from one game-screen observation.

    The game-state fields are placeholders for future recognition work.
    The frame field contains the captured RGB image as a NumPy array.
    """

    food: int = 0
    wood: int = 0
    gold: int = 0
    stone: int = 0

    population: int = 0
    population_limit: int = 0

    # Game time in seconds; populated by future image analysis.
    game_time: int = 0

    # Raw captured image in RGB order.
    frame: Optional[np.ndarray] = None

    # Time at which this observation was created.
    timestamp: Optional[datetime] = None

    # Set only when optional image saving is enabled.
    image_path: Optional[Path] = None
