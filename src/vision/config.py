# Author: Alexander Schoen
# Date: 06-Dec-2026
# Filename: config.py
"""
## Description:
    Configurable Constants
"""


# =====================================================================
# Image-processing configuration
# =====================================================================

GAUSSIAN_KERNEL = 9

CANNY_THRESHOLD_1 = 25
CANNY_THRESHOLD_2 = 150

CONTOUR_AREA_THRESHOLD = 50000
CONNECTIVITY = 8


# =====================================================================
# Viewer configuration
# =====================================================================

WINDOW_NAME = "HUD Section Tracking"
DISPLAY_SCALE = 0.50

# Set to True to print the current processing FPS once per second.
PRINT_FPS = False



# D-Bus interface names.
SCREENCAST_INTERFACE = "org.freedesktop.portal.ScreenCast"
REQUEST_INTERFACE = "org.freedesktop.portal.Request"
