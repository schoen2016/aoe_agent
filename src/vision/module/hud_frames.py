
# Author: Alexander Schoen
# Date: 06-Dec-2026
# Filename: hud_frame.py
"""
## Description:
    - Frames processes captured images and returns structured ScreenData.
"""

from datetime import datetime
import numpy as np
import cv2

from vision.data_type import ScreenData
from vision.module.viewer import Viewer

from vision.config import (
    GAUSSIAN_KERNEL,
    CANNY_THRESHOLD_1,
    CANNY_THRESHOLD_2,
    CONTOUR_AREA_THRESHOLD,
)

class Frames:
    """
    Process captured images and construct ScreenData observations.
    """

    def __init__(self, viewer: Viewer) -> None:
        self._viewer = viewer
        self._crop_cache: tuple[
            tuple[int, int],
            tuple[int, int],
        ] | None = None

    # pylint: disable=too-many-locals,too-many-statements
    def get_hud(self, frame: np.ndarray):
        """Searches for HUD borders"""
        if frame is None or frame.ndim != 3:
            raise RuntimeError("Invalid screen capture.")

        height, width = frame.shape[:2]

        print(f"Image dimensions: {width} x {height}")

        # 1. Original image
        original_bgr = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)

        # 2. Grayscale
        gray = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)

        # 3. Gaussian blur
        blurred = cv2.GaussianBlur(gray,(GAUSSIAN_KERNEL, GAUSSIAN_KERNEL),0)

        # 4. Canny edge detection
        edges = cv2.Canny(blurred,CANNY_THRESHOLD_1,CANNY_THRESHOLD_2)

        # 5. Fat Lines
        fatten_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, fatten_kernel)

        # 6. Line Segments
        binary = np.where(edges > 0,255,0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        closed = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)

        args = (closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contours, _ = cv2.findContours(*args)

        # Create an image showing only external contours
        external_mask = np.zeros_like(binary)

        for contour in contours:

            # Calculate enclosed area
            contour_area = cv2.contourArea(contour)

            # Ignore very small contours
            if contour_area < CONTOUR_AREA_THRESHOLD:
                continue

            # Draw the contour boundary
            cv2.drawContours(external_mask,[contour],-1, 255, thickness=1)

        connectivity = 8
        number_labels, labels, stats, _ = (
            cv2.connectedComponentsWithStats(external_mask,connectivity=connectivity))

        # Label zero is the background.
        keep_labels = []
        for label in range(1, number_labels):
            data = {
                "pixel_count": int(stats[label, cv2.CC_STAT_AREA]),
                "label": label,
                "x": int(stats[label, cv2.CC_STAT_LEFT]),
                "y": int(stats[label, cv2.CC_STAT_TOP]),
                "width": int(stats[label, cv2.CC_STAT_WIDTH]),
                "height": int(stats[label, cv2.CC_STAT_HEIGHT]),
                "binary": labels[labels == label].astype(np.uint8) * 255,
            }
            keep_labels.append(data)

        # create an images containing the labels
        label_image_all = np.zeros((*edges.shape, 3), dtype=np.uint8)

        final_labels = []
        for data in keep_labels:

            x = data["x"]
            y = data["y"]
            width = data["width"]
            height = data["height"]

            label_image = np.zeros((*edges.shape, 3), dtype=np.uint8)
            color = (
                (data["label"] * 37) % 256,
                (data["label"] * 71) % 256,
                (data["label"] * 113) % 256,
            )
            label_image[labels == data["label"]] = color
            label_image_all[labels == data["label"]] = color
            # Create an inner edge image for the label
            kernel = np.ones((2, 2), np.uint8)
            eroded = cv2.erode(label_image, kernel, iterations=1)
            inner_edge = cv2.subtract(label_image, eroded)

            inner_edge_overlay = original_bgr.copy()
            mask = np.any(inner_edge > 0, axis=2)
            inner_edge_overlay[mask] = color

            data["bounding_area"] = original_bgr[y:y + height, x:x + width]
            data["image"] = inner_edge_overlay
            final_labels.append(data)

        return final_labels

    def _read_frame(self, frame):
        """Collect HUD data in different screen locations"""
        start_time = datetime.now()
        hud_data = self.get_hud(frame)
        data = {
            "hud_data": hud_data
        }
        print("Frame read and processed in"
              f"{(datetime.now() - start_time).total_seconds():.3f} seconds.")
        return data

    def _draw_overlay(self, frame, data):
        """Overlay a red box over all HUD related information
        for visual tracking and debugging"""
        hud_data = data.get("hud_data", [])
        overlay = frame.copy()

        for label_data in hud_data:
            x = label_data['x']
            y = label_data['y']
            width = label_data['width']
            height = label_data['height']
            color = (
                (label_data['label'] * 37) % 256,
                (label_data['label'] * 71) % 256,
                (label_data['label'] * 113) % 256,
            )
            cv2.rectangle(overlay, (x, y), (x + width, y + height), color, 2)

        return overlay


    def get_frame(self, timeout: float = 15) -> tuple[np.ndarray, datetime]:
        ''' Return
            - frame: numpy array
            - captured: timestamp
        '''

        # Obtain a fresh frame directly from the in-memory capture buffer.
        frame = self._viewer.get_latest_frame(timeout=timeout)

        processed_frame = self._process_frame(frame)

        # Get positional data of all objects of interest in the frame
        frame_data = self._read_frame(processed_frame)

        # Draw overlay on the frame for visualization
        frame_overlay = self._draw_overlay(processed_frame, frame_data)

        return frame_overlay, datetime.now()
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a captured screen frame.

        Detect and remove black padding along the right and bottom
        edges once per captured resolution, then reuse those bounds.
        """
        source_shape = frame.shape[:2]
        crop_cache = self._crop_cache
        if crop_cache is None or crop_cache[0] != source_shape:
            crop_size = self._detect_crop_size(frame)
            if crop_size is None:
                return frame

            crop_cache = (source_shape, crop_size)
            self._crop_cache = crop_cache

        crop_height, crop_width = crop_cache[1]
        return frame[:crop_height, :crop_width]

    @staticmethod
    def _detect_crop_size(
        frame: np.ndarray,
    ) -> tuple[int, int] | None:
        # Identify pixels that are nearly black.
        black_pixels = np.all(frame <= 10, axis=2)
        if black_pixels.all():
            return None

        # ---------------------------------------------------------
        # Remove right-side padding
        # ---------------------------------------------------------

        # Calculate the percentage of black pixels in each column.
        black_columns = black_pixels.mean(axis=0)

        # Start at the right edge of the image.
        crop_x = frame.shape[1]

        # Move left while columns are almost entirely black.
        while crop_x > 0 and black_columns[crop_x - 1] >= 0.98:
            crop_x -= 1

        # Only crop if a meaningful black area was detected.
        if crop_x >= frame.shape[1] * 0.95:
            crop_x = frame.shape[1]

        # ---------------------------------------------------------
        # Remove bottom padding
        # ---------------------------------------------------------

        # Recalculate black pixels after the right-side crop.
        black_pixels = np.all(frame[:, :crop_x] <= 10, axis=2)

        # Calculate the percentage of black pixels in each row.
        black_rows = black_pixels.mean(axis=1)

        # Start at the bottom edge of the image.
        crop_y = frame.shape[0]

        # Move upward while rows are almost entirely black.
        while crop_y > 0 and black_rows[crop_y - 1] >= 0.98:
            crop_y -= 1

        # Only crop if a meaningful black area was detected.
        if crop_y >= frame.shape[0] * 0.95:
            crop_y = frame.shape[0]

        return crop_y, crop_x


    def get_screen_data(self, timeout: float = 15) -> ScreenData:
        """Return screen data to agent"""
        frame, captured_at = self.get_frame(timeout=timeout)
        return ScreenData(
            food=0,
            wood=0,
            gold=0,
            stone=0,
            population=0,
            population_limit=0,
            game_time=0,
            frame=frame,
            timestamp=captured_at,
            image_path=None,
        )