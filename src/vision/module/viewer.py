"""
vision.py

Public entry point for vision-related operations in the AoE4 bot.

The Vision class owns:
    - A persistent GNOME ScreenCast / PipeWire capture session.
    - Continuous frame reception through GStreamer.
    - Access to captured frames as NumPy arrays.
    - Construction of ScreenData observations.
    - Optional image saving for diagnostics.

The capture session starts lazily the first time a frame is requested.
Later requests reuse the same session and do not reopen the GNOME chooser.
"""


import re
import threading
import time
import tkinter as tk
from typing import Callable
import numpy as np
import dbus

from dbus.mainloop.glib import DBusGMainLoop
from PIL import Image, ImageTk
import gi
# Specify the GStreamer version before importing it.
gi.require_version("Gst", "1.0")

# pylint: disable=wrong-import-position
from gi.repository import GLib, Gst

from vision.data_type import ScreenData
from vision.config import (
    REQUEST_INTERFACE,
    WINDOW_NAME,
    SCREENCAST_INTERFACE,
)

# ---------------------------------------------------------------------
# Vision class
# ---------------------------------------------------------------------

class Viewer:
    """
    Manage GNOME ScreenCast capture and display processed screen data.
    """


    def __init__(
        self,
        capture_type: str = "window",
        frame_update_interval_ms: int = 16,
        drop_old_frames: bool = True,
    ) -> None:
        """Initialize capture state and viewer/capture queue settings."""

        if capture_type not in ("window", "monitor"):
            raise ValueError(
                "capture_type must be 'window' or 'monitor'."
            )
        if frame_update_interval_ms < 0:
            raise ValueError("frame_update_interval_ms must be non-negative.")

        self._capture_type = capture_type
        self._frame_update_interval_ms = frame_update_interval_ms
        self._drop_old_frames = drop_old_frames

        # D-Bus and portal objects.
        self._bus = None
        self._portal = None

        # GLib event loop.
        self._loop = None
        self._loop_thread = None

        # GStreamer objects.
        self._pipeline = None
        self._session = None

        # Capture state.
        self._capture_started = False
        self._capture_starting = False
        self._capture_error = None

        # Synchronization.
        self._ready_event = threading.Event()
        self._frame_condition = threading.Condition()
        self._initialization_lock = threading.Lock()

        # Latest captured frame and frame counters.
        self._latest_frame = None
        self._frame_counter = 0
        self._last_returned_frame_counter = 0

        # D-Bus request token counter.
        self._request_counter = 0

    # -----------------------------------------------------------------
    # D-Bus request helper
    # -----------------------------------------------------------------

    def _send_portal_request(
        self,
        method,
        callback,
        *args,
        options=None,
    ):
        """
        Send an asynchronous GNOME portal request and register its callback.

        Portal options must use D-Bus variant values (a{sv}).
        """

        self._request_counter += 1
        token = f"vision_request{self._request_counter}"

        sender = re.sub(r"\.", "_", self._bus.get_unique_name()[1:])
        request_path = (
            f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
        )

        # Listen for the portal's response to this request.
        self._bus.add_signal_receiver(
            callback,
            signal_name="Response",
            dbus_interface=REQUEST_INTERFACE,
            bus_name="org.freedesktop.portal.Desktop",
            path=request_path,
        )

        # Build the options dictionary using D-Bus variant values.
        request_options = dbus.Dictionary(
            options or {},
            signature="sv",
        )

        request_options["handle_token"] = dbus.String(token)

        # Send the portal method call.
        method(
            *(args + (request_options,)),
            dbus_interface=SCREENCAST_INTERFACE,
        )

    # -----------------------------------------------------------------
    # Portal response callbacks
    # -----------------------------------------------------------------

    def _on_session_created(self, response_code, results):
        """Continue setup after GNOME creates the ScreenCast session."""

        if response_code != 0:
            self._set_capture_error(
                RuntimeError(
                    f"GNOME ScreenCast session creation failed: {response_code}"
                )
            )
            return

        self._session = results["session_handle"]

        # The portal uses bit 1 for monitors and bit 2 for windows.
        source_type = 1 if self._capture_type == "monitor" else 2
        self._send_portal_request(
            self._portal.SelectSources,
            self._on_sources_selected,
            self._session,
            options={"types": dbus.UInt32(source_type)},
        )

    def _on_sources_selected(self, response_code, _results):
        """Ask GNOME to start streaming the selected source."""

        if response_code != 0:
            self._set_capture_error(
                RuntimeError(
                    f"GNOME screen-source selection failed: {response_code}"
                )
            )
            return

        self._send_portal_request(
            self._portal.Start,
            self._on_capture_started,
            self._session,
            "",
        )

    def _on_capture_started(self, response_code, results):
        """Connect GStreamer to the PipeWire stream after user approval."""

        if response_code != 0:
            self._set_capture_error(
                RuntimeError(
                    f"GNOME screen capture did not start: {response_code}"
                )
            )
            return

        try:
            # Obtain the PipeWire node ID for the selected source.
            node_id = results["streams"][0][0]

            # Open the PipeWire connection supplied by the portal.
            pipewire_fd = self._portal.OpenPipeWireRemote(
                self._session,
                {},
                dbus_interface=SCREENCAST_INTERFACE,
            ).take()

            # Receive RGB frames through GStreamer appsink.
            pipeline_description = (
                f"pipewiresrc fd={pipewire_fd} path={node_id} ! "
                "videoconvert ! "
                "video/x-raw,format=RGB ! "
                "appsink name=sink emit-signals=true "
                "sync=false max-buffers=1 "
                f"drop={'true' if self._drop_old_frames else 'false'}"
            )

            self._pipeline = Gst.parse_launch(pipeline_description)

            # Each arriving frame is passed to _on_new_sample().
            sink = self._pipeline.get_by_name("sink")
            sink.connect("new-sample", self._on_new_sample)

            # Start the continuous stream.
            state_result = self._pipeline.set_state(Gst.State.PLAYING)

            if state_result == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError(
                    "GStreamer could not start the PipeWire pipeline."
                )

            self._capture_started = True
            self._ready_event.set()

        except Exception as error:
            self._set_capture_error(error)

    # -----------------------------------------------------------------
    # GStreamer frame callback
    # -----------------------------------------------------------------

    def _on_new_sample(self, sink):
        """
        Called by GStreamer whenever a new frame arrives.

        The callback converts the incoming RGB buffer into an independent
        NumPy array and updates the shared latest-frame buffer.
        """

        sample = sink.emit("pull-sample")

        if sample is None:
            return Gst.FlowReturn.OK

        buffer = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)

        width = structure.get_value("width")
        height = structure.get_value("height")

        success, mapped_data = buffer.map(Gst.MapFlags.READ)

        if not success:
            return Gst.FlowReturn.ERROR

        try:
            # Copy the mapped RGB data before unmapping the GStreamer buffer.
            frame = np.frombuffer(
                mapped_data.data,
                dtype=np.uint8,
            ).reshape((height, width, 3)).copy()

        finally:
            buffer.unmap(mapped_data)

        # Publish the newest frame and wake waiting callers.
        with self._frame_condition:
            self._latest_frame = frame
            self._frame_counter += 1
            self._frame_condition.notify_all()

        return Gst.FlowReturn.OK

    # -----------------------------------------------------------------
    # Capture initialization and error handling
    # -----------------------------------------------------------------

    def _set_capture_error(self, error):
        """Store a capture initialization error and wake waiting callers."""

        self._capture_error = error
        self._ready_event.set()

        with self._frame_condition:
            self._frame_condition.notify_all()

    def _start_capture(self):
        """
        Start the persistent GNOME ScreenCast session if it is not running.

        The GLib event loop runs in a background thread so portal callbacks
        and GStreamer frame delivery continue between frame requests.
        """

        with self._initialization_lock:

            if self._capture_started:
                return

            if not self._capture_starting:
                self._capture_starting = True

                try:
                    # Route D-Bus signals through GLib.
                    DBusGMainLoop(set_as_default=True)

                    # Initialize GStreamer.
                    Gst.init(None)

                    # Create the GLib event loop.
                    self._loop = GLib.MainLoop()

                    # Connect to the user's session bus and GNOME portal.
                    self._bus = dbus.SessionBus()
                    self._portal = self._bus.get_object(
                        "org.freedesktop.portal.Desktop",
                        "/org/freedesktop/portal/desktop",
                    )

                    # Keep the GLib loop running to receive portal responses.
                    self._loop_thread = threading.Thread(
                        target=self._loop.run,
                        name="vision-glib-loop",
                        daemon=True,
                    )
                    self._loop_thread.start()

                    # Request a new ScreenCast session.
                    self._send_portal_request(
                        self._portal.CreateSession,
                        self._on_session_created,
                        options={"session_handle_token": "aoe_vision"},
                    )

                except Exception as error:
                    self._set_capture_error(error)

        # Wait for portal setup and GStreamer pipeline initialization.
        if not self._ready_event.wait(timeout=60):
            raise TimeoutError(
                "Timed out waiting for GNOME screen capture to initialize."
            )

        if self._capture_error is not None:
            raise RuntimeError(
                f"Could not initialize screen capture: {self._capture_error}"
            ) from self._capture_error

    # -----------------------------------------------------------------
    # Internal frame access and processing
    # -----------------------------------------------------------------

    def get_latest_frame(self, timeout: float = 15) -> np.ndarray:
        """
        Return a fresh RGB frame as a NumPy array.

        This method does not create a ScreenData object or save an image.

        Each call waits for a frame newer than the last frame returned by
        this Viewer instance. The returned array is a copy, so processing
        cannot modify the shared capture buffer.
        """

        self._start_capture()

        deadline = time.monotonic() + timeout

        with self._frame_condition:
            while (
                self._latest_frame is None
                or self._frame_counter <= self._last_returned_frame_counter
            ):
                if self._capture_error is not None:
                    raise RuntimeError(
                        f"Screen capture failed: {self._capture_error}"
                    ) from self._capture_error

                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for a fresh screen frame."
                    )

                self._frame_condition.wait(timeout=remaining)

            # Copy the frame so callers cannot modify the shared buffer.
            frame = self._latest_frame.copy()
            self._last_returned_frame_counter = self._frame_counter

        return frame



    # -----------------------------------------------------------------
    # Capture shutdown
    # -----------------------------------------------------------------

    def close(self):
        """
        Stop screen capture and release resources.

        This method:
        1. Stops the GStreamer pipeline.
        2. Closes the GNOME ScreenCast session.
        3. Stops the GLib event loop.
        4. Waits for the background thread to finish.
        """

        # Stop the GStreamer pipeline.
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None

        # Close the GNOME ScreenCast session.
        if self._session is not None and self._bus is not None:
            try:
                session_object = self._bus.get_object(
                    "org.freedesktop.portal.Desktop",
                    self._session,
                )

                session_interface = dbus.Interface(
                    session_object,
                    "org.freedesktop.portal.Session",
                )

                session_interface.Close()

            except Exception as error:
                print(f"Warning: Could not close ScreenCast session: {error}")

            self._session = None

        # Stop the GLib event loop.
        if self._loop is not None and self._loop.is_running():
            self._loop.quit()

        # Wait for the background thread to finish.
        if (
            self._loop_thread is not None
            and self._loop_thread.is_alive()
            and threading.current_thread() != self._loop_thread
        ):
            self._loop_thread.join(timeout=5)

        # Reset capture state.
        self._capture_started = False
        self._capture_starting = False
        self._ready_event.clear()

        with self._frame_condition:
            self._latest_frame = None
            self._frame_counter = 0
            self._last_returned_frame_counter = 0
            self._frame_condition.notify_all()

        self._loop = None
        self._loop_thread = None
        self._bus = None
        self._portal = None

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    @staticmethod
    def _make_tk_image(frame: np.ndarray, root: tk.Tk) -> ImageTk.PhotoImage:
        image = Image.fromarray(frame)

        max_width = 1600
        if image.width > max_width:
            new_height = int(image.height * max_width / image.width)
            image = image.resize(
                (max_width, new_height),
                Image.Resampling.BILINEAR,
            )

        return ImageTk.PhotoImage(image, master=root)

    def run_live_viewer(
        self,
        get_screen_data: Callable[[], ScreenData],
        on_screen_data: Callable[[ScreenData], None],
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """Display the same processed observations published to the agent."""

        root = None
        observation_stop = threading.Event()
        observation_errors: list[Exception] = []
        observation_thread = None

        try:
            print("Starting screen capture...", flush=True)

            # Get first frame before creating the display window.
            screen_data = get_screen_data()
            on_screen_data(screen_data)

            if screen_data.frame is None:
                raise RuntimeError("Vision returned no image.")

            observation_lock = threading.Lock()
            latest_observation = screen_data
            observation_version = 0

            def get_latest_observation() -> tuple[ScreenData, int]:
                with observation_lock:
                    return latest_observation, observation_version

            print(
                f"Initial frame: {screen_data.frame.shape}",
                flush=True
            )

            def publish_observations() -> None:
                nonlocal latest_observation, observation_version
                try:
                    while not observation_stop.is_set():
                        if should_stop is not None and should_stop():
                            return
                        observation = get_screen_data()
                        on_screen_data(observation)
                        with observation_lock:
                            latest_observation = observation
                            observation_version += 1
                except Exception as error:
                    observation_errors.append(error)

            # ---------------------------------------------------------
            # Create Tkinter window
            # ---------------------------------------------------------

            window = tk.Tk()
            root = window
            window.title(WINDOW_NAME)
            window.lift()

            tk_image = self._make_tk_image(screen_data.frame, window)
            image_label = tk.Label(window, image=tk_image)
            image_label.image = tk_image
            image_label.pack()
            window.update_idletasks()

            # Start updating frames.
            print("Tkinter viewer started.", flush=True)
            window.after(
                self._frame_update_interval_ms,
                self.update_frame,
                get_latest_observation,
                0,
                image_label,
                window,
            )

            observation_thread = threading.Thread(
                target=publish_observations,
                name="vision-observation-loop",
                daemon=True,
            )
            observation_thread.start()

            def check_stop() -> None:
                if observation_errors or (
                    should_stop is not None and should_stop()
                ):
                    window.quit()
                else:
                    window.after(100, check_stop)

            window.after(100, check_stop)

            # Start Tkinter event loop.
            window.mainloop()

        finally:
            observation_stop.set()
            if observation_thread is not None:
                observation_thread.join()

            print("Stopping viewer...", flush=True)

            if root is not None:
                try:
                    root.destroy()
                except tk.TclError:
                    pass

            print("Viewer stopped; screen capture continues.", flush=True)

        if observation_errors:
            raise RuntimeError(
                "The screen observation worker failed."
            ) from observation_errors[0]

    # ---------------------------------------------------------
    # Frame update callback
    # ---------------------------------------------------------

    def update_frame(
        self,
        get_latest_observation: Callable[[], tuple[ScreenData, int]],
        last_observation_version: int,
        image_label: tk.Label,
        root: tk.Tk) -> None:
        """Display each new observation published by the vision worker."""
        try:
            screen_data, observation_version = get_latest_observation()
            if observation_version > last_observation_version:
                if screen_data.frame is None:
                    raise RuntimeError("Vision returned no image.")

                tk_image = self._make_tk_image(screen_data.frame, root)

                image_label.configure(image=tk_image)
                image_label.image = tk_image
                last_observation_version = observation_version

            root.after(
                self._frame_update_interval_ms,
                self.update_frame,
                get_latest_observation,
                last_observation_version,
                image_label,
                root,
            )

        except tk.TclError:
            if root.winfo_exists():
                raise
