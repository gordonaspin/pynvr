"""
Frame recorder classes for handling video recording from cameras.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from logging import getLogger
from pathlib import Path
from threading import Event
from urllib.parse import quote

import cv2

from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
from pynvr.utils import make_readable_ts, make_ts_string, tags_to_str, RollingAverage

logger = getLogger("pynvr.recorder")

class FrameRecorder:
    """Base class for frame recorders that handle recording video from a camera."""
    def __init__(
            self,
            camera: Camera,
            stop_event: Event,
            add_recording_callback: Callable,
            recorder_config: RecorderConfig
            ):
        self.camera: Camera = camera
        self.stop_event = stop_event
        self.add_recording_callback: Callable = add_recording_callback
        self.recorder_config: RecorderConfig = recorder_config
        self.max_pre_frames: int = int(20 * recorder_config.pre_duration)
        self.uuid: str = str(uuid.uuid4())
        # Rolling buffer (automatically discards frames past the time limit)
        self.rolling_buffer: deque = deque(maxlen=self.max_pre_frames)

        # Recording queue (unlimited size, used during active recording)
        self.record_queue: deque = deque()

        self.frame_count: int = 0
        self.window_start: float = time.time()
        # Thread management states
        self.event: threading.Event = threading.Event()
        self.lock: threading.Lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.duration_seconds: float = 0
        self.formatted_duration: str = "0:00:00"
        self.temporary_media_filename: Path = None
        self.temporary_log_filename: Path = None
        self.list_filename: Path = None

        self.final_fps: int = None
        self.final_tags: dict | None = None
        self.final_tags_str: str = None
        self.final_timestamp_tags_str: str = None
        self.final_start_time: float | None = None
        self.final_end_time: float | None = None
        self.final_media_filename: Path = None
        self.final_log_filename: Path = None
        self.final_metadata_filename: Path = None
        self.final_timestamp_name_tags: str = None
        self.final_motion: dict | None = None

        self.fps: RollingAverage = RollingAverage()

    # The public API methods that subclasses can override if needed
    # These methods are called by the NVR to manage recording lifecycle
    # start_recording() → add_frame() ... → stop_recording()

    def start_recording(self):
        """ gather metadata and setup for recording, then spawn the recording thread """
        if self.stop_event.is_set():
            return

        if not self._can_start():
            return

        start: float = self.camera.recording_state.recording_start_time
        self.final_start_time: float = start - self.recorder_config.pre_duration
        timestamp_str: str = make_ts_string(self.final_start_time)
        self.final_fps: int = self.fps.as_int()
        self.final_tags: dict = deepcopy(self.camera.motion.active_objects_dict)
        self.final_motion: dict = self.camera.motion.to_dict()
        self.final_tags_str: str = tags_to_str(self.final_tags)
        self.final_timestamp_tags_str: str = timestamp_str + \
            "_" + self.camera.camera_info.name + "_" + self.final_tags_str
        self.final_media_filename = Path(
            self.camera.camera_info.recordings_dir,
            self.final_timestamp_tags_str + ".mp4")
        self.final_metadata_filename = Path(
            self.camera.camera_info.metadata_dir,
            self.final_timestamp_tags_str + ".json")
        self.final_log_filename = Path(
            self.camera.camera_info.logs_dir,
            self.final_timestamp_tags_str + ".log")

        #pylint: disable=consider-using-with
        self.temporary_media_filename: Path  = Path(tempfile.NamedTemporaryFile(
            "w+b",
            dir=self.camera.camera_info.recordings_dir,
            suffix=".mp4",
            delete=False).name)

        self.temporary_log_filename: Path = self.temporary_media_filename.with_suffix(".log")

        self._seed_buffer()
        self._start_thread()

    def add_frame(self, frame):
        """Call this inside your main loop for every single incoming frame."""
        now = time.time()
        self.frame_count += 1
        if now - self.window_start >= 1.0:
            self.fps.update(self.frame_count / (now - self.window_start))
            self.frame_count = 0
            self.window_start = now

        if not self._should_add_frame():
            return

        with self.lock:
            # Always make a copy to prevent OpenCV reference overwrites
            copied_frame = frame.copy()

            # Keep updating the rolling pre-buffer history
            # Convert to microseconds for better precision in ffmpeg timestamps
            now_ns = time.monotonic_ns() // 1000
            self.rolling_buffer.append((now_ns, copied_frame))

            # If actively recording, append subsequent frames to the stream
            if self.camera.recording_state.recording:
                self.record_queue.append((now_ns, copied_frame))

    def stop_recording(self):
        """Signals the recording to stop. Main thread can keep running."""
        self.event.set()

        self.final_end_time = time.time()

        # We join the thread to guarantee the file is written and safe on disk
        if self.thread:
            self.thread.join()

        self._finalize_files()


    def _should_add_frame(self):
        """Determine if the current frame should be added to the recording queue."""
        # default implementation: always add frames to the rolling buffer
        return True

    def _can_start(self):
        """Check if there are enough frames in the rolling buffer to start recording."""
        with self.lock:
            if len(self.rolling_buffer) == 0:
                return False
        return True

    def _seed_buffer(self):
        """Seed the recording queue with frames from the rolling buffer."""
        fps = self.fps.as_int() if self.fps.as_int() > 0 else 20
        frames = fps * self.recorder_config.pre_duration
        self.record_queue = deque(list(self.rolling_buffer)[-frames:])

    def _start_thread(self):
        """Start the background thread that will write frames to disk."""
        self.thread = threading.Thread(
            target=self._async_writer_worker,
            daemon=False,  # Not daemon because we want to guarantee it finishes writing
        )
        self.thread.start()
        logger.debug("FrameRecorder started")

    def _get_additional_metadata(self):
        return {}

    def _finalize_files(self):
        self._finalize_media_file()
        self._finalize_log_file()

        cap = cv2.VideoCapture(self.final_media_filename)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = int(self.fps.as_int())

        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        self.duration_seconds = 0.0
        if frame_count and fps:
            self.duration_seconds = frame_count / fps

        self.formatted_duration = str(timedelta(seconds=int(self.duration_seconds)))

        metadata = self._create_metadata()

        pre = self.recorder_config.pre_duration
        post = self.recorder_config.post_duration
        if self.duration_seconds < (pre + post) * 5 / 6:
            logger.info(f"auto-deleted {self.duration_seconds:.2f}s {self.final_media_filename}")
            os.remove(self.final_media_filename)
        else:
            with open(self.final_metadata_filename, "w", encoding="utf-8") as f:
                json.dump(metadata, f, default=lambda o: o.__dict__, indent=4)

            if self.duration_seconds <= 0.0:
                logger.error(f"recording broken {self.formatted_duration}")

            else:
                self.report_complete()
                self.add_recording_callback(self.final_metadata_filename)

    def report_complete(self):
        """Override this method in subclasses to report that the recording is complete."""
        logger.info(
            self.name + " " +
            self.camera.camera_info.name +
            " recording available "
            + self.formatted_duration,
            extra = {
                "recording": True,
                "file_path": self.final_metadata_filename
            })

    def _finalize_media_file(self):
        shutil.move(self.temporary_media_filename, self.final_media_filename)

    def _finalize_log_file(self):
        shutil.move(self.temporary_log_filename, self.final_log_filename)

    def _create_metadata(self):
        # Convert to a standard dict and sets to lists
        serializable_tags = {k: list(v) for k, v in self.final_tags.items()}

        json_data = {
            "camera": self.camera.camera_info.name,
            "fps": self.final_fps,
            "tags": serializable_tags,
            "media_filename": quote(str(self.final_media_filename)),
            "log_filename": quote(str(self.final_log_filename)),
            "start_time": self.final_start_time,
            "end_time": self.final_end_time,
            "duration": self.duration_seconds,
            "duration_fmt": self.formatted_duration,
            "start_fmt": make_readable_ts(self.final_start_time),
            "end_fmt": make_readable_ts(self.final_end_time),
            "metadata_filename": quote(str(self.final_metadata_filename)),
            "recorder_type": self.name,
            "motion": self.final_motion
        }
        return json_data | self._get_additional_metadata()
