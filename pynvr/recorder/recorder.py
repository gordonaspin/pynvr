"""
Frame recorder classes for handling video recording from cameras.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from logging import getLogger
from pathlib import Path
from threading import Event

import cv2
from pydantic import BaseModel

from pynvr.api.types import RecordingEvent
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
        self.temporary_media_filename: Path = None
        self.temporary_log_filename: Path = None

        self.recording_event: RecordingEvent = RecordingEvent()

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

        start_time: float = (
            self.camera.recording_state.recording_start_time -
            self.recorder_config.pre_duration
        )
        timestamp_str: str = make_ts_string(start_time)
        tags: defaultdict[str, set] = deepcopy(self.camera.motion.active_objects_dict)
        timestamp_camera_tags_str: str = (
            timestamp_str + "_" +
            self.camera.camera_info.name + "_" +
            tags_to_str(tags)
        )

        # Use RecordingEvent to store metadata about the recording
        self.recording_event.start_time = start_time
        self.recording_event.recorder_type = self.name
        self.recording_event.camera = self.camera.camera_info.name
        self.recording_event.fps = self.fps.as_int()
        self.recording_event.tags = tags
        self.recording_event.media_filename = Path(
            self.camera.camera_info.recordings_dir,
            timestamp_camera_tags_str + ".mp4")
        self.recording_event.metadata_filename = Path(
            self.camera.camera_info.metadata_dir,
            timestamp_camera_tags_str + ".json")
        self.recording_event.log_filename = Path(
            self.camera.camera_info.logs_dir,
            timestamp_camera_tags_str + ".log")
        self.recording_event.motion = self.camera.motion.to_dict()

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

        end_time: float = time.time()
        self.recording_event.end_time = end_time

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

    def _get_extra_metadata(self) -> BaseModel | None:
        return None

    def _finalize_files(self):
        self._finalize_media_file()
        self._finalize_log_file()

        cap = cv2.VideoCapture(self.recording_event.media_filename)
        #cap = cv2.VideoCapture(self.final_media_filename)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = int(self.fps.as_int())

        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        self.recording_event.duration_time = 0.0
        if frame_count and fps:
            self.recording_event.duration_time = frame_count / fps

        self._create_metadata()

        pre = self.recorder_config.pre_duration
        post = self.recorder_config.post_duration
        if self.recording_event.duration_time < (pre + post) * 5 / 6:
            logger.info(
                f"auto-deleted {self.recording_event.duration_time:.2f}s" +
                f" {self.recording_event.media_filename}")
            os.remove(self.recording_event.media_filename)
        else:
            json_file = Path(self.recording_event.metadata_filename)
            json_file.write_text(self.recording_event.model_dump_json(indent=2), encoding="utf-8")

            if self.recording_event.duration_time <= 0.0:
                logger.error(
                    "recording broken " +
                    str(timedelta(seconds=int(self.recording_event.duration_time)))
                    + " " + str(self.recording_event.media_filename))

            else:
                self.report_complete()
                self.add_recording_callback(self.recording_event.metadata_filename)

    def report_complete(self):
        """Override this method in subclasses to report that the recording is complete."""
        logger.info(
            self.name + " " +
            self.camera.camera_info.name +
            " recording available "
            + str(timedelta(seconds=int(self.recording_event.duration_time))),
            extra = {
                "recording": True,
                "file_path": self.recording_event.metadata_filename
            })

    def _finalize_media_file(self):
        shutil.move(self.temporary_media_filename, self.recording_event.media_filename)

    def _finalize_log_file(self):
        shutil.move(self.temporary_log_filename, self.recording_event.log_filename)

    def _create_metadata(self):
        self.recording_event.start_fmt = make_readable_ts(self.recording_event.start_time)
        self.recording_event.end_fmt = make_readable_ts(self.recording_event.end_time)
        self.recording_event.duration_fmt = str(
            timedelta(
                seconds=int(self.recording_event.duration_time)
                )
            )

        self.recording_event.extra_metadata = self._get_extra_metadata() # pylint: disable=assignment-from-none
