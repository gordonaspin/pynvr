"""
OpenCVFrameRecorder for handling video recording from cameras.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from logging import getLogger
from threading import Event, current_thread
from typing import override

import cv2

from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
from pynvr.recorder.recorder import Recorder

logger = getLogger("pynvr.recorder")


class OpenCVFrameRecorder(Recorder):
    """A recorder that uses OpenCV to encode frames into a video file."""
    def __init__(
            self,
            camera: Camera,
            stop_event: Event,
            add_recording_callback: Callable,
            recorder_config: RecorderConfig,
            fps: int = 20
            ):
        self.name = "OpenCVFrame"
        super().__init__(
            camera=camera,
            stop_event=stop_event,
            add_recording_callback=add_recording_callback,
            recorder_config=recorder_config,
            fps=fps
        )

    def _async_writer_worker(self):
        """Background thread that continuously drains the queue and writes to disk."""
        current_thread().name = f" {self.camera.camera_info.name} {self.name}Recorder"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            self.temporary_media_filename,
            fourcc,
            self.fps,
            (self.camera.resolution.width, self.camera.resolution.height)
            )

        try:
            while not self.stop_event.is_set():
                frame = None
                with self.lock:
                    # Check if there are frames ready to be written
                    if len(self.record_queue) > 0:
                        _, frame = self.record_queue.popleft()
                    # If queue is empty AND not recording, we are completely done
                    elif self.event.is_set() and len(self.record_queue) == 0:
                        break

                if frame is not None:
                    # High CPU overhead compression happens here safely on the background thread
                    video_writer.write(frame)
                else:
                    # Queue is momentarily empty, yield CPU execution to the main thread
                    time.sleep(0.01)
        finally:
            video_writer.release()

    @override
    def _finalize_media_file(self):
        """Moves the moov atom to the front of an MP4 file for browser streaming."""
        # Define the FFmpeg command as a list of strings
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            self.temporary_media_filename,
            "-c:v",
            "libx264",  # Explicitly convert the mp4v video to H.264
            "-c:a",
            "copy",  # Copy audio if present without changes
            "-movflags",
            "+faststart",  # Move metadata to the front for streaming
            self.recording_event.media_filename,
        ]

        try:
            #pylint: disable=consider-using-with
            log_file = open(self.temporary_log_filename, "w", encoding="utf-8")
            # Launch the process safely using a context manager
            with subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=log_file, text=True
            ) as process:
                # Wait for completion and capture outputs
                process.communicate()
                if process.returncode != 0:
                    logger.error("ffmpeg Error in OpenCVFrameRecorder")

                self.temporary_media_filename.unlink(missing_ok=True)

        except FileNotFoundError:
            logger.error("ffmpeg is not installed or not in your system PATH.")

        finally:
            log_file.close()

    @override
    def start_recording(self):
        """Start the recording process."""
        if self.stop_event.is_set():
            return

        logger.debug(f"{self.camera.camera_info.name} cv2 FrameRecorder started")
        super().start_recording()  # This will set up the filename and log_filename
