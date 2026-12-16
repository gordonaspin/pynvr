"""
FFmpegFrameRecorder for handling video recording from cameras.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from logging import getLogger
from threading import Event, current_thread
from typing import override

from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
from pynvr.recorder.recorder import Recorder

logger = getLogger("pynvr.recorder")


class FFmpegFrameRecorder(Recorder):
    """A recorder that uses FFmpeg to encode frames into a video file."""
    def __init__(
            self,
            camera: Camera,
            stop_event: Event,
            add_recording_callback: Callable,
            recorder_config: RecorderConfig,
            fps: int = 20
            ):
        self.name = "FFmpegFrame"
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

        command = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",       # Matches OpenCV format
            "-s", f"{self.camera.resolution.width}x{self.camera.resolution.height}",
            "-r", f"{self.fps}",            # Framerate
            "-i", "-",                 # Input from Python pipe

            # --- Compression & Compatibility Settings ---
            "-c:v", "libx264",         # H.264 codec (universal browser support)
            "-pix_fmt", "yuv420p",     # Crucial for browser playback
            "-crf", "23",              # Balanced quality vs file size (lower = higher quality)
            "-preset", "medium",       # Balanced encoding speed vs file size

            # --- Browser Optimization ---
            "-movflags", "+faststart", # Puts index at front for instant browser playback
            self.temporary_media_filename
        ]

        try:
            #pylint: disable=consider-using-with
            log_file = open(self.temporary_log_filename, "w", encoding="utf-8")

            # Run the process
            #pylint: disable=consider-using-with
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
                )

            first_pts_μs = None
            frame_number = 0
            delta_μs = 0
            prev_pts_μs = 0
            while not self.stop_event.is_set():
                frame = None
                with self.lock:
                    if len(self.record_queue) > 0:
                        timestamp_μs, frame = self.record_queue.popleft()
                    elif self.event.is_set() and len(self.record_queue) == 0:
                        break

                if frame is None:
                    time.sleep(0.01)
                    continue

                if first_pts_μs is None:
                    first_pts_μs = timestamp_μs

                timestamp_μs -= first_pts_μs
                delta_μs = timestamp_μs - prev_pts_μs
                prev_pts_μs = timestamp_μs

                sleep_time = (delta_μs / 1_000_000) * 0.9
                if sleep_time > 0:
                    time.sleep(sleep_time)
                process.stdin.write(frame.tobytes())
                frame_number += 1

        except Exception as e:
            logger.error(f"Error in FFmpegFrameRecorder: {e}")

        finally:
            log_file.close()
            process.stdin.close()
            process.wait()

    @override
    def start_recording(self):
        """Start the recording process."""
        if self.stop_event.is_set():
            return

        logger.debug(f"{self.camera.camera_info.name} {self.name}Recorder started")
        super().start_recording()  # This will set up the filename and log_filename
