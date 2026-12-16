"""
AVFFmpegFrameRecorder for handling video recording from cameras.
"""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from logging import getLogger
from threading import Event, current_thread
from typing import override
import warnings

import av

from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
from pynvr.utils import make_readable_ts
from pynvr.recorder.recorder import Recorder

warnings.filterwarnings(
    "ignore",
    message=(
        r".*The libvpx encoder did not use these options: \{'partitions':"
        r" '0'\}.*"
    ),
    category=Warning,
)

logger = getLogger("pynvr.recorder")

class AVFFmpegFrameRecorder(Recorder):
    """A recorder that uses PyAV (FFmpeg bindings) to encode frames into a video file."""
    def __init__(
            self,
            camera: Camera,
            stop_event: Event,
            add_recording_callback: Callable,
            recorder_config: RecorderConfig,
            fps: int = 20
            ):
        self.name = "AVFFmpegFrame"
        super().__init__(
            camera=camera,
            stop_event=stop_event,
            add_recording_callback=add_recording_callback,
            recorder_config=recorder_config,
            fps=fps
        )

    def _async_writer_worker(self):
        camera_name = self.camera.camera_info.name
        current_thread().name = f" {camera_name} {self.name}Recorder"

        try:
            #pylint: disable=consider-using-with
            log_file = open(self.temporary_log_filename, "w", encoding="utf-8")
            log_file.write(
                f"{self.name}Recorder started {camera_name} at {make_readable_ts}\n")
            log_file.write(f"writing to {self.temporary_media_filename}\n")
            output = av.open(
                str(self.temporary_media_filename),
                mode="w",
                format="mp4",
                options={
                    "movflags": "faststart",
                }
            )
            stream = output.add_stream("libx264", rate=self.fps)
            log_file.write("libx264 stream added\n")
            stream.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
            }
            stream.width = self.camera.resolution.width
            stream.height = self.camera.resolution.height
            stream.pix_fmt = "yuv420p"
            stream.codec_context.max_b_frames = 0
            log_file.write(
                f"stream width: {stream.width} height: {stream.height} pix_fmt: yuv420p\n")
            frame_number = 0
            while not self.stop_event.is_set():
                frame = None
                with self.lock:
                    if len(self.record_queue) > 0:
                        _, frame = self.record_queue.popleft()
                    elif self.event.is_set() and len(self.record_queue) == 0:
                        break

                if frame is None:
                    time.sleep(0.01)
                    continue

                video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
                frame_number += 1
                packet_number = 0
                log_file.write(f"encoding frame to stream: {frame_number}\n")
                for packet in stream.encode(video_frame):
                    packet_number += 1
                    log_file.write(
                        f"sending frame {frame_number}, packet {packet_number} to muxer\n"
                        )
                    output.mux(packet)

            log_file.write("flushing stream\n")
            packet_number = 0
            for packet in stream.encode():
                log_file.write(
                    f"flushing frame {frame_number}, packet {packet_number} to muxer\n"
                )
                output.mux(packet)

            output.close()
            log_file.close()

        except Exception as e:
            logger.error(f"AVError in AVFFmpegFrameRecorder: {e}")
            traceback.print_exc()


    @override
    def start_recording(self):
        """Start the recording process."""
        if self.stop_event.is_set():
            return

        logger.debug(f"{self.camera.camera_info.name} {self.name} FrameRecorder started")
        super().start_recording()  # This will set up the filename and log_filename
