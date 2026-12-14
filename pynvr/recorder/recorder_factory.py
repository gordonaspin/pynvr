"""
Frame recorder classes for handling video recording from cameras.
"""
from __future__ import annotations
from collections.abc import Callable
from logging import getLogger
from threading import Event

from pynvr.recorder.ffmpeg_frame_recorder import FFmpegFrameRecorder
from pynvr.recorder.opencv_frame_recorder import OpenCVFrameRecorder
from pynvr.recorder.avffmpeg_frame_recorder import AVFFmpegFrameRecorder
from pynvr.recorder.ffmpeg_segment_recorder import FFmpegSegmentRecorder

from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
logger = getLogger("pynvr.recorder")

class FrameRecorderFactory:
    """Factory class to create FrameRecorder instances based on the specified recorder type."""
    known_recorders = {
        # pylint: disable=used-before-assignment
        "FFmpegFrame": FFmpegFrameRecorder, # pyright: ignore[reportUndefinedVariable]
        "OpenCVFrame": OpenCVFrameRecorder, # pyright: ignore[reportUndefinedVariable]
        "AVFFmpegFrame": AVFFmpegFrameRecorder, # pyright: ignore[reportUndefinedVariable]  
        "FFmpegSegment": FFmpegSegmentRecorder, # pyright: ignore[reportUndefinedVariable]
    }
    @staticmethod
    def create(
        camera: Camera,
        recorder_class: str,
        stop_event: Event,
        add_recording_callback: Callable,
        recorder_config: RecorderConfig
        ):
        """
        Create a FrameRecorder instance based on the specified recorder_name.
        """
        ctor = FrameRecorderFactory.known_recorders.get(
            recorder_class,
            AVFFmpegFrameRecorder) # pyright: ignore[reportUndefinedVariable]

        return ctor(
            camera=camera,
            stop_event=stop_event,
            add_recording_callback=add_recording_callback,
            recorder_config=recorder_config)
