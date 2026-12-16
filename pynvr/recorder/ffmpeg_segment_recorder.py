"""
FFmpegSegmentRecorder for handling video recording from cameras.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from logging import getLogger
from pathlib import Path
from threading import Event, current_thread
from typing import override

from pynvr.api.types import FFmpegRecordingMetadata
from pynvr.camera.camera import Camera
from pynvr.config.config import RecorderConfig
from pynvr.file_cleaner import FileCleaner
from pynvr.recorder.recorder import Recorder

logger = getLogger("pynvr.recorder")


class FFmpegSegmentRecorder(Recorder):
    """
    A recorder that captures pre-existing FFmpeg segments
    from disk and merges them into a single MP4.
    """
    def __init__(
            self,
            camera: Camera,
            stop_event: Event,
            add_recording_callback: Callable,
            recorder_config: RecorderConfig,
            fps: int = 20
            ):
        self.name = "FFmpegSegment"
        self.metadata: FFmpegRecordingMetadata = FFmpegRecordingMetadata()

        super().__init__(
            camera=camera,
            stop_event=stop_event,
            add_recording_callback=add_recording_callback,
            recorder_config=recorder_config,
            fps=fps
        )

    @override
    def _should_add_frame(self):
        # Segment recorder doesn't use individual frames
        # it uses ffmpeg segments directly from disk
        return False

    @override
    def _can_start(self):
        # Segment recorder can always "start" (it just arms the worker)
        return True

    @override
    def _seed_buffer(self):
        pass

    @override
    def start_recording(self):
        """
        For segment recording, 'start' just means:
        - start the merge worker thread (it will wait on self.event)
        """
        if self.stop_event.is_set():
            return

        camera_name = self.camera.camera_info.name
        recorder_name = self.name
        logger.debug(f"{camera_name} {recorder_name}Recorder started")
        super().start_recording()  # This will set up the filename and log_filename

    @override
    def stop_recording(self):
        """
        Capture everything needed to finalize this recording,
        without ever reading camera state again later.
        """
        current_thread().name = f"{self.camera.camera_info.name} {self.name}Recorder"

        self.recording_event.end_time = time.time()

        # Resolve segments for this event window
        self.metadata.segments = self._get_segments(
            start_time=self.recording_event.start_time,
            end_time=self.recording_event.end_time,
        )

        camera_name = self.camera.camera_info.name
        recorder_name = self.name
        logger.debug(
            camera_name + " " +
            recorder_name + " captured " +
            str(len(self.metadata.segments)) + " segments for recording"
            )
        super().stop_recording()  # This will signal the worker to start merging


    def _async_writer_worker(self):
        """
        Runs ffmpeg merge in a separate thread.
        When the process finishes, write metadata and finalize files.
        """
        # Wait until stop_recording() has populated segments + snapshots
        self.event.wait()
        self.event.clear()

        self.metadata.list_filename = self.recording_event.media_filename.with_suffix(".list")

        if not self.metadata.segments:
            # Nothing to merge → nothing to record
            return

        # Protect these segments from cleanup while we merge
        FileCleaner.do_not_delete_set.update(self.metadata.segments)

        # Wait until the last segment in the window is fully written
        last_segment = self.metadata.segments[-1]
        self._wait_for_last_segment_to_finish(last_segment)

        # Build concat list file
        with open(self.metadata.list_filename, "w", encoding="utf-8") as f:
            for segment_file in self.metadata.segments:
                try:
                    stat_entry = segment_file.stat()
                    if stat_entry.st_size > 0:
                        f.write(f"file '{segment_file.absolute()}'\n")
                except FileNotFoundError:
                    continue

        # Run ffmpeg concat to merge segments into a single MP4
        # with the moov atom at the front for streaming

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-fflags", "+genpts",
            "-f", "concat",
            "-safe", "0",
            "-i", self.metadata.list_filename,
            "-c", "copy",
            "-movflags", "+faststart",

            self.temporary_media_filename,
        ]

        try:
            #pylint: disable=consider-using-with
            log_file = open(self.temporary_log_filename, "w", encoding="utf-8")
            logger.debug(
                self.camera.camera_info.name + " merging " +
                str(len(self.metadata.segments)) + " segments"
                )
            #pylint: disable=consider-using-with
            process = subprocess.Popen(
                ffmpeg_cmd,
                stdout=subprocess.PIPE,
                stderr=log_file,
            )
            process.communicate()
        finally:
            log_file.close()
            FileCleaner.do_not_delete_set -= set(self.metadata.segments)

    @override
    def _get_extra_metadata(self) -> FFmpegRecordingMetadata:
        # Use the segments captured for this recording
        return self.metadata

    def _get_segments(self, start_time: float, end_time: float) -> list[Path]:
        """
        Return all .ts segments whose timestamp falls within [start_time, end_time].
        """
        selected: list[tuple[Path, float]] = []

        for f in self.camera.camera_info.segments_dir.glob("*.ts"):
            try:
                if f.is_file():
                    mtime = f.stat().st_mtime
                    if start_time <= mtime <= end_time:
                        selected.append((f, mtime))
            except OSError:
                pass

        selected.sort(key=lambda x: x[1])
        return [f[0] for f in selected]

    def _wait_for_last_segment_to_finish(
        self,
        last_segment: Path,
        timeout: float = 5.0,
        stable_time: float = 3.0,
    ):
        """
        Wait until the last segment *within the event window* is fully written.
        """
        deadline = time.time() + timeout
        last_size = -1
        stable_since = None

        while time.time() < deadline:
            try:
                size = last_segment.stat().st_size
            except FileNotFoundError:
                time.sleep(0.05)
                continue

            if size != last_size:
                last_size = size
                stable_since = time.time()
            else:
                if stable_since is not None and time.time() - stable_since >= stable_time:
                    return

            time.sleep(0.05)

        # Timeout → proceed anyway
        return
