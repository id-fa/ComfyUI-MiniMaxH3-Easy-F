"""Segment Decode's streaming encoder, in process.

Upstream pipes raw frames to an ``ffmpeg`` executable (imageio-ffmpeg's, or one on PATH) and runs it
a second time to add the audio. This does both with PyAV, which ComfyUI itself requires, so the node
needs no executable and starts no process.

Fork module: it does not import ``nodes.py``.
"""

from __future__ import annotations

import io
import os
from fractions import Fraction

import av
import numpy as np

# What upstream passed on the command line.
VIDEO_CODEC = "libx264"
VIDEO_OPTIONS = {"preset": "veryfast", "crf": "18"}
CONTAINER_OPTIONS = {"movflags": "faststart"}

# ffmpeg's own default for a bare channel count (`-ac N`).
_DEFAULT_LAYOUTS = {1: "mono", 2: "stereo", 3: "2.1", 4: "4.0", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}


class VideoWriter:
    """Encodes rgb24 frames to H.264 as they arrive.

    Shaped like the ``subprocess.Popen`` it replaces (``stdin.write`` / ``stdin.close`` /
    ``stderr.read`` / ``wait`` / ``kill``) so that upstream's loop around it stays as it is. A failure
    is raised from ``write`` or ``close`` instead of being reported through an exit code.
    """

    def __init__(self, path: str, width: int, height: int, fps):
        self._width = int(width)
        self._height = int(height)
        self._frame_bytes = self._width * self._height * 3
        self._time_base = 1 / Fraction(fps)
        self._count = 0
        self._container = av.open(path, mode="w", options=dict(CONTAINER_OPTIONS))
        try:
            stream = self._container.add_stream(VIDEO_CODEC, rate=Fraction(fps), options=dict(VIDEO_OPTIONS))
            stream.width = self._width
            stream.height = self._height
            stream.pix_fmt = "yuv420p"
        except Exception:
            self._abort()
            raise
        self._stream = stream
        self.stdin = self
        self.stderr = io.BytesIO()

    def write(self, data: bytes) -> None:
        if len(data) != self._frame_bytes:
            raise ValueError(
                f"Context Segment frame has {len(data)} bytes, expected {self._frame_bytes} "
                f"({self._width}x{self._height} rgb24); the frame size changed between segments"
            )
        if self._container is None:
            raise RuntimeError("The Context Segment video encoder is already closed")
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(self._height, self._width, 3)
        # Converted here rather than by the encoder, which would use bilinear: bicubic is what the
        # ffmpeg command line used for the chroma planes.
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(
            format="yuv420p", interpolation="BICUBIC"
        )
        frame.pts = self._count
        frame.time_base = self._time_base
        self._count += 1
        self._container.mux(self._stream.encode(frame))

    def close(self) -> None:
        if self._container is None:
            return
        try:
            self._container.mux(self._stream.encode(None))
            container, self._container = self._container, None
            container.close()
        except Exception:
            self._abort()
            raise

    def wait(self) -> int:
        return 0

    def kill(self) -> None:
        self._abort()

    def _abort(self) -> None:
        container, self._container = self._container, None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def mux_pcm_audio(
    video_path: str,
    pcm_path: str,
    sample_rate: int,
    channels: int,
    duration: float,
    output_path: str,
) -> None:
    """Copy the video stream and add interleaved float32 PCM as AAC, both ending at ``duration``."""
    sample_rate = int(sample_rate)
    channels = int(channels)
    layout = _DEFAULT_LAYOUTS.get(channels)
    if layout is None or sample_rate <= 0:
        raise RuntimeError(f"Unsupported streamed audio format: {channels} channels at {sample_rate} Hz")
    sample_bytes = 4 * channels
    total = min(os.path.getsize(pcm_path) // sample_bytes, int(round(float(duration) * sample_rate)))
    chunk = max(1024, sample_rate // 2)

    with av.open(video_path) as source, open(pcm_path, "rb") as pcm, av.open(
        output_path, mode="w", options=dict(CONTAINER_OPTIONS)
    ) as output:
        video_in = source.streams.video[0]
        video_out = output.add_stream_from_template(video_in)
        audio_out = output.add_stream("aac", rate=sample_rate, layout=layout)
        fed = 0

        def feed_audio_until(seconds: float | None) -> None:
            # In step with the video, so the muxer has nothing to hold back.
            nonlocal fed
            while fed < total and (seconds is None or fed / sample_rate <= seconds):
                data = pcm.read(min(chunk, total - fed) * sample_bytes)
                count = len(data) // sample_bytes
                if count <= 0:
                    fed = total
                    return
                samples = np.frombuffer(data[: count * sample_bytes], dtype="<f4").reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(samples, format="flt", layout=layout)
                frame.sample_rate = sample_rate
                frame.pts = fed
                frame.time_base = Fraction(1, sample_rate)
                fed += count
                output.mux(audio_out.encode(frame))

        for packet in source.demux(video_in):
            if packet.dts is None:
                continue
            if float(packet.dts * packet.time_base) >= float(duration):
                continue
            feed_audio_until(float(packet.dts * packet.time_base))
            packet.stream = video_out
            output.mux(packet)
        feed_audio_until(None)
        output.mux(audio_out.encode(None))
