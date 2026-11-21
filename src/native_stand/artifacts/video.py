"""Encode bounded RGB frames and publish the video with its provenance."""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .io import file_sha256, write_json_new


def destination(path):
    path = Path(path)
    path = path.parent.resolve() / path.name
    receipt = path.with_suffix(".mp4.json")
    if path.suffix != ".mp4":
        raise ValueError("Video output must end in .mp4")
    if any(p.exists() or p.is_symlink() for p in (path, receipt)):
        raise FileExistsError("Video or receipt already exists: " + str(path))
    return path, receipt


def encoder_path():
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ValueError("Recording requires FFmpeg with the libx264 encoder")
    return exe


def encode(output, frames, *, width, height, fps, expected_frames, provenance):
    """Spool bounded PNGs for FFmpeg; publish only after encoding succeeds."""
    from PIL import Image

    output, receipt = destination(output)
    exe = encoder_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".video-", dir=output.parent) as scratch:
        video = Path(scratch) / "video.mp4"
        metadata = Path(scratch) / "receipt.json"
        command = [
            exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            str(fps),
            "-c:v",
            "png",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with (Path(scratch) / "frames.pngs").open("w+b") as spool:
            count = 0
            deadline = time.monotonic() + 240
            for frame in frames:
                if len(frame) != width * height * 3 or count >= expected_frames:
                    raise ValueError("Unexpected RGB frame size or count")
                Image.frombytes("RGB", (width, height), frame).save(spool, "PNG", compress_level=1)
                if spool.tell() > 512 * 1024**2 or time.monotonic() > deadline:
                    raise ValueError("Video frame spool exceeded the 512 MiB or 240 s bound")
                count += 1
            if count != expected_frames:
                raise ValueError("The video does not contain the expected frame stream")
            spool.seek(0)
            completed = subprocess.run(
                command,
                stdin=spool,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=180,
                check=False,
            )
            if completed.returncode or not video.is_file() or video.stat().st_size == 0:
                raise RuntimeError("FFmpeg: " + completed.stderr.decode(errors="replace")[-3000:])
        result = dict(
            **provenance,
            video=str(output),
            video_sha256=file_sha256(video),
            receipt=str(receipt),
            codec="h264",
            pixel_format="yuv420p",
            frames=count,
            fps=fps,
            width=width,
            height=height,
            video_seconds=count / fps,
        )
        write_json_new(metadata, result)
        os.link(video, output)
        try:
            os.link(metadata, receipt)
        except OSError:
            output.unlink()
            raise
    return result
