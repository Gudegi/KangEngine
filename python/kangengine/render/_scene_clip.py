"""Sample owned App scene snapshots into a seekable browser motion file."""

from collections.abc import Callable
from dataclasses import replace
import math
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

from ._scene_packet import encode_packet


def export_scene_clip(
    app,
    output_path: str | Path,
    *,
    frame_count: int,
    fps: float = 60,
    update: Callable[[float], None] | None = None,
) -> None:
    """Save sampled scene state for server-free browser playback.

    Args:
        app: Initialized scene viewer App. Use ``web_port=None`` to capture
            without an HTTP server or built WASM viewer. Call your setup first.
        output_path: Destination .kclip file; its parent directory must exist.
        frame_count: Number of samples, including the sample at time zero.
        fps: Sample frequency in Hz, in 1..240. Playback holds each recorded pose.
        update: Optional callback receiving sample time in seconds before drawing.
            Owns simulation/animation advancement; no physics step is implicit.

    Raises:
        ValueError: Invalid sampling parameters or a file larger than about 537 MB.
        RuntimeError: The App is not a scene viewer.
    """
    app._check_owner_thread()
    if app._scene_stream is None:
        raise RuntimeError("Scene clip export requires viewer='scene'")
    if type(frame_count) is not int or not 1 <= frame_count <= 1_000_000:
        raise ValueError("frame_count must be in 1..1000000")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError("fps must be finite and in 1..240")
    output = Path(output_path)
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=output.parent, suffix=".kclip", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(struct.pack("<4sIfI", b"KCLP", 1, fps, frame_count))
            previous = None
            for frame_idx in range(frame_count):
                if update is not None:
                    update(frame_idx / fps)
                app.draw_frame()
                # Unchanged poses still advance the recording sequence.
                snapshot = replace(
                    app._scene_stream._state.snapshot, sequence=frame_idx + 1
                )
                packet = encode_packet(
                    snapshot, None if frame_idx % 120 == 0 else previous
                )
                file.write(struct.pack("<I", len(packet)))
                file.write(packet)
                if file.tell() > 512 * 1024 * 1024:
                    raise ValueError("Scene clip exceeds the limit of about 537 MB")
                previous = snapshot
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
