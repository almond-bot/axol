"""Live camera video for another program on this computer (**Share camera video**).

A session that shares its cameras adds one extra output to each camera
pipeline (``gst_zed._shared_video_branch``): uncompressed NV12 at
:data:`SHARED_VIDEO_FPS`, written to shared memory by GStreamer's ``shmsink``.
Any program on the computer reads it with ``shmsrc``. The video runs for the
whole session, between recordings too, and is one-way: a reader can't reach
the cameras, the recording or the robot through it.

This module holds what isn't GStreamer: each camera's address and size, and
who may read it. The addresses are fixed (``<folder>/<camera>.sock``) so a
reader never has to search for them.
"""

from __future__ import annotations

import logging
import os
import pwd
import re
from dataclasses import dataclass
from pathlib import Path

from ..utils.rtprio import operator_user
from .constants import HEADSET_STREAM_FPS

_logger = logging.getLogger(__name__)

SHARED_VIDEO_FPS = HEADSET_STREAM_FPS

# Logged when a session that asked to share runs without the relay process.
SHARING_UNAVAILABLE = (
    "Camera video isn't shared: sharing needs the GStreamer camera pipeline, "
    "which didn't start. Run `axol gst.install`, then start again."
)

# What each camera sends, whatever it captures, so a reader's caps never change
# with the panel's resolution settings. The head camera sends both eyes side by
# side, each at this size.
_HEAD_CAMERA = "overhead"
_HEAD_DIMS = (960, 600)
_WRIST_DIMS = (640, 400)

_SERVICE_DIR = Path("/run/axol-video")
_SHM_DIR = Path("/dev/shm")
# The name becomes a file name and part of a pipeline description.
_CAMERA_NAME = re.compile(r"[A-Za-z0-9_-]+")


def shared_video_dir() -> Path:
    """The folder the sockets live in.

    ``/run/axol-video`` for the installed service. ``/run`` needs root, so a
    session started from someone's own login uses their runtime folder,
    ``/run/user/<uid>/axol-video``.
    """
    if os.geteuid() == 0:
        return _SERVICE_DIR
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.geteuid()}"
    return Path(runtime) / "axol-video"


@dataclass(frozen=True)
class SharedVideo:
    """One camera's shared output: its address and the frame it sends."""

    camera: str
    socket_path: Path
    width: int
    height: int
    # Both eyes of a stereo camera side by side. ``width`` covers the pair.
    both_eyes: bool = False


def shared_video_for(camera: str, *, stereo: bool) -> SharedVideo | None:
    """The shared output of the camera in slot ``camera``.

    The head camera shares both eyes when it is stereo. Every other camera
    shares one view, a stereo wrist its left eye, as the headset stream does.
    ``None`` when the slot's name can't be a file name.
    """
    if not _CAMERA_NAME.fullmatch(camera):
        _logger.warning(
            "The %r camera isn't shared: its name can only use letters, digits, "
            "- and _.",
            camera,
        )
        return None
    head = camera == _HEAD_CAMERA
    both_eyes = head and stereo
    width, height = _HEAD_DIMS if head else _WRIST_DIMS
    return SharedVideo(
        camera=camera,
        socket_path=shared_video_dir() / f"{camera}.sock",
        width=2 * width if both_eyes else width,
        height=height,
        both_eyes=both_eyes,
    )


def _operator_gid() -> int | None:
    """The operator's group, when this process is root and there is one."""
    if os.geteuid() != 0:
        return None
    user = operator_user()
    if user is None:
        return None
    try:
        return pwd.getpwnam(user).pw_gid
    except KeyError:
        return None


def _share(path: Path, mode: int) -> None:
    """Open ``path`` to the operator's group, and to no other account.

    The service runs as root with a ``027`` umask, which masks shmsink's own
    ``perms``, so the mode is set here. A session started from a login already
    creates everything as that account.
    """
    gid = _operator_gid()
    if gid is not None:
        os.chown(path, -1, gid)
    os.chmod(path, mode)


def prepare_socket(shared: SharedVideo) -> None:
    """Make the folder and clear a socket left by a session that was killed.

    With one in the way, shmsink picks another name without an error.
    """
    folder = shared.socket_path.parent
    folder.mkdir(exist_ok=True)
    _share(folder, 0o750)
    remove_socket(shared)


def remove_socket(shared: SharedVideo) -> None:
    shared.socket_path.unlink(missing_ok=True)


def shared_memory_files() -> set[Path]:
    """The shared memory this process's shmsinks have created."""
    # shmsink names each one ``shmpipe.<pid>.<n>``, padded with spaces.
    return {
        path
        for path in _SHM_DIR.glob("shmpipe.*")
        if path.name.split(".")[1].strip() == str(os.getpid())
    }


def open_to_operator(shared: SharedVideo, memory: Path) -> None:
    """Let the operator's account read one camera's video.

    Connecting to a socket takes write permission on it. The frames themselves
    are readable only.
    """
    _share(memory, 0o640)
    _share(shared.socket_path, 0o660)
