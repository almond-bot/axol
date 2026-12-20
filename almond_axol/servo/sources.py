"""Where the servo's camera frames come from.

:class:`CloudSource` takes a camera's live point clouds from Teleop's 3D
scene (``serve/scene_link.SceneHub.latest_cloud``): the image and the depth
it lines up with, and where the camera was (the scene's own pose, with its
head camera corrections), the same frames the agent's ``look`` sees. The
serve process only hands the message on, with ``T_torso_scene`` to place it:
decoding it is the tracker process's work.

The head camera's clouds come at most ``scene.clouds.MAX_HZ`` (10) a
second, and only while the Teleop page shows the 3D scene, as for ``look``.
A wrist camera works the same way once its pose can be trusted
(``scene/worker.py``'s ``fuses_into_scene``).
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from .types import FramePacket

_EPOCH_SEQ = struct.Struct("<II")
_EPOCH_SEQ_AT = 4


class CloudSource:
    """A camera's newest scene point cloud, as frame packets."""

    def __init__(self, scene: Any, slot: str) -> None:
        self.scene = scene
        self.slot = slot

    def latest(self) -> FramePacket | None:
        msg = self.scene.latest_cloud(self.slot)
        if msg is None:
            return None
        return packet_of(msg, self.scene.torso_from_scene())


def packet_of(msg: bytes, T_torso_scene: Any) -> FramePacket | None:
    """The frame packet for one scene point cloud message (``LPC1``), placed
    in the torso frame by ``T_torso_scene`` (None: the scene frame). None
    for a message too short to be one."""
    if len(msg) < _EPOCH_SEQ_AT + _EPOCH_SEQ.size:
        return None
    epoch, seq = _EPOCH_SEQ.unpack_from(msg, _EPOCH_SEQ_AT)
    return FramePacket(
        key=(int(epoch), int(seq)),
        cloud=bytes(msg),
        T_torso_scene=(
            None if T_torso_scene is None else np.asarray(T_torso_scene, np.float64)
        ),
    )
