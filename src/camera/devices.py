"""Finds the built-in camera's OpenCV index on macOS, so a nearby iPhone is never picked.

OpenCV's AVFoundation backend numbers cameras by listing video and muxed devices and sorting
them by `uniqueID`. An iPhone used as a Continuity Camera can sort before the built-in camera
and become index 0. This module rebuilds the same list and picks by device type instead.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

BUILTIN = "builtin"
BUILTIN_TYPE = "AVCaptureDeviceTypeBuiltInWideAngleCamera"


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str
    device_type: str
    unique_id: str


def list_cameras() -> list[CameraDevice]:
    """Cameras in OpenCV's index order; empty off macOS or without PyObjC."""
    if sys.platform != "darwin":
        return []
    try:
        import objc
    except ImportError:
        return []
    namespace: dict[str, object] = {}
    try:
        objc.loadBundle("AVFoundation", namespace, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
        device_class = namespace["AVCaptureDevice"]
        devices = list(device_class.devicesWithMediaType_("vide")) + list(device_class.devicesWithMediaType_("muxx"))
    except Exception:
        return []
    found = [(str(d.uniqueID()), str(d.localizedName()), str(d.deviceType())) for d in devices]
    return order_like_opencv(found)


def order_like_opencv(devices: Sequence[tuple[str, str, str]]) -> list[CameraDevice]:
    """`devices` are (unique_id, name, device_type); OpenCV sorts them by unique_id."""
    ordered = sorted(devices, key=lambda device: device[0])
    return [CameraDevice(i, name, kind, uid) for i, (uid, name, kind) in enumerate(ordered)]


def pick_builtin(cameras: Sequence[CameraDevice]) -> CameraDevice | None:
    for camera in cameras:
        if camera.device_type == BUILTIN_TYPE:
            return camera
    for camera in cameras:
        name = camera.name.lower()
        if ("macbook" in name or "facetime" in name) and "desk view" not in name:
            return camera
    return None


def resolve_camera(
    spec: str, lister: Callable[[], list[CameraDevice]] = list_cameras
) -> tuple[int, str]:
    """Turns "builtin", an index or part of a camera's name into (OpenCV index, description).

    Raises ValueError when "builtin" or a name matches no camera this Mac lists.
    """
    if spec.lstrip("-").isdigit():
        index = int(spec)
        named = next((c for c in lister() if c.index == index), None)
        return index, f"index {index}" + (f" ({named.name})" if named else "")
    cameras = lister()
    if spec == BUILTIN:
        camera = pick_builtin(cameras)
        if camera is None:
            if not cameras:
                # Without the device list (no PyObjC, not macOS) index 0 is the only guess left.
                return 0, "index 0 (camera list unavailable)"
            raise ValueError("no built-in camera found; cameras: " + describe(cameras))
        return camera.index, f"{camera.name} (index {camera.index})"
    matches = [c for c in cameras if spec.lower() in c.name.lower()]
    if not matches:
        raise ValueError(f"no camera named like {spec!r}; cameras: " + describe(cameras))
    return matches[0].index, f"{matches[0].name} (index {matches[0].index})"


def describe(cameras: Sequence[CameraDevice]) -> str:
    return ", ".join(f"{c.index}: {c.name}" for c in cameras) or "none listed"
