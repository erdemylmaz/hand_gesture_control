"""Picking the built-in camera from OpenCV's device order."""

from __future__ import annotations

import pytest

from src.camera.devices import BUILTIN_TYPE, CameraDevice, order_like_opencv, pick_builtin, resolve_camera

IPHONE = ("1A2B3C4D-0000-0000-0000-000000000000", "Erdem's iPhone Camera", "AVCaptureDeviceTypeContinuityCamera")
MACBOOK = ("6C707041-05AC-0011-0002-000000000001", "MacBook Pro Camera", BUILTIN_TYPE)
DESK = ("6C707041-05AC-0011-0002-000000000002", "MacBook Pro Desk View Camera", "AVCaptureDeviceTypeDeskViewCamera")


def lister(*devices):
    return lambda: order_like_opencv(devices)


def test_an_iphone_that_sorts_first_is_skipped_for_builtin():
    cameras = order_like_opencv([MACBOOK, IPHONE, DESK])
    assert [c.name for c in cameras][0] == "Erdem's iPhone Camera"
    assert resolve_camera("builtin", lister(MACBOOK, IPHONE, DESK)) == (1, "MacBook Pro Camera (index 1)")


def test_name_fallback_skips_desk_view_when_types_are_unknown():
    cameras = [CameraDevice(0, "MacBook Pro Desk View Camera", "?", "a"), CameraDevice(1, "MacBook Pro Camera", "?", "b")]
    assert pick_builtin(cameras).index == 1


def test_an_index_and_a_name_still_work():
    assert resolve_camera("2", lister(MACBOOK))[0] == 2
    assert resolve_camera("iphone", lister(MACBOOK, IPHONE))[0] == 0


def test_no_builtin_camera_is_an_error_and_no_list_falls_back_to_zero():
    with pytest.raises(ValueError):
        resolve_camera("builtin", lister(IPHONE))
    assert resolve_camera("builtin", lambda: [])[0] == 0
