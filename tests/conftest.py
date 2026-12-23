import cv2
import numpy as np
import pytest


def make_video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "input.avi", 12)


@pytest.fixture
def longer_video(tmp_path):
    return make_video(tmp_path / "longer.avi", 40)
