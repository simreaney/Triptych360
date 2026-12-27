import numpy as np
import pytest

from triptych import camera as cam

FORWARD = np.array([0, 0, -1.0])


def edge(camera, steps, side, height, wall_angle=90, joined=True):
    """Direction through the left (-1) or right (+1) edge of a wall."""
    rot, _ = cam.wall_pose(camera, steps, wall_angle, joined, "inside")
    t = np.tan(np.radians(camera.fov / 2))
    ray = rot @ np.array([side * t, height * t, -1])
    return ray / np.linalg.norm(ray)


def test_look_directions():
    assert (cam.rotation(90) @ FORWARD)[0] == pytest.approx(1)     # right
    assert (cam.rotation(0, 45) @ FORWARD)[1] > 0.7                # up


def test_stage_left_is_the_audience_right():
    walls = dict(cam.WALLS[3])
    rot, _ = cam.wall_pose(cam.Camera(), walls["Stage Left Wall View"], 90, True, "inside")
    assert (rot @ FORWARD)[0] == pytest.approx(1)


@pytest.mark.parametrize("pitch", [0, 10, -30, 80])
@pytest.mark.parametrize("fov", [40, 90, 110])
def test_edges_meet_at_any_tilt_and_zoom(pitch, fov):
    camera = cam.Camera(yaw=37, pitch=pitch, fov=fov)
    for height in (-1, 0, 0.7):
        np.testing.assert_allclose(edge(camera, 0, 1, height), edge(camera, 1, -1, height), atol=1e-12)
        np.testing.assert_allclose(edge(camera, -1, 1, height), edge(camera, 0, -1, height), atol=1e-12)


def test_unjoined_walls_keep_the_room_angle():
    camera = cam.Camera(fov=60)
    rot, _ = cam.wall_pose(camera, 1, 75, False, "inside")
    np.testing.assert_allclose(rot, cam.rotation(75), atol=1e-12)


def test_joined_walls_never_exceed_a_circle():
    assert cam.max_fov(3, True) == 120
    assert cam.max_fov(2, True) == cam.max_fov(3, False) == 150


def test_orbit_always_looks_at_the_model():
    for steps in (-1, 0, 1):
        rot, eye = cam.wall_pose(cam.Camera(yaw=50, pitch=20), steps, 90, True, "orbit")
        np.testing.assert_allclose(eye + rot @ FORWARD * cam.HOME_ORBIT_DISTANCE, 0, atol=1e-12)


@pytest.mark.parametrize("axis,up", [("z", [0, 0, 1]), ("y", [0, 1, 0]), ("-y", [0, -1, 0])])
def test_up_axes(axis, up):
    matrix = cam.UP_AXES[axis]
    np.testing.assert_allclose(matrix @ up, [0, 1, 0])
    assert np.linalg.det(matrix) == pytest.approx(1)  # a turn, not a mirror image


def test_move_follows_the_view():
    camera = cam.Camera(yaw=90)
    camera.move(0, 0, 0.5)
    np.testing.assert_allclose(camera.position, [0.5, 0, 0], atol=1e-12)


def test_viewport_keeps_shape():
    assert cam.fit_viewport(800, 800, 16 / 9) == (0, 175, 800, 450)
    assert cam.fit_viewport(1920, 1080, 1.0) == (420, 0, 1080, 1080)
    assert cam.fit_viewport(640, 480) == (0, 0, 640, 480)
