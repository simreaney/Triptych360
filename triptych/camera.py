"""Camera and wall geometry. Pure maths: no Qt and no OpenGL.

Conventions
-----------
* World axes: +X right, +Y up, -Z forward.
* Yaw is positive when looking right, pitch is positive when looking up.
* Wall offsets are in "wall steps". Stage left is the AUDIENCE'S RIGHT, so the
  Stage Left wall is +1 step and the Stage Right wall is -1 step.
"""
import math
from dataclasses import dataclass, field

import numpy as np

HOME_ORBIT_DISTANCE = 1.5
MIN_FOV = 30.0
MAX_FOV = 150.0
MAX_PITCH = 85.0
FLY_LIMIT = 3.0  # scenes are scaled to a radius of about 1

WALLS = {
    2: [("Front View", 0), ("Stage Right View", -1)],
    3: [("Stage Left Wall View", 1), ("Front Wall View", 0), ("Stage Right Wall View", -1)],
}

UP_AXES = {
    "y": np.eye(3),
    "z": np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]),
    "-y": np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]),
}


@dataclass
class Camera:
    yaw: float = 0.0
    pitch: float = 0.0
    fov: float = 90.0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def look(self, d_yaw, d_pitch):
        self.yaw = (self.yaw + d_yaw) % 360.0
        self.pitch = max(-MAX_PITCH, min(MAX_PITCH, self.pitch + d_pitch))

    def move(self, right, up, forward):
        """Move in the direction the front wall is facing."""
        step = rotation(self.yaw, self.pitch) @ np.array([right, 0.0, -forward])
        step[1] += up
        self.position = np.clip(self.position + step, -FLY_LIMIT, FLY_LIMIT)

    def zoom_to(self, fov, max_fov=MAX_FOV):
        self.fov = max(MIN_FOV, min(max_fov, fov))


def rotation(yaw_deg, pitch_deg=0.0):
    """Camera-to-world rotation: pitch first, then yaw."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return ry @ rx


def wall_rotation(camera, offset_deg):
    """Rotation for one wall of a rigid room.

    The offset is applied inside the camera's own frame. The walls then tilt
    together as one unit, so neighbouring edges still meet when looking up or down.
    """
    return rotation(camera.yaw, camera.pitch) @ rotation(offset_deg)


def max_fov(wall_count, joined):
    """Joined walls must not cover more than a full circle between them."""
    return min(MAX_FOV, 360.0 / wall_count) if joined else MAX_FOV


def wall_step(fov, wall_angle, joined):
    """Angle between neighbouring walls.

    When joined, the turn between walls follows the zoom, so each wall starts
    exactly where its neighbour ends. At fov == wall_angle this is true to life.
    """
    return fov if joined else wall_angle


def wall_pose(camera, offset_steps, wall_angle, joined, mode):
    """(camera-to-world rotation, position) for one wall.

    mode "inside": all walls share one viewpoint (360 media, fly-through).
    mode "orbit": each wall looks at the model from its own side.
    """
    if mode == "orbit":
        rot = rotation(camera.yaw + offset_steps * wall_angle, camera.pitch)
        return rot, rot @ np.array([0.0, 0.0, HOME_ORBIT_DISTANCE])
    step = wall_step(camera.fov, wall_angle, joined)
    return wall_rotation(camera, offset_steps * step), camera.position.copy()


def view_matrix(rot, position, model=None):
    """World-to-camera matrix, with an optional 3x3 model orientation."""
    view = np.eye(4)
    view[:3, :3] = rot.T @ (np.eye(3) if model is None else model)
    view[:3, 3] = -rot.T @ position
    return view


def projection_matrix(fov_deg, aspect, near=0.002, far=50.0):
    """Perspective projection from a HORIZONTAL field of view."""
    sx = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    return np.array([
        [sx, 0, 0, 0],
        [0, sx * aspect, 0, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, -1, 0],
    ])


def fit_viewport(width, height, aspect=None):
    """Largest centred (x, y, w, h) with this aspect ratio; None fills the window."""
    width, height = max(1, int(width)), max(1, int(height))
    if aspect is None:
        return 0, 0, width, height
    w, h = width, round(width / aspect)
    if h > height:
        w, h = round(height * aspect), height
    w, h = max(1, w), max(1, h)
    return (width - w) // 2, (height - h) // 2, w, h
