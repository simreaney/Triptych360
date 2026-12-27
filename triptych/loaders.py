"""Read images and 3D files into plain arrays. No Qt and no OpenGL, so this can
run on a background thread."""
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import laspy
import numpy as np
from PIL import Image
from plyfile import PlyData

from .camera import UP_AXES

log = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 32768 * 16384  # large panoramas are normal here

IMAGE_TYPES = (".png", ".jpg", ".jpeg")
VIDEO_TYPES = (".mp4", ".mkv", ".avi", ".mov")
MODEL_TYPES = (".las", ".laz", ".ply", ".splat")
ALL_TYPES = IMAGE_TYPES + VIDEO_TYPES + MODEL_TYPES

MAX_POINTS = 10_000_000
MAX_SPLATS = 5_000_000
SH_C0 = 0.28209479177387814  # turns a splat's base colour term into RGB


@dataclass
class Panorama:
    pixels: np.ndarray  # height x width x 3, top row first


@dataclass
class PointCloud:
    positions: np.ndarray            # n x 3 float32, radius about 1
    rgb: Optional[np.ndarray]        # n x 3 uint8
    intensity: Optional[np.ndarray]  # n float32
    total: int                       # points in the file, before thinning
    up_axis: str = "z"


@dataclass
class Splats:
    positions: np.ndarray   # n x 3 float32
    rgba: np.ndarray        # n x 4 uint8
    covariance: np.ndarray  # n x 6 float32: xx xy xz yy yz zz
    total: int
    up_axis: str = "y"


def kind_of(path):
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_TYPES:
        return "image"
    if suffix in VIDEO_TYPES:
        return "video"
    if suffix in MODEL_TYPES:
        return "model"
    return None


def load(path, max_texture=16384):
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_TYPES:
        return load_image(path, max_texture)
    if suffix in (".las", ".laz"):
        return load_las(path)
    if suffix == ".ply":
        return load_ply(path)
    if suffix == ".splat":
        return load_splat(path)
    raise ValueError(f"Unsupported file type: {suffix or 'none'}")


def load_image(path, max_texture=16384):
    with Image.open(path) as img:
        img = img.convert("RGB")
        if max(img.size) > max_texture:
            scale = max_texture / max(img.size)
            size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            log.warning("Image %s is larger than the graphics card allows; using %s", img.size, size)
            img = img.resize(size, Image.LANCZOS)
        return Panorama(np.asarray(img))


# ---------------------------------------------------------------- helpers

def normalise(points):
    """Centre on the median and scale so that nearly all points are within radius 1.

    Uses float64 throughout: map coordinates have 6-7 digits before the point.
    The 99th percentile stops a few stray points from shrinking the whole scene.
    """
    points = np.asarray(points, dtype="f8")
    points = points - np.median(points, axis=0)
    distance = np.linalg.norm(points, axis=1)
    radius = float(np.percentile(distance, 99)) or float(distance.max()) or 1.0
    return (points / radius).astype("f4"), radius


def _stretch(values):
    """Scale to 0-1, ignoring the most extreme 2% at each end."""
    values = np.asarray(values, dtype="f4")
    low, high = np.percentile(values, (2, 98))
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.full(values.shape, 0.5, dtype="f4")
    return np.clip((values - low) / (high - low), 0, 1)


# Viridis: readable with colour blindness, and brightness rises with height.
_RAMP = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype="f4")


def _ramp(t):
    stops = np.linspace(0, 1, len(_RAMP))
    return np.column_stack([np.interp(t, stops, _RAMP[:, c]) for c in range(3)]).astype("u1")


def colour_points(cloud, mode="auto", up_axis="z"):
    """n x 3 uint8 colours. Falls back to height when the chosen data is missing."""
    if mode in ("auto", "original") and cloud.rgb is not None:
        return cloud.rgb
    if mode == "intensity" and cloud.intensity is not None:
        grey = (_stretch(cloud.intensity) * 215 + 40).astype("u1")
        return np.repeat(grey[:, None], 3, axis=1)
    return _ramp(_stretch(cloud.positions @ UP_AXES[up_axis][1].astype("f4")))


def default_point_radius(count):
    """World-space radius that roughly closes the gaps on a surface scan."""
    return float(np.clip(1.2 / math.sqrt(max(1, count)), 0.0006, 0.02))


# ---------------------------------------------------------------- LiDAR

def load_las(path, max_points=MAX_POINTS):
    """Read in chunks and thin evenly, so huge scans do not fill the memory."""
    positions, colours, intensities = [], [], []
    with laspy.open(path) as reader:
        total = reader.header.point_count
        if total == 0:
            raise ValueError("The file has no points.")
        step = max(1, math.ceil(total / max_points))
        origin = np.array(reader.header.mins, dtype="f8")
        names = set(reader.header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= names
        seen = 0
        for chunk in reader.chunk_iterator(2_000_000):
            pick = slice((-seen) % step, None, step)
            seen += len(chunk)
            xyz = np.column_stack([np.asarray(chunk[a])[pick] for a in "xyz"])
            positions.append(xyz - origin)
            intensities.append(np.asarray(chunk["intensity"])[pick])
            if has_rgb:
                colours.append(np.column_stack([np.asarray(chunk[c])[pick] for c in ("red", "green", "blue")]))
    points, _ = normalise(np.concatenate(positions))
    intensity = np.concatenate(intensities).astype("f4")
    rgb = np.concatenate(colours) if colours else None
    if rgb is not None:
        rgb = _las_rgb(rgb)
    return PointCloud(points, rgb, intensity if intensity.max() > intensity.min() else None, total, "z")


def _las_rgb(raw):
    top = raw.max()
    if top == 0:  # colour fields exist but were never filled in
        return None
    # Colours should be 16-bit, but many files hold 8-bit values.
    rgb = raw.astype("f4") / (65535.0 if top > 255 else 255.0)
    rgb = np.power(rgb, 0.6) * 0.9 + 0.1  # lift dark scans
    return (np.clip(rgb, 0, 1) * 255).astype("u1")


# ---------------------------------------------------------------- PLY and splats

def _columns(vertex, names):
    return np.column_stack([np.asarray(vertex[n], dtype="f4") for n in names])


def load_ply(path):
    ply = PlyData.read(path)
    if "vertex" not in ply:
        raise ValueError("The PLY file has no vertices.")
    vertex = ply["vertex"].data
    names = vertex.dtype.names or ()
    if not all(n in names for n in "xyz"):
        raise ValueError("The PLY file has no x/y/z values.")
    if len(vertex) == 0:
        raise ValueError("The PLY file has no vertices.")
    if all(n in names for n in ("scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")):
        return _splats_from_ply(vertex, names)
    return _cloud_from_ply(vertex, names)


def _cloud_from_ply(vertex, names):
    total = len(vertex)
    vertex = vertex[::max(1, math.ceil(total / MAX_POINTS))]
    points, _ = normalise(np.column_stack([np.asarray(vertex[a], dtype="f8") for a in "xyz"]))
    rgb = None
    if all(n in names for n in ("red", "green", "blue")):
        kind = vertex["red"].dtype
        raw = _columns(vertex, ("red", "green", "blue"))
        full = np.iinfo(kind).max if kind.kind in "iu" else 1.0
        rgb = (np.clip(raw / full, 0, 1) * 255).astype("u1")
    elif all(n in names for n in ("f_dc_0", "f_dc_1", "f_dc_2")):
        rgb = _sh_to_rgb(vertex)
    intensity = next((np.asarray(vertex[n], dtype="f4") for n in names if "intensity" in n.lower()), None)
    return PointCloud(points, rgb, intensity, total, "y")


def _sh_to_rgb(vertex):
    rgb = 0.5 + SH_C0 * _columns(vertex, ("f_dc_0", "f_dc_1", "f_dc_2"))
    return (np.clip(rgb, 0, 1) * 255).astype("u1")


def _splats_from_ply(vertex, names):
    rgba = np.full((len(vertex), 4), 255, dtype="u1")
    if all(n in names for n in ("f_dc_0", "f_dc_1", "f_dc_2")):
        rgba[:, :3] = _sh_to_rgb(vertex)
    elif all(n in names for n in ("red", "green", "blue")):
        rgba[:, :3] = np.clip(_columns(vertex, ("red", "green", "blue")), 0, 255)
    if "opacity" in names:
        opacity = np.clip(np.asarray(vertex["opacity"], dtype="f4"), -30, 30)
        rgba[:, 3] = 255.0 / (1.0 + np.exp(-opacity))
    scales = np.exp(np.clip(_columns(vertex, ("scale_0", "scale_1", "scale_2")), -30, 30))
    return _make_splats(_columns(vertex, "xyz"), scales, _columns(vertex, ("rot_0", "rot_1", "rot_2", "rot_3")), rgba)


SPLAT_DTYPE = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])


def load_splat(path):
    data = Path(path).read_bytes()
    if not data:
        raise ValueError("The .splat file is empty.")
    if len(data) % SPLAT_DTYPE.itemsize:
        raise ValueError("This is not a supported .splat file.")
    raw = np.frombuffer(data, dtype=SPLAT_DTYPE)
    quats = (raw["rot"].astype("f4") - 128.0) / 128.0
    return _make_splats(raw["xyz"], raw["scale"], quats, raw["rgba"])


def _make_splats(xyz, scales, quats, rgba):
    """Build normalised splats. Quaternions are in w, x, y, z order."""
    total = len(xyz)
    keep = np.isfinite(xyz).all(1) & np.isfinite(scales).all(1) & np.isfinite(quats).all(1) & (rgba[:, 3] > 0)
    if not keep.any():
        raise ValueError("The file has no visible splats.")
    index = np.flatnonzero(keep)
    if len(index) > MAX_SPLATS:  # keep the ones that matter most: large and solid
        weight = scales[index].prod(1).astype("f8") ** (2 / 3) * rgba[index, 3]
        index = np.sort(index[np.argpartition(-weight, MAX_SPLATS)[:MAX_SPLATS]])
    points, radius = normalise(xyz[index])
    return Splats(points, rgba[index].copy(), covariance(scales[index] / radius, quats[index]), total)


def covariance(scales, quats):
    """Shape of each splat: rotation x scale² x rotation-transposed."""
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    q = np.where(norm > 0, quats / np.where(norm > 0, norm, 1), np.array([1, 0, 0, 0], dtype="f4"))
    w, x, y, z = q.T
    rot = np.empty((len(q), 3, 3), dtype="f4")
    rot[:, 0] = np.column_stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)))
    rot[:, 1] = np.column_stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)))
    rot[:, 2] = np.column_stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
    m = rot * scales[:, None, :]
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return np.column_stack([(m[:, a] * m[:, b]).sum(1) for a, b in pairs]).astype("f4")
