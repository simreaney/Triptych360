"""Saved settings, kept in the user's own application folder."""
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

VERSION = 2
DEFAULTS = {
    "version": VERSION,
    "yaw": 0.0, "pitch": 0.0, "fov": 90.0, "position": [0.0, 0.0, 0.0],
    "last_media": None,
    "num_screens": 3,
    "aspect_ratio_mode": "window",
    "wall_angle": 90.0,
    "joined": True,
    "frameless": False,
    "monitors": {},           # wall title -> monitor key; missing means automatic
    "auto_rotate": True,
    "volume": 100, "muted": False,
    "model_view": "orbit", "point_colour": "auto", "point_size": 100, "up_axis": "auto",
    "playlist": [], "playlist_seconds": 30, "playlist_on": False,
}
CHOICES = {
    "num_screens": (2, 3),
    "aspect_ratio_mode": ("window", "1:1", "16:9"),
    "model_view": ("orbit", "fly"),
    "point_colour": ("auto", "original", "height", "intensity"),
    "up_axis": ("auto", "z", "y", "-y"),
}
RANGES = {
    "fov": (30, 150), "pitch": (-85, 85), "wall_angle": (30, 120), "volume": (0, 100),
    "point_size": (10, 400), "playlist_seconds": (3, 3600),
}


def _valid(key, value):
    default = DEFAULTS[key]
    if key in CHOICES:
        return value in CHOICES[key]
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        low, high = RANGES.get(key, (float("-inf"), float("inf")))
        return low <= value <= high
    if key == "last_media":
        return value is None or isinstance(value, str)
    if key == "position":
        return (isinstance(value, list) and len(value) == 3
                and all(isinstance(v, (int, float)) for v in value))
    if key == "playlist":
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    return isinstance(value, type(default))


def load(path, legacy_path=None):
    """Read settings. Bad or unknown values fall back to defaults."""
    settings = json.loads(json.dumps(DEFAULTS))
    source = next((Path(p) for p in (path, legacy_path) if p and Path(p).exists()), None)
    if source is None:
        return settings
    try:
        saved = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("settings file is not a JSON object")
    except (OSError, ValueError) as e:
        log.warning("Could not read settings from %s: %s", source, e)
        return settings
    if "version" not in saved:  # first format: yaw and pitch had the opposite sign
        for key in ("yaw", "pitch"):
            if isinstance(saved.get(key), (int, float)):
                saved[key] = -saved[key]
    for key, value in saved.items():
        if key in DEFAULTS and key != "version":
            if _valid(key, value):
                settings[key] = value
            else:
                log.warning("Ignoring bad setting %s=%r", key, value)
    return settings


def save(path, settings):
    """Write to a temporary file first, so a power cut cannot leave half a file."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        os.replace(temp, path)
        return True
    except OSError as e:
        log.error("Could not save settings to %s: %s", path, e)
        return False
