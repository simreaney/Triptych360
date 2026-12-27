import json

from triptych import settings


def test_round_trip(tmp_path):
    path = tmp_path / "folder" / "config.json"
    data = settings.load(path)
    data.update(yaw=12.5, last_media="/a/b.jpg")
    assert settings.save(path, data)
    assert settings.load(path) == data


def test_bad_values_fall_back(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"version": 2, "num_screens": 7, "fov": "wide", "joined": 1, "playlist": [3], "yaw": 5}))
    data = settings.load(path)
    assert (data["num_screens"], data["fov"], data["joined"], data["playlist"], data["yaw"]) == (3, 90.0, True, [], 5)


def test_damaged_file(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"yaw": 1')
    assert settings.load(path) == settings.DEFAULTS


def test_reads_the_old_file(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"yaw": 20, "pitch": -5, "num_screens": 2, "frameless": True}))
    data = settings.load(tmp_path / "missing.json", old)
    assert (data["yaw"], data["pitch"], data["num_screens"], data["frameless"]) == (-20, 5, 2, True)


def test_defaults_are_not_shared(tmp_path):
    settings.load(tmp_path / "x")["playlist"].append("a")
    assert settings.DEFAULTS["playlist"] == []
