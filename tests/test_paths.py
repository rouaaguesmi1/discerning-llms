"""Nothing large may land in the repository or in a synced folder without a warning."""
from pathlib import Path

import pytest

from discerning_llms import paths


def test_cache_follows_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("DISCERNING_CACHE", str(tmp_path / "elsewhere"))
    assert paths.models_dir() == (tmp_path / "elsewhere" / "models").resolve()
    assert not (tmp_path / "elsewhere").exists(), "asking for a path must not create it"


@pytest.mark.parametrize("inside", ["", "cache", "data/weights"])
def test_a_cache_inside_the_repository_is_refused(monkeypatch, inside):
    monkeypatch.setenv("DISCERNING_CACHE", str(paths.REPO_ROOT / inside))
    with pytest.raises(paths.UnsafeCacheError):
        paths.cache_dir()


def test_default_cache_is_in_the_home_folder(monkeypatch):
    monkeypatch.delenv("DISCERNING_CACHE")
    assert paths.cache_dir() == (Path.home() / ".cache" / "discerning_llms").resolve()


def test_synced_folders_are_recognised(tmp_path):
    assert paths.synced_folder(tmp_path / "OneDrive - Work" / "models") == "OneDrive - Work"
    assert paths.synced_folder(Path("C:/data/models")) is None


def test_a_file_that_is_held_open_for_a_moment(monkeypatch, tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.write_text("new")
    old.write_text("old")
    real, refusals = Path.replace, iter([True, True])

    def busy(self, target):
        if next(refusals, False):
            raise PermissionError("another program reads this file")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    paths.swap_in(new, old)
    assert old.read_text() == "new" and not new.exists()


def test_a_file_that_stays_locked_is_reported(monkeypatch, tmp_path):
    (tmp_path / "new").write_text("new")
    monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        paths.swap_in(tmp_path / "new", tmp_path / "old", patience=0.1)
    assert (tmp_path / "new").exists()
