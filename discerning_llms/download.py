"""Downloads that resume, verify themselves and never start on their own.

    python -m discerning_llms.download                     what exists, how large it is, what is already here
    python -m discerning_llms.download base                asks before it downloads
    python -m discerning_llms.download base math500 --yes  for scripts

``data/files.json`` pins every file to a revision and a SHA-256 checksum. An interrupted download continues where it
stopped. Nothing in this package calls ``fetch`` for weights by itself: code that needs a missing file explains how to get
it (see ``MissingFileError``).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .paths import cache_dir, datasets_dir, ensure_dir, models_dir, synced_folder

CHUNK = 1 << 20
RESERVE = 1_500_000_000                          # bytes that must stay free, so a download cannot fill the disk
GROUPS = {
    "base": ("tokenizer-base", "weights-base"),
    "reasoning": ("tokenizer-reasoning", "weights-reasoning"),
    "tokenizers": ("tokenizer-base", "tokenizer-reasoning"),
    "teachers": ("teacher-r1-train", "teacher-qwen3-train"),
}


class DownloadError(RuntimeError):
    """The file could not be fetched, or it is not the file the host published."""


class MissingFileError(FileNotFoundError):
    """A file is needed but not in the cache. The message says how to get it."""


@dataclass(frozen=True)
class RemoteFile:
    """One pinned file: where it comes from, what it must contain, and where it belongs."""

    key: str
    url: str
    size: int
    sha256: str
    license: str
    kind: str                                    # "model" or "dataset"
    folder: str
    about: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]

    @property
    def path(self) -> Path:
        root = models_dir() if self.kind == "model" else datasets_dir()
        return root.joinpath(*self.folder.split("/"), self.name)

    @property
    def present(self) -> bool:
        return self.path.is_file() and self.path.stat().st_size == self.size

    def require(self) -> Path:
        """The local path, or an error that explains the download: what, how large, which license, and where."""
        if self.present:
            return self.path
        raise MissingFileError(
            f"{self.about} is not in the cache.\n"
            f"  Get it with: python -m discerning_llms.download {self.key}\n"
            f"  Size: {self.size / 1e9:.2f} GB   License: {self.license}   Goes to: {self.path.parent}")


@lru_cache(maxsize=1)
def registry() -> dict[str, RemoteFile]:
    records = json.loads((Path(__file__).parent / "data" / "files.json").read_text(encoding="utf-8"))
    return {key: RemoteFile(key=key, **record) for key, record in records.items()}


def remote_file(key: str) -> RemoteFile:
    files = registry()
    if key not in files:
        raise KeyError(f"unknown file {key!r}. Run `python -m discerning_llms.download` to see all names.")
    return files[key]


def expand(names: Iterable[str]) -> list[RemoteFile]:
    """Turn group names such as ``base`` into single files, without duplicates."""
    keys = [key for name in names for key in GROUPS.get(name, (name,))]
    return [remote_file(key) for key in dict.fromkeys(keys)]


def free_bytes(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def _open(url: str, start: int, timeout: float):
    headers = {"User-Agent": "python-urllib"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def _stream(remote: RemoteFile, have: int, sink, timeout: float, log: Callable[[str], None]) -> None:
    """Append the rest of the file to ``sink``. Raises OSError when the connection breaks."""
    reported = time.time()
    with _open(remote.url, have, timeout) as response:
        if have and response.status != 206:      # the server ignored the range, so start again
            sink.seek(0)
            sink.truncate()
            have = 0
        while block := response.read(CHUNK):
            sink.write(block)
            have += len(block)
            if time.time() - reported > 60:
                log(f"{remote.key}: {have / 1e6:,.0f} of {remote.size / 1e6:,.0f} MB")
                reported = time.time()


def refuse_when_offline(remote: RemoteFile) -> None:
    """``DISCERNING_OFFLINE=1`` turns every download into an error, for checks that must not use the network."""
    if os.environ.get("DISCERNING_OFFLINE") == "1":
        raise DownloadError(f"{remote.key} is not in the cache, and DISCERNING_OFFLINE=1 forbids downloads")


def fetch(remote: RemoteFile, *, attempts: int = 100, timeout: float = 30.0, reserve: int = RESERVE,
          log: Callable[[str], None] = print) -> Path:
    """Download one file into the cache and return its path. Resumes, then verifies size and checksum."""
    if remote.present:
        return remote.path
    refuse_when_offline(remote)
    part = remote.path.with_name(remote.name + ".part")
    ensure_dir(part.parent)
    have = part.stat().st_size if part.exists() else 0
    if free_bytes(part.parent) - (remote.size - have) < reserve:
        raise DownloadError(f"{remote.key} needs {remote.size / 1e9:.2f} GB and would leave less than "
                            f"{reserve / 1e9:.1f} GB free. Make room, or set DISCERNING_CACHE to another drive.")
    begin, problem = time.time(), None
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have >= remote.size:
            break
        try:
            with part.open("ab") as sink:
                _stream(remote, have, sink, timeout, log)
        except (urllib.error.URLError, OSError) as error:
            problem = error
            time.sleep(min(30.0, 1.0 + attempt))
    size = part.stat().st_size if part.exists() else 0
    if size != remote.size:
        raise DownloadError(f"{remote.key}: got {size:,} of {remote.size:,} bytes. Last problem: {problem}. "
                            "Run the same command again to continue.")
    if (found := sha256_of(part)) != remote.sha256:
        part.unlink()
        raise DownloadError(f"{remote.key}: checksum {found[:12]}… is not the published {remote.sha256[:12]}…")
    part.replace(remote.path)
    log(f"{remote.key}: {remote.size / 1e6:,.0f} MB in {time.time() - begin:,.0f} s, checksum verified")
    return remote.path


def fetch_to_memory(remote: RemoteFile, *, attempts: int = 100, timeout: float = 30.0,
                    log: Callable[[str], None] = print) -> io.BytesIO:
    """Download a file into RAM and verify it, without touching the disk. Useful for a checkpoint that is tried once.

    A file that is already in the cache is read from there.
    """
    if remote.present:
        return io.BytesIO(remote.path.read_bytes())
    refuse_when_offline(remote)
    sink, problem = io.BytesIO(), None
    for attempt in range(attempts):
        have = sink.seek(0, io.SEEK_END)
        if have >= remote.size:
            break
        try:
            _stream(remote, have, sink, timeout, log)
        except (urllib.error.URLError, OSError) as error:
            problem = error
            time.sleep(min(30.0, 1.0 + attempt))
    size = sink.seek(0, io.SEEK_END)
    if size != remote.size:
        raise DownloadError(f"{remote.key}: got {size:,} of {remote.size:,} bytes. Last problem: {problem}.")
    if (found := hashlib.sha256(sink.getbuffer()).hexdigest()) != remote.sha256:
        raise DownloadError(f"{remote.key}: checksum {found[:12]}… is not the published {remote.sha256[:12]}…")
    sink.seek(0)
    return sink


def overview() -> str:
    lines = [f"Cache folder: {cache_dir()}"]
    if folder := synced_folder():
        lines.append(f"Warning: this folder is inside {folder}, so large files will be uploaded. Set DISCERNING_CACHE.")
    lines.append("Groups: " + ", ".join(f"{name} = {' + '.join(keys)}" for name, keys in GROUPS.items()))
    for remote in registry().values():
        lines.append(f"  {'here' if remote.present else '    '}  {remote.size / 1e6:>7,.0f} MB  {remote.key:<22} {remote.about}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="file or group names; leave empty to list everything")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args(argv)
    if not args.names:
        print(overview())
        return 0
    wanted = [remote for remote in expand(args.names) if not remote.present]
    if not wanted:
        print("Everything is already here.")
        return 0
    for remote in wanted:
        print(f"{remote.key}: {remote.about}, {remote.size / 1e9:.2f} GB, license {remote.license}, to {remote.path.parent}")
    print(f"Total {sum(r.size for r in wanted) / 1e9:.2f} GB, free space {free_bytes(cache_dir()) / 1e9:.1f} GB")
    if not args.yes and input("Download now? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing downloaded.")
        return 1
    for remote in wanted:
        fetch(remote, log=lambda text: print(text, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
