"""Downloads against a small local server: resume, verification, and clear messages. No internet is used."""
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from discerning_llms import download
from discerning_llms.download import (
    DownloadError, MissingFileError, RemoteFile, expand, fetch, fetch_to_memory, registry)

CONTENT = bytes(range(256)) * 4000                                         # about 1 MB


class Server(BaseHTTPRequestHandler):
    log: list[str | None] = []
    break_after: int | None = None                                         # close the first connection early
    ignore_range = False

    def do_GET(self):
        wanted = self.headers.get("Range")
        Server.log.append(wanted)
        start = int(wanted.split("=")[1].rstrip("-")) if wanted and not Server.ignore_range else 0
        body = CONTENT[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Server.break_after and len(Server.log) == 1:
            self.wfile.write(body[:Server.break_after])
            self.close_connection = True
        else:
            self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    Server.log, Server.break_after, Server.ignore_range = [], None, False
    http = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/file.bin"
    http.shutdown()


def remote(url, **changes):
    values = dict(key="toy", url=url, size=len(CONTENT), sha256=hashlib.sha256(CONTENT).hexdigest(), license="none",
                  kind="model", folder="test/toy", about="A toy file")
    return RemoteFile(**{**values, **changes})


def quiet(_):
    pass


def test_download_verifies_and_is_not_repeated(server):
    file = remote(server)
    assert fetch(file, reserve=0, log=quiet).read_bytes() == CONTENT
    fetch(file, reserve=0, log=quiet)
    assert len(Server.log) == 1, "a file that is present must not be downloaded again"


def test_a_broken_connection_resumes_where_it_stopped(server, monkeypatch):
    monkeypatch.setattr(download.time, "sleep", quiet)
    Server.break_after = 300_000
    assert fetch(remote(server), reserve=0, log=quiet).read_bytes() == CONTENT
    assert Server.log == [None, "bytes=300000-"]


def test_a_server_without_resume_support_starts_again(server):
    file = remote(server)
    part = file.path.with_name(file.name + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x" * 1000)
    Server.ignore_range = True
    assert fetch(file, reserve=0, log=quiet).read_bytes() == CONTENT


def test_a_wrong_checksum_is_an_error_and_leaves_no_file(server):
    file = remote(server, sha256="0" * 64)
    with pytest.raises(DownloadError, match="checksum"):
        fetch(file, reserve=0, log=quiet)
    assert not list(file.path.parent.iterdir())


def test_the_disk_is_never_filled(server, monkeypatch):
    monkeypatch.setattr(download, "free_bytes", lambda path: len(CONTENT) + 10)
    with pytest.raises(DownloadError, match="DISCERNING_CACHE"):
        fetch(remote(server), reserve=1000, log=quiet)
    assert Server.log == []


def test_a_missing_file_explains_command_size_license_and_place():
    with pytest.raises(MissingFileError) as error:
        registry()["weights-base"].require()
    text = str(error.value)
    assert "python -m discerning_llms.download weights-base" in text
    assert "1.50 GB" in text and "Apache-2.0" in text and "qwen3-from-scratch" in text


def test_registry_is_pinned_and_complete():
    files = registry()
    assert len(files) == 55
    for file in files.values():
        assert len(file.sha256) == 64 and file.size > 0 and file.license and file.about
        assert "/main/" not in file.url, f"{file.key} is not pinned to a revision"
    assert not any("7_5_plus_kl" in file.url for file in files.values()), "those files are damaged upstream"
    assert [f.key for f in expand(["base", "tokenizer-base"])] == ["tokenizer-base", "weights-base"]
    with pytest.raises(KeyError, match="unknown file"):
        expand(["weights-bse"])


def test_listing_downloads_nothing(capsys):
    assert download.main([]) == 0
    assert "weights-reasoning" in capsys.readouterr().out


def test_no_means_no(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    monkeypatch.setattr(download, "fetch", lambda *a, **k: pytest.fail("must not download"))
    assert download.main(["base"]) == 1
    assert "1.50 GB" in capsys.readouterr().out


def test_a_file_can_go_to_memory_and_never_touch_the_disk(server, monkeypatch):
    monkeypatch.setattr(download.time, "sleep", quiet)
    Server.break_after = 300_000
    file = remote(server)
    assert fetch_to_memory(file, log=quiet).getvalue() == CONTENT
    assert Server.log == [None, "bytes=300000-"] and not file.path.parent.exists()
    with pytest.raises(DownloadError, match="checksum"):
        fetch_to_memory(remote(server, sha256="0" * 64), log=quiet)
