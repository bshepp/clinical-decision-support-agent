"""app/sources/archive.py: the hosted demo installs its sources from one verified archive.

Everything here is offline: the download goes through httpx.MockTransport.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import httpx
import pytest

from app.config import settings
from app.sources import archive
from app.sources.archive import ArchiveError

URL = "https://data.example/datasets/someone/sources/resolve/abc123/sources.tar.gz"
TOKEN = "hf_test_token_value_never_printed"
CACHE_NAME = "00153e78e61e3a77aa2672463c4f4022f6656acd092259730a406380dc691bdc.json"


def make_sources(root: Path) -> Path:
    (root / "ddinter" / "raw").mkdir(parents=True)
    (root / "rxnav").mkdir()
    (root / "ddinter" / "index.json").write_text(json.dumps({"rows": [1, 2, 3]}), encoding="utf-8")
    (root / "ddinter" / "raw" / "ddinter_downloads_code_A.csv").write_text("a,b\n", encoding="utf-8")
    (root / "rxnav" / "meta.json").write_text(json.dumps({"rxnorm_version": "x"}), encoding="utf-8")
    (root / "rxnav" / "names.json").write_text(json.dumps(["aspirin"]), encoding="utf-8")
    (root / "rxnav" / CACHE_NAME).write_text(json.dumps({"idGroup": {}}), encoding="utf-8")
    return root


def packed(tmp_path: Path) -> tuple[bytes, str]:
    out = tmp_path / "packed.tar.gz"
    digest = archive.pack(make_sources(tmp_path / "installed"), out)
    return out.read_bytes(), digest


def tar_of(members: dict[str, bytes], *, links: dict[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for name, body in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
            for name, target in (links or {}).items():
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = target
                tar.addfile(info)
    return buffer.getvalue()


def serving(body: bytes, *, status: int = 200, seen: list | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, content=body)
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def no_requests() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request to {request.url}")
    return httpx.Client(transport=httpx.MockTransport(handler))


def files_under(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# -- pack ---------------------------------------------------------------------------------

def test_pack_holds_the_index_and_the_rxnav_folder_and_not_the_raw_downloads(tmp_path):
    data, digest = packed(tmp_path)
    assert digest == hashlib.sha256(data).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = sorted(tar.getnames())
    assert names == ["ddinter/index.json", f"rxnav/{CACHE_NAME}", "rxnav/meta.json",
                     "rxnav/names.json"]


def test_packing_the_same_files_twice_gives_the_same_digest(tmp_path):
    source = make_sources(tmp_path / "installed")
    first = archive.pack(source, tmp_path / "one.tar.gz")
    second = archive.pack(source, tmp_path / "two.tar.gz")
    assert first == second


def test_pack_refuses_a_folder_with_no_interaction_table(tmp_path):
    (tmp_path / "empty" / "rxnav").mkdir(parents=True)
    with pytest.raises(ArchiveError, match="index.json"):
        archive.pack(tmp_path / "empty", tmp_path / "out.tar.gz")
    assert not (tmp_path / "out.tar.gz").exists()


# -- install ------------------------------------------------------------------------------

def test_a_packed_archive_installs_the_same_files(tmp_path):
    data, digest = packed(tmp_path)
    dest = tmp_path / "dest" / "sources"
    count = archive.install(URL, digest, TOKEN, dest, client=serving(data))
    assert count == 4
    assert files_under(dest) == ["ddinter/index.json", f"rxnav/{CACHE_NAME}", "rxnav/meta.json",
                                 "rxnav/names.json"]
    assert json.loads((dest / "ddinter" / "index.json").read_text(encoding="utf-8")) == {
        "rows": [1, 2, 3]}
    assert files_under(dest.parent) == [f"sources/{n}" for n in files_under(dest)]  # no leftovers


def test_a_wrong_digest_installs_nothing(tmp_path):
    data, _ = packed(tmp_path)
    dest = tmp_path / "dest"
    with pytest.raises(ArchiveError, match="sha256"):
        archive.install(URL, "0" * 64, TOKEN, dest, client=serving(data))
    assert not dest.exists() or files_under(dest) == []
    assert files_under(tmp_path) == sorted(
        f"installed/{n}" for n in files_under(tmp_path / "installed")) + ["packed.tar.gz"]


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_a_refused_download_installs_nothing_and_names_the_status(tmp_path, status):
    dest = tmp_path / "dest"
    with pytest.raises(ArchiveError, match=str(status)):
        archive.install(URL, "0" * 64, TOKEN, dest, client=serving(b"denied", status=status))
    assert not dest.exists()


def test_a_download_that_cannot_connect_is_an_archive_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ArchiveError, match="ConnectError"):
        archive.install(URL, "0" * 64, TOKEN, tmp_path / "dest", client=client)


def test_the_token_goes_to_the_first_host_and_not_to_a_redirect_on_another_host(tmp_path):
    data, digest = packed(tmp_path)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "data.example":
            return httpx.Response(302, headers={"location": "https://cdn.example/blob?sig=1"})
        return httpx.Response(200, content=data)
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    archive.install(URL, digest, TOKEN, tmp_path / "dest", client=client)
    assert [r.url.host for r in seen] == ["data.example", "cdn.example"]
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert "authorization" not in seen[1].headers


def test_no_token_means_no_authorization_header(tmp_path):
    data, digest = packed(tmp_path)
    seen: list[httpx.Request] = []
    archive.install(URL, digest, "", tmp_path / "dest", client=serving(data, seen=seen))
    assert "authorization" not in seen[0].headers


@pytest.mark.parametrize("url", ["http://data.example/sources.tar.gz", "ftp://data.example/x",
                                 "file:///etc/passwd", "data.example/sources.tar.gz"])
def test_only_https_addresses_are_fetched(tmp_path, url):
    with pytest.raises(ArchiveError, match="https"):
        archive.install(url, "0" * 64, TOKEN, tmp_path / "dest", client=no_requests())


def test_a_download_over_the_size_limit_is_refused(tmp_path, monkeypatch):
    data, digest = packed(tmp_path)
    monkeypatch.setattr(archive, "MAX_DOWNLOAD_BYTES", len(data) - 1)
    with pytest.raises(ArchiveError, match="larger"):
        archive.install(URL, digest, TOKEN, tmp_path / "dest", client=serving(data))
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize("name", ["../evil.json", "/abs/evil.json", "rxnav/sub/deep.json",
                                  "ddinter/raw/file.csv", "rxnav/notes.txt", "other/index.json",
                                  "rxnav/..json/../x.json"])
def test_an_archive_with_any_unexpected_member_installs_nothing(tmp_path, name):
    data = tar_of({"ddinter/index.json": b"{}", "rxnav/meta.json": b"{}", name: b"{}"})
    dest = tmp_path / "dest"
    with pytest.raises(ArchiveError, match="unexpected"):
        archive.install(URL, hashlib.sha256(data).hexdigest(), TOKEN, dest, client=serving(data))
    assert not dest.exists() or files_under(dest) == []
    assert files_under(tmp_path) == []


def test_an_archive_with_a_link_installs_nothing(tmp_path):
    data = tar_of({"ddinter/index.json": b"{}"}, links={"rxnav/meta.json": "/etc/passwd"})
    with pytest.raises(ArchiveError, match="unexpected"):
        archive.install(URL, hashlib.sha256(data).hexdigest(), TOKEN, tmp_path / "dest",
                        client=serving(data))
    assert files_under(tmp_path) == []


def test_an_archive_without_the_interaction_table_installs_nothing(tmp_path):
    data = tar_of({"rxnav/meta.json": b"{}"})
    with pytest.raises(ArchiveError, match="index.json"):
        archive.install(URL, hashlib.sha256(data).hexdigest(), TOKEN, tmp_path / "dest",
                        client=serving(data))
    assert files_under(tmp_path) == []


def test_a_file_that_is_not_an_archive_installs_nothing(tmp_path):
    data = b"<html>Sign in</html>"
    with pytest.raises(ArchiveError, match="not a readable"):
        archive.install(URL, hashlib.sha256(data).hexdigest(), TOKEN, tmp_path / "dest",
                        client=serving(data))
    assert files_under(tmp_path) == []


@pytest.mark.parametrize("existing", ["ddinter", "rxnav"])
def test_an_existing_sources_folder_is_never_overwritten(tmp_path, existing):
    data, digest = packed(tmp_path)
    dest = tmp_path / "dest"
    (dest / existing).mkdir(parents=True)
    (dest / existing / "mine.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArchiveError, match="already"):
        archive.install(URL, digest, TOKEN, dest, client=no_requests())
    assert files_under(dest) == [f"{existing}/mine.json"]


# -- what start-up runs -------------------------------------------------------------------

@pytest.fixture
def configured(tmp_path, monkeypatch):
    data, digest = packed(tmp_path)
    dest = tmp_path / "space-sources"
    monkeypatch.setattr(settings, "sources_dir", str(dest))
    monkeypatch.setattr(settings, "sources_archive_url", URL, raising=False)
    monkeypatch.setattr(settings, "sources_archive_sha256", digest, raising=False)
    monkeypatch.setattr(settings, "sources_archive_token", TOKEN, raising=False)
    return data, digest, dest


def test_with_no_archive_configured_nothing_is_fetched(configured, monkeypatch):
    _, _, dest = configured
    monkeypatch.setattr(settings, "sources_archive_url", "")
    message = archive.install_if_configured(client=no_requests())
    assert "no sources archive" in message
    assert not dest.exists()


def test_a_configured_archive_is_installed_where_the_app_reads_its_sources(configured):
    data, _, dest = configured
    message = archive.install_if_configured(client=serving(data))
    assert "installed 4" in message
    assert (dest / "ddinter" / "index.json").exists()


def test_sources_that_are_already_installed_are_left_alone(configured):
    data, _, dest = configured
    archive.install_if_configured(client=serving(data))
    message = archive.install_if_configured(client=no_requests())
    assert "already installed" in message


@pytest.mark.parametrize("digest", ["", "abc", "g" * 64, "0" * 63])
def test_an_archive_with_no_usable_digest_is_refused_before_any_request(configured, monkeypatch,
                                                                         digest):
    _, _, dest = configured
    monkeypatch.setattr(settings, "sources_archive_sha256", digest)
    with pytest.raises(ArchiveError, match="SOURCES_ARCHIVE_SHA256"):
        archive.install_if_configured(client=no_requests())
    assert not dest.exists()


def test_the_digest_may_be_given_in_capitals(configured, monkeypatch):
    data, digest, dest = configured
    monkeypatch.setattr(settings, "sources_archive_sha256", f"  {digest.upper()}  ")
    archive.install_if_configured(client=serving(data))
    assert (dest / "ddinter" / "index.json").exists()


def test_the_installed_archive_is_what_the_app_loads(configured):
    """The registry finds the interaction table the archive put in place (here a malformed
    one, so the source reads as not installed, which is the registry's own rule)."""
    from app.sources.registry import load_sources
    data, _, dest = configured
    archive.install_if_configured(client=serving(data))
    sources = load_sources(dest, offline=True)
    assert sources.interactions is None            # {"rows": [1, 2, 3]} is not a real table
    assert sources.directory is not None           # rxnav/meta.json is present


# -- the command line ---------------------------------------------------------------------

def test_install_exits_zero_when_there_is_nothing_to_do(configured, monkeypatch, capsys):
    monkeypatch.setattr(settings, "sources_archive_url", "")
    assert archive.main(["install"]) == 0
    assert "no sources archive" in capsys.readouterr().out


def test_install_exits_non_zero_and_says_why_when_the_archive_is_refused(configured, monkeypatch,
                                                                        capsys):
    monkeypatch.setattr(settings, "sources_archive_sha256", "")
    assert archive.main(["install"]) == 1
    captured = capsys.readouterr()
    assert "SOURCES_ARCHIVE_SHA256" in captured.err
    assert "not checked" in captured.err


def test_no_message_ever_holds_the_token(configured, monkeypatch, capsys):
    data, _, _ = configured
    monkeypatch.setattr(settings, "sources_archive_sha256", "0" * 64)
    monkeypatch.setattr(archive, "_default_client", lambda: serving(data))
    assert archive.main(["install"]) == 1
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


def test_pack_prints_the_digest_to_put_in_the_settings(tmp_path, capsys):
    source = make_sources(tmp_path / "installed")
    out = tmp_path / "sources.tar.gz"
    assert archive.main(["pack", str(out), "--sources-dir", str(source)]) == 0
    printed = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in printed
    assert "4 files" in printed
