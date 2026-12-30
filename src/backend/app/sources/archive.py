"""The installed sources as one archive: packed on the machine that ran the set-up, fetched
and verified by a hosted copy of the demo when it starts.

Why this exists: DDInter is licensed for non-commercial use and this project never
redistributes it, so the interaction table cannot sit in the repository or in a public
image. A hosted demo instead downloads one archive from a private place at start-up.

    pack     venv/Scripts/python.exe -m app.sources.archive pack sources.tar.gz
    install  python -m app.sources.archive install        (run by space/start.sh)

`install` does nothing unless SOURCES_ARCHIVE_URL is set. It installs only an archive whose
sha256 equals SOURCES_ARCHIVE_SHA256, only into a folder that holds no sources yet, and it
installs all of the archive or none of it. On any failure nothing is installed, so every
check reads "not checked" rather than resting on a half-installed source.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import urlsplit

import httpx

from app.config import settings

INDEX = "ddinter/index.json"
FOLDERS = ("rxnav", "ddinter")          # moved into place in this order; the index goes last
MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 120.0

# The interaction index, and plain .json files directly inside rxnav/. Nothing else.
_ALLOWED = re.compile(r"(?:ddinter/index\.json|rxnav/[A-Za-z0-9_-][A-Za-z0-9._-]*\.json)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ArchiveError(Exception):
    """The archive could not be packed, fetched, verified or installed."""


# -- pack ---------------------------------------------------------------------------------

def _members(sources_dir: Path) -> list[tuple[str, Path]]:
    root = Path(sources_dir)
    index = root / "ddinter" / "index.json"
    if not index.is_file():
        raise ArchiveError(f"{index} does not exist: there is no interaction table to pack "
                           "(run scripts/setup_sources.py first)")
    members = [(INDEX, index)]
    rxnav = root / "rxnav"
    if rxnav.is_dir():
        for path in rxnav.iterdir():
            name = f"rxnav/{path.name}"
            if path.is_file() and _ALLOWED.fullmatch(name):
                members.append((name, path))
    return sorted(members)


def pack(sources_dir: Path, out: Path) -> str:
    """Write the archive and return its sha256. The same files always give the same bytes."""
    members = _members(Path(sources_dir))
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name, path in members:
                body = path.read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(body)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(body))
    data = buffer.getvalue()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_bytes(data)
    os.replace(part, out)
    return hashlib.sha256(data).hexdigest()


# -- fetch --------------------------------------------------------------------------------

def _default_client() -> httpx.Client:
    return httpx.Client(timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True)


def fetch(url: str, token: str, *, client: Optional[httpx.Client] = None) -> bytes:
    """The archive's bytes. The token is sent to the address given and to no other host:
    httpx drops the Authorization header when a redirect leaves the first host."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        raise ArchiveError("the archive address must start with https://")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    owned = client is None
    client = _default_client() if owned else client
    try:
        with client.stream("GET", url, headers=headers) as response:
            if response.status_code != 200:
                raise ArchiveError(f"the archive download answered HTTP {response.status_code}")
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise ArchiveError(
                        f"the archive is larger than {MAX_DOWNLOAD_BYTES} bytes; refused")
                chunks.append(chunk)
            return b"".join(chunks)
    except httpx.HTTPError as exc:
        raise ArchiveError(f"the archive download failed: {type(exc).__name__}") from exc
    finally:
        if owned:
            client.close()


# -- unpack -------------------------------------------------------------------------------

def _read_members(data: bytes) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar:
                if not member.isfile() or not _ALLOWED.fullmatch(member.name):
                    raise ArchiveError(f"the archive holds an unexpected member: {member.name!r}")
                handle = tar.extractfile(member)
                if handle is None or member.name in files:
                    raise ArchiveError(f"the archive holds an unexpected member: {member.name!r}")
                files[member.name] = handle.read()
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ArchiveError(f"the download is not a readable .tar.gz archive: "
                           f"{type(exc).__name__}") from exc
    if INDEX not in files:
        raise ArchiveError(f"the archive has no {INDEX}; it is not a sources archive")
    return files


def _refuse_existing(dest: Path) -> None:
    for folder in FOLDERS:
        if (dest / folder).exists():
            raise ArchiveError(f"{dest / folder} already exists; an installed sources folder "
                               "is never overwritten")


def unpack(data: bytes, dest: Path) -> int:
    """Put the archive's files under dest, all of them or none. Returns how many."""
    dest = Path(dest)
    files = _read_members(data)
    _refuse_existing(dest)
    staging = dest.with_name(dest.name + ".incoming")
    moved: list[Path] = []
    try:
        shutil.rmtree(staging, ignore_errors=True)
        for name, body in files.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        dest.mkdir(parents=True, exist_ok=True)
        for folder in FOLDERS:
            if (staging / folder).is_dir():
                os.replace(staging / folder, dest / folder)
                moved.append(dest / folder)
    except OSError as exc:
        for path in moved:
            shutil.rmtree(path, ignore_errors=True)
        raise ArchiveError(f"could not write the sources under {dest}: "
                           f"{type(exc).__name__}") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return len(files)


# -- install ------------------------------------------------------------------------------

def install(url: str, sha256: str, token: str, dest: Path, *,
            client: Optional[httpx.Client] = None) -> int:
    """Fetch, verify and unpack. Returns how many files were installed."""
    dest = Path(dest)
    _refuse_existing(dest)
    data = fetch(url, token, client=client)
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ArchiveError(f"the download's sha256 is {found}, not the expected {sha256}; "
                           "nothing was installed")
    return unpack(data, dest)


def install_if_configured(*, client: Optional[httpx.Client] = None) -> str:
    """What start-up runs. Returns one line saying what happened; raises ArchiveError when a
    configured archive could not be installed."""
    dest = Path(settings.sources_dir)
    url = settings.sources_archive_url.strip()
    if not url:
        return "no sources archive is configured; nothing to fetch"
    if (dest / "ddinter" / "index.json").exists():
        return f"sources are already installed in {dest}; nothing fetched"
    digest = settings.sources_archive_sha256.strip().lower()
    if not _SHA256.fullmatch(digest):
        raise ArchiveError("SOURCES_ARCHIVE_SHA256 must be the archive's sha256 (64 hex "
                           "characters); an archive that cannot be verified is not installed")
    count = install(url, digest, settings.sources_archive_token.strip(), dest, client=client)
    return f"installed {count} source files into {dest}"


# -- command line -------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.sources.archive",
                                     description="Pack or install the sources archive.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install", help="fetch and install the configured archive, if any")
    packing = commands.add_parser("pack", help="pack the installed sources into one archive")
    packing.add_argument("out", help="where to write the archive, e.g. sources.tar.gz")
    packing.add_argument("--sources-dir", default=settings.sources_dir)
    args = parser.parse_args(argv)

    try:
        if args.command == "pack":
            digest = pack(Path(args.sources_dir), Path(args.out))
            count = len(_members(Path(args.sources_dir)))
            print(f"packed {count} files into {args.out} ({Path(args.out).stat().st_size} bytes)")
            print(f"sha256: {digest}")
            return 0
        print(install_if_configured(), flush=True)
        return 0
    except ArchiveError as exc:
        print(f"sources archive: {exc}", file=sys.stderr)
        if args.command == "install":
            print("No sources were installed, so the medication checks will read "
                  "'not checked'.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
