"""The file that hands a request's encoded pictures and videos to the engine, and the memory of those it has read."""
from __future__ import annotations

import hashlib
import os
import stat
import struct
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

MEDIA_HEAD = struct.Struct("<4iQ")              # ahead of a picture or video in a request's file: magic, parts, rows, 0, identity
MEDIA_MAGIC = 0x31495653                        # "SVI1"
MEDIA_NEEDED = "media rows needed "             # the engine's refusal of a request that names media it does not hold: their places
MEDIA_READ_MAX = 4096                           # pictures and videos the engine has read, remembered by key


def trim_raw_keys(raw_keys: dict[str, str], max_entries: int = 512) -> None:
    """Keep the latest raw image keys (LRU order). Caller holds the vision lock."""
    while len(raw_keys) > max_entries:
        raw_keys.pop(next(iter(raw_keys)))


class DataUriHashCache:
    """Bounded LRU caching decoded bytes + SHA-256 prefix for exact `data:` URIs.

    `max_bytes` counts both the UTF-8 size of each retained URI key and the decoded
    raw image bytes (`len(source.encode("utf-8")) + len(raw)`). Small fixed per-entry
    object overhead and the 32-char hash prefix are bounded by `max_entries`.
    """

    def __init__(self, max_entries: int = 64, max_bytes: int = 64 << 20):
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._cache: OrderedDict[str, tuple[bytes, str, int]] = OrderedDict()
        self._bytes = 0

    def get(self, source: str) -> tuple[bytes, str] | None:
        hit = self._cache.get(source)
        if hit is not None:
            self._cache.move_to_end(source)
            return hit[0], hit[1]
        return None

    def put(self, source: str, raw: bytes, rkey: str) -> None:
        entry_bytes = len(source.encode("utf-8")) + len(raw)
        if entry_bytes > (16 << 20) or entry_bytes > self._max_bytes:
            return
        old = self._cache.pop(source, None)
        if old is not None:
            self._bytes -= old[2]
        self._cache[source] = (raw, rkey, entry_bytes)
        self._bytes += entry_bytes
        while len(self._cache) > self._max_entries or self._bytes > self._max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._bytes -= evicted[2]


def read_cached_raw(obj, source: str, allowed, load_fn) -> tuple[bytes, str | None]:
    """Read raw image bytes, reusing decoded bytes and SHA-256 prefix for exact `data:` URIs."""
    lock = getattr(obj, "lock", None)
    if not (isinstance(source, str) and source.startswith("data:") and lock is not None):
        raw = load_fn(source, allowed)
        has_cache = lock is not None and getattr(obj, "raw_keys", None) is not None and getattr(obj, "cache", None) is not None
        return raw, (hashlib.sha256(raw).hexdigest()[:32] if has_cache else None)
    with lock:
        uc = getattr(obj, "_uri_cache", None)
        if uc is None:
            uc = DataUriHashCache()
            obj._uri_cache = uc
        hit = uc.get(source)
    if hit is not None:
        return hit
    raw = load_fn(source, allowed)
    rkey = hashlib.sha256(raw).hexdigest()[:32]
    with lock:
        uc.put(source, raw, rkey)
    return raw, rkey


@contextmanager
def image_memo(obj):
    """Keep the request's image keys through the encoder queue, including a nested retry."""
    local = getattr(obj, "_hash_local", None)
    if local is None:
        yield
        return
    previous = getattr(local, "memo", None)
    local.memo = {}
    try:
        yield
    finally:
        local.memo = previous


def image_keys(obj, data: bytes) -> tuple[str, str | None]:
    """Hash of these bytes and, when read skipped conversion, the key of the normalized image."""
    memo = getattr(getattr(obj, "_hash_local", None), "memo", None)
    if memo is not None:
        hit = memo.get(id(data))
        if hit is not None and hit[0] is data:
            return hit[1]
    return hashlib.sha256(data).hexdigest()[:32], None


def note_image_keys(obj, data: bytes, raw: str, normalized: str | None) -> None:
    memo = getattr(getattr(obj, "_hash_local", None), "memo", None)
    if memo is not None:
        memo[id(data)] = (data, (raw, normalized))


def normalized_key(raw_keys, raw, remembered=None):
    """Touch the shared entry under the vision lock. The waiting request can outlive that entry."""
    key = raw_keys.pop(raw, None)
    if key is None:
        return remembered
    raw_keys[raw] = key
    return key


def _unlink_quietly(path: Path) -> None:
    """Drop a scratch file; on Windows the encoder can still hold it open, and a request must not fail for that."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class VideoRows(NamedTuple):
    """An encoded video: `groups` records of `rows` rows each, and each group's time in seconds."""
    groups: int
    rows: int
    times: list


def video_rows(line: str) -> VideoRows:
    """A video reply's `OK <groups> <nx> <ny> <ms> <time,...>` as VideoRows."""
    w = line.split()
    return VideoRows(int(w[1]), int(w[2]) * int(w[3]), [float(t) for t in w[5].split(",")])


class Media(NamedTuple):
    """A picture or video of a request: its key in the server's cache, its name for the engine (the digest of its rows as
    they were first encoded), its rows (an image's token count or a video's VideoRows) and their verified bytes, None
    when its name stands for them."""
    key: str
    name: str
    rows: object
    blob: bytes | None
    fit: tuple[int, int] | None = None   # debug canvas survives when only the name remains
    digest: str | None = None            # these bytes can differ from the first encode that gave the media its name


class ReadMedia:
    """The pictures and videos the engine has read, by key; the latest MEDIA_READ_MAX of them. Under a lock of its own: a
    request notes its media while another one's encode, waiting for the engine, holds the vision lock."""

    def __init__(self):
        self.lock, self.media = threading.Lock(), OrderedDict()

    def note(self, media: list[Media]) -> None:
        with self.lock:
            for m in media:
                self.media[m.key] = m
                self.media.move_to_end(m.key)
            while len(self.media) > MEDIA_READ_MAX:
                self.media.popitem(last=False)

    def get(self, key: str) -> Media | None:
        with self.lock:
            return self.media.get(key)

    def clear(self) -> None:
        with self.lock:
            self.media.clear()


class MediaFile(os.PathLike):
    """A request's embeddings file. Each picture or video has a head with its identity (from its name), then its rows; one
    the engine has read before is named by its head alone, since the conversation that read it needs no rows of it. An
    engine that has to read one again refuses the request before its first token, and `supply` puts those rows in the
    file."""

    def __init__(self, vision, jobs: list, media: list[Media]):
        self.vision, self.jobs, self.path = vision, jobs, None
        self._write(media)

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def _write(self, media: list[Media]) -> None:
        path = self.vision._ensure_workdir() / f"req-{uuid.uuid4().hex[:12]}.sve"
        spans, size = {}, 0
        try:
            with open(path, "wb") as f:
                for i, m in enumerate(media):
                    parts, rows = (m.rows.groups, m.rows.rows) if isinstance(m.rows, VideoRows) else (1, m.rows)
                    size += f.write(MEDIA_HEAD.pack(MEDIA_MAGIC, parts, rows if m.blob is None else 0, 0, int(m.name[:16], 16)))
                    if m.blob is not None:
                        spans[i] = (size, len(m.blob))
                        size += f.write(m.blob)
        except BaseException:
            _unlink_quietly(path)
            raise
        if self.path is not None:
            _unlink_quietly(self.path)
        self.path, self.media = path, [m._replace(blob=None) for m in media]
        self.spans, self.size, self.with_rows = spans, size, spans.keys()

    def _recover_rows(self) -> list[Media]:
        """Recover rows already in this request, even with the cache off. Trust only the bytes verified here."""
        media = self.media.copy()
        if not self.spans:
            return media

        def opener(path, flags):
            return os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))

        try:
            if not stat.S_ISREG(self.path.lstat().st_mode):
                return media
            with open(self.path, "rb", opener=opener) as f:
                info = os.fstat(f.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != self.size:
                    return media
                verified = {}    # repeated pictures can share one verified copy of the bytes in memory
                for i, (offset, size) in self.spans.items():
                    f.seek(offset)
                    blob = f.read(size)
                    if len(blob) == size and hashlib.sha256(blob).hexdigest() == media[i].digest:
                        media[i] = media[i]._replace(blob=verified.setdefault(media[i].digest, blob))
        except OSError:
            pass       # gather any rows we could not verify
        return media

    def read(self) -> None:
        """The engine has read this request's prompt: from now on its media can be named."""
        if (seen := getattr(self.vision, "seen", None)) is not None:
            seen.note(self.media)

    def supply(self, error: str) -> bool:
        """Put the rows `error` (the engine's refusal) asks for in the file; False when it asks for none this file lacks."""
        if not error.startswith(MEDIA_NEEDED):
            return False
        try:
            need = {int(i) for i in error[len(MEDIA_NEEDED):].split(",")} | self.with_rows
        except ValueError:
            return False
        if need == self.with_rows or any(i < 0 or i >= len(self.jobs) for i in need):
            return False
        print(f"[server] media={len(self.jobs)} read again: {len(need - self.with_rows)} (their conversation is gone)", flush=True)
        pins = []
        try:
            media = self._recover_rows()
            missing = [i for i, m in enumerate(media) if i in need and m.blob is None]
            jobs = [self.jobs[i] for i in missing]
            with image_memo(self.vision):
                # A raw image may outlive the shared lookup while the engine reads the prompt.
                for i, (kind, data, _) in zip(missing, jobs):
                    if kind == "image":
                        raw = hashlib.sha256(data).hexdigest()[:32]
                        key = media[i].key
                        note_image_keys(self.vision, data, raw, key if raw != key else None)
                fresh = self.vision._gather(jobs, pins, set(range(len(jobs))))
            for i, m in zip(missing, fresh, strict=True):
                media[i] = m
            self._write(media)
        finally:
            self.vision._unpin(pins)
        return True


class MediaManifest(os.PathLike):
    """Engine-owned media handles with a verified-byte fallback for cache eviction or restart."""

    def __init__(self, path: Path, blobs: list[bytes], invalidate):
        self.path, self.blobs = path, blobs
        self.invalidate = invalidate

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def legacy_path(self) -> Path:
        self.invalidate()
        with open(self.path, "wb") as f:
            for blob in self.blobs:
                f.write(blob)
        return self.path
