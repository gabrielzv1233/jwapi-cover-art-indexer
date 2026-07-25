from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import quote, urlencode, urlparse

import math

import numpy as np
import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
from urllib3.util.retry import Retry

BASE_URL = "https://juicewrldapi.com"
API_BASE = f"{BASE_URL}/juicewrld/files"
BROWSE_URL = f"{API_BASE}/browse/"
THUMBNAIL_URL = f"{API_BASE}/image-thumbnail/"
DOWNLOAD_URL = f"{API_BASE}/download/"
FILE_BROWSER_URL = f"{BASE_URL}/files"
ROOT_PATH = "Cover Arts"
DEFAULT_DB = "index.sqlite3"
DEFAULT_THUMBNAIL_SIZE = 32
IMAGE_EXTENSIONS = {
    ".avif",
    ".bmp",
    ".gif",
    ".heic",
    ".heif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

console = Console()
_thread_local = threading.local()


@dataclass(slots=True)
class CoverItem:
    name: str
    path: str
    size: int
    modified: str | None
    extension: str
    mime_type: str | None


@dataclass(slots=True)
class Fingerprint:
    thumbnail_width: int
    thumbnail_height: int
    source_sha256: str
    pixel_sha256: str
    average_hash: str
    phash: str
    dhash: str
    whash: str
    colorhash: str
    center_phash: str
    region_phashes: str
    gray32: bytes
    rgb16: bytes
    hsv_histogram: bytes


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_session() -> requests.Session:
    session = requests.Session()
    
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=4))
    session.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=4))
    
    session.headers.update({
    "User-Agent": (
        "JuiceWRLDBrowser/1.0 "
        "ReverseImageIndexer/1.0 "
        "(+https://juice.swaws.dev; contact: gabrielzv1233@gmail.com)"
        )
    })
    
    return session


def thread_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = create_session()
        _thread_local.session = session
    return session


def build_thumbnail_url(path: str, size: int) -> str:
    return f"{THUMBNAIL_URL}?{urlencode({'path': path, 'size': size})}"


def build_download_url(path: str) -> str:
    return f"{DOWNLOAD_URL}?{urlencode({'path': path})}"


def build_browser_url(path: str) -> str:
    folder = str(PurePosixPath(path).parent)
    return f"{FILE_BROWSER_URL}/{quote(folder, safe='')}"


def open_database(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS covers (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            title TEXT NOT NULL,
            artist TEXT,
            folder_path TEXT NOT NULL,
            extension TEXT,
            mime_type TEXT,
            file_size INTEGER NOT NULL,
            modified TEXT,
            thumbnail_size INTEGER NOT NULL,
            thumbnail_width INTEGER NOT NULL,
            thumbnail_height INTEGER NOT NULL,
            thumbnail_url TEXT NOT NULL,
            download_url TEXT NOT NULL,
            browser_url TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            pixel_sha256 TEXT NOT NULL,
            average_hash TEXT NOT NULL,
            phash TEXT NOT NULL,
            dhash TEXT NOT NULL,
            whash TEXT NOT NULL,
            colorhash TEXT NOT NULL,
            center_phash TEXT NOT NULL,
            region_phashes TEXT NOT NULL,
            gray32 BLOB NOT NULL,
            rgb16 BLOB NOT NULL,
            hsv_histogram BLOB NOT NULL,
            indexed_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_covers_artist ON covers(artist);
        CREATE INDEX IF NOT EXISTS idx_covers_title ON covers(title);
        CREATE INDEX IF NOT EXISTS idx_covers_modified ON covers(modified);
        CREATE INDEX IF NOT EXISTS idx_covers_pixel_sha256 ON covers(pixel_sha256);
        CREATE INDEX IF NOT EXISTS idx_covers_phash ON covers(phash);

        CREATE TABLE IF NOT EXISTS index_runs (
            id INTEGER PRIMARY KEY,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            root_path TEXT NOT NULL,
            thumbnail_size INTEGER NOT NULL,
            files_seen INTEGER NOT NULL DEFAULT 0,
            files_indexed INTEGER NOT NULL DEFAULT 0,
            files_unchanged INTEGER NOT NULL DEFAULT 0,
            files_failed INTEGER NOT NULL DEFAULT 0,
            error TEXT
        );
        """
    )
    return connection


def browse_directory(session: requests.Session, path: str, page_size: int = 500) -> Iterable[dict[str, Any]]:
    page = 1
    while True:
        response = session.get(
            BROWSE_URL,
            params={"path": path, "page": page, "page_size": page_size},
            timeout=(10, 60),
        )
        response.raise_for_status()
        payload = response.json()
        items = payload.get("items")
        if not isinstance(items, list):
            raise RuntimeError(f"Unexpected browse response for {path!r}: missing items list")

        yield from items

        if not payload.get("has_more"):
            break
        page += 1


def crawl_cover_metadata(root_path: str) -> list[CoverItem]:
    session = create_session()
    directories = [root_path]
    files: list[CoverItem] = []
    visited: set[str] = set()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]Scanning folders[/bold] {task.description}"),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(root_path, total=None)

        while directories:
            current = directories.pop()
            if current in visited:
                continue
            visited.add(current)
            progress.update(task, description=current, completed=len(visited))

            for item in browse_directory(session, current):
                item_type = str(item.get("type", ""))
                item_path = str(item.get("path", ""))
                if not item_path:
                    continue

                if item_type == "directory":
                    directories.append(item_path)
                    continue

                extension = str(item.get("extension") or PurePosixPath(item_path).suffix).lower()
                mime_type = item.get("mime_type")
                is_image = extension in IMAGE_EXTENSIONS or (
                    isinstance(mime_type, str) and mime_type.startswith("image/")
                )
                if not is_image:
                    continue

                files.append(
                    CoverItem(
                        name=str(item.get("name") or PurePosixPath(item_path).name),
                        path=item_path,
                        size=int(item.get("size") or 0),
                        modified=item.get("modified"),
                        extension=extension,
                        mime_type=mime_type,
                    )
                )

    files.sort(key=lambda item: item.path.casefold())
    return files


def bits_to_hex(bits: np.ndarray) -> str:
    flattened = np.asarray(bits, dtype=np.uint8).reshape(-1)
    value = 0
    for bit in flattened:
        value = (value << 1) | int(bool(bit))
    return f"{value:0{(flattened.size + 3) // 4}x}"


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def average_hash(image: Image.Image) -> str:
    pixels = np.asarray(normalized_rgb(image, (8, 8)).convert("L"), dtype=np.float32)
    return bits_to_hex(pixels > pixels.mean())


def difference_hash(image: Image.Image) -> str:
    pixels = np.asarray(normalized_rgb(image, (9, 8)).convert("L"), dtype=np.int16)
    return bits_to_hex(pixels[:, 1:] > pixels[:, :-1])


def dct_matrix(size: int) -> np.ndarray:
    positions = np.arange(size, dtype=np.float32)
    frequencies = positions[:, None]
    matrix = np.cos((math.pi / size) * (positions + 0.5) * frequencies)
    matrix[0] *= math.sqrt(1.0 / size)
    matrix[1:] *= math.sqrt(2.0 / size)
    return matrix.astype(np.float32)


_DCT_32 = None


def perceptual_hash(image: Image.Image) -> str:
    global _DCT_32
    if _DCT_32 is None:
        _DCT_32 = dct_matrix(32)
    pixels = np.asarray(normalized_rgb(image, (32, 32)).convert("L"), dtype=np.float32)
    coefficients = _DCT_32 @ pixels @ _DCT_32.T
    low_frequency = coefficients[:8, :8]
    median = float(np.median(low_frequency.reshape(-1)[1:]))
    return bits_to_hex(low_frequency > median)


def haar_wavelet_hash(image: Image.Image) -> str:
    values = np.asarray(normalized_rgb(image, (32, 32)).convert("L"), dtype=np.float32)
    current = values.copy()
    active = 32
    while active > 8:
        block = current[:active, :active]
        row_avg = (block[:, 0::2] + block[:, 1::2]) / 2.0
        row_diff = (block[:, 0::2] - block[:, 1::2]) / 2.0
        transformed_rows = np.concatenate((row_avg, row_diff), axis=1)
        col_avg = (transformed_rows[0::2, :] + transformed_rows[1::2, :]) / 2.0
        col_diff = (transformed_rows[0::2, :] - transformed_rows[1::2, :]) / 2.0
        current[:active, :active] = np.concatenate((col_avg, col_diff), axis=0)
        active //= 2
    low_frequency = current[:8, :8]
    median = float(np.median(low_frequency.reshape(-1)[1:]))
    return bits_to_hex(low_frequency > median)


def compact_color_hash(image: Image.Image) -> str:
    hsv = np.asarray(normalized_rgb(image, (32, 32)).convert("HSV"), dtype=np.uint8)
    h = np.minimum(hsv[..., 0] // 64, 3)
    s = np.minimum(hsv[..., 1] // 64, 3)
    v = np.minimum(hsv[..., 2] // 64, 3)
    indices = h.astype(np.int16) * 16 + s.astype(np.int16) * 4 + v.astype(np.int16)
    histogram = np.bincount(indices.ravel(), minlength=64).astype(np.float32)
    return bits_to_hex(histogram > histogram.mean())


def normalized_rgb(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(
        ImageOps.exif_transpose(image).convert("RGB"),
        size,
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )


def center_crop(image: Image.Image, fraction: float) -> Image.Image:
    width, height = image.size
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))


def region_images(image: Image.Image) -> dict[str, Image.Image]:
    width, height = image.size
    regions: dict[str, Image.Image] = {
        "full": image,
        "center_90": center_crop(image, 0.90),
        "center_75": center_crop(image, 0.75),
    }

    tile_width = max(1, round(width * 0.60))
    tile_height = max(1, round(height * 0.60))
    positions = {
        "top_left": (0, 0),
        "top_center": ((width - tile_width) // 2, 0),
        "top_right": (width - tile_width, 0),
        "middle_left": (0, (height - tile_height) // 2),
        "middle_center": ((width - tile_width) // 2, (height - tile_height) // 2),
        "middle_right": (width - tile_width, (height - tile_height) // 2),
        "bottom_left": (0, height - tile_height),
        "bottom_center": ((width - tile_width) // 2, height - tile_height),
        "bottom_right": (width - tile_width, height - tile_height),
    }

    for name, (left, top) in positions.items():
        regions[name] = image.crop((left, top, left + tile_width, top + tile_height))

    return regions


def hsv_histogram(image: Image.Image) -> bytes:
    hsv = np.asarray(normalized_rgb(image, (32, 32)).convert("HSV"), dtype=np.uint8)
    h = np.minimum(hsv[..., 0] // 32, 7)
    s = np.minimum(hsv[..., 1] // 64, 3)
    v = np.minimum(hsv[..., 2] // 64, 3)
    indices = h.astype(np.int16) * 16 + s.astype(np.int16) * 4 + v.astype(np.int16)
    histogram = np.bincount(indices.ravel(), minlength=128).astype(np.float32)
    total = float(histogram.sum())
    if total:
        histogram /= total
    return histogram.tobytes()


def fingerprint_image(image_bytes: bytes) -> Fingerprint:
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The thumbnail response was not a readable image") from error

    width, height = image.size
    rgb32_image = normalized_rgb(image, (32, 32))
    gray32_image = rgb32_image.convert("L")
    rgb16_image = normalized_rgb(image, (16, 16))

    rgb32 = np.asarray(rgb32_image, dtype=np.uint8)
    gray32 = np.asarray(gray32_image, dtype=np.uint8)
    rgb16 = np.asarray(rgb16_image, dtype=np.uint8)

    regions = {name: perceptual_hash(region) for name, region in region_images(image).items()}

    return Fingerprint(
        thumbnail_width=width,
        thumbnail_height=height,
        source_sha256=hashlib.sha256(image_bytes).hexdigest(),
        pixel_sha256=hashlib.sha256(rgb32.tobytes()).hexdigest(),
        average_hash=average_hash(image),
        phash=perceptual_hash(image),
        dhash=difference_hash(image),
        whash=haar_wavelet_hash(image),
        colorhash=compact_color_hash(image),
        center_phash=perceptual_hash(center_crop(image, 0.75)),
        region_phashes=json.dumps(regions, separators=(",", ":"), sort_keys=True),
        gray32=gray32.tobytes(),
        rgb16=rgb16.tobytes(),
        hsv_histogram=hsv_histogram(image),
    )


def fetch_and_fingerprint(item: CoverItem, thumbnail_size: int) -> tuple[CoverItem, Fingerprint]:
    session = thread_session()
    response = session.get(
        THUMBNAIL_URL,
        params={"path": item.path, "size": thumbnail_size},
        timeout=(10, 60),
    )
    response.raise_for_status()
    return item, fingerprint_image(response.content)


def title_and_artist(path: str) -> tuple[str, str | None, str]:
    pure_path = PurePosixPath(path)
    parts = pure_path.parts
    title = pure_path.stem
    artist = parts[1] if len(parts) >= 3 and parts[0] == ROOT_PATH else None
    return title, artist, str(pure_path.parent)


def upsert_cover(
    connection: sqlite3.Connection,
    item: CoverItem,
    fingerprint: Fingerprint,
    thumbnail_size: int,
) -> None:
    title, artist, folder_path = title_and_artist(item.path)
    values = {
        "path": item.path,
        "name": item.name,
        "title": title,
        "artist": artist,
        "folder_path": folder_path,
        "extension": item.extension,
        "mime_type": item.mime_type,
        "file_size": item.size,
        "modified": item.modified,
        "thumbnail_size": thumbnail_size,
        "thumbnail_width": fingerprint.thumbnail_width,
        "thumbnail_height": fingerprint.thumbnail_height,
        "thumbnail_url": build_thumbnail_url(item.path, thumbnail_size),
        "download_url": build_download_url(item.path),
        "browser_url": build_browser_url(item.path),
        "source_sha256": fingerprint.source_sha256,
        "pixel_sha256": fingerprint.pixel_sha256,
        "average_hash": fingerprint.average_hash,
        "phash": fingerprint.phash,
        "dhash": fingerprint.dhash,
        "whash": fingerprint.whash,
        "colorhash": fingerprint.colorhash,
        "center_phash": fingerprint.center_phash,
        "region_phashes": fingerprint.region_phashes,
        "gray32": fingerprint.gray32,
        "rgb16": fingerprint.rgb16,
        "hsv_histogram": fingerprint.hsv_histogram,
        "indexed_at": utc_now(),
    }
    columns = ", ".join(values)
    placeholders = ", ".join(f":{column}" for column in values)
    updates = ", ".join(f"{column}=excluded.{column}" for column in values if column != "path")
    connection.execute(
        f"""
        INSERT INTO covers ({columns})
        VALUES ({placeholders})
        ON CONFLICT(path) DO UPDATE SET {updates}
        """,
        values,
    )


def crawl_command(args: argparse.Namespace) -> int:
    database_path = Path(args.database).expanduser().resolve()
    connection = open_database(database_path)
    started_at = utc_now()
    cursor = connection.execute(
        "INSERT INTO index_runs (started_at, root_path, thumbnail_size) VALUES (?, ?, ?)",
        (started_at, args.root, args.thumbnail_size),
    )
    run_id = int(cursor.lastrowid)
    connection.commit()

    indexed = 0
    unchanged = 0
    failed: list[tuple[str, str]] = []

    try:
        items = crawl_cover_metadata(args.root)
        console.print(f"[bold]Found {len(items):,} image files.[/bold]")

        existing_rows = connection.execute(
            "SELECT path, file_size, modified, thumbnail_size FROM covers"
        ).fetchall()
        existing = {
            row["path"]: (row["file_size"], row["modified"], row["thumbnail_size"])
            for row in existing_rows
        }

        pending: list[CoverItem] = []
        for item in items:
            old = existing.get(item.path)
            if not args.force and old == (item.size, item.modified, args.thumbnail_size):
                unchanged += 1
            else:
                pending.append(item)

        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Indexing thumbnails", total=len(pending))

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                futures = {
                    executor.submit(fetch_and_fingerprint, item, args.thumbnail_size): item
                    for item in pending
                }

                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        completed_item, fingerprint = future.result()
                        upsert_cover(connection, completed_item, fingerprint, args.thumbnail_size)
                        indexed += 1
                        if indexed % 100 == 0:
                            connection.commit()
                    except Exception as error:
                        failed.append((item.path, str(error)))
                    finally:
                        progress.advance(task)

        connection.commit()

        if args.prune:
            seen_paths = {item.path for item in items}
            stored_paths = {row["path"] for row in connection.execute("SELECT path FROM covers")}
            removed = stored_paths - seen_paths
            if removed:
                connection.executemany("DELETE FROM covers WHERE path = ?", ((path,) for path in removed))
                connection.commit()
                console.print(f"[yellow]Pruned {len(removed):,} missing database entries.[/yellow]")

        connection.execute(
            """
            UPDATE index_runs
            SET finished_at = ?, files_seen = ?, files_indexed = ?, files_unchanged = ?, files_failed = ?
            WHERE id = ?
            """,
            (utc_now(), len(items), indexed, unchanged, len(failed), run_id),
        )
        connection.commit()
    except Exception as error:
        connection.execute(
            "UPDATE index_runs SET finished_at = ?, error = ? WHERE id = ?",
            (utc_now(), str(error), run_id),
        )
        connection.commit()
        raise
    finally:
        connection.close()

    table = Table(title="Cover index complete")
    table.add_column("Result")
    table.add_column("Count", justify="right")
    table.add_row("Indexed", f"{indexed:,}")
    table.add_row("Unchanged", f"{unchanged:,}")
    table.add_row("Failed", f"{len(failed):,}")
    table.add_row("Database", str(database_path))
    console.print(table)

    if failed:
        console.print("\n[bold red]Failed images:[/bold red]")
        for path, error in failed:
            console.print(f"[red]{path}[/red]: {error}")
        return 1

    return 0


def hash_similarity(left: str, right: str) -> float:
    return max(0.0, 1.0 - hamming_distance(left, right) / 64.0)


def colorhash_similarity(left: str, right: str) -> float:
    return hash_similarity(left, right)


def normalized_mae_similarity(left: bytes, right: bytes) -> float:
    left_array = np.frombuffer(left, dtype=np.uint8).astype(np.float32)
    right_array = np.frombuffer(right, dtype=np.uint8).astype(np.float32)
    if left_array.size != right_array.size or not left_array.size:
        return 0.0
    return max(0.0, 1.0 - float(np.mean(np.abs(left_array - right_array))) / 255.0)


def histogram_similarity(left: bytes, right: bytes) -> float:
    left_hist = np.frombuffer(left, dtype=np.float32)
    right_hist = np.frombuffer(right, dtype=np.float32)
    if left_hist.size != right_hist.size or not left_hist.size:
        return 0.0
    coefficient = float(np.sum(np.sqrt(np.maximum(left_hist, 0) * np.maximum(right_hist, 0))))
    return min(1.0, max(0.0, coefficient))


def best_region_similarity(left_json: str, right_json: str) -> float:
    left_regions = json.loads(left_json)
    right_regions = json.loads(right_json)
    best = 0.0
    for left_hash in left_regions.values():
        for right_hash in right_regions.values():
            best = max(best, hash_similarity(left_hash, right_hash))
    return best


def score_match(query: Fingerprint, row: sqlite3.Row) -> dict[str, Any]:
    if query.pixel_sha256 == row["pixel_sha256"]:
        full_score = 1.0
        crop_score = 1.0
        score = 1.0
        exact_pixels = True
    else:
        similarities = {
            "phash": hash_similarity(query.phash, row["phash"]),
            "dhash": hash_similarity(query.dhash, row["dhash"]),
            "whash": hash_similarity(query.whash, row["whash"]),
            "average_hash": hash_similarity(query.average_hash, row["average_hash"]),
            "colorhash": colorhash_similarity(query.colorhash, row["colorhash"]),
            "gray32": normalized_mae_similarity(query.gray32, row["gray32"]),
            "rgb16": normalized_mae_similarity(query.rgb16, row["rgb16"]),
            "histogram": histogram_similarity(query.hsv_histogram, row["hsv_histogram"]),
            "region": best_region_similarity(query.region_phashes, row["region_phashes"]),
        }
        full_score = (
            similarities["phash"] * 0.28
            + similarities["dhash"] * 0.18
            + similarities["whash"] * 0.12
            + similarities["average_hash"] * 0.07
            + similarities["colorhash"] * 0.08
            + similarities["gray32"] * 0.12
            + similarities["rgb16"] * 0.08
            + similarities["histogram"] * 0.07
        )
        crop_score = similarities["region"] * 0.82 + similarities["histogram"] * 0.18
        score = max(full_score, crop_score * 0.94)
        exact_pixels = False

    return {
        "score": score,
        "full_score": full_score,
        "crop_score": crop_score,
        "exact_pixels": exact_pixels,
        "path": row["path"],
        "name": row["name"],
        "title": row["title"],
        "artist": row["artist"],
        "thumbnail_url": row["thumbnail_url"],
        "download_url": row["download_url"],
        "browser_url": row["browser_url"],
        "file_size": row["file_size"],
        "modified": row["modified"],
        "phash_distance": hamming_distance(query.phash, row["phash"]),
        "dhash_distance": hamming_distance(query.dhash, row["dhash"]),
    }


def read_image_source(source: str) -> bytes:
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        response = create_session().get(source, timeout=(10, 60))
        response.raise_for_status()
        return response.content
    return Path(source).expanduser().read_bytes()


def search_database(database_path: Path, image_bytes: bytes, limit: int) -> list[dict[str, Any]]:
    query = fingerprint_image(image_bytes)
    connection = open_database(database_path)
    try:
        rows = connection.execute("SELECT * FROM covers").fetchall()
    finally:
        connection.close()

    matches = [score_match(query, row) for row in rows]
    matches.sort(key=lambda match: match["score"], reverse=True)
    return matches[:limit]


def search_command(args: argparse.Namespace) -> int:
    database_path = Path(args.database).expanduser().resolve()
    image_bytes = read_image_source(args.image)
    matches = search_database(database_path, image_bytes, args.limit)

    if args.json:
        print(json.dumps({"matches": matches}, indent=2))
        return 0

    table = Table(title="Closest cover matches")
    table.add_column("#", justify="right")
    table.add_column("Similarity", justify="right")
    table.add_column("Artist")
    table.add_column("Title")
    table.add_column("pHash Δ", justify="right")
    table.add_column("Path")

    for index, match in enumerate(matches, start=1):
        table.add_row(
            str(index),
            f"{match['score'] * 100:.2f}%",
            match["artist"] or "",
            match["title"],
            str(match["phash_distance"]),
            match["path"],
        )

    console.print(table)
    for index, match in enumerate(matches, start=1):
        console.print(f"\n[bold]{index}. {match['path']}[/bold]")
        console.print(f"Thumbnail: {match['thumbnail_url']}")
        console.print(f"Download:  {match['download_url']}")
        console.print(f"Browser:   {match['browser_url']}")

    return 0


def stats_command(args: argparse.Namespace) -> int:
    database_path = Path(args.database).expanduser().resolve()
    connection = open_database(database_path)
    try:
        total = connection.execute("SELECT COUNT(*) FROM covers").fetchone()[0]
        artists = connection.execute("SELECT COUNT(DISTINCT artist) FROM covers").fetchone()[0]
        last_run = connection.execute(
            "SELECT * FROM index_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        connection.close()

    table = Table(title="Cover index statistics")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Database", str(database_path))
    table.add_row("Covers", f"{total:,}")
    table.add_row("Artists/folders", f"{artists:,}")
    if last_run:
        table.add_row("Last run started", last_run["started_at"])
        table.add_row("Last run finished", last_run["finished_at"] or "incomplete")
        table.add_row("Last run failures", f"{last_run['files_failed']:,}")
    console.print(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recursively index Juice WRLD API cover art and search it with lightweight image fingerprints."
    )
    parser.add_argument("--database", default=DEFAULT_DB, help=f"SQLite database path (default: {DEFAULT_DB})")
    subparsers = parser.add_subparsers(dest="command", required=True)

    crawl_parser = subparsers.add_parser("crawl", help="Crawl Cover Arts and update the SQLite index")
    crawl_parser.add_argument("--root", default=ROOT_PATH, help=f"API folder to crawl (default: {ROOT_PATH})")
    crawl_parser.add_argument(
        "--thumbnail-size",
        type=int,
        default=DEFAULT_THUMBNAIL_SIZE,
        help=f"Thumbnail size requested from the API (default: {DEFAULT_THUMBNAIL_SIZE})",
    )
    crawl_parser.add_argument("--workers", type=int, default=8, help="Concurrent thumbnail downloads (default: 8)")
    crawl_parser.add_argument("--force", action="store_true", help="Reprocess unchanged files")
    crawl_parser.add_argument("--prune", action="store_true", help="Remove database rows no longer present in the API")
    crawl_parser.set_defaults(handler=crawl_command)

    search_parser = subparsers.add_parser("search", help="Search the index with a local image or image URL")
    search_parser.add_argument("image", help="Local image path or HTTP(S) image URL")
    search_parser.add_argument("--limit", type=int, default=10, help="Number of matches to return (default: 10)")
    search_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    search_parser.set_defaults(handler=search_command)

    stats_parser = subparsers.add_parser("stats", help="Show database statistics")
    stats_parser.set_defaults(handler=stats_command)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "thumbnail_size", DEFAULT_THUMBNAIL_SIZE) < 8:
        parser.error("--thumbnail-size must be at least 8")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be at least 1")
    if getattr(args, "limit", 1) < 1:
        parser.error("--limit must be at least 1")

    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")
        return 130
    except Exception as error:
        console.print_exception(show_locals=False)
        console.print(f"[bold red]Error:[/bold red] {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
