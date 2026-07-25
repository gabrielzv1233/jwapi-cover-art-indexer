# Juice WRLD cover-art indexer
> this is a concept made with heavy use of AI to be rebuilt into a real app later

This script recursively crawls `Cover Arts` through the Juice WRLD API and builds a lightweight SQLite image-search index.

The crawl deliberately runs in two phases:

1. Recursively discover every unique image path and save all file metadata and URLs to `cover_files`.
2. Request thumbnails and generate fingerprints only for paths that are not already present in the processed `covers` table.

This means a later crawl still checks the folder tree for newly added images, but it does not request or process a thumbnail again when that exact API path has already been completed. Use `--force` only when you intentionally want to rebuild fingerprints for existing paths.

Stored data includes:

- Original API path
- Artist/folder and title
- Thumbnail URL
- Full download URL
- File-browser URL
- File metadata
- SHA-256 of the thumbnail response
- SHA-256 of normalized pixels
- aHash, pHash, dHash, wHash, and colorhash
- Center-crop and regional pHashes
- Normalized 32x32 grayscale pixels
- Normalized 16x16 RGB pixels
- A compact HSV color histogram

## Install

```bash
py -m pip install -r requirements.txt
```

## Crawl and build the database

```bash
py cover_art_indexer.py crawl
```

The default database is `cover_art_index.sqlite3`.

The terminal shows Rich progress for folder scanning, metadata indexing, thumbnail processing, elapsed time, and estimated time remaining.

Useful options:

```bash
py cover_art_indexer.py crawl --workers 12
py cover_art_indexer.py crawl --force
py cover_art_indexer.py crawl --prune
py cover_art_indexer.py --database covers.db crawl
```

Behavior on later runs:

- Same path already in `covers`: skipped without requesting its thumbnail
- New path: metadata is stored, then its thumbnail is downloaded and processed
- Previously failed path: retried because it has no completed fingerprint row
- `--force`: processes every discovered path again
- `--prune`: removes database paths that no longer exist upstream

## Test a local image against the index

```bash
py cover_art_indexer.py search "C:\path\to\cover.jpg"
```

Search displays progress and elapsed time while hashing the upload and comparing it with every processed cover.

Return JSON for use by an API:

```bash
py cover_art_indexer.py search "C:\path\to\cover.jpg" --limit 20 --json
```

The JSON response also contains `elapsed_seconds`. Progress is written to stderr, so stdout remains valid JSON.

Search an image URL:

```bash
py cover_art_indexer.py search "https://example.com/image.jpg"
```

## Database statistics

```bash
py cover_art_indexer.py stats
```

Statistics separately show discovered paths, completed fingerprints, and paths that are waiting or previously failed.

## Accuracy note

The default API thumbnail size is 32 pixels because that was the requested index format. It is very lightweight, but closely related fan covers may collapse into nearly identical fingerprints at that size. You can build a more discriminating index with:

```bash
py cover_art_indexer.py crawl --thumbnail-size 128 --force
```

Changing `--thumbnail-size` without `--force` will not reprocess paths that already have fingerprints, which prevents accidental duplicate API usage.
