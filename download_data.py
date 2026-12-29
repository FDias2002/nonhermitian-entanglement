"""Download and extract the companion numerical dataset from Zenodo.

Usage:
    python download_data.py                  # download from Zenodo
    python download_data.py --archive FILE   # extract a local archive instead
"""
import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# Zenodo record and archive checksum for release v1.0.0.
ZENODO_RECORD_ID = "25764427"
ZENODO_DOI = "10.5281/zenodo.25764427"
ARCHIVE_NAME = "nonhermitian-entanglement-data-v1.0.0.zip"
ARCHIVE_SHA256 = "e8bee78becf7990d5c4b50cff8b4f7b36a26d5b5ceab93783529c86ebf6918c8"


def default_url():
    if "PENDING" in ZENODO_RECORD_ID:
        return None
    return f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{ARCHIVE_NAME}?download=1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zf, dest):
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not (target == dest or dest in target.parents):
            raise ValueError(f"Unsafe path in archive: {member.filename}")
    zf.extractall(dest)


def install_archive(archive_path, force=False, expected_sha256=""):
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if expected_sha256:
        actual = sha256_file(archive_path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")
        print(f"Verified SHA-256: {actual}")

    if DATA_DIR.exists() and not force:
        raise FileExistsError(f"{DATA_DIR} already exists; pass --force to replace it.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(archive_path, "r") as zf:
            safe_extract(zf, tmp_path)
        extracted_data = tmp_path / "data"
        if not extracted_data.is_dir():
            raise ValueError("Archive does not contain a top-level data/ directory.")
        if DATA_DIR.exists():
            shutil.rmtree(DATA_DIR)
        shutil.move(str(extracted_data), str(DATA_DIR))
    print(f"Extracted dataset into {DATA_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=default_url(), help="URL of the Zenodo data archive")
    parser.add_argument("--archive", type=Path, help="Local zip archive to extract instead of downloading")
    parser.add_argument("--force", action="store_true", help="Replace an existing data/ directory")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 checksum verification")
    args = parser.parse_args()

    expected = "" if args.no_verify else ARCHIVE_SHA256

    if args.archive is not None:
        install_archive(args.archive, force=args.force, expected_sha256=expected)
        return

    if not args.url:
        sys.exit(
            "Zenodo download URL is not yet configured. "
            "Pass --archive <path-to-data.zip> or --url <zenodo-file-url>."
        )

    print(f"Downloading {args.url} ...")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / ARCHIVE_NAME
        urllib.request.urlretrieve(args.url, dest)
        install_archive(dest, force=args.force, expected_sha256=expected)


if __name__ == "__main__":
    main()
