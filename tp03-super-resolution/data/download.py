"""Prepare 200 DIV2K train images, 50 validation images, and Set5/Set14 HR."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from struct import Struct
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile
from zlib import MAX_WBITS, crc32, decompressobj

from PIL import Image


DIV2K_BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
DIV2K_SPLITS = {
    "train": ("DIV2K_train_HR", range(1, 201)),
    "validation": ("DIV2K_valid_HR", range(801, 851)),
}
TEST_SPLITS = {
    "Set5": (
        "d8b579a20afde95b4d8ed6bf6383447d33027295",
        "260fc447296333f6c2716bcd65513968c33b666f21a905537ee3330c51a1945b",
        ("baby", "bird", "butterfly", "head", "woman"),
    ),
    "Set14": (
        "5afcf80d267dba61cdfa9a32b1a6fe4cca57b6d7",
        "f9624340e0467734ae5c3f1fc346d2b8a8e2e1319f452f113e5f33b02f225ed3",
        ("baboon", "barbara", "bridge", "coastguard", "comic", "face", "flowers", "foreman",
         "lenna", "man", "monarch", "pepper", "ppt3", "zebra"),
    ),
}
BLOCK_BYTES = 16 * 1024 * 1024
LOCAL_HEADER = Struct("<4s5H3I2H")
MAX_LOCAL_METADATA = LOCAL_HEADER.size + 2 * 65535


def request_bytes(url, byte_range=None):
    headers = {"User-Agent": "gen-vis-tps/1.0 (academic image restoration benchmark)"}
    if byte_range is not None:
        headers["Range"] = byte_range
    request = Request(url, headers=headers)
    for attempt in range(4):
        try:
            with urlopen(request, timeout=70) as response:
                if byte_range is not None and response.status != 206:
                    raise ValueError(f"Archive host ignored Range for {url}: HTTP {response.status}")
                return response.read(), response.headers.get("Content-Range")
        except (OSError, IncompleteRead) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code in {401, 403, 404, 416}):
                raise
            waiting = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) else ""
            time.sleep(int(waiting) if waiting.isdecimal() else 2 ** attempt)


class RemoteZip:
    """Small seekable ZIP view that keeps a single HTTP range in memory."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.block, self.offset, self.size = self.fetch("bytes=-65536")
        self.transferred = len(self.block)

    def fetch(self, byte_range):
        payload, reported = request_bytes(self.url, byte_range)
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reported or "")
        if match is None:
            raise ValueError(f"Invalid Content-Range for {self.url}: {reported!r}")
        first, last, size = (int(value) for value in match.groups())
        if len(payload) != last - first + 1:
            raise ValueError(f"Incomplete ranged response for {self.url}: {reported}")
        return payload, first, size

    def seek(self, offset, whence=0):
        origin = {0: 0, 1: self.position, 2: self.size}[whence]
        position = origin + offset
        if position < 0:
            raise OSError("Cannot seek before the archive start")
        self.position = position
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        blocks = []
        while self.position < end:
            if not self.offset <= self.position < self.offset + len(self.block):
                start = self.position // BLOCK_BYTES * BLOCK_BYTES
                stop = min(self.size, start + BLOCK_BYTES)
                self.block, self.offset, reported_size = self.fetch(f"bytes={start}-{stop - 1}")
                if self.offset != start or reported_size != self.size or len(self.block) != stop - start:
                    raise ValueError(f"Unexpected archive range at offset {start}")
                self.transferred += len(self.block)
            relative = self.position - self.offset
            count = min(end - self.position, len(self.block) - relative)
            blocks.append(self.block[relative:relative + count])
            self.position += count
        return b"".join(blocks)


def write_image(path, payload):
    with Image.open(BytesIO(payload)) as image:
        image.verify()
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_remote_member(remote, item):
    """Fetch one local ZIP record, using the central directory as its reference."""
    start = item.header_offset
    stop = min(remote.size, start + MAX_LOCAL_METADATA + item.compress_size)
    payload, offset, archive_size = remote.fetch(f"bytes={start}-{stop - 1}")
    if (offset != start or archive_size != remote.size or len(payload) != stop - start
            or len(payload) < LOCAL_HEADER.size):
        raise ValueError(f"Incomplete ZIP record for {item.filename}")

    signature, _, flags, method, _, _, crc, compressed, original, name_len, extra_len = LOCAL_HEADER.unpack_from(payload)
    metadata_end = LOCAL_HEADER.size + name_len + extra_len
    data_end = metadata_end + item.compress_size
    if (signature != b"PK\x03\x04" or flags != item.flag_bits or flags & 1
            or method != item.compress_type or data_end > len(payload)):
        raise ValueError(f"Invalid ZIP header for {item.filename}")
    codec = "utf-8" if flags & 0x800 else "cp437"
    if payload[LOCAL_HEADER.size:LOCAL_HEADER.size + name_len].decode(codec) != item.orig_filename:
        raise ValueError(f"ZIP record name mismatch for {item.filename}")
    if not flags & 8 and (crc, compressed, original) != (item.CRC, item.compress_size, item.file_size):
        raise ValueError(f"ZIP record size or CRC mismatch for {item.filename}")

    content = payload[metadata_end:data_end]
    if method == zipfile.ZIP_DEFLATED:
        decoder = decompressobj(-MAX_WBITS)
        content = decoder.decompress(content, item.file_size + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError(f"Invalid ZIP deflate stream for {item.filename}")
    elif method != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported ZIP member compression {method} for {item.filename}")
    if len(content) != item.file_size or crc32(content) != item.CRC:
        raise ValueError(f"Incorrect decoded size or CRC for {item.filename}")
    return content, len(payload)


def div2k_subset(root, split, zip_dir, range_workers=4):
    directory, indexes = DIV2K_SPLITS[split]
    archive_name = f"{directory}.zip"
    url = DIV2K_BASE + archive_name
    local = zip_dir / archive_name if zip_dir else None
    remote = None if local is not None and local.is_file() else RemoteZip(url)
    output = root / directory
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(local if remote is None else remote) as archive:
        entries = {PurePosixPath(item.filename).name: item for item in archive.infolist() if not item.is_dir()}
        selected = sorted((entries[f"{index:04d}.png"] for index in indexes), key=lambda item: item.header_offset)
        def extract(item):
            output_path = output / PurePosixPath(item.filename).name
            data_is_valid = (output_path.is_file() and output_path.stat().st_size == item.file_size
                             and crc32(output_path.read_bytes()) == item.CRC)
            transferred = 0
            if not data_is_valid:
                if remote is None:
                    content = archive.read(item)
                else:
                    content, transferred = read_remote_member(remote, item)
                write_image(output_path, content)
            return (split, output_path, url, item.filename), transferred

        transferred = 0 if remote is None else remote.transferred
        workers = 1 if remote is None else range_workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, (row, fetched) in enumerate(pool.map(extract, selected), 1):
                rows.append(row)
                transferred += fetched
                if index % 25 == 0 or index == len(selected):
                    moved = "local ZIP" if remote is None else f"{transferred / 1024 ** 2:.0f} MiB transferred"
                    print(f"{split}: {index}/{len(selected)} verified images ({moved})", flush=True)
    return rows


def test_subset(root, split):
    revision, digest, names = TEST_SPLITS[split]
    url = f"https://huggingface.co/datasets/eugenesiow/{split}/resolve/{revision}/data/{split}_HR.tar.gz"
    data, _ = request_bytes(url)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected archive checksum for {split}")
    output = root / split
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        entries = {PurePosixPath(item.name).name: item for item in archive.getmembers() if item.isfile()}
        for name in names:
            item = entries[f"{name}.png"]
            path = output / f"{name}.png"
            write_image(path, archive.extractfile(item).read())
            rows.append((split, path, url, item.name))
    print(f"{split}: {len(rows)} verified HR images", flush=True)
    return rows


def write_manifest(root, path, rows):
    assets = set()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("split", "relative_path", "width", "height", "mode", "bytes", "sha256", "source_url", "archive_member"))
        for split, image_path, url, member in sorted(rows):
            with image_path.open("rb") as image_file:
                digest = file_digest(image_file, "sha256").hexdigest()
            if digest in assets:
                raise ValueError(f"Repeated image file in dataset manifest: {image_path}")
            assets.add(digest)
            with Image.open(image_path) as image:
                width, height = image.size
                mode = image.mode
            writer.writerow((split, image_path.relative_to(root).as_posix(), width, height, mode,
                             image_path.stat().st_size, digest, url, member))
    print(f"Verified {len(rows)} source assets in {path}")


def prepare(root, zip_dir, manifest, splits, range_workers=4):
    def extract(split):
        if split in DIV2K_SPLITS:
            return div2k_subset(root, split, zip_dir, range_workers)
        return test_subset(root, split)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(extract, splits) for row in group]
    if manifest is not None:
        write_manifest(root, manifest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--zip-dir", type=Path, help="Reuse full official DIV2K archives already on disk")
    parser.add_argument("--split", action="append", choices=(*DIV2K_SPLITS, *TEST_SPLITS))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--range-workers", type=int, choices=range(1, 7), default=4,
                        help="Maximum parallel archive members per DIV2K split (1 to 6)")
    args = parser.parse_args()
    all_splits = (*DIV2K_SPLITS, *TEST_SPLITS)
    splits = tuple(dict.fromkeys(args.split)) if args.split else all_splits
    prepare(args.root, args.zip_dir, args.manifest if set(splits) == set(all_splits) else None, splits,
            args.range_workers)
