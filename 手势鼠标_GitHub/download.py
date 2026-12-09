"""Download the pinned public dataset and backbone weights without a package cache."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
import hashlib
import shutil
import time
import zipfile

from settings import DATA

DATA_URL = ("https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/"
            "40b00da827c57b98efb5bc73f5abf49307c713d4/hagrid-sample-30k-384p.zip")
WEIGHT_URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
DATA_BYTES = 1_009_688_861
CHUNK = 8 * 1024 * 1024


def download_chunk(bounds, staging):
    start, end = bounds
    expected = f"bytes {start}-{end}/{DATA_BYTES}"
    for attempt in range(5):
        try:
            request = Request(DATA_URL, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=25) as response:
                if response.headers.get("Content-Range") != expected:
                    raise OSError(f"Unexpected response range for {expected}")
                block = response.read(end - start + 2)
            if len(block) != end - start + 1:
                raise OSError(f"Incomplete response range for {expected}")
            with staging.open("r+b", buffering=0) as output:
                output.seek(start)
                output.write(block)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def main():
    DATA.mkdir(exist_ok=True)
    target = DATA / "mobilenet_v3_small-047dcff4.pth"
    if not target.is_file():
        staging = target.with_suffix(".partial")
        with urlopen(WEIGHT_URL, timeout=45) as response, staging.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not hashlib.sha256(staging.read_bytes()).hexdigest().startswith("047dcff4"):
            raise OSError("Backbone weight does not match torchvision checksum")
        staging.replace(target)
    target = DATA / "hagrid.zip"
    if target.is_file() and target.stat().st_size == DATA_BYTES and zipfile.is_zipfile(target):
        print("Existing dataset archive verified")
        return
    staging = target.with_suffix(".partial")
    with staging.open("wb") as output:
        output.truncate(DATA_BYTES)
    ranges = [(start, min(start + CHUNK, DATA_BYTES) - 1) for start in range(0, DATA_BYTES, CHUNK)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for count, _ in enumerate(pool.map(lambda bounds: download_chunk(bounds, staging), ranges), 1):
            if count % 8 == 0 or count == len(ranges):
                print(f"HaGRID archive: {count}/{len(ranges)} chunks", flush=True)
    with zipfile.ZipFile(staging) as zipped:
        print(f"Archive contains {len(zipped.infolist())} ZIP entries", flush=True)
    staging.replace(target)


if __name__ == "__main__":
    main()
