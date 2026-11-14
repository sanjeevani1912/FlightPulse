"""P1: download the monthly BTS zip files (January-August 2026) into data/raw.

Run:  .venv/Scripts/python.exe scripts/00_download_data.py
Skips files that are already complete, resumes partial downloads, retries on errors and verifies every zip.
If the direct download fails, download the zips in a browser and put them in data/raw (do not unzip or rename them).
"""
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from src.config import MONTHS, RAW, YEAR
from src.data_io import zip_name
from src.utils import log

URL = "https://www.transtats.bts.gov/PREZIP/{name}"
MAX_TRIES = 5


def download(name: str) -> str:
    dest, part = RAW / name, RAW / (name + ".part")
    if dest.exists() and zipfile.is_zipfile(dest):
        log(f"{name}: already complete, skipping")
        return "exists"
    url = URL.format(name=name)
    for attempt in range(1, MAX_TRIES + 1):
        try:
            have = part.stat().st_size if part.exists() else 0           # resume a partial file
            head = requests.head(url, allow_redirects=True, timeout=(30, 60))
            if head.status_code == 404:
                log(f"{name}: not published (404)")
                return "not_found"
            total = int(head.headers.get("Content-Length", 0))
            headers = {"User-Agent": "Mozilla/5.0 (student data project)"}
            if have:
                headers["Range"] = f"bytes={have}-"
            log(f"{name}: attempt {attempt}/{MAX_TRIES}, have {have / 1e6:.1f} of {total / 1e6:.1f} MB")
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with open(part, "ab" if have and r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            if total and part.stat().st_size != total:
                raise IOError(f"incomplete: {part.stat().st_size} of {total} bytes")
            part.replace(dest)
            with zipfile.ZipFile(dest) as z:
                bad = z.testzip()
            if bad is not None:
                dest.unlink()
                raise IOError(f"corrupt zip member {bad}")
            log(f"{name}: OK ({dest.stat().st_size / 1e6:.1f} MB)")
            return "downloaded"
        except (requests.RequestException, IOError) as e:
            log(f"{name}: problem: {type(e).__name__}: {e}")
            time.sleep(5 * attempt)
    return "failed"


status = {m: download(zip_name(YEAR, m)) for m in MONTHS}
log("SUMMARY " + str(status))
bad = [m for m, s in status.items() if s not in ("exists", "downloaded")]
if bad:
    log(f"Months {bad} need a manual download: put the zip files in {RAW}")
    sys.exit(1)
