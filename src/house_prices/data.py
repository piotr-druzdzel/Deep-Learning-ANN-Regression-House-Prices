"""Download, check and read the King County house sales.

The data are not part of the repository. The file is downloaded once from OpenML, checked
against its SHA-256 checksum, and cached in ``data/``. A file whose checksum does not match is
never written, so a changed or corrupted download stops the notebook instead of silently
changing its numbers.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

# House sales in King County, OpenML dataset 42092 (https://www.openml.org/d/42092).
URL = "https://openml.org/data/v1/download/21578898/house_sales.arff"
SHA256 = "25817379c3f06c584ca61eb2413a8368af72fc5548848a0ceb9bb4a885e90401"
FILE_NAME = "house_sales.arff"


def sha256(content: bytes) -> str:
    """Hex SHA-256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        content: bytes = response.read()
    return content


def ensure_file(
    path: Path, url: str, checksum: str, download: Callable[[str], bytes] = _download
) -> Path:
    """Make sure ``path`` holds the content with this SHA-256, downloading it if needed.

    A file that is already there with the right checksum is used as it is. A download whose
    checksum does not match raises ``ValueError`` and is not written.
    """
    if path.is_file() and sha256(path.read_bytes()) == checksum:
        return path
    content = download(url)
    actual = sha256(content)
    if actual != checksum:
        raise ValueError(f"{url} has SHA-256 {actual}, expected {checksum}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def read_arff(text: str) -> pd.DataFrame:
    """Read a plain ARFF file: one ``@ATTRIBUTE name type`` line per column, then the rows as CSV.

    Enough for this file, which has no quoted names, no sparse rows and no missing values.
    """
    names = []
    lines = io.StringIO(text)
    for line in lines:
        words = line.split(maxsplit=2)
        if not words or words[0].startswith("%"):
            continue
        keyword = words[0].upper()
        if keyword == "@ATTRIBUTE":
            names.append(words[1])
        elif keyword == "@DATA":
            return pd.read_csv(lines, names=names, header=None)
    raise ValueError("no @DATA section: not an ARFF file")


def clean_sales(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse the dates, repair two kinds of entries, and sort the sales by date.

    - Dates come as ``20141013T000000`` and become timestamps.
    - ``yr_renovated`` is 0 for houses that were never renovated. ``last_work`` replaces it with
      the year of the last building work: the renovation, or else the construction.
    - One house has 33 bedrooms in 1,620 square feet, a typing error for 3.
    """
    sales = raw.copy()
    sales["date"] = pd.to_datetime(sales["date"], format="%Y%m%dT%H%M%S")
    sales["last_work"] = np.maximum(sales["yr_built"], sales["yr_renovated"])
    sales["bedrooms"] = sales["bedrooms"].replace(33, 3)
    sales["price_per_sqft"] = sales["price"] / sales["sqft_living"]
    return sales.sort_values(["date", "id"], kind="stable", ignore_index=True)


def load_sales(directory: Path = Path("data")) -> pd.DataFrame:
    """All 21,613 sales, one row each, oldest first. Downloaded on first use."""
    path = ensure_file(directory / FILE_NAME, URL, SHA256)
    return clean_sales(read_arff(path.read_text(encoding="utf-8")))
