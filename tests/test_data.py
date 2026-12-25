from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from house_prices.data import clean_sales, ensure_file, read_arff, sha256

ARFF = """% a comment
@RELATION house_sales

@ATTRIBUTE id INTEGER
@ATTRIBUTE date STRING
@ATTRIBUTE price REAL
@ATTRIBUTE bedrooms INTEGER
@ATTRIBUTE sqft_living INTEGER
@ATTRIBUTE yr_built INTEGER
@ATTRIBUTE yr_renovated INTEGER
@ATTRIBUTE zipcode {98001, 98002}

@DATA
2402100895,20140625T000000,640000.0,33,1620,1947,0,98002
7129300520,20140502T000000,221900.0,3,1180,1955,1991,98001
"""


def test_an_arff_file_is_read_with_the_names_and_types_of_its_columns() -> None:
    frame = read_arff(ARFF)

    assert list(frame.columns) == [
        "id",
        "date",
        "price",
        "bedrooms",
        "sqft_living",
        "yr_built",
        "yr_renovated",
        "zipcode",
    ]
    assert frame["price"].tolist() == [640000.0, 221900.0]
    assert frame["zipcode"].tolist() == [98002, 98001]


def test_a_file_without_a_data_section_is_refused() -> None:
    with pytest.raises(ValueError, match="@DATA"):
        read_arff("id,price\n1,2\n")


def test_sales_are_sorted_by_date_and_their_odd_entries_repaired() -> None:
    raw = read_arff(ARFF)
    before = raw.copy()

    sales = clean_sales(raw)

    assert sales["date"].tolist() == [pd.Timestamp("2014-05-02"), pd.Timestamp("2014-06-25")]
    assert sales["bedrooms"].tolist() == [3, 3]  # 33 bedrooms was a typing error
    assert sales["last_work"].tolist() == [1991, 1947]  # renovated in 1991; never renovated
    assert sales["price_per_sqft"].tolist() == pytest.approx([221900 / 1180, 640000 / 1620])
    pd.testing.assert_frame_equal(raw, before)  # the input is left as it was


class FakeServer:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.content


def test_the_file_is_downloaded_once_and_then_taken_from_the_cache(tmp_path: Path) -> None:
    server = FakeServer(b"sales")
    path = tmp_path / "data" / "sales.arff"

    for _ in range(2):
        ensure_file(path, "https://example.org/sales", sha256(b"sales"), download=server)

    assert server.calls == 1
    assert path.read_bytes() == b"sales"


def test_a_corrupted_cache_file_is_downloaded_again(tmp_path: Path) -> None:
    path = tmp_path / "sales.arff"
    path.write_bytes(b"tampered")

    ensure_file(path, "https://example.org/sales", sha256(b"sales"), FakeServer(b"sales"))

    assert path.read_bytes() == b"sales"


def test_a_download_with_the_wrong_checksum_is_refused_and_not_written(tmp_path: Path) -> None:
    path = tmp_path / "sales.arff"

    with pytest.raises(ValueError, match="SHA-256"):
        ensure_file(path, "https://example.org/sales", sha256(b"sales"), FakeServer(b"changed"))

    assert not path.exists()
