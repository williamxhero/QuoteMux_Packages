import hashlib
import json
import struct
import zipfile
import io
from pathlib import Path

import pytest
from quotemux_packages.a_stock_data import source, price_bands


@pytest.mark.parametrize("code", ["689009", "689009.SH", "SH689009", "000000", "200001", "900901", "920000", "00700.HK", "399001", "600519.SZ"])
def test_reject_before_io(monkeypatch, code):
    for module in (source, price_bands):
        monkeypatch.setattr(module, "_cached_package", lambda _: pytest.fail("unexpected IO"))
    with pytest.raises(ValueError):
        source.get_stock_quotes([code], "1d", "2026-11-19", "", "", "", "", None, "none")
    with pytest.raises(ValueError):
        price_bands.get_stock_price_band_snapshot("2026-11-19", {code: "sh"})


def test_real_archive(monkeypatch):
    base = Path(__file__).resolve().parents[2] / "artifacts/historical-candidates/2026-11-19"
    raw = next(base.glob("a-stock-data-tdx-daily/*/source.zip")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "36ad61c3fa8f799a8ba42fd079563e3a091745aab1af26d59fc6916ea9aa1ad0"
    for module in (source, price_bands):
        monkeypatch.setattr(module, "_cached_package", lambda _: ("offline", raw))
    expected = {r["code"]: r["market"][:2].lower() for r in json.loads(
        (base/"supermind-flow-candidate-joined-5216.json").read_bytes())}
    day = "2026-11-19"
    items = source.get_stock_daily_snapshot_full(day)
    assert len(items) == len(expected) == 5216
    assert {r.code for r in items} == expected.keys()
    bands = price_bands.get_stock_price_band_snapshot(day, expected)
    assert len(bands) == len(expected)
    assert {r["code"] for r in bands} == expected.keys()
    zeros = source.get_stock_daily_no_trade_placeholders(day)["rows"]
    assert len(zeros) == 9
    assert all(r["code"] not in expected and r["volume"] == r["amount"] == 0 for r in zeros)


def test_index_record_with_invalid_ohlc_is_ignored_before_stock_validation(monkeypatch):
    def cod_record(code: str, sequence: int, name: str) -> bytes:
        record = bytearray(150)
        record[:6] = code.encode("ascii")
        record[32:34] = struct.pack("<H", sequence)
        encoded_name = name.encode("gbk")
        record[40 : 40 + len(encoded_name)] = encoded_name
        return bytes(record)

    def quote_block(*, previous: float, open_: float, high: float, low: float, close: float, volume: int, amount: float) -> bytes:
        block = bytearray(512)
        block[4:44] = struct.pack("<5d", previous, open_, high, low, close)
        block[56:64] = struct.pack("<Q", volume)
        block[72:80] = struct.pack("<d", amount)
        return bytes(block)

    sh_codes = [cod_record(f"{value:06d}", index, f"沪股{value}") for index, value in enumerate(range(600000, 600020))]
    sh_quotes = [quote_block(previous=9, open_=10, high=11, low=9, close=10, volume=100, amount=1000) for _ in sh_codes]
    sz_codes = [cod_record("000001", 0, "平安银行"), cod_record("395001", 1, "深证成指")]
    sz_quotes = [
        quote_block(previous=9, open_=10, high=11, low=9, close=10, volume=100, amount=1000),
        quote_block(previous=0, open_=0, high=0, low=0, close=0, volume=0, amount=0),
    ]
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        for prefix, codes, quotes in (("sh", sh_codes, sh_quotes), ("sz", sz_codes, sz_quotes)):
            archive.writestr(f"{prefix}261223.cod", b"".join(codes))
            archive.writestr(f"{prefix}261223.md1", b"".join(quotes))

    monkeypatch.setattr(source, "TDX_MIN_STOCK_ROWS", {"sh": 1, "sz": 1})
    rows = source._parse_package(content.getvalue(), "20261223")

    assert len(rows) == len(sh_codes) + 1
    assert {row["code"] for row in rows} == {f"{value:06d}" for value in range(600000, 600020)} | {"000001"}
