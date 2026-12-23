import pandas as pd

from src.cloud import treatment_lookup as tl
from src.encrypt_keys import encrypt_single_id


def test_decrypt_keeps_leading_zeros():
    key = b"0123456789abcdef"
    raw = [str(n) for n in range(1234000, 1234300)]
    enc = [encrypt_single_id(key, r) for r in raw]
    assert any(e.startswith("0") for e in enc)
    assert [tl.decrypt(key, e) for e in enc] == raw


def test_only_treatment_that_took_place_counts():
    d = pd.DataFrame({"status": ["COMPLETED", "GIVEN EXTERNALLY", "STARTED", "PLANNED", "CANCELED", None]})
    assert tl.given(d, "detail").tolist() == [True, True, True, False, False, False]


def test_surgery_filter_and_window():
    assert "BREAST|MASTECTOMY|LUMPECTOMY" in tl.SURGERY and "BETWEEN DATE('2018-01-01')" in tl.SURGERY
