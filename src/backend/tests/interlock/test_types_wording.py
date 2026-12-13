import re
import string
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.interlock.types import (
    LockKind,
    LockResult,
    Outcome,
    REASON_OUTCOME,
    Reason,
    Receipt,
    digest_of,
)
from app.interlock.wording import REASON_TEXT, not_checked


def _receipt() -> Receipt:
    return Receipt(
        source_id="fixture-source",
        source_version="1",
        subject=("k1",),
        query="halcetin",
        summary="fixture lookup",
        digest=digest_of([]),
        looked_up_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def test_every_reason_has_wording_and_one_outcome():
    assert set(REASON_TEXT) == set(Reason) == set(REASON_OUTCOME)


def test_wording_placeholders_are_only_the_allowed_ones():
    allowed = {"others", "allergens", "names", "pair", "entry_id", "entry_title", "kind"}
    for reason, template in REASON_TEXT.items():
        fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
        assert fields <= allowed, reason


def test_clear_without_receipt_is_rejected():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.INTERACTION, outcome=Outcome.CLEAR,
                   reason=Reason.NO_INTERACTION_LISTED, text="x")


def test_reason_must_match_outcome():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.ALLERGY, outcome=Outcome.CLEAR,
                   reason=Reason.SOURCE_ERROR, text="x", receipts=[_receipt()])


def test_not_checked_with_a_receipt_is_rejected():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.ALLERGY, outcome=Outcome.NOT_CHECKED,
                   reason=Reason.SOURCE_ERROR, text="x", receipts=[_receipt()])


def test_not_checked_factory_uses_table_text_and_has_no_receipt():
    r = not_checked(LockKind.INTERACTION, Reason.PAIR_NOT_COVERED, pair="halcetin + prunavir")
    assert (r.outcome, r.receipts) == (Outcome.NOT_CHECKED, [])
    assert r.text == "the source does not cover the pair halcetin + prunavir"


def test_not_checked_factory_supplies_kind_and_unchecked_ids():
    r = not_checked(LockKind.ALLERGY, Reason.SOURCE_NOT_INSTALLED, unchecked_item_ids=["a", "b"])
    assert r.text == "no allergy source installed"
    assert r.unchecked_item_ids == ["a", "b"]


def test_not_checked_factory_refuses_a_clear_reason():
    with pytest.raises(ValueError):
        not_checked(LockKind.QUOTE, Reason.QUOTE_MATCHES)


def test_results_and_receipts_are_frozen():
    with pytest.raises(ValidationError):
        _receipt().summary = "changed"


def test_a_clear_reason_must_belong_to_the_lock():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.ALLERGY, outcome=Outcome.CLEAR,
                   reason=Reason.NO_INTERACTION_LISTED, text="x", receipts=[_receipt()])


def test_a_receipt_must_name_its_subject():
    with pytest.raises(ValidationError):
        Receipt(**(_receipt().model_dump() | {"subject": ()}))


def test_digest_ignores_key_order_and_is_sha256_hex():
    assert digest_of({"b": 1, "a": 2}) == digest_of({"a": 2, "b": 1})
    assert re.fullmatch(r"[0-9a-f]{64}", digest_of([]))
