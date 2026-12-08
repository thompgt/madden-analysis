from datetime import date

import pytest

from madden.names import dob_near, name_similarity, normalize_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("D.J. Reader", "dj reader"),
        ("DJ Reader", "dj reader"),
        ("Tre' Harris", "tre harris"),
        ("Patrick Surtain II", "patrick surtain"),
        ("Kenneth Murray, Jr.", "kenneth murray"),
        ("Gervon Dexter Sr", "gervon dexter"),
        ("John Franklin-Myers", "john franklin myers"),
        ("  Amon-Ra  St. Brown ", "amon ra st brown"),
        ("Zoë Smith", "zoe smith"),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize_name(raw: object, expected: str) -> None:
    assert normalize_name(raw) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("chig okonkwo", "chigoziem okonkwo"),  # prefix nickname
        ("kenny gainwell", "kenneth gainwell"),  # shared 3-letter stem
        ("pat surtain", "patrick surtain"),
        ("riq woolen", "tariq woolen"),  # token similarity alone
    ],
)
def test_name_similarity_accepts_nicknames(a: str, b: str) -> None:
    assert name_similarity(a, b) >= 85


def test_name_similarity_rejects_different_people_with_same_surname() -> None:
    assert name_similarity("josh allen", "kyle allen") < 85


def test_name_similarity_empty() -> None:
    assert name_similarity("", "anything") == 0.0


@pytest.mark.parametrize(
    ("a", "b", "near"),
    [
        (date(1997, 12, 20), date(1997, 12, 21), True),  # off by a day
        (date(2000, 8, 31), date(2001, 8, 31), True),  # off by a year
        (date(1995, 3, 6), date(1995, 6, 3), True),  # day/month swapped
        (date(2000, 4, 14), date(1976, 6, 19), False),  # father and son
        (date(1999, 1, 1), date(1999, 4, 14), False),
        (None, date(1999, 1, 1), False),
    ],
)
def test_dob_near(a: date | None, b: date | None, near: bool) -> None:
    assert dob_near(a, b) is near
