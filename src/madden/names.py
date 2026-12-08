"""Name and birth-date normalization used for cross-source player identity resolution."""

from __future__ import annotations

import re
import unicodedata
from datetime import date

import pandas as pd
from rapidfuzz import fuzz

_SUFFIX_RE = re.compile(r"\s+(jr|sr|ii|iii|iv|v)$")
_WS_RE = re.compile(r"\s+")


def normalize_name(name: object) -> str:
    """Lowercase ASCII name with punctuation and generational suffixes removed.

    >>> normalize_name("D.J. Reader")
    'dj reader'
    >>> normalize_name("Tre' Harris")
    'tre harris'
    >>> normalize_name("Patrick Surtain II")
    'patrick surtain'
    >>> normalize_name("Kenneth Murray, Jr.")
    'kenneth murray'
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = text.lower().replace(".", "").replace("'", "").replace(",", " ").replace("-", " ")
    text = _WS_RE.sub(" ", text).strip()
    return _SUFFIX_RE.sub("", text).strip()


def name_similarity(a: str, b: str) -> float:
    """Name similarity in [0, 100], nickname-aware.

    Plain ``token_sort_ratio`` misses common first-name variants ("chig okonkwo" vs
    "chigoziem okonkwo"). If last names match exactly and one first name is a prefix
    of the other, or they share a 3-letter stem (kenny/kenneth), the pair scores at
    least 90.
    """
    if not a or not b:
        return 0.0
    score = float(fuzz.token_sort_ratio(a, b))
    ta, tb = a.split(), b.split()
    if len(ta) >= 2 and len(tb) >= 2 and ta[-1] == tb[-1]:
        fa, fb = ta[0], tb[0]
        if fa.startswith(fb) or fb.startswith(fa) or (len(fa) >= 3 and len(fb) >= 3 and fa[:3] == fb[:3]):
            score = max(score, 90.0)
    return score


def dob_near(a: date | None, b: date | None) -> bool:
    """True if two birth dates plausibly describe one person despite a data-entry slip.

    Accepts: within 31 days, same month/day one year apart, or day and month swapped.
    """
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return False
    if abs((a - b).days) <= 31:
        return True
    if a.month == b.month and a.day == b.day and abs(a.year - b.year) == 1:
        return True
    return a.year == b.year and a.month == b.day and a.day == b.month
