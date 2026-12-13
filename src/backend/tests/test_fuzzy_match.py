"""
Tests for validation.base.fuzzy_match and diagnosis_in_differential.

These pin down the fix for the accuracy-inflating substring bug: short targets
like 'MI', 'No', 'A' must NOT match unrelated text via raw substring containment,
while genuine whole-word / phrase matches must still be found.
"""
from tracks.shared.legacy_report import CDSReport
from validation.base import diagnosis_in_differential, fuzzy_match


# ── Must NOT match (the inflation bug) ──

def test_two_letter_abbrev_does_not_substring_match_unrelated_word():
    # 'mi' is a substring of 'administer' but must not count as a match.
    assert fuzzy_match("administer the medication now", "MI") is False


def test_two_letter_word_does_not_match_longer_word():
    # 'no' is a substring of 'now' but is a different token.
    assert fuzzy_match("Now consider the next step", "No") is False


def test_single_letter_target_does_not_match():
    assert fuzzy_match("A patient presents with chest pain", "A") is False


def test_weak_fulltext_overlap_is_not_a_diagnosis_match():
    # Report shares only 1 of 3 content tokens (~0.33 recall) — below threshold.
    report = CDSReport(patient_summary="Patient presents with acute chest pain.")
    found, _rank, _loc = diagnosis_in_differential("acute bacterial endocarditis", report)
    assert found is False


# ── Must still match (no recall regression on real diagnoses) ──

def test_exact_phrase_still_matches():
    assert fuzzy_match("Differential includes acute myocardial infarction.", "myocardial infarction") is True


def test_legitimate_abbreviation_matches_as_whole_token():
    # 'MI' appearing as its own token should still match via content tokens.
    assert fuzzy_match("Findings consistent with MI on ECG", "MI") is True


def test_diagnosis_found_when_phrase_present_in_summary():
    report = CDSReport(
        patient_summary="Assessment: likely acute bacterial endocarditis given the findings."
    )
    found, _rank, _loc = diagnosis_in_differential("acute bacterial endocarditis", report)
    assert found is True
