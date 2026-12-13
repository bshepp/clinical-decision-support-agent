from app.interlock.scan import (
    DrugNameScanner,
    allergy_context_names,
    is_no_allergy_placeholder,
    states_no_known_allergies,
)

NAMES = ["zorvane", "quellimab", "tessaline", "calder sodium", "calder", "iron", "tin"]


def test_finds_whole_words_in_any_case_next_to_punctuation():
    s = DrugNameScanner(NAMES)
    assert s.names_in("Started ZORVANE, then (quellimab).") == ["zorvane", "quellimab"]


def test_does_not_match_inside_longer_words():
    s = DrugNameScanner(["iron", "zorvane"], stoplist=())
    assert s.names_in("environment prezorvane zorvanes iron7") == []


def test_hyphen_is_a_word_boundary():
    assert DrugNameScanner(NAMES).names_in("zorvane-induced rash") == ["zorvane"]


def test_multiword_name_is_a_phrase_and_longest_match_wins():
    assert DrugNameScanner(NAMES).names_in("on Calder  sodium\ndaily") == ["calder sodium"]


def test_shorter_name_still_found_alone():
    assert DrugNameScanner(NAMES).names_in("calder then calder sodium") == ["calder", "calder sodium"]


def test_stoplisted_and_short_names_are_ignored_and_reported():
    s = DrugNameScanner(NAMES)
    assert s.names_in("iron tin zorvane") == ["zorvane"]
    assert s.ignored == ["iron"]


def test_distinct_names_in_first_appearance_order():
    s = DrugNameScanner(NAMES)
    assert s.names_in("quellimab zorvane QUELLIMAB zorvane") == ["quellimab", "zorvane"]
    assert s.vocabulary_size == 5


def test_no_known_allergies_phrases():
    for t in ["NKDA", "No known drug allergies.", "Allergies: none", "Allergies: NKA",
              "denies any drug allergies", "no known allergies"]:
        assert states_no_known_allergies(t), t
    for t in ["allergic to zorvane", "no known history of asthma", ""]:
        assert states_no_known_allergies(t) is None, t


def test_placeholders():
    for v in ["NKDA", "none", "None known", "no known drug allergies", "n/a", " nil "]:
        assert is_no_allergy_placeholder(v), v
    assert not is_no_allergy_placeholder("zorvane")


def test_allergy_context_takes_names_from_sentences_about_allergy():
    text = "Takes zorvane daily. Allergic to quellimab and sulfa (rash). No tessaline."
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "sulfa"]


def test_negated_allergy_sentence_still_widens():
    assert allergy_context_names("No allergy to quellimab.", DrugNameScanner(NAMES)) == ["quellimab"]


def test_longer_alias_key_wins():
    assert allergy_context_names("Allergic to sulfa drugs.", DrugNameScanner(NAMES)) == ["sulfa drugs"]
