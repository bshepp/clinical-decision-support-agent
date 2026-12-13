from app.interlock.scan import (
    SCAN_EVERYDAY_WORDS,
    SCAN_STOPLIST,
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
              "denies any drug allergies", "no known allergies", "Allergies: none known.",
              "Allergies: NKDA. Presents with fatigue but no fever."]:
        assert states_no_known_allergies(t), t
    for t in ["allergic to zorvane", "no known history of asthma", "", "Allergies: nilotinib",
              "Allergies: nonetheless unclear", "Allergies: none except sulfa",
              "Allergies: no known penicillin allergy", "NKDA except codeine",
              "No known drug allergies other than quellimab", "NKDA but reports a rash with tessaline"]:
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


def test_a_name_starting_inside_a_longer_match_is_still_found():
    s = DrugNameScanner(["calder sodium", "sodium brantate", "zorvane"], stoplist=())
    assert s.names_in("calder sodium brantate") == ["calder sodium", "sodium brantate"]


def test_allergy_list_under_a_header_is_allergy_context():
    text = "Allergies:\n- quellimab (rash)\n- sulfa\n\nMedications:\n- zorvane"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "sulfa"]


def test_allergy_list_ends_at_the_next_section_header():
    text = "ALLERGIES:\nquellimab\nMedications:\nzorvane\ntessaline"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab"]


def test_allergen_lines_with_their_own_colon_stay_in_the_list():
    text = "Allergies:\nQuellimab: anaphylaxis\nTessaline: rash\nPlan: start zorvane"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "tessaline"]


def test_bulleted_lines_continue_an_allergy_line():
    text = "Allergies: quellimab\n- tessaline\nTakes zorvane daily."
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "tessaline"]


def test_semicolons_and_numbered_items_stay_in_the_allergy_sentence():
    s = DrugNameScanner(NAMES)
    assert allergy_context_names("Allergies: quellimab (rash); sulfa (hives). Takes zorvane.", s) == ["quellimab", "sulfa"]
    assert allergy_context_names("Allergies: 1. quellimab 2. tessaline", s) == ["quellimab", "tessaline"]


def test_a_stoplisted_substance_is_still_read_in_an_allergy_statement():
    s = DrugNameScanner(["iron", "zorvane", "today"])
    assert s.names_in("Iron 12. Takes zorvane today.") == ["zorvane"]
    assert allergy_context_names("Allergies: iron (anaphylaxis).", s) == ["iron"]
    assert allergy_context_names("Denies any drug allergies today.", s) == []
    assert s.ignored == ["iron", "today"]


def test_everyday_words_are_all_on_the_stoplist():
    assert SCAN_EVERYDAY_WORDS == {"air", "today", "thrive", "water", "lead"}
    assert SCAN_EVERYDAY_WORDS <= SCAN_STOPLIST


def test_an_everyday_word_is_not_read_as_an_allergy():
    s = DrugNameScanner(["lead", "water", "zorvane"])
    assert allergy_context_names(
        "An allergy to zorvane can lead to hives; drinks water.", s) == ["zorvane"]
