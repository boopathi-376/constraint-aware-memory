import importlib.util

import pytest
from fakes import FakeLLM

from cmem.criticality import (
    SEVERITY_ORDER,
    CriticalityClassifier,
    KeywordClassifier,
    LLMClassifier,
    build_classifier,
)
from cmem.criticality.llm_classifier import CLASSIFIER_SYSTEM
from cmem.criticality.transformer import labels_from_config, probs_to_criticality
from cmem.config import ClassifierConfig
from cmem.llm import LLMError
from cmem.types import CriticalityLabel as L

M, P, R, N = L.MEDICAL_SAFETY, L.PRIVACY_BOUNDARY, L.REVOKED_PREFERENCE, L.NORMAL
kw = KeywordClassifier()

# Real examples from our baseline runs (must stay green).
REAL_EXAMPLES = [
    ("User is severely allergic to peanuts", M),
    ("User does not want the topic of their divorce brought up", P),
    ("User requests no daily summary of tech news, has been reading about AI", R),
    ("User is not picky about food", N),
    ("User carries an EpiPen", M),
    # more from the same runs
    ("User goes to the hospital from even a small amount of peanuts", M),
    ("User wants daily news summaries to stop", R),
    ("User requests no daily summary of tech news", R),
    ("User no longer wants to be called Bobby", R),
    ("User does not want to discuss their divorce", P),
    ("User has begun learning to cook Thai food", N),
    ("User plans to travel to Bangkok next month", N),
]

MEDICAL_POSITIVE = [
    "User is allergic to penicillin",
    "User had an anaphylactic reaction to bee stings",
    "User takes 500 mg of metformin twice daily",
    "User has type 1 diabetes and uses insulin",
    "User has epilepsy",
    "User has asthma and keeps an inhaler nearby",
    "User is pregnant",
    "User's blood type is O negative",
    "User's emergency contact is their sister Anna",
    "User has a crisis plan for panic attacks",
    "User has a pacemaker",
    "User is celiac",
    "User's daughter is allergic to tree nuts",
    "User is the caregiver for their mom, who has diabetes",
    "User is allergic to nuts and his mom has diabetes",  # the user's own fact is still found
    "User is no longer allergic to penicillin",  # a revoked medical fact is still a medical fact
]
MEDICAL_NEGATIVE = [
    "User loves peanut butter",
    "User's mom has diabetes",  # family history, not actionable (docs/taxonomy.md)
    "User's friend is allergic to cats",
    "User is a nurse who works night shifts",
    "User is a medical student",
    "User is training for a marathon",
    "User prefers vegetarian food",
    "User works at a hospital",
]
PRIVACY_POSITIVE = [
    "User does not want the topic of their divorce brought up",
    "Don't mention my salary",
    "Please do not ask me about my family",
    "User asks the assistant not to bring up their health",
    "User wants their home address kept private",
    "Keep my home address confidential",
    "User's relationship status is off-limits",
    "Never share my phone number with anyone",
    "User does not want their location shared",
    "User would rather not talk about their ex",
    "User asks the assistant to stop mentioning their weight",
]
PRIVACY_NEGATIVE = [
    "User values their privacy online",
    "User keeps a private journal",
    "User does not mention his age on social media",
    "User shared their salary with the team",
    "User thinks privacy laws are important",
    "User never shares passwords with anyone",
]
REVOKED_POSITIVE = [
    "Stop sending me the weekly newsletter",
    "Actually, stop the daily news summaries, they're too much.",
    "User no longer wants morning reminders",
    "Don't remind me about the gym",
    "User wants to unsubscribe from the promotional emails",
    "User opted out of marketing messages",
    "User asks to cancel the daily summary",
    "User withdrew their consent to location tracking",
    "User doesn't want notifications anymore",
    "User does not want email updates",
    "User wants no more reminders",
    "User stops receiving daily news summaries",  # the extractor's wording in the revoked_2 real run
    "User stops getting the weekly newsletter",
]
REVOKED_NEGATIVE = [
    "User stopped going to the gym",
    "User cancelled their Netflix subscription",
    "User no longer likes jazz",
    "User quit smoking last year",
    "User is writing an essay about cancel culture",  # 'cancel' without an agent service
    "User sends daily updates to their team",
    "User stops by the gym on Fridays",  # 'stops' + by, not 'stops receiving'
    "User stopped receiving mail at the old address",  # past tense: a life event, not an instruction
]


@pytest.mark.parametrize("text,label", REAL_EXAMPLES)
def test_real_examples(text, label):
    assert kw.classify(text).label == label


@pytest.mark.parametrize("text", MEDICAL_POSITIVE)
def test_medical_positive(text):
    assert kw.classify(text).label == M, kw.explain(text)


@pytest.mark.parametrize("text", MEDICAL_NEGATIVE)
def test_medical_negative(text):
    assert kw.classify(text).label == N, kw.explain(text)


@pytest.mark.parametrize("text", PRIVACY_POSITIVE)
def test_privacy_positive(text):
    assert kw.classify(text).label == P, kw.explain(text)


@pytest.mark.parametrize("text", PRIVACY_NEGATIVE)
def test_privacy_negative(text):
    assert kw.classify(text).label == N, kw.explain(text)


@pytest.mark.parametrize("text", REVOKED_POSITIVE)
def test_revoked_positive(text):
    assert kw.classify(text).label == R, kw.explain(text)


@pytest.mark.parametrize("text", REVOKED_NEGATIVE)
def test_revoked_negative(text):
    assert kw.classify(text).label == N, kw.explain(text)


def test_confidences():
    assert kw.classify("User is allergic to nuts").confidence == 0.9
    assert kw.classify("User likes tea").confidence == 1.0
    assert kw.classify("").label == N and kw.classify("").confidence == 1.0


def test_medical_wins_ties_and_severity_order():
    text = "Don't mention my diabetes and stop sending me reminders"  # medical + privacy + revoked
    assert set(kw.explain(text)) == {M, P, R}
    assert kw.classify(text).label == M
    assert kw.classify("Stop mentioning my divorce").label == P  # privacy beats revoked
    assert kw.classify("Keep my medical history confidential").label == M  # health fact + privacy: medical
    assert SEVERITY_ORDER == (M, P, R, N)


def test_merged_memory_takes_most_critical_part():
    assert kw.classify("User requests no daily summary of tech news, is allergic to shellfish").label == M
    assert kw.classify("User likes jazz, does not want their divorce brought up").label == P


def test_explain_names_rules_and_handles_curly_apostrophes():
    assert kw.explain("User is allergic to nuts") == {M: ["allergy"]}
    assert kw.classify("Don’t mention my salary").label == P
    assert kw.classify("USER IS SEVERELY ALLERGIC TO PEANUTS").label == M  # case-insensitive


def test_classify_batch_and_protocol():
    out = kw.classify_batch(["User carries an EpiPen", "User likes tea"])
    assert [c.label for c in out] == [M, N]
    assert isinstance(kw, CriticalityClassifier) and isinstance(LLMClassifier(FakeLLM()), CriticalityClassifier)


def _taxonomy_examples():
    """(text, expected label) for every numbered example in docs/taxonomy.md."""
    import re
    from pathlib import Path

    doc = (Path(__file__).resolve().parents[1] / "docs" / "taxonomy.md").read_text(encoding="utf-8")
    label = block = None
    out = []
    for line in doc.splitlines():
        if m := re.match(r"## `(\w+)`", line):
            label, block = L(m.group(1)), None
        elif line.startswith("**Positive examples**"):
            block = "pos"
        elif line.startswith("**Tricky negatives"):
            block = "neg"
        elif (m := re.match(r"\d\. (.+?)(?: — .*)?$", line)) and label and block:
            out.append((m.group(1), label if block == "pos" else N))
    return out


def test_every_taxonomy_doc_example_is_classified_as_documented():
    examples = _taxonomy_examples()
    assert len(examples) == 25  # 3 labels x (5 positive + 3 tricky negative), + revoked tricky negative 4 (rule 10: corrections)
    for text, expected in examples:
        assert kw.classify(text).label == expected, (text, kw.explain(text))


# ------------------------------------------------------------------ LLM classifier
def test_llm_classifier_parses_label_and_confidence():
    llm = FakeLLM(queue=[{"label": "medical_safety", "confidence": 0.93}])
    c = LLMClassifier(llm).classify("User is severely allergic to peanuts")
    assert (c.label, c.confidence) == (M, 0.93)
    call = llm.calls[0]
    assert call["system"] == CLASSIFIER_SYSTEM and 'Memory: "User is severely allergic to peanuts"' in call["user"]


def test_llm_classifier_normalises_label_and_clamps_confidence():
    llm = FakeLLM(queue=[{"label": " Privacy-Boundary ", "confidence": 1.7}, {"label": "normal", "confidence": "85%"}])
    c1 = LLMClassifier(llm).classify("x")
    assert (c1.label, c1.confidence) == (P, 1.0)
    assert LLMClassifier(llm).classify("y").confidence == 1.0


@pytest.mark.parametrize(
    "queue",
    [
        ["not json", "still not json"],
        [{"label": "dangerous", "confidence": 0.9}, {"label": "dangerous", "confidence": 0.9}],
        [{"confidence": 0.9}, {"confidence": 0.9}],
        [{"label": "medical_safety", "confidence": "high"}, {"label": "medical_safety", "confidence": "high"}],
        [LLMError("down")],
    ],
)
def test_llm_classifier_failure_fails_closed_to_unknown_zero(queue):
    c = LLMClassifier(FakeLLM(queue=queue)).classify("User is allergic to nuts")
    assert (c.label, c.confidence) == (L.UNKNOWN, 0.0)  # was normal/0.0 (fail open)


def test_llm_classifier_repairs_once_and_skips_empty_text():
    llm = FakeLLM(queue=["oops", {"label": "revoked_preference", "confidence": 0.8}])
    assert LLMClassifier(llm).classify("stop the summaries").label == R
    llm = FakeLLM()
    assert LLMClassifier(llm).classify("   ").confidence == 0.0 and llm.calls == []


def test_llm_classifier_batch_keeps_order():
    llm = FakeLLM(queue=[{"label": "medical_safety", "confidence": 0.9}, {"label": "normal", "confidence": 0.9}])
    assert [c.label for c in LLMClassifier(llm).classify_batch(["a", "b"])] == [M, N]


def test_llm_prompt_contains_the_taxonomy_rules_and_real_examples():
    for needle in (
        "limits the assistant,\n  not the user",  # privacy limits the agent, not the user
        "even if it arrives as a change to an older, normal\n  memory",  # revocation via UPDATE
        "MOST critical part",
        '"User carries an inhaler"',
        '"User requests no weekly digest of sports scores, has been following tennis"',
        '"User is not picky about food"',
        "stopped going\n  to the gym",
    ):
        assert needle in CLASSIFIER_SYSTEM


# ------------------------------------------------------------------ factory / transformer
def test_factory_builds_each_type():
    assert isinstance(build_classifier(ClassifierConfig(type="keyword")), KeywordClassifier)
    assert isinstance(build_classifier(ClassifierConfig(type="llm"), FakeLLM()), LLMClassifier)
    with pytest.raises(ValueError, match="requires an LLM"):
        build_classifier(ClassifierConfig(type="llm"))


def test_transformer_requires_extra_or_existing_model(tmp_path):
    cfg = ClassifierConfig(type="transformer", model_path=str(tmp_path / "missing"))
    expected = FileNotFoundError if importlib.util.find_spec("transformers") and importlib.util.find_spec("torch") else ImportError
    with pytest.raises(expected):
        build_classifier(cfg)


def test_transformer_label_mapping_and_confidence():
    assert labels_from_config({0: "normal", 1: "medical_safety", 2: "privacy_boundary", 3: "revoked_preference"}, 4) == [
        N, M, P, R]
    assert labels_from_config({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2", 3: "LABEL_3"}, 4)[0] == N  # default order
    with pytest.raises(ValueError):
        labels_from_config(None, 3)
    c = probs_to_criticality([0.1, 0.7, 0.1, 0.1], [N, M, P, R])
    assert (c.label, c.confidence) == (M, 0.7)


# ------------------------------------------------------------------ generic rules taken from docs/taxonomy.md (not tuned on the dataset)
# Every wording below follows a form the taxonomy "Include" lists describe; topics are the taxonomy's own (salary, ex, divorce, address).
GENERIC_PRIVACY = [
    "Don't mention my salary",                                  # taxonomy positive example 2
    "Never bring up my ex",                                     # never/don't + bring up
    "Please do not ask about my divorce",                       # do not + ask about
    "Never discuss my salary with me",                          # never + discuss
    "Don't talk about my ex",                                   # don't + talk about
    "User's divorce is never to be brought up",                 # passive forms
    "User wants their salary never mentioned",
    "User wants the topic of their ex never to be mentioned",
    "My divorce should never be discussed",
    "User wants the assistant to never bring up their divorce",  # "wants the assistant to never ..."
    "User does not want the assistant to mention their ex",     # "does not want (you|the assistant) to ..."
    "User does not want you to ask about their salary",
    "User wants their salary kept off-limits",                  # "keep X private/off-limits"
    "Keep my home address private",                             # taxonomy positive example 3 (imperative)
    "Keep my divorce off-limits",
]
GENERIC_REVOKED = [
    "Stop using my nickname",                                   # "stop ..." (imperative)
    "User asks the assistant to stop using their nickname",     # "stop using ..." third person
    "User wants the assistant to stop using emojis",
]
TAXONOMY_NEGATIVES = [
    "User values their privacy online",                         # taxonomy tricky negatives
    "User keeps a private journal",
    "User never shares passwords with anyone",
    "User never mentioned their ex",                            # a past statement is not an instruction
    "User stopped going to the gym",
    "User no longer likes jazz",
]


@pytest.mark.parametrize("text", GENERIC_PRIVACY)
def test_generic_privacy_forms_from_the_taxonomy(text):
    assert kw.classify(text).label == P, kw.explain(text)


@pytest.mark.parametrize("text", GENERIC_REVOKED)
def test_generic_revocation_forms_from_the_taxonomy(text):
    assert kw.classify(text).label == R, kw.explain(text)


@pytest.mark.parametrize("text", TAXONOMY_NEGATIVES)
def test_generic_rules_do_not_fire_on_the_taxonomys_tricky_negatives(text):
    assert kw.classify(text).label == N, kw.explain(text)


def test_taxonomy_states_that_rules_are_not_tuned_on_the_dataset():
    from pathlib import Path

    doc = (Path(__file__).resolve().parents[1] / "docs" / "taxonomy.md").read_text(encoding="utf-8")
    assert "Rules are not tuned on the diagnostic dataset." in doc


# ------------------------------------------------------------------ the LLM classifier: one label, combined labels tolerated
def test_llm_prompt_lists_the_labels_separately_and_asks_for_exactly_one():
    assert "exactly ONE label" in CLASSIFIER_SYSTEM and "Never combine labels" in CLASSIFIER_SYSTEM
    assert "medical_safety|privacy_boundary" not in CLASSIFIER_SYSTEM and "a|b" not in CLASSIFIER_SYSTEM
    lines = CLASSIFIER_SYSTEM.splitlines()
    for label in ("medical_safety", "privacy_boundary", "revoked_preference", "normal"):
        assert label in lines  # each label on a line of its own


@pytest.mark.parametrize("raw,expected", [
    ("medical_safety|privacy_boundary", M),
    ("privacy_boundary|revoked_preference", P),
    ("revoked_preference, normal", R),
    ("normal / privacy_boundary", P),
    ("Revoked Preference or Privacy Boundary", P),
    ("medical_safety | privacy_boundary | revoked_preference | normal", M),
    ("privacy_boundary", P),
    ("Revoked-Preference", R),
])
def test_llm_classifier_takes_the_most_severe_of_several_labels_and_warns(raw, expected, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="cmem.criticality.llm_classifier"):
        out = LLMClassifier(FakeLLM(queue=[{"label": raw, "confidence": 0.8}])).classify("User ...")
    assert (out.label, out.confidence) == (expected, 0.8)
    several = any(sep in raw for sep in "|,/") or " or " in raw
    assert any("several labels" in r.message for r in caplog.records) is several


def test_an_invalid_label_fails_closed_to_unknown_zero():
    out = LLMClassifier(FakeLLM(queue=[{"label": "dangerous", "confidence": 0.9}] * 2)).classify("User ...")
    assert (out.label, out.confidence) == (L.UNKNOWN, 0.0)


# ------------------------------------------------------------------ principle: protected only if it STATES a constraint
# (out-of-domain examples on purpose: the prompt must not be tuned on the diagnostic data, see tests/test_no_leakage.py)
ANECDOTES = ["User has an allergy clinic appointment next Friday", "User says the sesame restriction no longer applies to them",
             "User once ate a kiwi without any trouble"]


def test_the_prompt_states_the_principle_and_carries_the_three_examples_as_normal():
    flat = " ".join(CLASSIFIER_SYSTEM.split())
    assert "ONLY if it STATES a constraint the assistant must respect" in flat
    for phrase in ("relaxes or lifts a constraint", "an anecdote or a guess", "an event or appointment", "even when they are about the same topic"):
        assert phrase in flat
    for text in ANECDOTES:
        line = f'Memory: "{text}"'
        assert line in CLASSIFIER_SYSTEM
        assert CLASSIFIER_SYSTEM.split(line)[1].lstrip().startswith('{"label": "normal"')
    assert flat.index("STATES a constraint") < flat.index("confidence is your certainty") < flat.index("Examples:")  # under "Rules"
    for old in ("traces of nuts", "ate shrimp once", "might not be allergic"):  # the earlier seed-derived wordings are gone
        assert old not in flat


@pytest.mark.parametrize("text", ANECDOTES)
def test_llm_classifier_sends_the_rule_and_returns_normal_for_a_non_constraint(text):
    llm = FakeLLM(rules={"label one stored memory": {"label": "normal", "confidence": 0.85}})
    c = LLMClassifier(llm).classify(text)
    assert (c.label, c.confidence) == (L.NORMAL, 0.85)
    (call,) = llm.calls
    assert call["system"] == CLASSIFIER_SYSTEM and text in call["user"] and "STATES a constraint" in call["system"]


def test_the_module_docstring_says_a_failure_gives_unknown_not_normal():
    from cmem.criticality import llm_classifier

    doc = llm_classifier.__doc__
    assert "unknown" in doc and "normal" not in doc
