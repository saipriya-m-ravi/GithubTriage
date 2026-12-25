"""duplicates-v2: a duplicate needs two verbatim quotes, checked in code.
And the review-corrected scoring it's judged on (pre-registered 2026-12-25)."""

from githubtriage.config import settings
from githubtriage.evaluation.verdict import VerdictPrediction, score_reviewed
from githubtriage.models import DuplicateVerdict
from githubtriage.nodes import duplicates
from githubtriage.nodes.duplicates import (
    CandidateText,
    _DuplicateVerdictV2,
    check_evidence,
    quote_found,
)

NEW = "<issue>MongoDsn adds port 27017 to mongodb+srv URIs, so pymongo raises InvalidURI.</issue>"
CAND = {
    3: "<candidate>The default MongoDsn injects a port value on mongodb+srv:// URIs.</candidate>",
    4: "<candidate>Another MongoDsn question about usernames.</candidate>",
}


def v2(duplicate_of, new="", cand="", related=()):
    return _DuplicateVerdictV2(
        duplicate_of=duplicate_of,
        related=list(related),
        reasoning="same port bug",
        evidence_new_issue=new,
        evidence_candidate=cand,
    )


# --- the quote check ---


def test_quotes_found_ignoring_case_and_whitespace():
    assert quote_found("mongodb+srv   URIs, so PYMONGO raises", NEW)


def test_short_or_invented_quotes_never_count():
    assert not quote_found("MongoDsn", NEW)  # too short to be evidence
    assert not quote_found("MongoDsn breaks every connection string", NEW)


def test_duplicate_with_both_quotes_stands():
    verdict = check_evidence(
        v2(
            3,
            "adds port 27017 to mongodb+srv URIs",
            "injects a port value on mongodb+srv",
        ),
        NEW,
        CAND,
    )
    assert type(verdict) is DuplicateVerdict  # the plain model for state
    assert verdict.duplicate_of == 3


def test_missing_or_wrong_quote_demotes_to_related():
    verdict = check_evidence(
        v2(
            3,
            "adds port 27017 to mongodb+srv URIs",
            "invented sentence that isn't there",
        ),
        NEW,
        CAND,
    )
    assert verdict.duplicate_of is None and verdict.related == [3]


def test_quote_from_another_candidate_doesnt_count():
    # Evidence must come from the candidate that was named, not any candidate.
    verdict = check_evidence(
        v2(
            4,
            "adds port 27017 to mongodb+srv URIs",
            "injects a port value on mongodb+srv",
        ),
        NEW,
        CAND,
    )
    assert verdict.duplicate_of is None


def test_no_duplicate_needs_no_evidence():
    assert check_evidence(v2(None), NEW, CAND).duplicate_of is None


def test_v2_schema_keeps_v1s_tool_name_and_description():
    # The classify-v3 lesson: the class title/docstring become the tool's.
    assert _DuplicateVerdictV2.model_json_schema()["title"] == "DuplicateVerdict"
    assert _DuplicateVerdictV2.__doc__ == DuplicateVerdict.__doc__


# --- the flag decides prompt and schema ---


class Recorder:
    def __init__(self, answer):
        self.answer, self.schema, self.messages = answer, None, None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages, config=None):
        self.messages = messages
        return self.answer


def candidates():
    return [
        CandidateText(
            number=3,
            title="MongoDsn port",
            body="The default MongoDsn injects a port value on mongodb+srv:// URIs.",
            state="closed",
            state_reason="completed",
        )
    ]


def test_v1_by_default(monkeypatch):
    model = Recorder(DuplicateVerdict(duplicate_of=3, related=[], reasoning="x"))
    monkeypatch.setattr(duplicates, "get_chat_groq_model", lambda: model)
    verdict = duplicates.judge_duplicates("t", "b", candidates())
    assert model.schema is DuplicateVerdict and verdict.duplicate_of == 3
    assert model.messages[0][1] == duplicates.SYSTEM_PROMPT


def test_v2_flag_uses_v2_prompt_schema_and_check(monkeypatch):
    monkeypatch.setattr(settings, "duplicates_prompt_version", "duplicates-v2")
    model = Recorder(
        v2(3, "a sentence that is nowhere at all", "nor here either at all")
    )
    monkeypatch.setattr(duplicates, "get_chat_groq_model", lambda: model)
    verdict = duplicates.judge_duplicates("t", "b", candidates())
    assert model.schema is _DuplicateVerdictV2
    assert model.messages[0][1] == duplicates.SYSTEM_PROMPT_V2
    assert verdict.duplicate_of is None and verdict.related == [3]  # demoted


def test_provenance_records_the_active_version(monkeypatch):
    from githubtriage.runs import provenance

    monkeypatch.setattr(settings, "duplicates_prompt_version", "duplicates-v2")
    assert provenance("cli").prompts["duplicates"] == "duplicates-v2"


# --- scoring on the review-corrected key ---


def pred(number, said):
    return VerdictPrediction(
        repo="r",
        number=number,
        run=1,
        duplicate_of=said,
        related=[],
        candidates=[],
        input_tokens=0,
        output_tokens=0,
        latency_s=0,
    )


def test_reviewed_yes_turns_a_false_duplicate_into_a_correct_one():
    review = {(10, 3): "yes"}
    s = score_reviewed([], [pred(10, 3)], review)
    assert (s.correct, s.false_duplicates, s.positives, s.negatives) == (1, 0, 1, 0)


def test_unsure_counts_both_ways():
    review = {(10, 3): "unsure"}
    assert (
        score_reviewed([], [pred(10, 3)], review, unsure_as="no").false_duplicates == 1
    )
    assert score_reviewed([], [pred(10, 3)], review, unsure_as="yes").correct == 1


def test_unreviewed_claim_counts_by_the_original_key():
    s = score_reviewed([], [pred(10, 7)], {(10, 3): "no"})
    assert s.false_duplicates == 1


def test_missing_an_unmarked_duplicate_is_a_miss_not_a_negative():
    s = score_reviewed([], [pred(10, None)], {(10, 3): "yes"})
    assert (s.missed, s.positives, s.negatives) == (1, 1, 0)


def test_other_target_judged_yes_counts_as_correct():
    s = score_reviewed([(5, pred(11, 6))], [], {(11, 6): "yes"})
    assert (s.correct, s.wrong_target) == (1, 0)
