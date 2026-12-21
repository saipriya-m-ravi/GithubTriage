"""Slice 6 module 3: the docs retrieval answer key and its scoring."""

from datetime import UTC, datetime

import pytest

from githubtriage.evaluation.docs_retrieval import (
    DocsQuestion,
    answer_key,
    distinct,
    first_rank,
    is_maintainer,
    mrr,
    normalize_link,
    parse_redirects,
    popularity_ranking,
    recall_at,
    with_splits,
)

REDIRECTS = {
    "usage/models.md": "concepts/models.md",
    "usage/types/custom.md": "concepts/types.md#custom-types",
}
PAGES = {"concepts/models", "concepts/types", "integrations/index", "index"}
WHEN = datetime(2024, 1, 1, tzinfo=UTC)


def comment(body, user="sydney-runkle", assoc="CONTRIBUTOR"):
    return {"user": user, "assoc": assoc, "body": body}


# --- who counts as a maintainer ---


@pytest.mark.parametrize(
    "user, assoc, expected",
    [
        ("sydney-runkle", "CONTRIBUTOR", True),  # left the team: status today lies
        ("someone", "MEMBER", True),
        ("someone", "NONE", False),
        ("someone", "CONTRIBUTOR", False),
    ],
)
def test_is_maintainer_uses_history_not_todays_status(user, assoc, expected):
    assert is_maintainer({"user": user, "assoc": assoc}) is expected


# --- links → snapshot pages ---


def test_parse_redirects_reads_quoted_pairs_only_after_redirect_maps():
    yml = (
        "nav:\n  - 'a.md': 'b.md'\nplugins:\n  - redirects:\n      redirect_maps:\n"
        "        'usage/models.md': 'concepts/models.md'\n"
        "        'usage/types/custom.md': 'concepts/types.md#custom-types'\n"
    )
    assert parse_redirects(yml) == REDIRECTS


@pytest.mark.parametrize(
    "path, expected",
    [
        (
            "latest/concepts/models/#attribute-copies",
            ("concepts/models", "attribute-copies"),
        ),
        ("dev/concepts/models/", ("concepts/models", None)),
        ("2.4/concepts/models/", ("concepts/models", None)),
        ("latest/usage/models/#x", ("concepts/models", "x")),  # redirect keeps anchor
        ("latest/usage/types/custom/", ("concepts/types", "custom-types")),
        ("latest/concepts/types/#as-a-method.", ("concepts/types", "as-a-method")),
        ("latest/", ("index", None)),
        ("1.10/usage/models/", None),  # the V1 docs: not this snapshot
    ],
)
def test_normalize_link(path, expected):
    assert normalize_link(path, REDIRECTS) == expected


# --- the answer key ---


def test_answer_key_keeps_indexed_pages_and_counts_every_exclusion():
    issues = [
        (1, WHEN, "closed"),  # usable: old URL via redirect
        (2, WHEN, "closed"),  # only a non-maintainer linked
        (3, WHEN, "closed"),  # only an API stub
        (4, WHEN, "open"),
        (5, WHEN, "closed"),  # a page gone from the snapshot
    ]
    comments = {
        1: [comment("see https://docs.pydantic.dev/latest/usage/models/#copies")],
        2: [comment("https://docs.pydantic.dev/latest/concepts/models/", "u", "NONE")],
        3: [comment("https://docs.pydantic.dev/latest/api/config/#x")],
        4: [comment("https://docs.pydantic.dev/latest/concepts/models/")],
        5: [comment("https://docs.pydantic.dev/latest/why/")],
    }
    questions, excluded = answer_key("o/r", issues, comments, REDIRECTS, PAGES)
    assert [(q.number, q.gold_pages, q.gold_sections) for q in questions] == [
        (1, ["concepts/models"], ["concepts/models#copies"])
    ]
    assert excluded == {
        "no maintainer docs link": 1,
        "links only to API reference stubs (not indexed)": 1,
        "still open": 1,
        "links only to pages not in the snapshot": 1,
    }


def test_several_links_give_several_gold_pages_once_each():
    comments = {
        1: [
            comment(
                "https://docs.pydantic.dev/latest/concepts/models/ and "
                "https://docs.pydantic.dev/dev/concepts/models/#a and "
                "https://docs.pydantic.dev/latest/api/config/ and "
                "https://docs.pydantic.dev/latest/integrations/"
            )
        ]
    }
    [q], _ = answer_key("o/r", [(1, WHEN, "closed")], comments, REDIRECTS, PAGES)
    assert q.gold_pages == ["concepts/models", "integrations/index"]
    assert q.gold_sections == ["concepts/models#a"]


def test_split_is_frozen_and_balanced():
    qs = [
        DocsQuestion(
            repo="o/r", number=n, created_at=WHEN, gold_pages=["x"], gold_sections=[]
        )
        for n in range(10)
    ]
    first = with_splits(qs)
    assert sum(q.split == "dev" for q in first) == 5
    again = with_splits(qs + [qs[0].model_copy(update={"number": 99})], first)
    assert {q.number: q.split for q in again if q.number < 10} == {
        q.number: q.split for q in first
    }


# --- scoring ---


def test_page_and_section_of_a_source_id():
    from githubtriage.evaluation.docs_retrieval import page_of, section_of

    assert section_of("docs:concepts/models#x~2") == "concepts/models#x"
    assert page_of("docs:concepts/models#x~2") == "concepts/models"
    assert page_of("docs:concepts/models~3") == "concepts/models"


def test_fuse_ids_rewards_both_lists_and_breaks_ties_by_vector_order():
    from githubtriage.docs_index import fuse_ids

    assert fuse_ids(["k1", "both"], ["v1", "both"]) == ["both", "v1", "k1"]


def test_split_pieces_count_once():
    assert distinct(["a", "a", "b", "a", "c"]) == ["a", "b", "c"]


def test_first_rank_recall_and_mrr():
    ranks = [first_rank(["a", "b", "c"], {"b"}), first_rank(["a"], {"z"}), 1]
    assert ranks == [2, None, 1]
    assert recall_at(ranks, 1) == pytest.approx(1 / 3)
    assert recall_at(ranks, 5) == pytest.approx(2 / 3)
    assert mrr(ranks) == pytest.approx((0.5 + 0 + 1) / 3)


def test_popularity_ranking_most_linked_first():
    qs = [
        DocsQuestion(
            repo="o/r", number=n, created_at=WHEN, gold_pages=p, gold_sections=[]
        )
        for n, p in enumerate(
            [["models"], ["models", "types"], ["migration"], ["models"]]
        )
    ]
    assert popularity_ranking(qs) == ["models", "migration", "types"]
