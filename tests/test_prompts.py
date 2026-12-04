"""Prompt resolution from the GroundingDINO-style syntax to COCO classes."""

from __future__ import annotations

import pytest

from cved.detect.base import COCO_CLASSES
from cved.detect.prompts import DEFAULT_PROMPT, resolve_prompt


def test_dot_separated_prompt_resolves_exact_classes() -> None:
    result = resolve_prompt("person . car . truck")
    assert set(result.class_names) == {"person", "car", "truck"}
    assert result.unresolved == ()
    assert not result.wildcard


@pytest.mark.parametrize("separator", [".", ",", ";", "\n", "|"])
def test_alternative_separators_are_accepted(separator: str) -> None:
    result = resolve_prompt(f"person {separator} car")
    assert set(result.class_names) == {"person", "car"}


def test_group_synonym_expands_to_several_classes() -> None:
    result = resolve_prompt("vehicle")
    assert {"car", "truck", "bus", "motorcycle", "bicycle"} <= set(result.class_names)


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("people", "person"),
        ("pedestrian", "person"),
        ("cars", "car"),
        ("motorbike", "motorcycle"),
        ("ship", "boat"),
        ("phone", "cell phone"),
    ],
)
def test_common_synonyms_and_plurals(term: str, expected: str) -> None:
    assert expected in resolve_prompt(term).class_names


def test_typo_is_tolerated() -> None:
    assert "bicycle" in resolve_prompt("bycicle").class_names


def test_unresolvable_term_is_reported_not_silently_dropped() -> None:
    """An operator must be able to see that a term cannot ever match."""
    result = resolve_prompt("person . forklift")
    assert "person" in result.class_names
    assert "forklift" in result.unresolved


def test_prompt_with_no_resolvable_terms_falls_back() -> None:
    result = resolve_prompt("forklift . pallet jack")
    assert set(result.class_names) == set(resolve_prompt(DEFAULT_PROMPT).class_names)
    assert set(result.unresolved) == {"forklift", "pallet jack"}


@pytest.mark.parametrize("wildcard", ["*", "all", "any", "anything", "everything"])
def test_wildcard_allows_every_class(wildcard: str) -> None:
    result = resolve_prompt(wildcard)
    assert result.wildcard
    assert len(result.class_names) == len(COCO_CLASSES)
    assert all(result.allows(index) for index in range(len(COCO_CLASSES)))


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_empty_prompt_uses_the_default(empty: str | None) -> None:
    result = resolve_prompt(empty)
    assert set(result.class_names) == set(resolve_prompt(DEFAULT_PROMPT).class_names)


def test_allows_rejects_classes_outside_the_prompt() -> None:
    result = resolve_prompt("person")
    person_id = COCO_CLASSES.index("person")
    car_id = COCO_CLASSES.index("car")
    assert result.allows(person_id)
    assert not result.allows(car_id)


def test_case_and_whitespace_are_insensitive() -> None:
    assert set(resolve_prompt("  PERSON  .  Car ").class_names) == {"person", "car"}
