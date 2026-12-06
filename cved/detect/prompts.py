"""Translate the GroundingDINO-style prompt syntax into COCO class filters.

The NVIDIA pipeline uses an open-vocabulary detector driven by prompts such as
``"person . car . truck"``. The portable backends here are closed-set COCO
detectors, so the prompt is resolved to a concrete set of class ids. Keeping the
prompt field means the existing API, UI and ``compose.yaml`` continue to work.

Terms that cannot be resolved are reported rather than silently dropped, so an
operator can see that ``"forklift"`` is not something a COCO model can detect.
"""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field

from .base import COCO_CLASSES

logger = logging.getLogger(__name__)

_CANONICAL = {name: index for index, name in enumerate(COCO_CLASSES)}

# Group terms and common synonyms an operator is likely to type.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "people": ("person",),
    "human": ("person",),
    "humans": ("person",),
    "pedestrian": ("person",),
    "pedestrians": ("person",),
    "man": ("person",),
    "woman": ("person",),
    "child": ("person",),
    "intruder": ("person",),
    "worker": ("person",),
    "vehicle": ("car", "truck", "bus", "motorcycle", "bicycle"),
    "vehicles": ("car", "truck", "bus", "motorcycle", "bicycle"),
    "automobile": ("car",),
    "cars": ("car",),
    "van": ("truck",),
    "lorry": ("truck",),
    "trucks": ("truck",),
    "motorbike": ("motorcycle",),
    "motorcycles": ("motorcycle",),
    "bike": ("bicycle",),
    "bikes": ("bicycle",),
    "cyclist": ("bicycle", "person"),
    "bag": ("backpack", "handbag", "suitcase"),
    "luggage": ("backpack", "handbag", "suitcase"),
    "baggage": ("backpack", "handbag", "suitcase"),
    "package": ("backpack", "handbag", "suitcase"),
    "animal": ("dog", "cat", "bird", "horse", "sheep", "cow"),
    "animals": ("dog", "cat", "bird", "horse", "sheep", "cow"),
    "weapon": ("knife", "scissors", "baseball bat"),
    "boats": ("boat",),
    "vessel": ("boat",),
    "ship": ("boat",),
    "aircraft": ("airplane",),
    "plane": ("airplane",),
    "drone": ("airplane", "bird"),
    "phone": ("cell phone",),
    "mobile": ("cell phone",),
}

_WILDCARDS = {"*", "all", "any", "anything", "everything"}

# Prompts arrive dot-separated, but operators also use commas, semicolons and
# newlines, so all of them are accepted as separators.
_SPLIT = re.compile(r"[.,;\n|]+")

DEFAULT_PROMPT = "person . car . truck . bicycle"


@dataclass(slots=True)
class PromptResolution:
    """The outcome of resolving one prompt string."""

    prompt: str
    class_ids: frozenset[int]
    matched: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unresolved: tuple[str, ...] = ()
    wildcard: bool = False

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(COCO_CLASSES[index] for index in sorted(self.class_ids))

    def allows(self, class_id: int) -> bool:
        return self.wildcard or class_id in self.class_ids


def _resolve_term(term: str) -> tuple[str, ...]:
    """Resolve one prompt term to canonical COCO class names."""
    if term in _CANONICAL:
        return (term,)
    if term in _SYNONYMS:
        return _SYNONYMS[term]

    singular = term[:-1] if term.endswith("s") and len(term) > 3 else None
    if singular and singular in _CANONICAL:
        return (singular,)
    if singular and singular in _SYNONYMS:
        return _SYNONYMS[singular]

    # Last resort: tolerate small typos such as "bycicle".
    close = difflib.get_close_matches(term, COCO_CLASSES, n=1, cutoff=0.86)
    if close:
        return (close[0],)
    return ()


def resolve_prompt(prompt: str | None) -> PromptResolution:
    """Resolve a prompt string into a COCO class filter.

    An empty prompt resolves to :data:`DEFAULT_PROMPT`; a wildcard term keeps
    every class.
    """
    raw = (prompt or "").strip()
    if not raw:
        raw = DEFAULT_PROMPT

    terms = [term.strip().lower() for term in _SPLIT.split(raw) if term.strip()]
    if not terms:
        terms = [term.strip().lower() for term in _SPLIT.split(DEFAULT_PROMPT) if term.strip()]

    if any(term in _WILDCARDS for term in terms):
        return PromptResolution(
            prompt=raw,
            class_ids=frozenset(range(len(COCO_CLASSES))),
            matched={"*": COCO_CLASSES},
            wildcard=True,
        )

    class_ids: set[int] = set()
    matched: dict[str, tuple[str, ...]] = {}
    unresolved: list[str] = []

    for term in terms:
        names = _resolve_term(term)
        if not names:
            unresolved.append(term)
            continue
        matched[term] = names
        class_ids.update(_CANONICAL[name] for name in names)

    if unresolved:
        logger.warning(
            "Prompt terms not representable by a COCO detector and ignored: %s",
            ", ".join(sorted(set(unresolved))),
        )

    if not class_ids:
        logger.warning(
            "Prompt %r resolved to no COCO classes; falling back to %r.",
            raw,
            DEFAULT_PROMPT,
        )
        fallback = resolve_prompt(DEFAULT_PROMPT)
        return PromptResolution(
            prompt=raw,
            class_ids=fallback.class_ids,
            matched=fallback.matched,
            unresolved=tuple(unresolved),
        )

    return PromptResolution(
        prompt=raw,
        class_ids=frozenset(class_ids),
        matched=matched,
        unresolved=tuple(unresolved),
    )
