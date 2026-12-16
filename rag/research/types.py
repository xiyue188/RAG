"""Shared, storage-independent inputs for offline comparisons and account research."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    id: str
    version_id: str
    index: int
    text: str
    source: str = ''
    document_id: str = ''


@dataclass(frozen=True)
class Action:
    tool: str
    query: str = ''
    anchor: str = ''


@dataclass(frozen=True)
class Observation:
    passages: tuple[Passage, ...] = ()
    metadata: tuple[dict, ...] = ()
    retrieval: dict | None = None
    incomplete: bool = False


@dataclass(frozen=True)
class Assessment:
    reason: str
    claims: tuple[dict, ...] = ()
    options: tuple[Action, ...] = ()
