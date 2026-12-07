"""Small local entailment checker for categorical, unary propositions.

No commonsense inference, existential import, or assumptions about spelling.
Return None for unsupported or contradictory premises rather than guessing.
"""

from dataclasses import dataclass
from itertools import product
import re


_PROPOSITION = re.compile(
    r"(all|some|no) ([a-z]+) (are not|are|cannot|can) ([a-z]+)",
    re.I | re.ASCII,
)
_TASK = re.compile(
    r"^((?:[^?.!]+\. ){1,4})does it follow that ([^?.!]+)\? answer yes or no only\.?$",
    re.I | re.ASCII,
)


@dataclass(frozen=True)
class Statement:
    exists: bool
    subject: str
    predicate: str
    positive: bool

    def opposite(self) -> "Statement":
        return Statement(not self.exists, self.subject, self.predicate, not self.positive)


def _parse(text: str) -> Statement | None:
    match = _PROPOSITION.fullmatch(text.lower())
    if not match:
        return None
    quantifier, subject, relation, predicate = match.groups()
    if relation in {"can", "cannot"}:
        predicate = "ability:" + predicate
    return Statement(quantifier == "some", subject, predicate,
                     (relation in {"are", "can"}) != (quantifier == "no"))


def _satisfiable(statements: list[Statement], terms: tuple[str, ...]) -> bool:
    universals = [s for s in statements if not s.exists]
    existential = [s for s in statements if s.exists]
    types = []
    for bits in product((False, True), repeat=len(terms)):
        values = dict(zip(terms, bits))
        if all(not values[s.subject] or values[s.predicate] == s.positive for s in universals):
            types.append(values)
    return bool(types) and all(any(values[s.subject] and values[s.predicate] == s.positive
                                  for values in types) for s in existential)


def check_entailment(prompt: str) -> bool | None:
    if len(prompt) > 600:
        return None
    match = _TASK.fullmatch(" ".join(prompt.split()))
    if not match:
        return None
    premises = [_parse(clause) for clause in match[1].strip().rstrip(".").split(". ")]
    conclusion = _parse(match[2])
    if conclusion is None or any(stmt is None for stmt in premises):
        return None
    statements = [stmt for stmt in premises if stmt is not None]
    terms = tuple(sorted({term for s in [*statements, conclusion] for term in (s.subject, s.predicate)}))
    if len(terms) > 8 or not _satisfiable(statements, terms):
        return None
    return not _satisfiable([*statements, conclusion.opposite()], terms)
