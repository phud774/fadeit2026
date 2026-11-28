"""Shared-task label taxonomy (direct parents, matching the supplied evaluator)."""

LABELS = (
    "Ad-hominem", "Appeal-to-authority", "Appeal-to-emotion",
    "Causal-oversimplification", "Cherry-picking", "Circular-reasoning",
    "Doubt", "Evading-the-burden-of-proof", "False-analogy",
    "False-dilemma", "Flag-waving", "Hasty-generalization",
    "Loaded-language", "Name-calling-or-labelling", "Red-herring",
    "Slippery-slope", "Slogan", "Strawman",
    "Thought-terminating-cliches", "Vagueness",
)
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
PARENTS = {
    "Ad-hominem": ("Red-herring",),
    "Appeal-to-authority": ("Red-herring",),
    "Appeal-to-emotion": ("Red-herring",),
    "Causal-oversimplification": ("Hasty-generalization",),
    "Cherry-picking": ("Hasty-generalization", "Red-herring"),
    "Circular-reasoning": ("Causal-oversimplification",),
    "Doubt": ("Ad-hominem",),
    "Evading-the-burden-of-proof": (),
    "False-analogy": ("Red-herring",),
    "False-dilemma": ("Hasty-generalization",),
    "Flag-waving": ("Appeal-to-emotion",),
    "Hasty-generalization": (),
    "Loaded-language": ("Appeal-to-emotion",),
    "Name-calling-or-labelling": ("Ad-hominem",),
    "Red-herring": (),
    "Slippery-slope": ("Hasty-generalization",),
    "Slogan": ("Appeal-to-emotion",),
    "Strawman": ("Red-herring",),
    "Thought-terminating-cliches": ("Appeal-to-emotion", "Hasty-generalization"),
    "Vagueness": ("Evading-the-burden-of-proof", "Hasty-generalization"),
}


def propagate(labels: set[str], confidence_floor: float) -> list[float]:
    """Set direct parents to at least lambda; no transitive propagation."""
    if not 0 <= confidence_floor <= 1:
        raise ValueError("confidence_floor must be between 0 and 1")
    target = [float(name in labels) for name in LABELS]
    for child in labels:
        for parent in PARENTS[child]:
            index = LABEL_TO_ID[parent]
            target[index] = max(target[index], confidence_floor)
    return target


def label_credit(predicted: str, gold: str, soft: bool) -> float:
    if predicted == gold:
        return 1.0
    return 0.5 if soft and predicted in PARENTS[gold] else 0.0
