"""Structural verifier for machine-learning-book chapter files.

Checks presence of the fixed chapter template only (headings, minimum
Mermaid diagram count, code blocks, step markers, exercise count).
Cannot and does not judge prose quality or technical correctness.
"""
import re
import sys
from pathlib import Path

REQUIRED_HEADINGS = [
    "## Intuition",
    "## The Math",
    "## Where This Is Used in Machine Learning",
    "## Diagrams",
    "## From-Scratch Implementation",
    "## Library Implementation",
    "## Exercises",
    "## Key Takeaways",
    "## Further Reading",
]

MIN_MERMAID_BLOCKS = 2
MIN_EXERCISES = 4


def verify_chapter(path: str) -> list[str]:
    text = Path(path).read_text()
    violations: list[str] = []

    if not re.search(r"^# .+", text, re.MULTILINE):
        violations.append("Missing H1 title (a line starting with '# ').")

    for heading in REQUIRED_HEADINGS:
        if heading not in text:
            violations.append(f"Missing required heading: '{heading}'")

    mermaid_count = len(re.findall(r"```mermaid", text))
    if mermaid_count < MIN_MERMAID_BLOCKS:
        violations.append(
            f"Too few mermaid diagrams: found {mermaid_count}, need at least {MIN_MERMAID_BLOCKS}."
        )

    python_block_count = len(re.findall(r"```python", text))
    if python_block_count < 2:
        violations.append(
            "Missing python code block(s): need at least one under "
            "'From-Scratch Implementation' and one under 'Library Implementation' "
            f"(found {python_block_count} total)."
        )

    if not re.search(r"\*\*Step \d+", text) and not re.search(r"^Step \d+", text, re.MULTILINE):
        violations.append(
            "Missing step-by-step math markers (expected lines like '**Step 1:** ...')."
        )

    exercises_section = re.search(
        r"## Exercises\n(.*?)\n## Key Takeaways", text, re.DOTALL
    )
    exercise_count = 0
    if exercises_section:
        exercise_count = len(re.findall(r"^\d+\.", exercises_section.group(1), re.MULTILINE))
    if exercise_count < MIN_EXERCISES:
        violations.append(
            f"Too few exercises: found {exercise_count}, need at least {MIN_EXERCISES} "
            "(3-5 conceptual + 1-2 coding)."
        )

    return violations


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python scripts/verify_chapter.py <path.md> [<path2.md> ...]")
        return 2

    exit_code = 0
    for path in argv:
        violations = verify_chapter(path)
        if violations:
            exit_code = 1
            print(f"FAIL: {path}")
            for v in violations:
                print(f"  - {v}")
        else:
            print(f"PASS: {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
