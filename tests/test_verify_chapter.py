import textwrap
from pathlib import Path

import pytest

from scripts.verify_chapter import verify_chapter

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


def make_valid_chapter() -> str:
    return textwrap.dedent(
        """
        # Linear Regression

        ## Intuition
        Some intuition text.

        ## The Math
        Formula example.

        **Step 1:** Set up the equation.
        **Step 2:** Solve for the unknown.

        ## Where This Is Used in Machine Learning
        Use cases.

        ## Diagrams

        ```mermaid
        graph TD
          A --> B
        ```

        ```mermaid
        graph TD
          C --> D
        ```

        ## From-Scratch Implementation

        ```python
        def fit(x, y):
            return x + y
        ```

        ## Library Implementation

        ```python
        from sklearn.linear_model import LinearRegression
        ```

        ## Exercises

        1. Conceptual question one?
        2. Conceptual question two?
        3. Conceptual question three?
        4. Coding exercise one.

        ## Key Takeaways
        - Point one.

        ## Further Reading
        - [Calculus](../01-math-foundations/02-calculus.md)
        """
    ).strip() + "\n"


def write_chapter(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "chapter.md"
    p.write_text(content)
    return p


def test_valid_chapter_has_no_violations(tmp_path):
    path = write_chapter(tmp_path, make_valid_chapter())
    assert verify_chapter(str(path)) == []


def test_missing_heading_is_reported(tmp_path):
    content = make_valid_chapter().replace("## Key Takeaways\n- Point one.\n\n", "")
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("## Key Takeaways" in v for v in violations)


def test_missing_h1_title_is_reported(tmp_path):
    content = make_valid_chapter().replace("# Linear Regression\n\n", "")
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("H1 title" in v for v in violations)


def test_too_few_mermaid_blocks_is_reported(tmp_path):
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            ```mermaid
            graph TD
              C --> D
            ```

            """
        ),
        "",
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("mermaid" in v.lower() for v in violations)


def test_missing_step_by_step_math_is_reported(tmp_path):
    content = make_valid_chapter().replace(
        "**Step 1:** Set up the equation.\n**Step 2:** Solve for the unknown.\n", ""
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("step" in v.lower() for v in violations)


def test_missing_python_code_block_is_reported(tmp_path):
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            ```python
            from sklearn.linear_model import LinearRegression
            ```

            """
        ),
        "",
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("python code block" in v.lower() for v in violations)


def test_too_few_exercises_is_reported(tmp_path):
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            1. Conceptual question one?
            2. Conceptual question two?
            3. Conceptual question three?
            4. Coding exercise one.
            """
        ).strip(),
        "1. Only one question?",
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any("exercise" in v.lower() for v in violations)


@pytest.mark.parametrize("heading", REQUIRED_HEADINGS)
def test_each_required_heading_individually_enforced(tmp_path, heading):
    content = make_valid_chapter().replace(heading, "## Renamed Section")
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    assert any(heading in v for v in violations)


def test_missing_python_from_library_implementation(tmp_path):
    """Missing python code block under Library Implementation (but has one under From-Scratch)."""
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            ## Library Implementation

            ```python
            from sklearn.linear_model import LinearRegression
            ```
            """
        ),
        textwrap.dedent(
            """
            ## Library Implementation

            Some explanation without code.
            """
        ),
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    # Should report missing python code block from Library Implementation section
    assert any("Library Implementation" in v for v in violations)


def test_missing_python_from_scratch_implementation(tmp_path):
    """Missing python code block under From-Scratch Implementation."""
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            ## From-Scratch Implementation

            ```python
            def fit(x, y):
                return x + y
            ```
            """
        ),
        textwrap.dedent(
            """
            ## From-Scratch Implementation

            Some explanation without code.
            """
        ),
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    # Should report missing python code block from From-Scratch Implementation section
    assert any("From-Scratch Implementation" in v for v in violations)


def test_missing_coding_exercise(tmp_path):
    """Four purely conceptual exercises with no coding exercise."""
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            1. Conceptual question one?
            2. Conceptual question two?
            3. Conceptual question three?
            4. Coding exercise one.
            """
        ).strip(),
        textwrap.dedent(
            """
            1. Conceptual question one?
            2. Conceptual question two?
            3. Conceptual question three?
            4. Conceptual question four?
            """
        ).strip(),
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    # Should report missing a coding exercise
    assert any("coding exercise" in v.lower() for v in violations)


def test_coding_exercise_with_fence_on_next_line(tmp_path):
    """Four exercises where the fourth (coding) has a code fence on the line after the numbered item.

    This tests the multi-line exercise extraction: the fourth exercise is purely conceptual text
    on its own line, but the code fence is on the following line. The existing regex with
    re.MULTILINE incorrectly stops at the first line break, dropping the fence from the match.
    This test should pass after the fix (indicating that the fence is now properly captured).
    """
    content = make_valid_chapter().replace(
        textwrap.dedent(
            """
            1. Conceptual question one?
            2. Conceptual question two?
            3. Conceptual question three?
            4. Coding exercise one.
            """
        ).strip(),
        textwrap.dedent(
            """
            1. Conceptual question one?
            2. Conceptual question two?
            3. Conceptual question three?
            4. Write a function.
            ```python
            def foo(): pass
            ```
            """
        ).strip(),
    )
    path = write_chapter(tmp_path, content)
    violations = verify_chapter(str(path))
    # Should NOT report missing a coding exercise because the fourth exercise contains a code fence
    assert verify_chapter(str(path)) == []
