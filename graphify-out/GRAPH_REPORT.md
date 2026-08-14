# Graph Report - /Users/tan/dev/knowledge base/Machine Learning  (2026-08-15)

## Corpus Check
- 6 files · ~338,669 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 36 nodes · 65 edges · 14 communities detected
- Extraction: 82% EXTRACTED · 18% INFERRED · 0% AMBIGUOUS · INFERRED: 12 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]
- [[_COMMUNITY_Community 12|Community 12]]
- [[_COMMUNITY_Community 13|Community 13]]

## God Nodes (most connected - your core abstractions)
1. `verify_chapter()` - 14 edges
2. `make_valid_chapter()` - 13 edges
3. `write_chapter()` - 13 edges
4. `test_missing_python_from_library_implementation()` - 5 edges
5. `test_missing_python_from_scratch_implementation()` - 5 edges
6. `test_missing_coding_exercise()` - 5 edges
7. `test_coding_exercise_with_fence_on_next_line()` - 5 edges
8. `test_valid_chapter_has_no_violations()` - 4 edges
9. `test_missing_heading_is_reported()` - 4 edges
10. `test_missing_h1_title_is_reported()` - 4 edges

## Surprising Connections (you probably didn't know these)
- `test_valid_chapter_has_no_violations()` --calls--> `verify_chapter()`  [INFERRED]
  /Users/tan/dev/knowledge base/Machine Learning/tests/test_verify_chapter.py → /Users/tan/dev/knowledge base/Machine Learning/scripts/verify_chapter.py
- `test_missing_heading_is_reported()` --calls--> `verify_chapter()`  [INFERRED]
  /Users/tan/dev/knowledge base/Machine Learning/tests/test_verify_chapter.py → /Users/tan/dev/knowledge base/Machine Learning/scripts/verify_chapter.py
- `test_missing_h1_title_is_reported()` --calls--> `verify_chapter()`  [INFERRED]
  /Users/tan/dev/knowledge base/Machine Learning/tests/test_verify_chapter.py → /Users/tan/dev/knowledge base/Machine Learning/scripts/verify_chapter.py
- `test_too_few_mermaid_blocks_is_reported()` --calls--> `verify_chapter()`  [INFERRED]
  /Users/tan/dev/knowledge base/Machine Learning/tests/test_verify_chapter.py → /Users/tan/dev/knowledge base/Machine Learning/scripts/verify_chapter.py
- `test_missing_step_by_step_math_is_reported()` --calls--> `verify_chapter()`  [INFERRED]
  /Users/tan/dev/knowledge base/Machine Learning/tests/test_verify_chapter.py → /Users/tan/dev/knowledge base/Machine Learning/scripts/verify_chapter.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.47
Nodes (10): make_valid_chapter(), test_each_required_heading_individually_enforced(), test_missing_h1_title_is_reported(), test_missing_heading_is_reported(), test_missing_python_code_block_is_reported(), test_missing_step_by_step_math_is_reported(), test_too_few_exercises_is_reported(), test_too_few_mermaid_blocks_is_reported() (+2 more)

### Community 1 - "Community 1"
Cohesion: 0.4
Nodes (5): Missing python code block under Library Implementation (but has one under From-S, test_missing_python_from_library_implementation(), main(), Structural verifier for machine-learning-book chapter files.  Checks presence of, verify_chapter()

### Community 2 - "Community 2"
Cohesion: 0.7
Nodes (4): convert_chunk(), main(), process_file(), to_latex()

### Community 3 - "Community 3"
Cohesion: 1.0
Nodes (2): Missing python code block under From-Scratch Implementation., test_missing_python_from_scratch_implementation()

### Community 4 - "Community 4"
Cohesion: 1.0
Nodes (2): Four exercises where the fourth (coding) has a code fence on the line after the, test_coding_exercise_with_fence_on_next_line()

### Community 5 - "Community 5"
Cohesion: 1.0
Nodes (2): Four purely conceptual exercises with no coding exercise., test_missing_coding_exercise()

### Community 6 - "Community 6"
Cohesion: 1.0
Nodes (0): 

### Community 7 - "Community 7"
Cohesion: 1.0
Nodes (0): 

### Community 8 - "Community 8"
Cohesion: 1.0
Nodes (0): 

### Community 9 - "Community 9"
Cohesion: 1.0
Nodes (1): Structural verifier for machine-learning-book chapter files. Checks presence of…

### Community 10 - "Community 10"
Cohesion: 1.0
Nodes (1): Missing python code block under Library Implementation (but has one under From-…

### Community 11 - "Community 11"
Cohesion: 1.0
Nodes (1): Missing python code block under From-Scratch Implementation.

### Community 12 - "Community 12"
Cohesion: 1.0
Nodes (1): Four purely conceptual exercises with no coding exercise.

### Community 13 - "Community 13"
Cohesion: 1.0
Nodes (1): Four exercises where the fourth (coding) has a code fence on the line after the…

## Knowledge Gaps
- **10 isolated node(s):** `Missing python code block under Library Implementation (but has one under From-S`, `Missing python code block under From-Scratch Implementation.`, `Four purely conceptual exercises with no coding exercise.`, `Four exercises where the fourth (coding) has a code fence on the line after the`, `Structural verifier for machine-learning-book chapter files.  Checks presence of` (+5 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 3`** (2 nodes): `Missing python code block under From-Scratch Implementation.`, `test_missing_python_from_scratch_implementation()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 4`** (2 nodes): `Four exercises where the fourth (coding) has a code fence on the line after the`, `test_coding_exercise_with_fence_on_next_line()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 5`** (2 nodes): `Four purely conceptual exercises with no coding exercise.`, `test_missing_coding_exercise()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 6`** (1 nodes): `scratch_test25.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 7`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 8`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 9`** (1 nodes): `Structural verifier for machine-learning-book chapter files. Checks presence of…`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 10`** (1 nodes): `Missing python code block under Library Implementation (but has one under From-…`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 11`** (1 nodes): `Missing python code block under From-Scratch Implementation.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 12`** (1 nodes): `Four purely conceptual exercises with no coding exercise.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 13`** (1 nodes): `Four exercises where the fourth (coding) has a code fence on the line after the…`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `verify_chapter()` connect `Community 1` to `Community 0`, `Community 3`, `Community 4`, `Community 5`?**
  _High betweenness centrality (0.145) - this node is a cross-community bridge._
- **Why does `make_valid_chapter()` connect `Community 0` to `Community 1`, `Community 3`, `Community 4`, `Community 5`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Why does `write_chapter()` connect `Community 0` to `Community 1`, `Community 3`, `Community 4`, `Community 5`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `verify_chapter()` (e.g. with `test_valid_chapter_has_no_violations()` and `test_missing_heading_is_reported()`) actually correct?**
  _`verify_chapter()` has 12 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Missing python code block under Library Implementation (but has one under From-S`, `Missing python code block under From-Scratch Implementation.`, `Four purely conceptual exercises with no coding exercise.` to the rest of the system?**
  _10 weakly-connected nodes found - possible documentation gaps or missing edges._