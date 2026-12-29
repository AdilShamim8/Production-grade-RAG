# Licensing Decision Document

**Status:** decision required from the repository owner — **no license has
been applied and none will be applied by the autonomous mission.**

## Current state (verified 2026-12-28)

- GitHub API reports `license: null` for `AdilShamim8/Production-grade-RAG`.
- No `LICENSE` file exists anywhere in the tree.
- The repository is public with 15 stars and links a deployed Streamlit app.

## Why this matters

Without a license, all rights are reserved by default. Nobody else may
legally copy, distribute or build on this code, and describing the
repository as "open source" or "openly licensed" would be false. Several
candidate texts below are permissive/copyleft choices with different
ecosystem effects.

## Options considered

| License | Effect | Typical fit |
|---|---|---|
| MIT | Permissive, short, attribution required, no patent grant text | Most common for developer tools; minimal friction |
| Apache-2.0 | Permissive + explicit patent grant + NOTICE mechanics | Larger projects wanting patent protection |
| BSD-3-Clause | Permissive + non-endorsement clause | Similar to MIT with extra clause |
| GPL-3.0 | Copyleft — derivatives must share source | Enforces openness of derivatives |
| AGPL-3.0 | Copyleft extended to network use | Prevents closed SaaS forks |
| CC-BY-4.0 | For creative/educational content, **not recommended for code** | Docs/corpus, not software |
| (none) | All rights reserved (current state) | Default; blocks reuse |

## Recommendation (for the owner's decision)

**MIT** is the recommended default for this repository's positioning (a
developer-installable RAG engine with a quickstart and public showcase
app): it matches the product goal of being installed and extended with
minimal friction, and it is the dominant license for comparable Python
tooling. If the owner intends to prevent closed-source hosted derivatives,
AGPL-3.0 is the alternative to consider, with the trade-off of reduced
corporate adoption.

## Required owner action

The repository owner must explicitly select a license. Concretely:

1. Choose one of the options above (or another).
2. Add the matching `LICENSE` file at the repository root with the owner's
   name and year.
3. Optionally add `license = { text = "..." }` / classifier to both
   `pyproject.toml` files.

This mission deliberately does **not** apply any license file, does not
add license classifiers, and keeps all README wording neutral until the
owner decides. Any statement in the repository implying open licensing
must be removed or withheld until a license is actually selected.
