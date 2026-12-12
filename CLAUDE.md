# leapsim — working rules

- Package code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean): design.md, experiments.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Hard rules:
  - Fixed seeds. Any change that alters results/results.json must be recorded in decisions.md with the reason.
  - Report planned / executed / validated separately. Synthetic results are never called validated.
  - Agents never see oracle quantities (truth, grounding) when deciding; only metrics use them.
  - Shared types come from epistemic-space; do not re-implement them here.
- Commits are authored by Chaemun Lee; Claude is added only as `Co-authored-by`.
- Release order: commit → push → tag → GitHub Release → TestPyPI → PyPI.
  Bump the version in both pyproject.toml and src/leapsim/__init__.py.
