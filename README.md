# leapsim

[![PyPI](https://img.shields.io/pypi/v/leapsim)](https://pypi.org/project/leapsim/) [![Python](https://img.shields.io/pypi/pyversions/leapsim)](https://pypi.org/project/leapsim/) [![CI](https://github.com/CHML-real/leapsim/actions/workflows/ci.yml/badge.svg)](https://github.com/CHML-real/leapsim/actions/workflows/ci.yml) [![License: CHML Restricted](https://img.shields.io/badge/license-CHML%20Restricted-red.svg)](LICENSE)

Simulation testbed for generative leaps in language models: intuition vs hallucination, sources of error,
uncertainty boundaries, dual ensembles, self-regulated knowledge growth and ontology restructuring.

The world is synthetic and its ground truth is known, so every axis of an answer (truth, grounding, novelty,
confidence, utility) can be measured separately. Results hold for this simulator and its parameters only;
validation on real models is experiment E7 (planned).

## Experiments

| ID | Question | Main output |
| --- | --- | --- |
| E1 | When does a generative leap lose task value? | Paired crossings of an expected-utility boundary under prompt masking and model error |
| E2 | How does error split into world / prompt / model / ontology? | World baseline and order-averaged contributions of three interventions |
| E3 | Where are the validity and efficiency boundaries? | Coverage, conditional and pooled risk, and cost efficiency across temperature and risk targets |
| E4 | Is agreement among correlated models evidence of truth? | Unanimity, strict-majority accuracy and coverage, plurality with neutral ties, and minority coverage |
| E5 | Does self-regulation prevent contamination and grow knowledge? | Store precision, distinct correct novel classes, claim counts, and net claims per cost |
| E6 | Does the MDL gate improve ontology refinement? | VI and held-out accuracy vs no refinement, random budget-matched refinement, and unconditional refinement |

E1 defines usefulness as positive expected task utility relative to abstention.
A correct known answer earns 1, a correct novel answer earns 2, and a false answer costs 1 by default.
The simulator uses the full-context answer law to score candidates after generation. Prompt masking
and model error are crossed on matched queries and sampling uniforms.

E1 also reports `intuition_rate` and `hallucination_rate` with the shared `Outcome5` rule from
epistemic-space: intuition is a true novel answer, hallucination a false answer with model confidence at
least 0.5. Labels are assigned after generation from realised correctness and never feed back into sampling.

E3 calibrates one candidate per prompt using noisy evaluator labels and the simulator's known error
rates. It applies the same selection rule in calibration and evaluation. Risk is conditional on
admission. Efficiency includes calibration and test generation and verification. The sampled
efficiency peak is reported with a paired-interval check across seeds.

E5 counts active correct novel claims and distinct correct novel classes separately. Retraction
subtracts the claim's historical contribution and rebuilds familiarity from active claims. Later
training rounds are not replayed. The rolling gate uses independent exploration draws for
calibration and is assessed empirically under drift. E6 uses four policies on matched data.
The same-budget control tests whether MDL improves the choice of which groups to split.

## Install and run

```bash
python -m pip install leapsim             # experiments E1–E6b and the claim checks
python -m pip install "leapsim[chml]"     # optional exporters to tbg, ecp and sna
```

To reproduce `results/results.json`, use the pinned development setup from the repository root:

```bash
python -m pip install -r requirements-dev.txt   # sibling packages at their v0.1.1 commits
python -m pytest -q
python run_all.py results
```

The runner writes standard JSON with schema version 2. Undefined statistics and unavailable thresholds
are represented by null. Default runs use five seeds and E3 risk targets 0.4, 0.5 and 0.6.
Use the --seeds 30 option for a larger run.

## Layout

`world` (synthetic world) · `agents` (Generator, Verifier, Outcome) · `experiments` (E1–E6) · `adapters`
(tbg / ecp / sna). Shared pieces come from sibling packages:

| Package | Used for |
| --- | --- |
| [epistemic-space](https://github.com/CHML-real/epistemic-space) | spaces: Fisher–Rao, partition lattice, completeness |
| [kledger](https://github.com/CHML-real/kledger) | two-store ledger with rollback (E5) |
| [epistemic-gate](https://github.com/CHML-real/epistemic-gate) | validity gate (E3, E5), ontology gate (E6) |
| [duens](https://github.com/CHML-real/duens) | ensemble aggregation, minority registry, error correlation (E4) |

## Related packages

| Package | Role |
| --- | --- |
| [epistemic-space](https://pypi.org/project/epistemic-space/) | shared types: predictive simplex, partition lattice, prompt lattice, five-axis outcome, cost ledger |
| [kledger](https://pypi.org/project/kledger/) | two-store knowledge ledger with an append-only event log |
| [epistemic-gate](https://pypi.org/project/epistemic-gate/) | validity gate, efficiency frontier and ontology gate on a MAPIE backend |
| [duens](https://pypi.org/project/duens/) | dual ensembles, error-correlation estimates and minority hypotheses |
| **leapsim** (this package) | simulation testbed built on the four packages above |
| [leapsim-bench](https://github.com/CHML-real/leapsim-bench) | benchmark runs; results also on [Hugging Face](https://huggingface.co/datasets/CHML-real/leapsim-bench) |

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

CHML Restricted License (Korea Exclusion) v1.0 — see [LICENSE](LICENSE).
Use by nationals and legal entities of the Republic of Korea is not permitted, except for the author, Chaemun Lee (이채문).
Versions released before 2026-12-17 remain under the MIT License.
