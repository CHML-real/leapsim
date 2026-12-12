# leapsim

Simulation testbed for generative leaps in language models: intuition vs hallucination, sources of error,
uncertainty boundaries, dual ensembles, self-regulated knowledge growth and ontology restructuring.

The world is synthetic and its ground truth is known, so every axis of an answer (truth, grounding, novelty,
confidence, utility) can be measured separately. Results hold for this simulator and its parameters only;
validation on real models is experiment E7 (planned).

## Experiments

| ID | Question | Main output |
| --- | --- | --- |
| E1 | Do intuition and hallucination come from the same leap? | truth–novelty correlation, AUROC of confidence vs grounding |
| E2 | How does error split into world / prompt / model / ontology? | error decomposition by prompt masking |
| E3 | Where are the validity and efficiency boundaries? | gated risk, validated novelty per total cost over leap size |
| E4 | Is agreement among correlated models evidence of truth? | majority vs crossed-ontology ensembles, minority-only truth |
| E5 | Does self-regulation prevent contamination; does knowledge "explode"? | store precision, net value per cost, growth-model fit |
| E6 | Can an MDL gate move a coarse ontology toward the world's partition? | VI trajectory, held-out accuracy |

## Install and run

```bash
pip install -e ".[dev]"     # needs epistemic-space; mapie for the risk-control gate
pytest -q
python run_all.py results   # about 15 s on 2 CPU cores -> results/results.json
```

## Layout

`world` (synthetic world) · `agents` (Generator, Verifier, Outcome) · `experiments` (E1–E6) · `adapters`
(tbg / ecp / sna). Shared pieces come from sibling packages:

| Package | Used for |
| --- | --- |
| [epistemic-space](https://github.com/CHML-real/epistemic-space) | spaces: Fisher–Rao, partition lattice, completeness |
| [kledger](https://github.com/CHML-real/kledger) | two-store ledger with rollback (E5) |
| [epistemic-gate](https://github.com/CHML-real/epistemic-gate) | validity gate (E3, E5), ontology gate (E6) |
| [duens](https://github.com/CHML-real/duens) | ensemble aggregation, minority registry, error correlation (E4) |

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

MIT
