# Changelog

## [Unreleased]

### Documentation

- README: PyPI, Python, CI and license badges, a related-packages table and PyPI install commands.

## [0.2.0] - 2026-12-12

### Changed

- Claim C3 now uses the unconditional violation share that Learn-then-Test controls
  (abstention counts as no violation); amended after the stage-3 sweep.

### Added

- E6b: a twin-class world whose true ontology needs merges; bidirectional MDL (split and merge,
  temperature-calibrated gains), split-only MDL, no change and unconditional random splitting.
- `leapsim.claims`: pre-registered claim checks C1a–C6b written into results.json.
- `world_kw` on every experiment for sensitivity sweeps.

- E1 reports `intuition_rate` and `hallucination_rate` from the shared epistemic-space `Outcome5` rule.

### Fixed

- Added paired utility-threshold interventions, order-averaged error attribution, and tied-score AUROC.
- Aligned E3 calibration and evaluation, excluded empty admissions from risk, and added risk sweeps.
- Distinguished plurality and majority, tracked distinct knowledge classes, and restored familiarity on retraction.
- Regenerated results with the patched epistemic-space, kledger and epistemic-gate; pins updated.
- Added matched ontology-refinement controls, pinned development dependencies, and emitted strict JSON (schema 2).

### Changed
- Ledger, gates and ensemble aggregation now come from `kledger`, `epistemic-gate` and `duens`;
  `leapsim.ledger` and `leapsim.gates` are thin layers. E1–E6 values are unchanged.
- E5 marks self-admitted claims in the no-verifier condition with verifier `"self"`.

### Added
- E4 reports the estimated error correlation (`error_rho_bar`) and effective ensemble size (`n_eff`).

### Removed
- The heuristic scan gate (superseded by the MAPIE gate).

### Changed (earlier in 0.2.0.dev0)
- Spaces now come from `epistemic-space` (`epispace`); `leapsim.spaces` is a compatibility layer.
- E6 splits the block with the largest BIC gain instead of the first block that passes,
  so results no longer depend on block numbering.
- E3 and E5 use the MAPIE risk-control gate (`MapieGate`).
- src layout, hatchling build.

## [0.1.0] - 2026-12-12

### Added
- Synthetic world, generators, verifier, two-store ledger, gates and experiments E1–E6.
