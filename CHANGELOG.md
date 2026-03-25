# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] — 2026-03-24

### Added

- Core decision model: `Decision`, `Option`, `Objective`, `Stakeholder`, `Uncertainty`, `Constraint`
- 7 reasoning agents: Bayesian, GameTheorist, DevilsAdvocate, Adversarial, RiskAssessor, Causal, DomainExpert
- 6 deliberation protocols: StructuredDebate, Delphi, BayesianAggregation, NashBargaining, VCG, MajorityJudgment
- Composable `ProtocolChain` for multi-phase deliberation
- MCTS search engine with UCB1 selection and LLM-guided evaluation
- Decision verification layer: Pareto optimality, consistency, calibration, robustness, dissent
- Audit trail system with event recording, querying, and JSON persistence
- Decision distillation producing executive memos in Markdown
- `Tribunal` orchestrator composing all layers into a single `deliberate()` call
- CLI with `run`, `agents`, `protocols`, and `validate` commands
- Unified LLM client via litellm supporting 100+ providers
- Full type annotations (`py.typed` PEP 561)
- CI pipeline with lint, typecheck, and test across Python 3.11–3.13
- PyPI packaging as `verdict-engine`
