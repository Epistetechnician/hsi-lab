# hsi-lab

[![CI](https://github.com/Epistetechnician/hsi-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Epistetechnician/hsi-lab/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) ![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg) ![Claims: Bounded Local](https://img.shields.io/badge/claims-A2%2FA3%20local%20only-orange.svg)

**Local-first experimental harness testing whether verified synthetic experience, experience codecs, small agent collectives, and adaptive relationship layers improve held-out adaptation at matched cost.**

Every experiment (`E1`–`E10`) runs from a digest-frozen packet with held-out cohorts drawn from an external lock salt, an isolated evaluator receipt, and an independent stdlib-only statistical validator ([`validator/recompute.py`](validator/recompute.py)). Decisions follow a fixed pre-registered rule (`PROMOTE` / `NO_CANDIDATE` / `INCONCLUSIVE`), and negative or null results are first-class.

- **One-Page Summary:** [docs/REPORT.md](docs/REPORT.md) — *what was tested, what held, what did not*
- **Technical Note:** [docs/NOTE.md](docs/NOTE.md) — *Does verified self-training work? Pre-registered experiments, mostly negative*
- **Design & Assurance:** [docs/PRD.md](docs/PRD.md) · [docs/assurance.md](docs/assurance.md) · [docs/spot-check.md](docs/spot-check.md)

> Nothing in this repository has been independently verified by a third party (`A4`). See [Non-Claims](#non-claims).

---

## Headline Findings

All numbers below are backed by committed receipts in [`docs/experiments/`](docs/experiments/) and recompute offline with `python3 scripts/verify_all.py`.

### What Held

| Finding | Evidence | Assurance |
| --- | --- | --- |
| **Typed-event codec beats text at equal bytes (`E1`)** | `+0.640 [0.614, 0.667]` | A3 (4 families) |
| **Fixed agent graph beats single/independent (`E3`); adaptive beats fixed under a cap (`E5`)** | `+0.352`; `+0.421` | A3 (toy worlds) |
| **Verified synthetic data beats unverified replay (`E6-verified`)** | `+0.238 [0.205, 0.270]` (7B); PyTorch/CUDA `+0.109`, `+0.1675` (`E6-torch`) | A3 / A2 |
| **~Half of that gain comes from a larger data pool (`E6-poolctl`)** | Verified minus pool-matched `+0.141 [0.106, 0.177]` | A3 |
| **Model-confidence-only filtering does not help (`E6-noisyver`)** | `+0.024 [-0.010, 0.057]` | A2 |

### What Did Not Hold (or Closed Null)

- **Controlled precision dose-response (`E9`): `NO_CANDIDATE`.** Holding kept-set size fixed at 40, all-correct vs. all-wrong (visible-consistent) synthetic sets differ by `-0.019 [-0.066, 0.028]` with no trend across five precision levels. This weakens the earlier `E6-noisyver` reading that *"precision is what pays"*; no claim that verifier precision itself drives the gain remains supported.
- **Code self-training (`E8` / `E8-rep` / `E8-he` / `E8-7b`): closed (`ADR 0008`).** On `MBPP+` and `HumanEval+` (`423` pooled tasks, 1.5B), running *any* execution filter beats no filter (`+0.062 [0.013, 0.111]`), but stronger tests add nothing over the single shown example (`+0.000 [-0.043, 0.043]`). On `Qwen2.5-7B` (`405` tasks, PyTorch/CUDA), `E8-7b` is a tight null (`-0.0025 [-0.025, 0.020]`).
- **Out-of-distribution rule types (`E6-ood`): `NO_CANDIDATE`.** Effect (`+0.091`) clears the bar, but a diversity guardrail fails.
- **Real-data share (`E10`): `INCONCLUSIVE`.** `50%` vs `0%` synthetic share yields `+0.038 [0.014, 0.062]` against a `+0.05` bar; replicate chain shows `-0.003`.
- **Unverified recursion (`E6`, `E6-llm`, `E6-llmgen`) & relations (`E7`):** No promotion / inconclusive.

### Self-Caught Corrections

- **Verifier audit:** An early verifier described as an *"exact oracle"* was audited to be only 19–43% truly correct on a non-circular probe metric; the study was re-run with the non-circular metric.
- **CUDA nondeterminism:** A3 digest reproduction for `E6-torch` failed (`96/175` aggregates matched exact digests due to GPU nondeterminism) while the conclusion replicated; recorded as a failed A3 in [`docs/decisions/0002-remote-gpu-backend.md`](docs/decisions/0002-remote-gpu-backend.md).

---

## Quick Verification

### 1. Recompute all committed receipts (stdlib only, no install, ~1 min)

```bash
python3 scripts/verify_all.py
```

### 2. Run the full test & lint gate

```bash
uv sync
./scripts/check
```

Individual quality gates:

```bash
uv run ruff check src tests validator
uv run ruff format --check src tests validator
uv run mypy src
uv run pytest                                                                       # model-free
HSI_LLM_TESTS=1 uv run --extra mlx pytest tests/integration/test_llm_backend.py     # requires checkpoint
```

### 3. Inspect a single receipt or watch a run

```bash
python3 -I validator/recompute.py docs/experiments/<X>-receipt.json <packet.frozen.json>
uv run hsi packet new E1 packets/e1-v1.json
uv run hsi watch <run-dir>     # read-only TUI; see docs/watch.md
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`src/hsi/`](src/hsi/) | Core harness: `contracts`, `environment`, `codec`, `collective`, `experience`, `verification`, `learning` (MLX & PyTorch), `evaluation` (`E1`–`E8`), `assurance`, `watch` TUI, and `cli` |
| [`validator/`](validator/) | Independent stdlib-only statistical receipt recomputation (`recompute.py`) |
| [`docs/REPORT.md`](docs/REPORT.md), [`docs/NOTE.md`](docs/NOTE.md) | Reviewer summary and short technical note |
| [`docs/experiments/`](docs/experiments/) | Committed experiment write-ups, receipts, and reproduction records (`E1`–`E10`) |
| [`docs/decisions/`](docs/decisions/) | Architecture & pre-registration ADRs (`0001`–`0009`) |
| [`docs/PRD.md`](docs/PRD.md), [`docs/assurance.md`](docs/assurance.md), [`docs/watch.md`](docs/watch.md) | Product spec, assurance ladder (`A1`–`A4`), and TUI monitor guide |
| [`packets/`](packets/), [`schemas/`](schemas/) | Frozen experiment packets and JSON schemas |
| [`scripts/`](scripts/) | `verify_all.py`, `check`, audit scripts, and packet runners |
| [`tests/`](tests/) | Unit, property (Hypothesis), and integration test suite |

---

## Non-Claims

- No general-intelligence, understanding, novelty, or production-readiness claims.
- Results cover small models (`1.5B`–`7B`), synthetic rule-induction worlds, and two public code benchmarks (`MBPP+`, `HumanEval+`) under supervised fine-tuning rather than RL.
- Run roots and custody lock salts live outside this repository by design.

## License

[MIT](LICENSE)
