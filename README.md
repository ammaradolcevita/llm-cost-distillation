# llm-cost-distillation

[![CI](https://github.com/ammaradolcevita/llm-cost-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/ammaradolcevita/llm-cost-distillation/actions/workflows/ci.yml)

**Can a small open-weight model, fine-tuned on my AI finance agent's own jobs, replace Claude for those jobs — how accurate is it, how much does it save, and from what volume does it pay off?**

> 🚧 Work in progress (December 2026). Results will appear here as each step lands.

## The idea

Production AI systems pay per token. Much of that bill comes from **narrow, repetitive tasks with a checkable right answer**. My [Finance Agent](https://github.com/ammaradolcevita/finance-agent) (a personal expense tracker used through Claude via a remote MCP server) has two of them: answering questions about my spending, and turning chat messages into transactions. A frontier model may be overkill for these. A small open-weight model, **fine-tuned on one task** (distillation), can be cheaper and faster, and it can run on your own hardware.

Self-hosting isn't free either, so this project calculates the **break-even point**: the daily volume above which the fine-tuned small model is cheaper than paying per token.

## Contestants

| # | Model | Runs on |
|---|---|---|
| C1 | Claude (Anthropic) | Anthropic API |
| C2 | Amazon Ergo (1.1T open-weight MoE, released 1 Dec 2026) | Amazon Bedrock |
| C3 | Small open-weight model, as released | Apple M2 Pro laptop, 16 GB (MLX) |
| C3+ | The same small model + 5–10 examples in the prompt | Apple M2 Pro laptop, 16 GB (MLX) |
| C4 | The same small model, LoRA fine-tuned on the task | Apple M2 Pro laptop, 16 GB (MLX) |

## Tasks (all data is synthetic)

- **ASK:** a question about spending (*"how much did I spend on eating out last month?"*, *"what did the Valencia ticket cost?"*) → a query, run on a made-up ledger.
- **RECORD:** a short chat message (*"groceries at Albert Heijn 23,40 yesterday"*) → amount, currency, date, merchant, category, account.

Every case has a known correct answer: code builds the ledger, picks the question and computes the answer first; a model only phrases the message ("labels by construction"). The test set is frozen and never used for training.

## Measured (all by code)

Execution accuracy (ASK) · field accuracy (RECORD) · valid-output rate · latency (p50/p95) · cost per 1,000 requests · break-even volume.

## Project layout

```
src/distill/   the Python package (CLI, config, data generators; later: sandbox, models, runner, scoring)
configs/       settings in YAML: data.yaml (seed, people, months), prices.yaml (USD per 1M tokens)
data/          synthetic train/test sets (.jsonl)
results/       raw model outputs, scores, charts
scripts/       helper scripts (privacy pre-commit guard)
tests/         pytest tests (never call paid APIs)
.github/       CI: lint + format check + tests on every push (no secrets)
```

## Run it

```bash
uv sync                      # install exact package versions from uv.lock
uv run distill --version     # the command-line tool
uv run distill show-config   # print the settings from configs/
uv run distill make-ledgers  # build the 6 fake ledgers (data/ledgers/*.duckdb, seeded, ~2 s)
uv run ruff check .          # lint
uv run pytest                # tests
```

## License

MIT
