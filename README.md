# llm-cost-distillation

**Which narrow, high-volume LLM tasks can move from an expensive closed model to a small fine-tuned open-weight model — how much does it save, and at what volume does it pay off?**

> 🚧 Work in progress (December 2026). Results will appear here as each step lands.

## The idea

Production AI systems pay per token. Much of that bill comes from **narrow, repetitive tasks with a checkable right answer**: sorting a customer email, pulling order details out of a message, parsing an expense. A frontier model is often overkill for these. A small open-weight model, **fine-tuned on one task** (distillation), can be cheaper and faster, and it can run on your own hardware.

Self-hosting isn't free either, so this project calculates the **break-even point**: the daily volume above which the fine-tuned small model is cheaper than paying per token.

## Contestants

| # | Model | Runs on |
|---|---|---|
| C1 | Claude (Anthropic) | Anthropic API |
| C2 | Amazon Ergo (1.1T open-weight MoE, released 1 Dec 2026) | Amazon Bedrock |
| C3 | Small open-weight model, as released | Apple M2 Pro laptop, 16 GB (MLX) |
| C4 | The same small model, LoRA fine-tuned on the task | Apple M2 Pro laptop, 16 GB (MLX) |

## Tasks (all data is synthetic)

- **T1 · Print order intake:** customer email to a print shop → intent, product, quantity, size, paper, finish, deadline.
- **T2 · Expense parsing:** short chat message → amount, currency, date, merchant, category, account.

Every test case has a known correct answer: code picks the answer first, then a model writes a realistic message that says exactly that ("labels by construction"). The test set is frozen and never used for training.

## Measured (all by code)

Field accuracy · fully-correct rate · valid-JSON rate · latency (p50/p95) · cost per 1,000 requests · break-even volume.

## Project layout

```
distill/    the Python package (generator, model adapters, eval runner, scoring)
data/       synthetic train/test sets (.jsonl)
results/    raw model outputs, scores, charts
scripts/    helper scripts (privacy pre-commit guard)
tests/      pytest tests (never call paid APIs)
```

## Run the tests

```bash
uv sync
uv run pytest
```

## License

MIT
