# Experiments

Each experiment is one script. It writes `results.json` beside itself; the `README.md` beside it says what was asked, what came back and what it means.

```sh
uv sync                                              # once: Python 3.12, torch, sentence-transformers
uv run python experiments/001-dimensionality/run.py
uv run python experiments/002-axes/run.py
uv run python experiments/003-compositionality/run.py
uv run python experiments/004-compression/run.py
uv run python experiments/008-llm-encoder/run.py     # rescored from cached model answers; no model calls
uv run python experiments/009-reader/train.py        # trains on the corpus in data/; no model calls
uv run python -m nss.export                          # refresh the explorer's data
```

Embeddings, the WordNet lexicon and the trained 4-D model are cached in `.cache/`. Delete it to start clean. The neural projections are trained on a GPU when one is present; GPU arithmetic is not bit-reproducible, so expect the third decimal to move between runs.

## Shared setup

| Piece | Choice |
|---|---|
| Reference geometry | `all-MiniLM-L6-v2` sentence embeddings, 384 dimensions, cosine distance |
| Controlled vocabulary | 487 hand-curated concepts in an is-a tree, [`datasets/vocabulary/concepts.txt`](../datasets/vocabulary/concepts.txt) |
| Relations | 12 relation types, 284 asserted triples, [`datasets/vocabulary/`](../datasets/vocabulary) |
| Background lexicon | The 19,560 most frequent WordNet lemmas, with every vocabulary label removed |
| Fitting | Every projection is fitted on the background lexicon only. The vocabulary is never seen in training unless a row says so. |

## Status

| # | Question | Status | One-line result |
|---|---|---|---|
| [001](001-dimensionality/README.md) | How many dimensions does the geometry need? | First pass done | Four dimensions keep about a quarter of each concept's neighbours. No collisions, but the geometry is coarse. |
| [002](002-axes/README.md) | Explicit, learned or hybrid axes? | First pass done | Named axes are mostly readable and hold 3% of the variance. Learned axes keep twice the neighbours and cannot be named. |
| [003](003-compositionality/README.md) | One point or a structure? | First pass done | A sentence vector's nearest neighbour is its own reversal 86% of the time. A 72-bit structure decodes exactly. |
| [004](004-compression/README.md) | Is it smaller, and what do coordinates buy over ids? | First pass done | Smaller in bytes, larger in LLM tokens. Coordinates have not yet beaten integer ids on any measure. |
| 005 | Can people navigate it? | Not started | Needs the explorer in front of users. |
| 006 | Does shape find analogies? | Not started | `shapeSignature` in `@nss/core` is the first tool for it. |
| 007 | Do nested spaces help? | Not started | 001 and 004 are the motivation. |
| [008](008-llm-encoder/README.md) | Can a large model be the text ↔ structure encoder? | First pass done | Claude, Codex and Gemini each recover 97% of structures from each other's sentences; the rule-based reader recovers 44%. Every model error is *causes* against *produces*. |
| [009](009-reader/README.md) | Can a small model be trained as the reader, and output 4-D addresses? | First pass done | A 27.5M-parameter reader recovers 92% of structures from model-written sentences, 90% when it outputs the 4-D address, and 12% from real book sentences. |
