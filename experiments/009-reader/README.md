# Experiment 009 — a small trained sentence → structure reader

**Question.** Experiment 008 showed that large models turn a sentence into an NSS structure almost perfectly. Can a small model be trained to do it, and can it give each concept as a 4-D address instead of an id?

**Short answer.** On model-written sentences, yes: a 27.5M-parameter reader recovers 92% of structures exactly, and reading the concept out as a 4-D address costs about two points against a plain id. On sentences from real books it recovers 12%. What it learned from model-written sentences does not carry to book prose.

## Run

```bash
uv run python experiments/009-reader/corpus.py real        # label book sentences (model calls, cached)
uv run python experiments/009-reader/corpus.py synthetic   # write 15,000 sentences (model calls, cached)
uv run python experiments/009-reader/corpus.py check       # a second model reads back 1,000
uv run python experiments/009-reader/train.py              # three seeds -> results.json
uv run python experiments/009-reader/train.py breakdown    # -> breakdown.json
uv run python experiments/009-reader/train.py no-real      # -> ablation_no_real.json
```

The corpus is in `data/`, so training needs no model calls. The raw model answers are in `.cache/009/`, which is not in the repository; rebuilding the corpus from nothing costs about 900 calls to the `claude`, `codex` and `agy` CLIs. Training takes about four minutes a seed on a laptop GPU.

## Data

| Set | Rows | Where the label comes from |
|---|---|---|
| Synthetic, training | 13,368 | The structure is sampled first; a model writes the sentence |
| Synthetic, development | 497 | Same |
| Synthetic, test | 1,000 | Same |
| Real, "states nothing", training | 725 | All three models returned no proposition |
| Real, two of three agree, training | 375 | The majority reading (221 of them empty), cut to two propositions |
| Real, "states nothing", test | 726 | All three models returned no proposition |
| Real, stated, test | 172 | All three models returned the same structure |
| Experiment 008 sentences, test | 540 | Gold structures from that experiment |

**Synthetic.** Each item is one proposition (70%) or two (30%). About a third of propositions come from the asserted triples and the is-a tree, some turned round; the rest join two random concepts with a random relation, so most claims are false and cannot be guessed from world knowledge. One in five is negated. Each item is written in one of four styles: plain, inverted, wordy, or loose (the concept is paraphrased, not named). Sentences average 11.5 words.

Claude wrote 7,238 sentences, Codex 7,237 and Gemini 525. Gemini was meant to write a third; its quota ran out, and its remaining 4,475 items were handed to the other two.

The same short sentence is sometimes written for two items. 132 training and 3 development sentences that repeat a test sentence word for word (from any test set) were removed, so no test sentence is trained on.

**Synthetic quality.** A model other than the writer read back the 1,000 test sentences and returned the exact gold structure for 97.8% (loose style 92.0%, the other three 99.6% or more). That is the large-model baseline on this test set. The 22 disagreements were not adjudicated: each is a sentence that misstates its structure or a misreading by the second model.

**Real.** 2,045 sentences of 5 to 28 words that mention at least two vocabulary concepts, from five Project Gutenberg science books (listed in `data/real_stats.json`). Claude, Codex and Gemini each labelled all of them.

| Outcome | Sentences | Share |
|---|---|---|
| All three: states nothing the vocabulary and relations can express | 1,451 | 71% |
| All three: the same structure | 172 | 8% |
| Two of three agree | 375 | 18% |
| No two agree, or a label outside the vocabulary | 47 | 2% |

So ordinary expository prose, even when filtered to sentences that mention two concepts, mostly says things a two-concept proposition over 487 concepts cannot hold. Real text could not supply training pairs in any number; it is used as the test, and as examples of "nothing to say".

The 172 stated structures are agreed by three models, not checked by a person. I read all of them: most are sound, and about ten are doubtful (index lines such as "Cooling, by evaporation, 35-36", or stretches such as "air causes pressure"). Two have more than two propositions, which the reader cannot output.

## Reader

`all-MiniLM-L6-v2`, fine-tuned, with two proposition slots read by a two-layer decoder. Each slot gives a relation (or "none"), a negation flag, and a source and a target concept. The same slot vector gives the concept four ways:

| Read-out | Output | Decoded by |
|---|---|---|
| ids | 487-way choice | the choice |
| emb | a 384-d vector | nearest label in MiniLM space |
| bytes | the 4-D address as four 8-bit digits | nearest landmark |
| xyz | the 4-D coordinate, by regression | nearest landmark |

All four are trained together, so they share the encoder and can be compared directly. *causes* and *produces* are settled by the target-type rule in `nss.data.normalize_relation`, for the gold and for every prediction. A sentence counts only if the whole set of propositions is exact.

## Results

Exact structures, mean of three seeds (lowest and highest seed in brackets).

| Test set | ids | emb | bytes | xyz | Rule-based reader | Large model |
|---|---|---|---|---|---|---|
| Synthetic (1,000) | 91.6% (89–96) | 88.6% (86–94) | 89.9% (86–95) | 78.5% (74–87) | 34.5% | 97.8% |
| Experiment 008 (540) | 90.2% (87–94) | 90.0% (87–94) | 89.6% (86–94) | 81.4% (77–89) | 45.2% | 100% |
| Real, stated (172) | 11.8% (9–14) | 10.8% (9–12) | 10.7% (9–12) | 6.4% (5–8) | 4.1% | not measured |
| Real, states nothing (726) | 89.0% | 89.1% | 88.5% | 88.1% | 86.1% | not measured |

The large-model column is a second model's read-back on the synthetic test, and Experiment 008's three readers under the same relation rule. On real text the large models made the labels, so they cannot be scored against them.

Synthetic test, by kind of sentence (ids read-out, with bytes beside it):

| Group | ids | bytes |
|---|---|---|
| One proposition | 96.1% | 94.3% |
| Two propositions | 79.4% | 78.1% |
| Style: plain | 97.8% | 97.8% |
| Style: wordy | 96.0% | 95.9% |
| Style: inverted | 92.8% | 92.3% |
| Style: loose | 79.5% | 73.6% |
| Triples never seen in training | 91.0% | 89.1% |
| Triples seen in training | 92.7% | 91.4% |
| Written by Claude | 90.2% | 88.3% |
| Written by Codex | 93.9% | 92.5% |
| Written by Gemini (42 sentences) | 82.5% | 81.0% |

## What it shows

**A small model learns the task on model-written sentences.** 92% exact against 98% for a large model and 35% for the rule-based reader. It scores within two points on triples it never saw in training (91.0% against 92.7%), so it mostly reads the sentence and does not recall facts. It also holds on Experiment 008's sentences, which came from a different prompt.

**A 4-D address as output is nearly as good as an id.** The address written as four bytes is two points behind the id (89.9% against 91.6%), and the gap is inside the spread between seeds. Regressing the coordinate directly is 13 points behind. The address works here as a second spelling of the id: four digits that the model learns per concept. Nothing in this experiment shows it gaining from the geometry. When the concept is paraphrased (loose style) the id leads by 6 points, which is the place a geometric output should have helped if it were going to.

**It does not carry to real text.** The reader gets 12% of the real stated sentences. The first seed's reader shows how (`breakdown.json`): it returns nothing for 68% of them, returns the exact structure for 9%, and returns something else for the rest. A second run trained on the synthetic sentences alone, with all 1,100 real training sentences left out (`ablation_no_real.json`, one seed), behaves the other way: it returns nothing for only 9% of the real stated sentences and is exact on 15%, and it invents a structure for 88% of the sentences that state nothing. So the real training sentences, 946 of which are labelled empty, make the reader quiet on book prose; neither run reads it well. The comparison is one seed each and removes all real rows at once, so it does not separate the empty ones from the 154 with propositions. Book sentences are longer, mention the concepts in passing, and state the relation indirectly; the synthetic sentences do none of that.

**Two propositions are the weak spot,** 79% against 96% for one, and 62% on Experiment 008's two-proposition sentences, with a wide spread between seeds (48% to 82%).

## Limits

- **The real test is small and model-labelled.** 172 sentences, about ten of them doubtful, from five old science books. A 2-point difference there is two or three sentences.
- **Same family of writers.** The synthetic test and training sentences come from the same three models and the same prompt. Experiment 008's sentences are the only test with a different prompt.
- **Gemini wrote 3.5%** of the synthetic corpus, not a third, and the reader does worst on its sentences.
- **Seeds differ a lot.** One seed reaches 96% on the synthetic test and the other two about 89–90%, and which seed does well changed between two otherwise near-identical runs. Three seeds is too few to pin the mean; read differences of under about three points as noise.
- **File access during labelling.** As in Experiment 008, Codex and Gemini were told not to read files but were not prevented.
- **One reader design.** No comparison of architectures, of training each read-out alone, or of slot counts.

## Next

1. Training sentences that look like real text: have the models write passages, or rewrite book sentences to state a given structure, and train on those.
2. A hand-checked real test set of a few hundred sentences.
3. Train each read-out alone, to see whether the address needs the id head beside it.
4. More than two propositions, and reified structures (a connection whose target is a structure).
