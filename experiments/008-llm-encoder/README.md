# Experiment 008: large models as the text ↔ structure encoder

## Question

Experiment 003 turned templated sentences into structures, so the step from English to structure was trivially perfect and its error was never counted. How well does that step work on sentences a model wrote freely, and does a large model do it better than the rule-based reader in `@nss/core`?

## Method

A round trip through English, with a known structure at the start.

1. **Gold structures.** 180 items over the 487-concept vocabulary and 12 relations, 220 propositions in all.
   - 140 single propositions, up to 12 per relation: 73 as asserted, 36 negated, 31 with the direction reversed. Negated and reversed claims are mostly false ("the river is inside the salmon"), so a reader cannot get them right from world knowledge.
   - 40 two-proposition chains that share a concept (*a → b*, *b → c*), 10 of them with the second proposition negated.
2. **Writers.** Each model gets the structures in notation and writes one natural sentence per item. It is told to phrase things its own way, to keep the direction and the claim as given even when false, and to add nothing.
3. **Readers.** Each model gets only the sentences, the concept list and the relation list, and returns propositions. All nine writer–reader pairs are scored.
4. **Baseline.** The rule-based `parseText` from `@nss/core` reads the same sentences; each phrase it finds is snapped to the nearest vocabulary label in MiniLM space.
5. **Score.** A sentence counts only if the returned set of propositions equals the gold set exactly: concepts, relation, direction and negation.

The models are the locally installed agent CLIs, called headlessly on their own logins (no API key): `claude` (claude-fable-5-2), `codex` (gpt-6-astra, high effort) and `agy` (Gemini, the CLI's default model, which it does not report). Each call runs in an empty directory with tools off or sandboxed; see [`python/nss/agents.py`](../../python/nss/agents.py). Sentences go to the readers in batches of 20.

```sh
uv run python experiments/008-llm-encoder/run.py
```

Every model answer is cached in `cache/`, so this rescoring makes no model calls. Delete `cache/` to run the models again (108 calls). `items.json`, `sentences.json` and `readings.json` hold the gold structures, the 540 sentences and what each reader returned.

## Results

Exact recovery, by reader (rows) and writer (columns), 180 sentences per cell:

| Reader | Claude wrote | Codex wrote | Gemini wrote | All 540 |
|---|---|---|---|---|
| Claude | 98.3% | 96.1% | 97.8% | 97.4% |
| Codex | 98.3% | 96.1% | 97.2% | 97.2% |
| Gemini | 98.3% | 96.7% | 97.8% | 97.6% |
| Rule-based reader | 66.1% | 45.0% | 22.2% | 44.4% |

By kind of item, all writers pooled:

| Reader | Asserted (219) | Negated (108) | Reversed (93) | Two propositions (120) |
|---|---|---|---|---|
| Claude | 100% | 100% | 98.9% | 89.2% |
| Codex | 100% | 100% | 97.8% | 89.2% |
| Gemini | 100% | 100% | 100% | 89.2% |
| Rule-based reader | 54.3% | 25.0% | 64.5% | 28.3% |

- **The model readers made one kind of error.** Of 1,620 readings, 42 were wrong, on 15 sentences, and every one was *causes* read as *produces* or the reverse. No concept, direction or negation errors, no invalid labels, no extra or missing propositions.
- **The error starts with the writer.** Given *electric current causes heat*, the writers wrote "generates heat", "gives off heat", "creates heat". All three readers then returned *produces*. The sentence fits both relations; the relation set does not separate them. Thirteen of the fifteen sentences are in two-proposition items, which is the whole of that column's shortfall: the chains were drawn from asserted triples and *causes heat* is common among them.
- **The readers agree with each other.** All three returned the same structure for 99.6% of sentences, so a majority vote of readers changes nothing (97.4%).
- **Readers follow the text, not their priors.** Reversed and negated claims, most of them false, were recovered as written.
- **The rule-based reader fails on ordinary wording.** It recovered 44% overall and returned nothing for 46 of every 100 propositions. It does best on Claude's sentences, which stay closest to the relation phrases it knows, and worst on Gemini's.

## Follow-up: a rule for *causes* against *produces*

The wording cannot separate the two relations, but the target can. The shared relation set now applies one rule (`normalize_relation` in `python/nss/data.py`): a physical thing that gets made is *produced*; an event, state, quantity or anything else abstract is *caused*. Fourteen asserted triples changed sides under it (*motor produces heat* became *motor causes heat*).

Applying the rule to both the gold structures and the cached readings, with no new model calls, all three model readers recover **540 of 540** sentences exactly. The rule-based reader moves from 44.4% to 45.2%.

This experiment's own inputs are frozen as they were when the models ran: `relations.snapshot.json` and `items.json`. The tables above are the original scores.

## What it means

- For clear, short statements, the English ↔ structure step is not where meaning is lost. A large model can be the encoder, and three unrelated models converge on the same structure.
- The relation inventory was the measured weak point. *causes* and *produces* overlap in wording, and no reader can fix that from the sentence. Defining each by the kind of thing on the target side removes every error seen here.
- The rule-based reader is adequate only for controlled English. The explorer should say that about its text box.

## Limits

- **This is close to a best case.** Sentences average 6.4 words. Every concept label appears as a whole word in 84% of Claude's sentences, 91% of Codex's and 73% of Gemini's, and in 97–99% once plurals and other inflections are counted. Mapping a paraphrased concept onto the vocabulary, long sentences, hedging, quantity and modality are barely tested.
- **Writers and readers are the same three models**, given the same relation list. A sentence one model finds natural is likely to be one the others parse well. Human-written sentences are the real test.
- **No nested phrases.** "The motor is overheating" still has no representation; that needs reified structures first.
- **The readers were told not to read files, not prevented.** Claude ran with its tools off. Codex and Gemini ran sandboxed in an empty directory but could still have read `items.json` elsewhere on disk, and their tool traces were not kept. The errors argue against a leak: where a writer drifted from *causes* to "generates", all three readers followed the sentence and returned *produces*, against the gold answer. A rerun should isolate the files or keep the traces.
- **One run, one sample of 180 items.** Model output is not reproducible; the cache is the record. Codex ran without the user's configuration because one of its hooks was replacing answers, so its model is pinned in `agents.py`.

## Next

1. ~~Fix or merge *causes* and *produces*, then rescore.~~ Done; see the follow-up above.
2. A harder set: sentences taken from real text (manuals, encyclopaedia entries), hand-labelled, with concepts that must be mapped rather than copied.
3. Reified structures, then phrases such as "the motor is overheating because of friction".
