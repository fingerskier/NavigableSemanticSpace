# Experiment 003: one point or a structure

**Question.** Does explicit structure preserve what a single embedding blurs, and at what cost in bits?

**Corpus.** Each of the 284 asserted triples is rendered through its relation template (*friction causes heat*), together with its reversal (*heat causes friction*), its negation (*friction does not cause heat*) and the negated reversal. Symmetric relations have no reversal. 1,066 sentences in all.

## Part A: where a sentence embedding puts minimal pairs

Cosine similarity to the original sentence:

| Compared with | mean | 5th–95th percentile |
|---|---:|---:|
| its reversal | 0.970 | 0.932–0.990 |
| its negation | 0.899 | 0.825–0.974 |
| its negated reversal | 0.874 | 0.805–0.930 |
| an unrelated proposition | 0.091 | −0.052–0.351 |

Nearest neighbour of each original among all other sentences:

| Nearest neighbour is | share |
|---|---:|
| its own reversal | 86.3% |
| its own negation | 13.4% |
| some other proposition | 0.4% |

To the embedding, *A causes B* and *B causes A* are nearly the same point. Direction and polarity are present, but as small offsets beside a large "what is this about" component.

## Part B: reading the structure back out

A probe (one hidden layer of 2,048 units) is trained on 60,000 random propositions over the vocabulary and tested on the 1,066 real ones, none of whose triples appear in training. It must name the subject (1 of 487), relation (1 of 12), object (1 of 487) and polarity. The sentence vector is given at full precision and squeezed to *k* principal components at 8 bits each.

| Representation | bits | exact | subject | relation | object | polarity |
|---|---:|---:|---:|---:|---:|---:|
| Sentence vector, 384 × float32 | 12,288 | 53.7% | 83.4% | 100% | 60.1% | 100% |
| Sentence vector, 128 PCs × 8 bit | 1,024 | 49.5% | 81.9% | 100% | 54.4% | 100% |
| Sentence vector, 64 PCs × 8 bit | 512 | 37.0% | 74.2% | 99.6% | 49.2% | 99.9% |
| Sentence vector, 32 PCs × 8 bit | 256 | 24.8% | 65.7% | 98.3% | 43.4% | 99.3% |
| Sentence vector, 16 PCs × 8 bit | 128 | 10.1% | 47.7% | 89.6% | 36.6% | 97.5% |
| Sentence vector, 9 PCs × 8 bit | 72 | 2.5% | 27.0% | 72.0% | 21.0% | 94.3% |
| Sentence vector, 4 PCs × 8 bit | 32 | 0.0% | 5.4% | 43.3% | 3.7% | 85.1% |
| **NSS structure**: two 4-d 8-bit addresses and a relation byte | **72** | **100%** | 100% | 100% | 100% | 100% |
| Knowledge-graph triple, integer ids | 23 | 100% | 100% | 100% | 100% | 100% |

## Reading

1. **The central hypothesis holds on this task.** At 72 bits a structure of two low-dimensional points and a typed, directed connection is read back exactly. A single point at the same 72 bits is read back 2.5% of the time, and at 170 times the bits, 54%.
2. **The win belongs to structure, not to geometry.** A plain triple of integer ids is also exact, in a third of the bits. Nothing in this experiment needs the landmarks to have coordinates. What the README calls topology does the work; what it calls geometry is, here, idle. Experiment 004 looks for where geometry earns its place.
3. **Who and what blur before which and whether.** The probe reads relation and polarity almost perfectly but confuses which noun is which. That fits Part A: role assignment is the weak dimension of a pooled sentence vector.

## Limits

The comparison is generous to structure in one way and harsh in another. Generous: the sentences are templated, so parsing them into triples is trivial; real language is not, and the encoder's errors are not counted here. Harsh: the probe is one architecture trained on 60,000 examples, so 54% is a lower bound on what the vector contains, not a ceiling. The sentence encoder is small (MiniLM); larger models separate reversals better, though the effect is known to persist. Quantification, temporality and conditionality from the README's list are not yet in the corpus.
