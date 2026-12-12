# Experiment 004: compression, and what coordinates buy

**Questions.** How large is a proposition in each format? And since Experiment 003 showed integer ids are smaller than coordinates, what do coordinates give in return?

## Part A: size of one proposition

Mean over the 284 asserted triples. Tokens are counted with the `cl100k_base` tokenizer as a stand-in for a language model's.

| Format | Example | bytes | tokens |
|---|---|---:|---:|
| Natural language | `friction causes heat` | 23.3 | 4.3 |
| Orthographic shorthand | `frctn css ht` | 13.8 | 6.1 |
| Semantic shorthand | `friction >causes> heat` | 24.6 | 6.5 |
| NSS written as JSON text | `{"l":[[…],[…]],"c":[[0,1,2]]}` | 53.9 | 31.0 |
| NSS binary | 2 counts, 2 addresses, 1 connection | 13.0 | n/a |
| Knowledge-graph ids, bit-packed | 9 + 9 + 4 + 1 bits | 2.9 | n/a |
| Sentence embedding, int8 | | 384 | n/a |
| Sentence embedding, float32 | | 1,536 | n/a |

The shared dictionary (487 labels with addresses, 12 relation templates) is 5,889 bytes. NSS binary saves 10.3 bytes per proposition over English, so the dictionary is repaid after about 570 propositions.

## Part B: lower resolution

Keep only the top *b* bits of each address component (or of an id) and let the receiver take the nearest landmark to the middle of the cell. Chance: cosine 0.264, same family 1.6%, same domain 8.2%.

| Scheme | bits per concept | exact | cosine to original | same family | same domain |
|---|---:|---:|---:|---:|---:|
| 4-d address | 32 | 100% | 1.000 | 100% | 100% |
| 4-d address | 20 | 99.4% | 0.996 | 99.8% | 99.8% |
| 4-d address | 16 | 98.2% | 0.989 | 98.8% | 99.2% |
| 4-d address | 12 | 83.2% | 0.905 | 88.1% | 90.1% |
| 4-d address | 8 | 33.5% | 0.587 | 44.4% | 58.5% |
| 4-d address | 4 | 3.3% | 0.361 | 13.1% | 25.5% |
| Ids in hierarchy order | 9 | 100% | 1.000 | 100% | 100% |
| Ids in hierarchy order | 8 | 50.1% | 0.708 | 93.2% | 97.7% |
| Ids in hierarchy order | 6 | 12.5% | 0.450 | 73.1% | 91.8% |
| Ids in hierarchy order | 4 | 3.3% | 0.345 | 30.4% | 79.5% |
| Ids in random order | 8 | 50.1% | 0.634 | 51.3% | 54.8% |
| Ids in random order | 4 | 3.3% | 0.278 | 5.7% | 10.7% |

## Part C: bit errors

Flip each transmitted bit independently with the given probability; 200 trials per concept.

| Bit error rate | Scheme | exact | cosine to original | same domain |
|---:|---|---:|---:|---:|
| 2% | 4-d address (32 bits) | 81.6% | 0.880 | 86.7% |
| 2% | ids, random order (9 bits) | 83.3% | 0.878 | 84.9% |
| 2% | ids, hierarchy order (9 bits) | 83.3% | 0.884 | 91.1% |
| 10% | 4-d address (32 bits) | 34.7% | 0.562 | 50.4% |
| 10% | ids, random order (9 bits) | 38.7% | 0.549 | 44.6% |
| 10% | ids, hierarchy order (9 bits) | 39.0% | 0.570 | 62.9% |

## Part D: words the dictionary has never seen

3,000 background words, none in the vocabulary. An id scheme cannot send them at all. A coordinate scheme encodes the word, sends four bytes, and the receiver takes the nearest landmark it knows.

| Measure | Value |
|---|---:|
| Cosine between the word and the landmark it decoded to | 0.384 |
| Cosine to the best landmark available (upper bound) | 0.543 |
| Cosine to a random landmark (chance) | 0.239 |
| Decoded landmark is the best available | 13.7% |
| Decoded landmark is among the ten best | 39.1% |

Examples: *means* → meaning, *govern* → government, *motive* → purpose (all the best available); *chapter* → group (best: book); *winter* → tree (best: cold); *mouse* → inside (best: computer).

## Reading

1. **Smaller for machines, larger for language models.** NSS binary is 56% of the bytes of English and under 1% of a float embedding. But a language model reads tokens, and English is already about four tokens per proposition. Every alternative written as text costs more: vowel-stripped shorthand costs 40% more tokens than the sentence it abbreviates, because the tokenizer has whole-word tokens for *friction* and none for *frctn*. NSS as JSON costs seven times more. The README's hope of lower token consumption fails for today's tokenizers; it would need NSS-native tokens (README section 11).
2. **Addresses are over-provisioned.** Sixteen bits per concept recover 98% of landmarks exactly, as Experiment 001's wide gaps predicted. For this vocabulary, 8 bits on each of four axes is twice what is needed.
3. **For known concepts, a well-ordered id beats a coordinate.** Numbering concepts in hierarchy order and dropping low bits gives graceful abstraction, and at equal bits it degrades more gently than the learned 4-d address (8 bits: same family 93% against 44%). That is variable resolution (README section 7) achieved with a tree and no geometry. Under bit errors the three schemes are indistinguishable in exact recovery, and the hierarchy-ordered id is best on domain. Plain binary coordinates are not noise-robust: flipping a high bit jumps across the space.
4. **Coordinates win where ids cannot play: open vocabulary.** A word outside the dictionary still gets an address and decodes to something related, about halfway between chance and the best possible landmark. This is the one measured advantage of geometry over a knowledge graph so far, and it is modest: the right landmark is in the top ten 39% of the time.

## What this says about the hypothesis

Taken with Experiment 003, the picture is: structure carries the proposition; a dictionary carries the vocabulary; coordinates add graceful handling of the unknown, and a space a person can look at. On compression alone, NSS in its current form does not beat a knowledge graph with a well-ordered id table. The README says that if topology adds little beyond knowledge graphs, that should inform direction. The more exact statement from these numbers is the reverse: topology is doing the work, and it is the *geometry* that has yet to justify itself beyond open vocabulary and navigation. Three directions follow:

- **Hierarchical addresses** (Experiment 007): make the high bits of an address name the region, so truncation abstracts the way the id tree does while new words still get placed.
- **Error-tolerant coding** of coordinates (Gray codes, or fewer bits on more axes) if noise robustness is wanted.
- **Measure navigation** (Experiment 005), the benefit this experiment cannot see.

## Limits

Single propositions only; multi-clause structures share landmarks and should compress better. Token counts use one tokenizer. Part D scores against the embedding model that also trained the projection.
