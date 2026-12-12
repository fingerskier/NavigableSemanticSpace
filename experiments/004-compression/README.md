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

Keep only the top *b* bits of each address component (or of an id) and let the receiver take the nearest landmark to the middle of the cell. *Same family* counts a parent, child or sibling as a hit. *Self or ancestor* counts only the concept itself or something more general, which is what abstraction would mean. Chance: cosine 0.264, same family 1.6%, same domain 8.2%, self or ancestor 0.4%.

| Scheme | bits per concept | exact | cosine to original | same family | same domain | self or ancestor |
|---|---:|---:|---:|---:|---:|---:|
| 4-d address | 32 | 100% | 1.000 | 100% | 100% | 100% |
| 4-d address | 20 | 99.4% | 0.996 | 99.8% | 99.8% | 99.4% |
| 4-d address | 16 | 98.2% | 0.989 | 98.8% | 99.2% | 98.2% |
| 4-d address | 12 | 83.2% | 0.905 | 88.1% | 90.1% | 83.6% |
| 4-d address | 8 | 33.5% | 0.587 | 44.4% | 58.5% | 35.1% |
| 4-d address | 4 | 3.3% | 0.361 | 13.1% | 25.5% | 7.4% |
| Ids in hierarchy order | 9 | 100% | 1.000 | 100% | 100% | 100% |
| Ids in hierarchy order | 8 | 50.1% | 0.708 | 93.2% | 97.7% | 50.1% |
| Ids in hierarchy order | 6 | 12.5% | 0.450 | 73.1% | 91.8% | 16.8% |
| Ids in hierarchy order | 4 | 3.3% | 0.345 | 30.4% | 79.5% | 4.5% |
| Ids in random order | 8 | 50.1% | 0.634 | 51.3% | 54.8% | 50.9% |
| Ids in random order | 4 | 3.3% | 0.278 | 5.7% | 10.7% | 4.5% |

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

3,000 background words, none in the vocabulary. Two senders, both holding the sentence encoder:

- The **coordinate sender** projects the word to 4-d and sends the four-byte address. It needs no landmark table. The receiver takes the nearest landmark.
- The **id sender** also holds the landmark table. It picks the nearest landmark in the full 384-d space and sends that landmark's 9-bit id.

| Measure | Value |
|---|---:|
| Coordinate sender: cosine between the word and the landmark the receiver reads | 0.384 |
| Id sender: cosine between the word and the landmark it chose (the best available) | 0.543 |
| Cosine to a random landmark (chance) | 0.239 |
| Coordinate sender lands on the best available landmark | 13.7% |
| Coordinate sender lands among the ten best | 39.1% |

Coordinate sender, examples: *means* → meaning, *govern* → government, *motive* → purpose (all the best available); *chapter* → group (best: book); *winter* → tree (best: cold); *mouse* → inside (best: computer).

## Reading

1. **Smaller for machines, larger for language models.** NSS binary is 56% of the bytes of English and under 1% of a float embedding. But a language model reads tokens, and English is already about four tokens per proposition. Every alternative written as text costs more: vowel-stripped shorthand costs 40% more tokens than the sentence it abbreviates, because the tokenizer has whole-word tokens for *friction* and none for *frctn*. NSS as JSON costs seven times more. The README's hope of lower token consumption fails for today's tokenizers; it would need NSS-native tokens (README section 11).
2. **Addresses are over-provisioned.** Sixteen bits per concept recover 98% of landmarks exactly, as Experiment 001's wide gaps predicted. For this vocabulary, 8 bits on each of four axes is twice what is needed.
3. **Truncation gives locality, not abstraction, in either scheme.** Dropping low bits of a hierarchy-ordered id keeps the receiver in the right family (93% at 8 of 9 bits) and domain, far better than a learned 4-d address at equal bits (44%). But it does not hand back the more general concept: *self or ancestor* tracks *exact* almost one for one in every scheme. Truncating *motor*'s id by one bit yields its child, *electric motor*. So the variable resolution of README section 7 is not obtained by cutting bits off either kind of address. It needs addresses designed so that a prefix names the parent.
4. **Ids are slightly more robust to bit errors.** At a 10% bit error rate, exact recovery is 34.7% for the 32-bit address and 38.7–39.0% for 9-bit ids: a longer code offers more bits to hit. Mean cosine is about level, and the hierarchy-ordered id is best on domain. Plain binary coordinates are not noise-robust; flipping a high bit jumps across the space.
5. **For unseen words, a sender with the dictionary still does better with an id.** The coordinate sender's result (0.384) is well above chance (0.239), so the address carries real information about a word no dictionary lists. But a sender that holds the landmark table can choose the best landmark directly and send its id, reaching 0.543 in 9 bits. The coordinate's remaining advantage is narrower: the sender needs only the encoder, not the table, and the same four bytes stay valid if the receiver's table later gains a closer landmark. Neither benefit is measured here.

## What this says about the hypothesis

Taken with Experiment 003, the picture is: structure carries the proposition; a dictionary carries the vocabulary; and coordinates, in this flat learned form, have not yet beaten integer identifiers on any measure taken: size, resolution, noise or unseen words. The README says that if topology adds little beyond knowledge graphs, that should inform direction. These numbers say something more specific: topology is doing the work, and it is the *geometry* that has still to justify itself. What remains in its favour is unmeasured: a space a person can look at and move through, and addresses that do not depend on the sender's copy of the dictionary. Three directions follow:

- **Hierarchical addresses** (Experiment 007): make the high bits of an address name the region and the parent, so truncation abstracts, while new words still get placed.
- **Measure navigation** (Experiment 005), the benefit these experiments cannot see.
- **Test dictionary drift**: sender and receiver with different landmark tables, where ids fail outright and coordinates should degrade gently.

## Limits

Single propositions only; multi-clause structures share landmarks and should compress better. Token counts use one tokenizer. Part D scores against the embedding model that also trained the projection. Part C compares codes of different lengths (32 against 9 bits) at the same per-bit error rate; no error-correcting code is applied to either.
