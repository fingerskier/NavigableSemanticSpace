# Review of the whitepaper

Written after building the first laboratory and running Experiments 001 to 004. Numbers cited here are in [`experiments/`](../experiments/README.md).

## Summary

The whitepaper is a sound research plan. Its best property is that it says how it could be wrong, and the first experiments take it up on that. The short version:

- **Structure is confirmed.** Representing a proposition as landmarks and typed, directed connections preserves direction and negation that a single embedding blurs, at a small fraction of the bits (Experiment 003).
- **Four-dimensional global geometry is not.** Four dimensions give every concept a distinct address but keep only about a quarter of its neighbours (Experiment 001).
- **The paper does not yet separate what geometry does from what a dictionary does.** In every measurement so far, a knowledge graph with integer ids matches or beats coordinates (Experiment 004). This is the most important gap, and the paper should confront it directly.

## What the paper gets right

1. **It separates address capacity from semantic capacity** (section 5.2). Experiment 001 bears this out: no collisions among 487 concepts at 32 bits, and 16 bits would do, yet the geometry is coarse.
2. **It refuses to fix the axes early** (section 5.1). Experiment 002 shows a real trade: named axes are mostly readable and hold 3% of the variance; learned axes keep twice the neighbours and have no names.
3. **It separates identity from position** (section 13.1). Two trainings of the same model agree on 32% of neighbour sets, so positions must be free to change under stable identities.
4. **It insists on counting the dictionary** (Experiment 004 in the plan). The dictionary is 5.9 kB and is repaid after about 570 propositions.
5. **It plans for failure** (section 18).

## What to change

### 1. State what coordinates are for

Section 3 contrasts "complex topology in a low-dimensional space" with "individual points in a high-dimensional space". That bundles two ideas:

- **Topology**: meaning as a graph of typed relations. This is the idea of knowledge graphs and AMR, and it works.
- **Low-dimensional geometry**: the nodes have short coordinates.

The experiments confirm the first and find the second idle for known concepts. A reader will ask what an NSS is beyond a knowledge graph whose node ids happen to be coordinates. The measured answers so far:

| Coordinates give | Evidence |
|---|---|
| An address for a concept the dictionary lacks | Partly. 004 D: decodes to a related landmark (cosine 0.38 against 0.24 chance), but a sender holding the dictionary does better by choosing a landmark and sending its id (0.54) |
| An address that needs no dictionary on the sending side | True by construction; value not measured |
| A space a person can look at and move through | Explorer; not yet measured (Experiment 005) |
| Graceful loss of precision | Not shown. A hierarchy-ordered id stays in the right family far more often (004 B) |
| Robustness to noise | Not shown. Ids are slightly better: 39% against 35% exact at 10% bit errors (004 C) |

Suggested revision to section 3: split the hypothesis in two (H1 structure, H2 low-dimensional addressing) and give each its own test. See [theory.md](theory.md).

### 2. A coordinate is an index, not a container

Section 6 says "the coordinates of these landmarks express semantic location". In practice, reading a coordinate means finding the nearest landmark in a shared table; decoding the coordinate alone with a neural decoder recovers the word 4% of the time (001). The coordinate is a lossy, neighbour-preserving *index into a codebook*, in the manner of vector quantisation. Saying so would sharpen sections 5 to 8 and connects NSS to a large literature.

### 3. Token efficiency is not available with today's models

Section 2 and Experiment 004 hope for lower token consumption. Measured: English is already about four tokens per simple proposition; vowel-stripped shorthand costs 40% more tokens, and NSS written as text costs seven times more. Tokenizers are built for English. The paper's own remedy, native NSS tokens (section 11), is the only route, and should be stated as a precondition.

A side effect worth noting for the opening epigraph: the orthographic shorthand it demonstrates is shorter for a human eye and longer for a model.

### 4. Variable resolution has a simpler rival

Section 7 proposes nested subspaces for abstraction. Experiment 004 B shows that numbering concepts in tree order and dropping low bits keeps the receiver in the right family (93% at 8 of 9 bits), where a learned coordinate at equal bits manages 44%. Neither returns the more general concept: truncating *motor*'s id gives *electric motor*. So nested spaces have a baseline to beat on locality and an open field on abstraction. The suggestion that follows is to combine them: let the high bits of an address name the parent region and the low bits be a learned local coordinate, so that a prefix is the abstraction.

### 5. Phrases need structure too

The explorer's sample sentence, "The motor is overheating because of friction", parses as *friction causes [motor is overheating]*. The phrase in brackets is not a landmark. Encoded as one point it lands nearest *voltage*. The right reading is a nested structure: *motor* has-state *overheating*, and that whole is the effect. The data model in section 13.1 has no way for a connection to point at a structure. It needs one (reification, or hyperedges); the open question "can semantic relationships themselves be represented as landmarks?" is the same issue.

### 6. Smaller points

- **Section 12 is missing.** Numbering jumps from 11 to 13. Either a section was dropped (a natural candidate is the communication protocol: context id, space version, wire format) or the rest should be renumbered. Left as is, pending your call.
- **Negation, modality, quantity** appear only under open questions, but Experiment 003 in the plan evaluates them. The wire format currently gives negation one bit per connection; the others have no representation.
- **Boundary** is listed as a candidate atom (section 4) and never used again. Either give it a role (a region of the space, such as a domain or a context) or drop it from the atoms.
- **Evaluation** (section 15) sums five costs with no units. A table of what is measured for each, as in `experiments/README.md`, would make it operational.
- **Prior art** should add vector quantisation, semantic differential, Natural Semantic Metalanguage, structure-mapping theory and knowledge-graph embeddings. See [bibliography.md](bibliography.md).
- Tables and diagrams in the README were not valid Markdown and have been reformatted; no wording was changed.

## Suggested next steps, in order

1. **Experiment 007, hierarchical addresses.** It answers the two weakest results (coarse 4-d geometry; truncation that does not abstract) with one design.
2. **Reified structures** in the data model and wire format, so a connection can take a structure as an end.
3. **Experiment 006, structural analogy**, which uses only topology, the part that works. `shapeSignature` in `@nss/core` is ready for it.
4. **A frontier-model encoder** (text to structure) behind the same interface as the current rule-based reader, to measure real parsing error, which Experiment 003 leaves out.
5. **Experiment 005, navigation**, once the explorer has been used by someone other than its author.
