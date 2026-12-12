# Theory

The whitepaper's central hypothesis, restated as separate claims so each can pass or fail alone.

## Claims

| | Claim | Test | Standing |
|---|---|---|---|
| **H1** | *Structure.* A proposition is better represented as landmarks joined by typed, directed connections than as one point. | Exp. 003: recover subject, relation, object and polarity at a fixed bit budget | **Supported.** 100% at 72 bits against 2.5% for a single vector at 72 bits and 54% at 12,288 |
| **H2** | *Low-dimensional addressing.* Landmarks can live in a space of about four dimensions without losing the distinctions that matter. | Exp. 001: neighbour preservation and collisions against a 384-d reference | **Split.** Distinct addresses: yes. Neighbourhoods: about a quarter survive |
| **H3** | *Geometry adds to structure.* Coordinates give something that arbitrary identifiers do not. | Exp. 004: resolution, noise, unseen words, against integer ids | **Not shown.** Ids match or beat coordinates on every measure taken |
| **H4** | *Nameable axes.* A few axes can carry human-readable meaning without ruining the geometry. | Exp. 002 | **Trade-off.** Named axes hold 3% of the variance and keep half the neighbours of learned ones |
| **H5** | *Resolution.* Meaning can be sent at lower precision and degrade toward the more general. | Exp. 004 B | **Not yet.** Truncation gives a nearby concept, not a more general one, for coordinates and ids alike |
| **H6** | *Shape.* Propositions with the same relational form can be recognised as analogous. | Exp. 006 | Untested. Tooling exists |
| **H7** | *Navigation.* People can find concepts and build propositions by moving through the space. | Exp. 005 | Untested. Explorer exists |
| **H8** | *Communication.* Models can exchange NSS structures more cheaply than text. | Exp. 004 A | **No**, with present tokenizers; yes in bytes |

## The decomposition

An NSS message has three parts, and the experiments let each be costed separately.

1. **A dictionary**, shared in advance: landmark labels with their addresses, and the relation types. 5.9 kB for 487 concepts. This is where the vocabulary lives.
2. **A structure**: which landmarks, and how they are connected. Thirteen bytes for one proposition. This is where the proposition lives.
3. **A geometry**: the fact that addresses near each other mean related things. This is what lets a sender address something without consulting the dictionary, and lets a person see the vocabulary laid out.

The first two are a knowledge graph. The third is what NSS adds. It is also the part with the least evidence behind it so far, so it is where the next experiments point.

## A coordinate is an index

Reading an address means finding the nearest landmark in the dictionary. The coordinate does not contain the concept; a neural decoder given only a quantised 4-d coordinate recovers the word 4% of the time (Exp. 001). So an address is best understood as an entry in a codebook, as in vector quantisation, with the extra property that nearby entries are related.

That reframes the design question. It is not "how much meaning fits in four numbers" but "what should be true of a codebook's layout". Candidate properties, each testable:

- **Locality**: neighbours are related. Measured: weak in four dimensions.
- **Prefix abstraction**: dropping low bits yields the more general concept. Measured: absent in the learned space, and absent in a tree-ordered id too, which stays in the right family but returns a sibling or child as often as a parent.
- **Extensibility**: a new concept can be given an address without moving the others. Present, by construction of the encoder.
- **Stability**: addresses survive retraining. Absent (32% neighbour agreement across seeds).

## Why not one high-dimensional point

Sentence embeddings place *A causes B* and *B causes A* at cosine 0.97; for 86% of propositions the nearest other sentence is the reversal (Exp. 003 A). The vector is dominated by what the sentence is about. Roles and polarity are encoded, since a probe finds relation and polarity perfectly, but as small offsets, and they are the first thing lost when the vector is compressed. Structure moves exactly that information out of the geometry and into explicit, cheap symbols.

## Why low dimensions at all

The argument for few dimensions is human, not informational: four numbers can be shown, steered and remembered; 384 cannot. If Experiment 005 finds that people cannot navigate even four dimensions usefully, the case for low-dimensional coordinates has no measured support left, and a hierarchy of small local spaces becomes the stronger design.
