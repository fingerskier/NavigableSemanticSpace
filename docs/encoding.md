# Encoding and decoding

How text becomes an NSS structure and comes back.

```
text ──parse──► clauses ──locate──► addresses ──┐
                                                ├─► structure ──► 13+ bytes
                              relation codes ───┘
bytes ──► structure ──resolve──► landmarks ──render──► text
```

## The models

| Stage | Model | Size | Runs in |
|---|---|---|---|
| Sentence encoder | `all-MiniLM-L6-v2`, frozen, mean-pooled, normalised | 23 MB | Python (sentence-transformers); browser (transformers.js) |
| Projection, learned | MLP 384 → 512 → 256 → 4, GELU, tanh | 1.3 MB | Python (torch); browser (`mlpProjector`) |
| Projection, linear | One 384 × 4 matrix per space | about 40 kB each | both |
| Decoder to embedding | MLP 4 → 256 → 512 → 384 | not shipped | Python only, for Experiment 001 |
| Relation reader | Rule-based: relation phrases from `relations.json` | none | `parseText` |
| Decoder to text | Templates from `relations.json` | none | `renderStructure` |

The browser and Python projections are tested against each other: `packages/core/test` checks that the TypeScript encoder lands within one quantisation step of Python on a fixture.

### What is and is not a neural network here

Placing a concept is neural: sentence encoder, then projection. Reading the relation is not: it is a phrase table. That was a deliberate first step. It keeps the encoder inspectable, and the whitepaper's own Experiment 003 corpus is templated. The cost is that only controlled English is understood:

| Input | Result |
|---|---|
| `friction causes heat` | exact |
| `the vaccine does not prevent infection` | exact, negated |
| `friction causes heat; heat causes expansion` | two connections sharing a landmark |
| `heat is not caused by friction` | *friction* does not cause *heat* |
| `the motor is overheating because of friction` | *friction* causes [*motor is overheating*], and the bracketed phrase lands on the nearest landmark, which is *voltage* |
| `despite the heat, the motor ran` | no relation phrase found, so the whole text is located as one concept |

The fourth row is the instructive failure. A phrase that is itself a small proposition should become a nested structure, not a point. See [review.md](review.md), item 5.

### Planned

1. **A frontier model as encoder**, behind the same interface: text in, clauses out. The whitepaper (section 11) expects this. It needs an API key, so it will be optional and off by default in the hosted explorer.
2. **A learned relation classifier** over the sentence embedding, replacing the phrase table. Experiment 003 B shows the relation is recoverable from the vector with near-perfect accuracy, so this is low risk.
3. **A trained decoder** from structure to fluent text, replacing templates.

## Wire format, version 0

```
byte 0         L, number of landmarks      (0–255)
byte 1         C, number of connections    (0–255)
4 × L bytes    landmark addresses, one byte per axis
3 × C bytes    source index, target index, flags
               flags: bit 7 = negated; bits 0–6 = relation code
```

`friction causes heat` in the learned space:

```
02 01  99 71 f6 98  8d 49 ba a1  00 01 02
└L┘└C┘ └ friction ┘ └── heat ──┘ └ 0→1, causes ┘
```

Thirteen bytes, against 20 for the English. Three propositions sharing landmarks cost 2 + 4 × 4 + 3 × 3 = 27 bytes.

### What version 0 leaves out, on purpose

- **Space id and version.** Required before any exchange between two parties; addresses are meaningless without it (Experiment 002). To be added as a header.
- **Context id.** In the data model, not on the wire.
- **Variable resolution.** Addresses are always 8 bits per axis. The explorer estimates the size at lower resolution but does not pack bits.
- **Nesting.** No connection to a structure.

## The dictionary

Sender and receiver must share, for a given space version:

| Item | Size |
|---|---:|
| Landmark labels and addresses (487) | about 5.6 kB |
| Relation codes and templates (12) | about 0.3 kB |
| For free text: the sentence encoder and projection | 24 MB |

A receiver that only reads structures needs the first two rows. Only a sender that encodes arbitrary text needs the models. The dictionary is repaid, in bytes against English, after about 570 propositions (Experiment 004 A).
