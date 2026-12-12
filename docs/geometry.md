# Geometry

## The space

Four dimensions, each coordinate in [-1, 1]. Euclidean distance. Quantised to 8 bits per axis for storage and transmission, giving a 32-bit address written as eight hex digits (`e8cbf89a`).

| Property | Value | Source |
|---|---:|---|
| Addressable positions | 4,294,967,296 | 256⁴ |
| Landmarks | 487 | controlled vocabulary |
| Address collisions among landmarks | 0 | Exp. 001 |
| Collisions among 19,560 background words | 22 | Exp. 001 |
| Median gap to nearest landmark | 30 steps | Exp. 001 |
| Bits per axis actually needed for 98% exact recovery | 4 | Exp. 004 B |
| Neighbours preserved from 384-d (kNN recall@10) | 24% | Exp. 001 |

Quantisation is not the constraint. Recall is the same before and after quantising. The constraint is the number of dimensions.

## Four ways to build it

All four start from the same 384-d sentence embedding and are fitted on a background lexicon of 19,560 words. The explorer can switch between them.

| Space | Axes | How | Neighbours kept | Readable axes |
|---|---|---|---:|---|
| **Learned** | n1–n4 | Autoencoder with a neighbour-preserving loss | 24.7% | No |
| **PCA** | pc1–pc4 | Directions of greatest variance | 15.3% | First one, roughly |
| **Hybrid** | concrete, animate, res1, res2 | Two named, two fitted to the remainder | 14.8% | Two of four |
| **Explicit** | concrete, dynamic, animate, positive | Each axis is the difference between two sets of pole words | 11.6% | Mostly |

### Explicit axes

An axis is defined by twenty words: ten for each end. Its direction in embedding space is the difference of the two means. A concept's coordinate is its projection on that direction, scaled so three standard deviations of the lexicon span the axis. Pole words must not be vocabulary labels, or the vocabulary is no longer held out; the code asserts this. To add or change an axis, edit `EXPLICIT_AXES` in `python/nss/project.py` and re-run the export.

### The learned space

```
384 → 512 → 256 → 4 (tanh)     encoder, shipped to the browser (1.3 MB)
  4 → 256 → 512 → 384          decoder, used only in experiments
```

Trained on two losses: cosine reconstruction of the embedding (with noise the size of one quantisation step added to the code), and a stochastic-neighbour loss that makes points near in 384-d near in 4-d. Details in `fit_neural`.

## Distance

Distance between two addresses is Euclidean, reported in quantisation steps (0 to 510 across the full diagonal). It is comparable within a space and meaningless across spaces.

## Addresses belong to a space version

An address means nothing without the space that issued it. Retraining the learned space with a different seed moves everything: only 32% of neighbour sets survive (Exp. 002). Landmark identity is therefore kept apart from position, as the whitepaper specifies, and the explorer carries a structure across spaces by landmark identity, never by address.

## Resolution

`coarsen(address, bits)` keeps the top bits of each component and returns the centre of the cell. In the learned space this is a blunt instrument: at 2 bits per axis only a third of landmarks survive and the survivors are not systematically the more general concept. The whitepaper's variable resolution needs a space built for it. See Experiment 004 B and the proposal for hierarchical addresses in [review.md](review.md).

## Open

- **Curvature.** Hyperbolic space fits trees in few dimensions. The vocabulary is a tree. Untried.
- **More dimensions.** Recall is 0.32 at 8 and 0.38 at 16; the return per axis is small.
- **Local spaces.** One small space per domain, with far fewer concepts to keep apart. Experiment 007.
