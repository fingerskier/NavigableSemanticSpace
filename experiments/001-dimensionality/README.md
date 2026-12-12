# Experiment 001: dimensional sufficiency

**Question.** How much of a 384-dimensional semantic geometry survives in 2 to 64 dimensions, for concepts the projection has never seen?

**Method.** Fit three projections on the background lexicon, then place the 487 vocabulary concepts with each:

- **random**: an orthonormal random projection, the floor.
- **pca**: principal components, the linear baseline.
- **neural**: an autoencoder (384 → 512 → 256 → *d* → 256 → 512 → 384, tanh bottleneck) trained to reconstruct the embedding and to keep neighbours near, using a stochastic-neighbour loss as in parametric t-SNE.

Coordinates lie in [-1, 1] and are quantised to 8 bits per axis.

**Measures.**

- *kNN recall@10*: of a concept's ten nearest neighbours in 384-d, the share still among its ten nearest in *d* dimensions.
- *Trustworthiness@10*: penalises false neighbours (1.0 is perfect).
- *Spearman*: rank correlation of all pairwise distances.
- *Family P@5*: of the five nearest neighbours, the share that are the concept's parent, child or sibling in the curated tree. The 384-d reference scores 0.325.
- *Domain purity@10*: share of the ten nearest neighbours in the same domain. Reference: 0.400.
- *Round trip*: quantise the address, run the neural decoder, and ask whether the decoded vector is closer to the original word than to any of 20,047 others.

## Results

| dims | method | kNN recall@10 | trustworthiness | Spearman | family P@5 | domain purity | vocabulary collisions |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | random | 0.041 | 0.538 | 0.122 | 0.029 | 0.116 | 7 |
| 2 | pca | 0.071 | 0.646 | 0.284 | 0.067 | 0.178 | 7 |
| 2 | neural | 0.132 | 0.707 | 0.419 | 0.091 | 0.219 | 5 |
| 3 | pca | 0.114 | 0.712 | 0.353 | 0.101 | 0.238 | 0 |
| 3 | neural | 0.200 | 0.783 | 0.421 | 0.149 | 0.305 | 0 |
| **4** | random | 0.062 | 0.594 | 0.163 | 0.037 | 0.121 | 0 |
| **4** | pca | 0.154 | 0.757 | 0.408 | 0.135 | 0.281 | 0 |
| **4** | neural | **0.243** | **0.814** | 0.418 | **0.169** | **0.318** | 0 |
| 8 | pca | 0.262 | 0.846 | 0.482 | 0.182 | 0.328 | 0 |
| 8 | neural | 0.318 | 0.866 | 0.449 | 0.199 | 0.343 | 0 |
| 16 | pca | 0.366 | 0.908 | 0.550 | 0.235 | 0.367 | 0 |
| 16 | neural | 0.375 | 0.906 | 0.510 | 0.226 | 0.375 | 0 |
| 32 | pca | 0.464 | 0.946 | 0.619 | 0.260 | 0.367 | 0 |
| 32 | neural | 0.400 | 0.924 | 0.537 | 0.235 | 0.377 | 0 |
| 64 | pca | 0.538 | 0.957 | 0.672 | 0.267 | 0.334 | 0 |
| 64 | neural | 0.398 | 0.922 | 0.525 | 0.250 | 0.393 | 0 |

Neural round trip through 8-bit addresses and the decoder:

| dims | decoded word is the original (top-1 of 20,047) | cosine to original | lexicon collisions (of 19,560) |
|---:|---:|---:|---:|
| 2 | 1.6% | 0.533 | 5,235 |
| 4 | 4.3% | 0.586 | 22 |
| 8 | 17.7% | 0.653 | 1 |
| 16 | 41.9% | 0.705 | 0 |
| 32 | 67.8% | 0.745 | 0 |
| 64 | 83.4% | 0.777 | 0 |

Full rows, including dimensions 3 and 6 and quantised recall, are in `results.json`.

## Reading

1. **Four dimensions hold addresses, not the geometry.** All 487 concepts get distinct 32-bit addresses, and so do all but 22 of 19,560 background words. But only about one neighbour in four survives, and the curated hierarchy is recovered at half the rate of the reference (0.169 against 0.325).
2. **The learned projection matters most where dimensions are scarce.** At four dimensions it keeps 58% more neighbours than PCA. From 16 dimensions up, PCA is as good or better; this autoencoder was tuned for the low end and its neighbour loss saturates.
3. **Eight-bit quantisation costs nothing.** Recall before and after quantising differs in the third decimal at every dimension. The median nearest-neighbour gap at four dimensions is 30 quantisation steps, so the address space is far from full.
4. **A coordinate alone does not carry the word.** Decoding a 4-d address with the neural decoder recovers the exact word 4% of the time. Reading an address means looking up the nearest landmark in a shared table. The table is the dictionary; the coordinate is an index into it with useful neighbours.

## What this says about the hypothesis

Four dimensions fail as a *global* semantic geometry by the README's own test: local neighbourhoods are mostly not preserved. They succeed as a compact address space with weak but real locality. The README names the fallback: raise the dimensionality or make the space hierarchical. The numbers favour hierarchy. Recall climbs slowly with dimension (0.24 at 4, 0.32 at 8, 0.38 at 16), so each extra axis buys little, while a local space for one domain has far fewer concepts to keep apart. That is Experiment 007.

## Limits

One embedding model, one vocabulary, one random seed per cell. The reference geometry is itself only a proxy for meaning. Single words and short noun phrases only.
