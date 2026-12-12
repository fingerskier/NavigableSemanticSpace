# Experiment 002: explicit, learned and hybrid axes

**Question.** In four dimensions, what is gained and lost by naming the axes?

**Method.** Four spaces, all fitted on the background lexicon and evaluated on the unseen vocabulary:

- **explicit**: four named axes, *concrete*, *dynamic*, *animate*, *positive*. Each is the difference between the mean embeddings of two sets of ten pole words (for example *rock, table, hand…* against *idea, truth, justice…*). The pole words are in [`python/nss/project.py`](../../python/nss/project.py).
- **hybrid**: *concrete* and *animate*, plus the two principal components of whatever those two miss.
- **pca**: four principal components, each stretched to fill its byte range.
- **neural**: the autoencoder from Experiment 001, 400 epochs.

## Results

| space | kNN recall@10 | trustworthiness | Spearman | family P@5 | domain purity |
|---|---:|---:|---:|---:|---:|
| explicit | 0.125 | 0.679 | 0.211 | 0.116 | 0.237 |
| hybrid | 0.145 | 0.723 | 0.269 | 0.124 | 0.263 |
| pca | 0.153 | 0.756 | 0.406 | 0.131 | 0.279 |
| neural | **0.247** | **0.813** | 0.394 | **0.173** | **0.329** |

What sits at the ends of each axis (vocabulary concepts, lowest and highest):

| space | axis | low end | high end |
|---|---|---|---|
| explicit | concrete | meaning, theory, truth, idea, fact, freedom | physical object, wrench, screwdriver, table, plastic, metal |
| explicit | dynamic | frequency, shelf, dependence, structure, rest, strength | process, dance, motion, running, physical process, movement |
| explicit | animate | gear, hardness, steel, aluminum, volume, machine part | person role, human, bird, insect, lizard, dog |
| explicit | positive | enemy, hate, disease, injury, failure, death | love, joy, beauty, peace, transfer, hope |
| pca | pc1 | oak, lake, fungus, hospital, pine, insect | truth, end, failure, lie, reasoning, fact |
| pca | pc4 | authority, nation, judge, opposition, government, law | physical process, lubrication, evaporation, microscope, respiration, physical object |
| neural | n1 | physics, frequency, cognition, time concept, radiation, voltage | train, river, walking, road, lake, swimming |
| neural | n3 | shame, religion, fever, opposition, justice, election | scale, radiation, overheating, falling, temperature, density |

Other measurements:

| Measurement | Value |
|---|---:|
| Share of embedding variance in the four explicit directions | 2.9% |
| Share in the top four principal components | 7.6% |
| Largest cosine between two explicit directions | 0.076 |
| Neural spaces from different seeds: overlap of 10-nearest-neighbour sets (Jaccard) | 0.318 |
| Neural kNN recall, vocabulary unseen in training | 0.247 |
| Neural kNN recall, vocabulary included in training | 0.296 |
| PCA kNN recall, unseen / included | 0.153 / 0.153 |

## Reading

1. **The named axes work as names.** Each puts the expected concepts at its ends, and the four directions are nearly orthogonal. A person can predict roughly where a concept will sit, which no learned axis offers.
2. **They carry little.** Four hand-chosen directions hold 3% of the variance and keep one neighbour in eight. Most of what distinguishes *wrench* from *screwdriver* is not abstractness, dynamism, animacy or valence.
3. **Learned axes are twice as faithful and unreadable.** The neural space keeps twice the neighbours of the explicit one. Its axes have recognisable tendencies (n1 runs from abstract physics to outdoor travel) but no axis has a clean name. PCA's first component is recognisably concrete-to-abstract; the rest are mixtures.
4. **Hybrid lands between, closer to explicit.** Two named axes cost most of the fidelity that two free axes can win back.
5. **Learned spaces are not stable.** Two trainings that differ only in seed agree on 32% of neighbour sets. Addresses from one training are meaningless in another. This is the README's space-alignment and versioning problem, measured: any wire format must carry a space id and version.
6. **Generalisation is good.** Concepts never seen in training are placed nearly as well as concepts that were (0.247 against 0.296). The encoder can address new text without retraining.

## What this says about the hypothesis

The README asks that the project not commit early to universal axes. These results support that, and suggest the choice is per use: named axes for the interface a person steers by, learned axes for the address a machine decodes. A direction worth testing is to keep the learned space as the address and offer named directions as *controls* over it (move toward "more concrete") instead of as coordinates.

## Limits

One choice of four named axes and ten pole words each; other axis sets may do better. "Readable" is judged by eye from the table above, not measured with people.
