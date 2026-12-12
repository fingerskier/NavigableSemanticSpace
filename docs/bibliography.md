# Bibliography

Grouped by the claim each bears on. Entries marked ★ are in the whitepaper's own list. "Established" means the cited work shows it; "NSS hypothesis" marks what this project still has to show.

## Meaning as geometry

- ★ Gärdenfors, P. (2000). *Conceptual Spaces: The Geometry of Thought.* MIT Press. Concepts as regions in spaces whose dimensions are qualities. The closest ancestor of explicit axes.
- Osgood, C., Suci, G., Tannenbaum, P. (1957). *The Measurement of Meaning.* University of Illinois Press. The semantic differential: three recurring dimensions (evaluation, potency, activity) from human ratings. Precedent for a small number of named axes, and for how little they capture.
- Mikolov, T. et al. (2013). Distributed representations of words and phrases and their compositionality. *NeurIPS.* Directions in embedding space carry relations.
- Reimers, N., Gurevych, I. (2019). Sentence-BERT. *EMNLP.* The family of sentence encoder used as the reference geometry here.
- Grand, G., Blank, I., Pereira, F., Fedorenko, E. (2022). Semantic projection recovers rich human knowledge of multiple object features from word embeddings. *Nature Human Behaviour.* Projecting onto a line between pole words recovers human judgments: the method behind the explicit axes.
- Ethayarajh, K. (2019). How contextual are contextualized word representations? *EMNLP.* Embedding spaces are anisotropic; a few directions dominate.

## Low dimensions

- van der Maaten, L., Hinton, G. (2008). Visualizing data using t-SNE. *JMLR.*
- van der Maaten, L. (2009). Learning a parametric embedding by preserving local structure. *AISTATS.* The parametric form, so unseen points can be placed; the learned space follows it.
- McInnes, L., Healy, J., Melville, J. (2018). UMAP. arXiv:1802.03426.
- Venna, J., Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods. *ICANN.* Trustworthiness and continuity, the measures in Experiment 001.
- ★ Nickel, M., Kiela, D. (2017). Poincaré embeddings for learning hierarchical representations. *NeurIPS.* Trees fit in very few hyperbolic dimensions. Directly relevant to the weak result for flat four dimensions; untried here.

*Established:* neighbourhoods can be kept approximately in two or three dimensions for display. *NSS hypothesis:* that four dimensions suffice as a working address space. Experiment 001 says: for addresses yes, for geometry no.

## Meaning as structure

- ★ Banarescu, L. et al. (2013). Abstract Meaning Representation for sembanking. *LAW.* Sentences as rooted, typed graphs. NSS structures are a small subset.
- Miller, G. (1995). WordNet: a lexical database for English. *CACM.* Source of the background lexicon and the model for the is-a tree.
- Speer, R., Chin, J., Havasi, C. (2017). ConceptNet 5.5. *AAAI.* Common-sense relations of the kind in `triples.tsv`.
- Bordes, A. et al. (2013). Translating embeddings for modeling multi-relational data. *NeurIPS.* Relations as translations between entity vectors: one answer to "when is a connection a geometric transformation?"
- Gentner, D. (1983). Structure-mapping: a theoretical framework for analogy. *Cognitive Science.* Analogy as shared relational structure. The theory behind Experiment 006.
- Weisfeiler, B., Leman, A. (1968). The reduction of a graph to canonical form. The refinement used by `shapeSignature`.

*Established:* graphs preserve role and direction. *NSS hypothesis:* that giving the nodes coordinates adds something. Experiments 003 and 004 say: not yet, beyond unseen words.

## Composition in vectors

- ★ Kanerva, P. (2009). Hyperdimensional computing. *Cognitive Computation.*
- Plate, T. (1995). Holographic reduced representations. *IEEE Trans. Neural Networks.*
- Smolensky, P. (1990). Tensor product variable binding. *Artificial Intelligence.*

These bind roles to fillers inside one high-dimensional vector. NSS takes the opposite route: keep the binding explicit and the vectors small. Experiment 003 B is a comparison with the unstructured version of that idea.

## Compression and codes

- ★ Shannon, C. (1948). A mathematical theory of communication. *Bell System Technical Journal.*
- van den Oord, A., Vinyals, O., Kavukcuoglu, K. (2017). Neural discrete representation learning. *NeurIPS.* Vector quantisation with a learned codebook. An NSS address is an index into a codebook in this sense; see [theory.md](theory.md).

## Small vocabularies and constructed languages

- Wilkins, J. (1668). *An Essay towards a Real Character, and a Philosophical Language.* A classification tree whose paths are the words: the tree-ordered id of Experiment 004, three centuries early, with its known brittleness.
- Ogden, C. K. (1930). *Basic English.* 850 words as a controlled vocabulary.
- Wierzbicka, A. (1996). *Semantics: Primes and Universals.* Oxford. Natural Semantic Metalanguage: about 65 proposed universal primitives.

## Grounding

- ★ Barsalou, L. (1999). Perceptual symbol systems. *Behavioral and Brain Sciences.*

## To add

Interlingua machine translation; formal concept analysis; topological data analysis; category-theoretic semantics (DisCoCat). The whitepaper names these areas; no specific work has yet been used.
