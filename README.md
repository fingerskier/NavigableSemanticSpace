# NavigableSemanticSpace
App demonstrating a NSS

> English is hopelessly complicated, extra letters and redundant vowels, like 'gh' and 'ou', abond.
> As wel, certin leters, like 'c' and 'y', have multyple fonymz wich mace them unycycary.
> Also, cyrtn condz, like 'th' and 'sh', can be ynferd witot te xtra lytr.
> I kanot fathym a mor frynytic kakofony of grafymc tan tyz,
> To a cyrtin potry yxysts yn yts complyxty- arysng and rysydyng yn ty mynd of bot atr an redr.

## Status

A first laboratory exists. **[Open the explorer](https://fingerskier.github.io/NavigableSemanticSpace/)** · [Documentation](docs/README.md) · [Experiments](experiments/README.md) · [Review of this whitepaper](docs/review.md)

| Piece | Where | State |
|---|---|---|
| Controlled vocabulary: 487 concepts, 12 relation types, 284 relations | [`datasets/vocabulary/`](datasets/vocabulary) | First version |
| Numerical lab: embeddings, four ways of building a 4-D space, metrics | [`python/nss/`](python/nss) | Working |
| Experiments 001–004 | [`experiments/`](experiments/README.md) | First pass, with results |
| Core library: data model, geometry, wire format, shape, controlled-English reader | [`packages/core/`](packages/core) | Working, tested |
| Explorer: 3-D view with a fourth-axis slice, search, encode, structure editor | [`packages/explorer/`](packages/explorer) | Working |

What the first experiments say, in brief:

- **Structure works.** A proposition stored as two landmarks and a typed connection is read back exactly from 72 bits. A sentence embedding squeezed to 72 bits gives 2.5%, and at full size 54%; its nearest neighbour is its own reversal 86% of the time.
- **Four dimensions give addresses, not geometry.** Every concept gets a distinct 32-bit address, but only about a quarter of its neighbours stay near.
- **Coordinates have yet to beat plain identifiers**, except for words outside the dictionary. A knowledge-graph triple is smaller, and a tree-ordered id abstracts more gracefully.
- **It saves bytes, not tokens.** NSS binary is 56% the size of English; written as text for a language model it costs seven times the tokens.

```sh
npm install && npm run dev                            # explorer at localhost:5173
npm test                                              # core library tests
uv sync && uv run python experiments/001-dimensionality/run.py
```

## Treatise

A compositional, low-dimensional geometry of meaning

Preliminary whitepaper  
Status: Exploratory research  
Scope: Semantic representation, information geometry, graph theory, human–AI communication

## 1. Abstract

NavigableSemanticSpace (NSS) proposes a system for representing, navigating, composing and communicating meaning through low-dimensional geometric spaces and topological structures.

Conventional language represents meaning through sequences of symbols.  Modern embedding systems represent semantic similarity through points in high-dimensional vector spaces.  NSS explores an alternative: representing complex meaning through arrangements, relationships and trajectories of points within relatively low-dimensional, navigable semantic spaces.

Rather than embedding an entire proposition into a single opaque vector, NSS seeks to preserve its compositional structure while retaining the geometric properties that make vector embeddings useful.

The initial research target is a four-dimensional semantic space, with provisions for nested spaces, variable semantic resolution, typed relationships and contextual interpretation.

The ultimate objective is a shared semantic substrate that humans can navigate, machines can manipulate and artificial intelligence can interpret.

## 2. Motivation

Human language is simultaneously expressive, redundant, ambiguous and computationally expensive.

Much of its apparent redundancy serves legitimate purposes: error correction, contextual disambiguation, historical continuity, rhythm and aesthetic expression. Nevertheless, the emergence of capable language models invites reconsideration of how much information must be explicitly encoded in communication.

An intelligent decoder can reconstruct meaning from incomplete representations.

For example:
- Conventional: "The motor is overheating because of friction."
- Orthographic shorthand: "mtr ovrheat bc frictn"
- Semantic shorthand: "motor + excessive heat ← friction"
- NSS: A geometric structure connecting the corresponding semantic primitives.

Each representation transfers some responsibility from the encoder to the decoder.

NSS investigates whether meaning can be encoded directly into a navigable structure, reducing dependence on conventional linguistic representations without sacrificing essential distinctions.

## 3. Central hypothesis

Complex meaning may be represented more effectively through complex topology in a low-dimensional semantic space than through individual points in a high-dimensional space.

This hypothesis is not an established result. Its validity depends upon the task, the geometry of the semantic space, the expressiveness of its relationships and the cost of encoding and decoding.

NSS distinguishes between:
- Semantic position: what a concept means.
- Semantic distance: how concepts differ.
- Semantic direction: how meaning evolves.
- Semantic topology: how concepts are arranged and related.
- Semantic trajectory: how meaning develops through an ordered traversal.
- Semantic resolution: how precisely meaning is specified.

## 4. Foundational primitives

NSS begins with a small collection of structural primitives.

| Primitive | Function |
|---|---|
| Point | Addressable semantic landmark |
| Connection | Relationship between landmarks |
| Boundary | Delimitation of a semantic region |
| Path | Ordered traversal of landmarks |
| Structure | Composition of points and connections |
| Space | Coordinate domain containing structures |
| Projection | Mapping between semantic spaces |
| Context | Information constraining interpretation |

Points, connections and boundaries are candidates for the fundamental atoms from which the remaining structures emerge.

The minimality of this alphabet should be investigated experimentally rather than assumed.

## 5. Four-dimensional semantic space

The initial implementation shall investigate a semantic space of the form:

```
S ⊆ R⁴

p = (x, y, z, w)
```

A point represents a semantic landmark or a location within a semantic continuum.

Four dimensions are proposed as a practical experimental starting point because they permit:
- Relatively intuitive visualization through projections and slices.
- Compact coordinate representations.
- Straightforward geometric operations.
- Interactive human navigation.
- Computationally inexpensive distance calculations.

Four dimensions are not presumed to be sufficient for universal semantic representation.

### 5.1 Axis construction

Three approaches should be compared:

**Explicit axes**

Dimensions are assigned interpretable semantic meanings, such as abstractness, dynamism or agency.

**Learned axes**

Coordinates emerge from optimization against semantic relationships, similarity judgments and downstream tasks.

**Hybrid axes**

Some dimensions are explicitly constrained while others emerge through training.

The project should avoid prematurely committing to a universal set of semantic axes.

### 5.2 Quantization

With eight bits per dimension, a four-dimensional space contains:

```
256⁴ = 4,294,967,296 addressable positions
```

A position can therefore be represented using 32 bits.

This establishes address capacity, not semantic capacity. The number of reliably distinguishable concepts depends upon their distribution, separation, contextual interpretation and the required error tolerance.

Quantization should be configurable.

## 6. Meaning as structure

A semantic point need not contain the entirety of a proposition.

Instead, propositions may emerge from arrangements of semantic landmarks.

For example:

```
Motor ──has──────────► Temperature
                            │
                     exceeds threshold
                            │
                            ▼
                      Abnormal state
                            ▲
                            │
                       caused by
                            │
                         Friction
```

The coordinates of these landmarks express semantic location.  Their connections express the relationships necessary to construct the proposition.

Two structures containing identical landmarks may have different meanings.

```
A causes B
B causes A
```

Their vocabulary is identical. Their topology and directionality are not.

Consequently, NSS must preserve relational structure rather than treating meaning exclusively as a collection of nearby points.

### 6.1 Semantic trajectories

An ordered sequence of points can represent the development of a concept, action, argument or process.

```
P = [p₀, p₁, p₂, ..., pₙ]
```

Potential applications include:
- Narratives
- Instructions
- Reasoning chains
- State transitions
- Conceptual transformations
- Temporal processes

A trajectory is not necessarily equivalent to a proposition.  Branching, cycles, nested structures and higher-order relationships may be required.

### 6.2 Semantic shape

A collection of landmarks and connections possesses geometric and topological properties.

These properties may include:
- Distances
- Directionality
- Connectivity
- Cycles
- Branching
- Symmetry
- Dimensionality
- Boundaries
- Higher-order relationships

NSS investigates whether these properties can support meaningful structural comparison.

For example, two propositions concerning entirely different subjects might share the same causal structure.

This could permit comparison by conceptual form independently of vocabulary.

## 7. Variable semantic resolution

Meaning need not always be represented at maximum precision.

Consider:

```
Entity
  └── Artifact
       └── Machine
            └── Motor
                 └── Electric motor
                      └── Brushless DC motor
```

Each successive level increases specificity.

NSS should investigate representing semantic regions as navigable subspaces, potentially with their own local coordinate systems.

```
Global semantic space
    └── Mechanical space
         └── Motor space
              └── BLDC space
```

A concept could therefore be represented by:

```
(space_id, coordinate, resolution)
```

A user or agent may navigate toward greater specificity when necessary and retreat toward abstraction when detail becomes irrelevant.

This introduces a potential mechanism for semantic compression: transmit only the resolution required by the receiving context.

## 8. Context as a compression dictionary

Meaning is not always recoverable from an isolated representation.

The word "motor", for example, can refer to an electrical machine, a biological protein or an anatomical function.

Context constrains the relevant semantic region.

NSS should support contextual reference frames that establish:
- Active semantic spaces.
- Relevant entities and relationships.
- Expected types of propositions.
- Previously established landmarks.
- Required precision.
- Interpretation constraints.

A contextualized semantic address may require considerably less information than a globally unambiguous address.

This permits a variable-length communication protocol in which predictable information is omitted and reconstructed by the receiver.

The associated risk is semantic drift: the sender and receiver may operate with incompatible contexts.

Context identity and versioning are therefore essential.

## 9. Semantic operators

NSS should investigate a compositional algebra of meaning.

Candidate operations include:

| Operator | Intended function |
|---|---|
| Locate | Resolve a concept to a semantic position |
| Navigate | Traverse a semantic space |
| Relate | Connect concepts |
| Compose | Combine semantic structures |
| Abstract | Reduce semantic specificity |
| Refine | Increase semantic specificity |
| Project | Map between spaces |
| Compare | Evaluate semantic or structural similarity |
| Transform | Modify a semantic structure |
| Resolve | Interpret an ambiguous representation |
| Encode | Translate an external representation into NSS |
| Decode | Translate NSS into an external representation |

These operators are provisional. Their formal definitions should emerge from experiments.

Particular attention should be given to closure, reversibility, composition, invariance and information loss.

## 10. Human navigation

A principal distinction between NSS and conventional embedding systems is its emphasis on direct human interaction.

A human should be able to:
- Search for a semantic landmark.
- Navigate nearby concepts.
- Inspect semantic distances.
- Select and connect landmarks.
- Traverse relationships.
- Enter nested semantic spaces.
- Increase or decrease semantic resolution.
- Construct propositions graphically.
- Compare semantic structures.
- Translate structures into natural language.

The interface should function as a semantic laboratory rather than merely a graph visualization utility.

Potential visualization methods include:
- Interactive 3D projections with a fourth-axis control.
- Parallel coordinates.
- Animated semantic trajectories.
- Nested semantic maps.
- Graph overlays.
- Local neighborhood exploration.

Visualization must distinguish actual geometric relationships from layout artifacts.

## 11. Artificial intelligence integration

NSS should initially operate independently of model architecture.

Existing frontier models can serve as:
- Semantic encoders.
- Semantic decoders.
- Relationship classifiers.
- Landmark generators.
- Ambiguity resolvers.
- Structural evaluators.
- Assistants for semantic-space construction.

A model could receive a labeled NSS structure and translate it into natural language without requiring specialized training.

Later research may investigate:
- Fine-tuned semantic encoders and decoders.
- Learned projections into model embedding spaces.
- Native NSS tokenizers.
- Semantic structure prediction.
- Graph-based reasoning models.
- Direct model-to-model semantic communication.

Raw numerical coordinates are not presumed to be inherently intelligible to existing language models. A shared mapping, schema or learned projection is required.

## 13. Preliminary architecture

```
NavigableSemanticSpace/
├── README.md
├── docs/
│   ├── theory.md
│   ├── primitives.md
│   ├── geometry.md
│   ├── operators.md
│   ├── encoding.md
│   ├── visualization.md
│   └── bibliography.md
├── packages/
│   ├── core/
│   ├── geometry/
│   ├── topology/
│   ├── encoder/
│   ├── decoder/
│   ├── storage/
│   └── explorer/
├── datasets/
├── experiments/
│   ├── dimensionality/
│   ├── semantic-neighborhoods/
│   ├── compositionality/
│   ├── compression/
│   └── structural-similarity/
└── benchmarks/
```

The initial implementation should favor modularity, reproducibility and inspectability over production performance.

A TypeScript core, browser-based explorer and SQLite-compatible persistence layer would provide a practical starting point.

Python may be used for numerical experiments, optimization and model training.

### 13.1 Preliminary data model

```ts
type Coordinate = [number, number, number, number];

interface SemanticSpace {
  id: string;
  version: string;
  dimensions: number;
  parentSpaceId?: string;
  parentLandmarkId?: string;
}

interface SemanticLandmark {
  id: string;
  spaceId: string;
  position: Coordinate;
  labels: string[];
  description?: string;
  subspaceId?: string;
}

interface SemanticConnection {
  id: string;
  sourceId: string;
  targetId: string;
  relationId: string;
  directed: boolean;
  weight?: number;
}

interface SemanticStructure {
  id: string;
  landmarkIds: string[];
  connectionIds: string[];
  contextId?: string;
}
```

This schema is illustrative, not normative.

Landmark identity is deliberately separated from position so that coordinates can evolve without invalidating existing references.

## 14. Research program

### Experiment 001 — Dimensional sufficiency

Construct a controlled vocabulary and compare semantic representations in 2, 4, 8, 16 and higher-dimensional spaces.

Measure:
- Neighborhood preservation.
- Semantic retrieval accuracy.
- Coordinate collisions.
- Geometric distortion.
- Human navigability.

Determine what is gained and lost through dimensional reduction.

### Experiment 002 — Explicit versus learned geometry

Construct equivalent semantic spaces using manually defined, learned and hybrid coordinates.

Evaluate interpretability, consistency and generalization to previously unseen concepts.

### Experiment 003 — Compositional meaning

Encode a controlled corpus of propositions using both conventional sentence embeddings and NSS structures.

Evaluate preservation of:
- Causality
- Negation
- Agency
- Quantification
- Temporality
- Conditionality
- Relationship direction

Determine whether explicit structure compensates for reduced dimensionality.

### Experiment 004 — Semantic compression

Compare four communication formats:
1. Conventional natural language.
2. Orthographic shorthand.
3. Conventional vector embeddings.
4. NSS structures.

Measure serialized size, model token consumption, reconstruction accuracy, computational cost and downstream task performance.

Include shared dictionary and context overhead when calculating compression efficiency.

### Experiment 005 — Human semantic navigation

Build an interactive semantic explorer.

Evaluate whether users can locate concepts, construct propositions and discover relationships without relying primarily on text search.

Measure navigation time, error rates, learnability and subjective cognitive load.

### Experiment 006 — Structural analogy

Construct propositions with different vocabularies but equivalent relational structures.

Investigate whether geometric and topological comparison can identify meaningful analogies.

### Experiment 007 — Nested semantic spaces

Compare flat and hierarchical semantic representations.

Evaluate whether nested spaces improve local semantic resolution without introducing excessive navigation, storage or contextual complexity.

## 15. Evaluation criteria

NSS should not be evaluated exclusively through embedding similarity.

A useful semantic representation must balance multiple objectives.

```
Total cost =
    encoding cost
  + representation cost
  + decoding cost
  + interpretation error
  + navigation cost
```

The project should seek Pareto improvements rather than optimize a single metric prematurely.

A successful result might be:
- Greater interpretability at equivalent semantic fidelity.
- Lower storage requirements at equivalent task performance.
- Better preservation of relationships.
- More effective human navigation.
- Improved structural analogy.
- More efficient contextual communication.

Negative results should be documented alongside successful experiments.

## 16. Prior art and intellectual foundations

NSS draws upon several established research traditions:

| Research area | Relevance |
|---|---|
| Conceptual spaces | Geometric representation of concepts |
| Distributional semantics | Meaning inferred from linguistic context |
| Vector embeddings | Learned semantic geometry |
| Knowledge graphs | Explicit relational representation |
| Abstract Meaning Representation | Graph-based sentence semantics |
| Formal concept analysis | Concept hierarchies and shared attributes |
| Information theory | Compression and recoverability |
| Vector symbolic architectures | Compositional distributed representations |
| Manifold learning | Low-dimensional representations |
| Hyperbolic embeddings | Geometric representation of hierarchies |
| Topological data analysis | Structural properties of data |
| Category theory | Composition and structural relationships |
| Interlingua systems | Language-independent meaning representation |

An especially relevant starting point is Peter Gärdenfors' Conceptual Spaces: The Geometry of Thought (2000).

Other preliminary bibliographic anchors include:
- Claude Shannon, A Mathematical Theory of Communication (1948).
- Pentti Kanerva, Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors (2009).
- Laura Banarescu et al., Abstract Meaning Representation for Sembanking (2013).
- Maximilian Nickel and Douwe Kiela, Poincaré Embeddings for Learning Hierarchical Representations (2017).
- Lawrence W. Barsalou, Perceptual Symbol Systems (1999).

A dedicated bibliography should track prior art, related implementations and distinctions between established results and NSS hypotheses.

NSS does not presently claim novelty for geometric semantics, compositional graphs or semantic compression individually.  Its potential contribution lies in their integration into a navigable, variable-resolution semantic system.

## 17. Open questions

- Can a small number of dimensions support useful global semantic geometry?
- Are semantic axes universal, domain-specific or observer-dependent?
- Should semantic spaces be Euclidean, hyperbolic, curved or topological?
- Can semantic relationships themselves be represented as landmarks?
- When is a connection reducible to a geometric transformation?
- Can semantic categories emerge from structural shape?
- How should negation, uncertainty and modality be represented?
- Can meaning be reconstructed from topology independently of coordinates?
- How can semantic spaces evolve without breaking existing references?
- Can two independently constructed semantic spaces be aligned?
- What information must be retained for lossless reconstruction?
- Can humans acquire fluency in navigating and composing semantic structures?
- Can AI models learn to communicate through NSS more efficiently than through natural language?

## 18. Initial milestone
The first milestone is not a universal semantic language.
It is a functioning experimental laboratory containing:
- A controlled vocabulary of approximately 100–500 concepts.
- A configurable four-dimensional semantic space.
- Explicit semantic relationships.
- An interactive landmark and structure editor.
- Natural-language encoding and decoding through an NN.
- Reproducible comparison against conventional embeddings.
- Quantitative and qualitative evaluation tools.

The laboratory should allow the central hypothesis to fail.
If four-dimensional geometry proves insufficient, dimensionality should increase or the space should become hierarchical.  If topology contributes little beyond conventional knowledge graphs, that result should inform the project's direction.

## 19. Vision
Language ordinarily requires meaning to be serialized.
NSS explores whether meaning can instead be inhabited, navigated, arranged and transformed.
A sentence becomes a structure.
A vocabulary becomes a space.
An argument becomes a traversal.
An analogy becomes a correspondence between shapes.
Abstraction becomes a change in resolution.
Communication becomes the reconstruction of a semantic structure within a shared or alignable space.

The long-term ambition is not to replace natural language, but to establish a complementary medium in which meaning can be manipulated directly by both humans and artificial intelligence.

Meaning as geometry. Expression as topology. Understanding as navigation.

