# Primitives

The whitepaper (section 4) lists eight. This is what each means in the laboratory today.

| Primitive | Definition here | In code | Status |
|---|---|---|---|
| **Point** | A position in a space: four numbers in [-1, 1], or four bytes when quantised (an *address*) | `Coordinate`, `Address` | Implemented |
| **Landmark** | A point with an identity and a label, listed in the space's dictionary | `SemanticLandmark` | Implemented: 487 |
| **Connection** | A typed link from one landmark to another; may be directed; may be negated | `SemanticConnection`, `Relation` | Implemented: 12 types |
| **Structure** | A set of landmarks and the connections among them | `SemanticStructure` | Implemented, with a wire format |
| **Path** | An ordered traversal | none | A chain of connections serves for now; no ordering beyond that |
| **Boundary** | The edge of a region | none | Not implemented. See below |
| **Space** | A coordinate domain with a version and named axes | `SemanticSpace` | Four alternative spaces over one landmark set |
| **Projection** | A map from one space to another | `Projector` | 384-d embedding → 4-d; not yet space → space |
| **Context** | What constrains interpretation | `contextId` field | A field only. The space id and version are the one piece of context enforced |

## Point and landmark are different things

A point is anywhere. A landmark is a point someone has named and both parties know. Free text encodes to a point; it is *read* as the nearest landmark. The distance between the two is the encoder's honesty: the explorer shows it ("22.8 steps") whenever the text was not already a landmark.

## Connections

| Relation | Directed | Example |
|---|---|---|
| is a | yes | *motor* is a kind of *machine* (from the vocabulary tree) |
| has part | yes | *motor* has *rotor* |
| causes | yes | *friction* causes *heat*. The target is an event, state, quantity or other abstract thing |
| prevents | yes | *lubrication* prevents *friction* |
| used for | yes | *thermometer* is used for *measurement* |
| requires | yes | *combustion* requires *oxygen* |
| produces | yes | *cow* produces *milk*. The target is a physical thing or substance that gets made |
| located in | yes | *rotor* is located in *motor* |
| measures | yes | *thermometer* measures *temperature* |
| opposite of | no | *heat* is the opposite of *cold* |
| exceeds | yes | *whale* exceeds *shark* |
| acts on | yes | *magnet* acts on *iron* |

Relations are symbols with a code, not landmarks. Whether they should be landmarks too (so that *causes* has a position, and *prevents* sits somewhere related) is an open question from the whitepaper and untested.

## What is missing

- **Reification.** A connection cannot yet take a structure as an end, so "the motor's overheating is caused by friction" cannot be said exactly. This is the first data-model change to make.
- **Boundary.** The natural role is a region: a domain (the eight colour groups in the explorer are informal boundaries), or the scope of a context. Until something uses it, it is not an atom.
- **Quantity and modality.** Negation has one bit. "Some", "all", "may", "must", "before" have nothing.
- **Order.** A structure is a set. A trajectory (whitepaper 6.1) needs sequence.

## Is the alphabet minimal?

The whitepaper asks that minimality be tested, not assumed. On current evidence: point, landmark and typed connection are doing all the work in every experiment. Structure is derived from them. Path, boundary and context have not yet been needed by any measurement.
