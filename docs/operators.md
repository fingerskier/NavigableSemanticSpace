# Operators

The whitepaper (section 9) lists twelve candidate operators. This maps each to what exists.

| Operator | Meaning here | Where | Status |
|---|---|---|---|
| **Locate** | Text → address. Exact label first; otherwise embed and project | explorer `locate`; `Projector.encode` | Implemented |
| **Resolve** | Address → nearest landmark | `nearest(table, address)` | Implemented. No use of context yet |
| **Navigate** | Neighbours of a landmark; parent and children | `nearest(…, k)`; explorer | Implemented |
| **Relate** | Add a typed connection | explorer `connect` | Implemented |
| **Compose** | Merge two structures, identifying shared landmarks | `compose(a, b)` | Implemented |
| **Abstract** | Lower the resolution of an address | `coarsen(address, bits)` | Implemented; behaves poorly in the learned space |
| **Refine** | Raise resolution | navigation to children | By hand only |
| **Compare** | Same relational form? | `shapeSignature`, `skeletonSignature` | Structural part implemented; no graded similarity |
| **Encode** | Text → structure; structure → bytes | `parseText`, `encodeStructure` | Implemented for controlled English |
| **Decode** | Bytes → structure → text | `decodeStructure`, `renderStructure` | Implemented |
| **Project** | Space → space | none | Not implemented; structures cross spaces by landmark identity |
| **Transform** | Rewrite a structure | none | Not implemented |

## Properties asked for in the whitepaper

**Closure.** Compose, Relate and Abstract take structures to structures.

**Reversibility.** `decodeStructure(encodeStructure(s))` equals `s` exactly. Text → structure → text is exact for sentences built from landmark labels and known relation phrases, and lossy otherwise. Abstract is not reversible.

**Composition.** `compose` is associative and idempotent (`compose(s, s)` equals `s`), and commutative up to landmark order, which `shapeSignature` ignores.

**Invariance.** `shapeSignature` is unchanged by reordering landmarks or substituting different ones; it changes when a relation type, a negation or a direction changes relative to the rest of the graph. `skeletonSignature` also ignores relation types.

**Information loss.** Locate loses whatever separates the text from its nearest landmark (shown as a distance). Abstract loses precision by design. Nothing else loses information.

## Shape

`shapeSignature` runs Weisfeiler-Leman colour refinement over the typed, directed graph and returns a canonical string. Two structures with the same string have the same form:

```
friction → causes → heat → causes → expansion
poverty  → causes → hunger → causes → death
```

Both are `3[c0,c1,c2]{c1>2>c0,c2>2>c1}`. This is the starting point for Experiment 006. It answers "same or different"; a graded measure of structural similarity (graph edit distance, or a kernel) is still to do.
