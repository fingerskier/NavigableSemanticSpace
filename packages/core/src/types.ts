/** Data model. Follows README section 13.1; identity is separate from position throughout. */

/** A position in a 4-D space, each component in [-1, 1]. */
export type Coordinate = [number, number, number, number];
/** The same position quantised to one byte per axis: a 32-bit address. */
export type Address = [number, number, number, number];

export interface SemanticSpace {
  id: string;
  version: string;
  dimensions: number;
  /** Bits per axis used when addresses are serialised. */
  bits: number;
  axes: string[];
  parentSpaceId?: string;
  parentLandmarkId?: string;
}

export interface SemanticLandmark {
  /** Stable index into the space's landmark table. */
  id: number;
  label: string;
  address: Address;
  /** is-a parent, -1 at the root. */
  parent: number;
  depth: number;
  domain: number;
}

export interface Relation {
  id: string;
  code: number;
  directed: boolean;
  template: string;
  negated: string;
  phrases: string[];
}

export interface SemanticConnection {
  /** Indices into the owning structure's landmark list. */
  source: number;
  target: number;
  relation: number;
  negated?: boolean;
}

/** A proposition (or several): landmarks by address, connections between them. */
export interface SemanticStructure {
  landmarks: Address[];
  connections: SemanticConnection[];
  contextId?: string;
}
