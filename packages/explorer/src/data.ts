import { linearProjector, mlpProjector, type Projector, type ProjectorSpec, type Relation } from "@nss/core";

export interface SpaceMeta {
  id: string;
  name: string;
  description: string;
  axes: string[];
}

export interface Landmark {
  label: string;
  parent: number;
  depth: number;
  domain: number;
  group: number;
}

export interface World {
  spaces: SpaceMeta[];
  landmarks: Landmark[];
  byLabel: Map<string, number>;
  children: number[][];
  /** Per space: landmark addresses, 4 bytes per landmark. */
  tables: Record<string, Uint8Array>;
  lexicon: string[];
  lexTables: Record<string, Uint8Array>;
  relations: Relation[];
  triples: [number, number, number][];
  projector(space: string): Promise<Projector>;
}

/**
 * Sixteen domains are too many to tell apart by colour, so they are folded into eight
 * groups. Colour is never the only cue: every landmark carries its label.
 */
export const GROUPS = [
  { name: "Artifacts", colour: "#338ced", domains: ["artifact"] },
  { name: "Living things and bodies", colour: "#e76624", domains: ["living thing", "body part"] },
  { name: "Nature and substances", colour: "#00a888", domains: ["natural object", "substance"] },
  { name: "Quantities, properties, states", colour: "#d28e05", domains: ["quantity", "property", "state"] },
  { name: "Processes and events", colour: "#e24d8b", domains: ["process", "event"] },
  { name: "Mind", colour: "#0aac23", domains: ["emotion", "cognition"] },
  { name: "Society", colour: "#9887ef", domains: ["social entity"] },
  { name: "Frames: relation, space, time", colour: "#eb6263", domains: ["relation", "space concept", "time concept", "entity", "physical object", "abstract entity"] },
];

const url = (name: string) => `${import.meta.env.BASE_URL}data/${name}`;
const json = async (name: string) => (await fetch(url(name))).json();
const bytes = async (name: string) => new Uint8Array(await (await fetch(url(name))).arrayBuffer());

export async function loadWorld(): Promise<World> {
  const [space, lexicon] = await Promise.all([json("space.json"), json("lexicon.json")]);
  const spaces: SpaceMeta[] = space.spaces;
  const groupOf = new Map(GROUPS.flatMap((g, i) => g.domains.map((d) => [d, i] as const)));
  const landmarks: Landmark[] = space.landmarks.map((l: any) => ({ ...l, group: groupOf.get(space.landmarks[l.domain].label) ?? 7 }));
  const children: number[][] = landmarks.map(() => []);
  landmarks.forEach((l, i) => l.parent >= 0 && children[l.parent].push(i));
  const tables: Record<string, Uint8Array> = {};
  const lexTables: Record<string, Uint8Array> = {};
  await Promise.all(
    spaces.map(async (s) => {
      tables[s.id] = Uint8Array.from((space.coords[s.id] as number[][]).flat());
      lexTables[s.id] = await bytes(`lexicon.${s.id}.bin`);
    }),
  );
  let specs: Promise<Record<string, ProjectorSpec>> | undefined;
  const cache = new Map<string, Promise<Projector>>();
  const projector = (id: string) => {
    if (!cache.has(id)) {
      cache.set(
        id,
        (async () => {
          const spec = (await (specs ??= json("projectors.json")))[id];
          if (spec.kind === "linear") return linearProjector(spec);
          const raw = await bytes(spec.weights);
          return mlpProjector(spec, new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4));
        })(),
      );
    }
    return cache.get(id)!;
  };
  return {
    spaces, landmarks, children, tables, lexicon, lexTables, projector,
    byLabel: new Map(landmarks.map((l, i) => [l.label, i])),
    relations: space.relations,
    triples: space.triples,
  };
}
