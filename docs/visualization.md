# The explorer

A browser application in `packages/explorer`, published to GitHub Pages. It loads a static export of the laboratory's spaces and runs the encoder in the page. No server; text typed into it does not leave the browser.

```sh
npm install
npm run dev       # local development
npm run build     # static site in packages/explorer/dist
```

## What is on screen

**Centre.** The 487 landmarks as coloured points and 12,000 background words as faint grey ones, drawn in three of the four dimensions. Colour marks one of eight groups of domains; every landmark also has a text label, so colour is never the only cue. Labels appear for whatever is nearest the camera and thin out as they would collide.

**Top.** Four spaces built four ways: Learned, Explicit, Hybrid, PCA. Switching rearranges the same landmarks. A structure you have built follows its landmarks, since addresses do not carry across spaces.

**Left.**
- *Find*: search landmarks and background words. A background word shows which landmark it would be read as, and how far away that is.
- *Encode text*: type controlled English. Relations found are added to the structure; each phrase shows where it landed and whether that was exact. Text with no relation phrase is located as a single concept. The first encode of unfamiliar text downloads the sentence encoder (about 45 MB, cached afterwards).
- *View*: choose which axis is the fourth, and slice through it. Toggle the is-a tree and the background words. Click a legend entry to hide a group.

**Right.**
- *Landmark*: address, position on each axis, place in the hierarchy, the ten nearest landmarks, and known relations with a + to add each to the structure.
- *Structure*: the proposition in English, its size in bytes beside the English, the bytes on the wire, its shape signature, a resolution slider, and a form to connect any two landmarks. *Copy link* puts the whole structure in the URL.

## The fourth axis

Three axes are drawn. The fourth is handled three ways at once, since no single one is adequate:

1. **Choose it.** Any of the four axes can be the hidden one.
2. **Slice it.** Two sliders set a window on the hidden axis; points outside fade. Narrow the window and sweep it to see the space in layers.
3. **Read it.** The hidden coordinate is in every tooltip and in the landmark panel.

## Telling geometry from layout

The whitepaper asks that the display distinguish real geometric relationships from artefacts of projection. Two things do this:

- The neighbour list is computed in all four dimensions, and each row shows two numbers: the true distance in address steps, and how far apart the two points appear on screen. A true neighbour that looks far away, or a near-looking point that is not in the list, is the projection misleading you.
- Lines are drawn from the selected landmark to its true nearest neighbours, so they stay attached as you rotate.

Nothing on screen is a layout: every position is a coordinate from the space, with one axis dropped.

## What it is for

Mapped to the whitepaper's list in section 10:

| A person should be able to | Explorer |
|---|---|
| Search for a landmark | Find |
| Navigate nearby concepts | Click a point; neighbour list |
| Inspect semantic distances | Neighbour list, tooltip |
| Select and connect landmarks | Connect form; + on known relations |
| Traverse relationships | Known relations are links |
| Enter nested spaces | Not yet (no nested spaces exist) |
| Change resolution | Resolution slider on a structure |
| Construct propositions graphically | Partly: by form, not yet by dragging between points |
| Compare structures | Shape signature shown; no side-by-side yet |
| Translate structures into language | Always shown |

## Not yet

Drag-to-connect in the 3-D view; side-by-side comparison of two structures; parallel-coordinates view; trajectories as animation; saving structures beyond the URL; a light theme; keyboard navigation of the point cloud (the panels are keyboard-accessible, the canvas is not).
