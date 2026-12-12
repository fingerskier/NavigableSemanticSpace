/**
 * Sentence encoder, in the browser. The same all-MiniLM-L6-v2 weights the Python lab uses,
 * run by transformers.js. Loaded on first use only (about 45 MB of runtime and weights, then cached by the browser).
 * Text never leaves the page.
 */
let extractor: Promise<(text: string, options: object) => Promise<{ data: Float32Array }>> | undefined;

export function embed(text: string, onStatus: (message: string) => void): Promise<Float32Array> {
  extractor ??= (async () => {
    onStatus("Loading the sentence encoder (about 45 MB, first use only)…");
    const tf = await import("@huggingface/transformers");
    tf.env.allowLocalModels = false;
    return (await tf.pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2")) as any;
  })();
  extractor.catch(() => (extractor = undefined)); // allow a retry after a failed download
  return extractor.then(async (run) => (await run(text, { pooling: "mean", normalize: true })).data);
}
