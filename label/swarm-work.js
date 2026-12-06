/**
 * @file    swarm-work.js
 *          Work function: label a range of notes with the fine-tuned Qwen3-0.6B (int4 ONNX on WebGPU through
 *          onnxruntime-web). The model loads once per sandbox and the prompt prefix's attention cache is computed
 *          once, then each note runs only its own tokens plus the suffix. The label is the most likely code token.
 * @author  Dan Desjardins
 * @date    2026-12-02
 */
async function swarmWork(datum, arg)
{
  /* Loading counts as the first LOAD_SHARE of the slice, then notes labelled. The scheduler wants a
     report every 15-30 s; the timer also covers single long steps. */
  const LOAD_SHARE = 0.3;
  let done = 0;
  const advance = (f) => { done = Math.max(done, Math.min(1, f)); };
  progress(0);
  const keepAlive = setInterval(() => progress(done), 15000);
  try
  {
    const ort = require('ort-jspi.js');

    /* Sandboxes can be reused by another job: never serve another job's model */
    if (globalThis.__swarm && globalThis.__swarm.graph !== arg.graph)
    {
      const old = globalThis.__swarm;
      globalThis.__swarm = null;
      await old.session.release().catch(() => {});
    }
    if (!globalThis.__swarm)
    {
      /* The weights (model.onnx.data) arrive in pieces, the graph separately */
      const bytes = new Uint8Array(arg.total);
      let off = 0;
      for (let i = 0; i < arg.pieces; i++)
      {
        const res = await fetch(`${arg.base}/piece_${String(i).padStart(3, '0')}`);
        if (!res.ok)
          throw new Error(`piece ${i}: HTTP ${res.status}`);
        const piece = new Uint8Array(await res.arrayBuffer());
        bytes.set(piece, off);
        off += piece.length;
        advance(LOAD_SHARE * (i + 1) / arg.pieces);
      }
      const g = await fetch(arg.graph);
      if (!g.ok)
        throw new Error(`graph: HTTP ${g.status}`);
      const session = await ort.InferenceSession.create(new Uint8Array(await g.arrayBuffer()), {
        executionProviders: ['webgpu'],
        preferredOutputLocation: 'gpu-buffer',  /* the attention cache stays on the GPU */
        externalData: [{ path: 'model.onnx.data', data: bytes }],
      });
      globalThis.__swarm = { graph: arg.graph, session, prefix: null };
    }
    const S = globalThis.__swarm;
    const session = S.session;

    const kvNames = session.inputNames.filter((n) => n.startsWith('past_key_values'));
    const i64 = (a) => BigInt64Array.from(a, BigInt);
    const run = (ids, past, pastLen, fetches) =>
    {
      const n = ids.length;
      const feeds = {
        input_ids: new ort.Tensor('int64', i64(ids), [1, n]),
        attention_mask: new ort.Tensor('int64', new BigInt64Array(pastLen + n).fill(1n), [1, pastLen + n]),
        ...past,
      };
      if (session.inputNames.includes('position_ids'))
        feeds.position_ids = new ort.Tensor('int64', i64(Array.from({ length: n }, (_, i) => pastLen + i)), [1, n]);
      return session.run(feeds, fetches);
    };
    /* Logits live on the GPU and are not garbage collected: keep the last row, free the buffer */
    const lastLogits = async (t) =>
    {
      const data = await t.getData(true);
      const vocab = t.dims[2];
      return data.slice((t.dims[1] - 1) * vocab, t.dims[1] * vocab);
    };

    if (!S.prefix)
    {
      const empty = {};
      for (const n of kvNames)
        empty[n] = new ort.Tensor('float32', new Float32Array(0), [1, arg.kvHeads, 0, arg.headDim]);
      const out = await run(arg.prefixIds, empty, 0, session.outputNames);
      out.logits.dispose();
      const past = {};
      for (const k of Object.keys(out))
        if (k.startsWith('present'))
          past[k.replace('present', 'past_key_values')] = out[k];
      S.prefix = { past, len: arg.prefixIds.length };
    }

    /* The tokenized notes stay on the internal data server; cached per sandbox */
    globalThis.__swarmNotes = globalThis.__swarmNotes || {};
    if (!globalThis.__swarmNotes[datum.url])
    {
      const res = await fetch(datum.url);
      if (!res.ok)
        throw new Error(`${datum.url}: HTTP ${res.status}`);
      globalThis.__swarmNotes[datum.url] = await res.json();
    }

    advance(LOAD_SHARE);
    const labels = [], noteMs = [], count = datum.end - datum.start;
    for (const note of globalThis.__swarmNotes[datum.url].slice(datum.start, datum.end))
    {
      const t0 = Date.now();
      const out = await run(note.concat(arg.suffixIds), S.prefix.past, S.prefix.len, ['logits']);
      const row = await lastLogits(out.logits);
      let best = 0;
      for (let c = 1; c < arg.codeTokens.length; c++)
        if (row[arg.codeTokens[c]] > row[arg.codeTokens[best]])
          best = c;
      labels.push(best);
      noteMs.push(Date.now() - t0);
      advance(LOAD_SHARE + (1 - LOAD_SHARE) * labels.length / count);
    }
    return { labels, noteMs };
  }
  finally
  {
    clearInterval(keepAlive);
  }
}
module.exports = swarmWork;
