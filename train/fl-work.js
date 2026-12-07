/**
 * @file    fl-work.js
 *          Work function: LoRA fine-tuning of Qwen3 in a DCP sandbox, with jax-js on WebGPU.
 *          The weights load once per sandbox: lower layers frozen (forward only), top layers carry the adapter.
 *          'train' runs Adam over one site's notes and returns the updated adapter; 'eval' scores the dev set.
 *          A note's score for each barrier code is its last hidden state times that code's first-token output row.
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
async function flWork(datum, arg)
{
  /* Loading counts as the first LOAD_SHARE of the slice, then examples done. The scheduler wants a
     report every 15-30 s; the timer also covers single long steps. */
  const LOAD_SHARE = 0.3;
  let done = 0;
  const advance = (f) => { done = Math.max(done, Math.min(1, f)); };
  progress(0);
  const keepAlive = setInterval(() => progress(done), 15000);
  try
  {
    const { jax, optax } = require('jax-js.js');
    const makeQwen3 = require('./qwen3-jax');
    const np = jax.numpy;
    const m = arg.manifest, H = m.hidden, R = m.rank;
    const PROJ = { q: [H, m.heads * m.headDim], k: [H, m.kvHeads * m.headDim], v: [H, m.kvHeads * m.headDim],
                   o: [m.heads * m.headDim, H], gate: [H, m.ffn], up: [H, m.ffn], down: [m.ffn, H] };
    /* jax-js consumes array arguments; .ref keeps an array alive for reuse */
    const isArray = (t) => t && typeof t === 'object' && 'shape' in t && 'dtype' in t;
    const refs = (t) => (isArray(t) ? t.ref : Array.isArray(t) ? t.map(refs)
      : Object.fromEntries(Object.entries(t).map(([k, v]) => [k, refs(v)])));

    /* The adapter is one flat vector; SPEC maps each LoRA matrix to its slice of it */
    const SPEC = [];
    let size = 0;
    for (let j = 0; j < m.top; j++)
      for (const [n, [din, dout]] of Object.entries(PROJ))
      {
        SPEC.push([`${j}.A_${n}`, j, `A_${n}`, [din, R], size]); size += din * R;
        SPEC.push([`${j}.B_${n}`, j, `B_${n}`, [R, dout], size]); size += R * dout;
      }
    const unflat = (p) =>
    {
      const tree = Array.from({ length: m.top }, () => ({}));
      SPEC.forEach(([, j, k, shape, o], i) => { tree[j][k] = (i === SPEC.length - 1 ? p : p.ref).slice([o, o + shape[0] * shape[1]]).reshape(shape); });
      return tree;
    };
    const toParams = (ad) =>
    {
      if (ad instanceof Float32Array)
      {
        if (ad.length !== size)
          throw new Error(`adapter has ${ad.length} values, expected ${size}`);
        return np.array(ad);
      }
      const f = new Float32Array(size);
      for (const [key, , , , o] of SPEC)
        f.set(ad[key], o);
      return np.array(f);
    };
    /* The adapter comes inline, or by URL from the data server as raw float32 in SPEC order (an 8B adapter is
       too big for a slice, and as JSON too big for the sandbox heap) */
    const adapterIn = async () =>
    {
      if (!datum.adapterUrl)
        return datum.adapter;
      const res = await fetch(datum.adapterUrl);
      if (!res.ok)
        throw new Error(`adapter ${datum.adapterUrl}: HTTP ${res.status}`);
      return new Float32Array(await res.arrayBuffer());
    };
    const fromParams = async (p) =>
    {
      const f = new Float32Array(await p.data()), out = {};
      for (const [key, , , shape, o] of SPEC)
        out[key] = f.slice(o, o + shape[0] * shape[1]);
      return out;
    };

    /* float16 -> float32 table: the sandbox has no Float16Array */
    const lut = new Float32Array(65536);
    for (let x = 0; x < 65536; x++)
    {
      const s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, f = x & 1023;
      lut[x] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
    }

    async function loadModel()
    {
      const devices = await jax.init();
      if (!devices.includes('webgpu'))
        throw new Error(`WebGPU not available (${devices})`);
      jax.defaultDevice('webgpu');

      /* Each tensor goes to the GPU as soon as its bytes have arrived, so the host never holds the whole file.
         The embedding table stays on the host as float16: only each prompt's rows are uploaded */
      const T = {};
      let embed16 = null, head16 = null;
      const take = (name, u8) =>
      {
        const t = m.tensors[name];
        if (name === 'embed')
          embed16 = new Uint16Array(u8.buffer, u8.byteOffset, t.bytes / 2);
        else if (name === 'head')
          head16 = new Uint16Array(u8.buffer, u8.byteOffset, t.bytes / 2);
        else if (t.dtype === 'float16')
        {
          const bits = new Uint16Array(u8.buffer, u8.byteOffset, t.bytes / 2), f32 = new Float32Array(bits.length);
          for (let i = 0; i < bits.length; i++)
            f32[i] = lut[bits[i]];
          T[name] = np.array(f32).reshape(t.shape);
        }
        else if (t.dtype === 'q4')
          T[name] = np.array(new Uint32Array(u8.buffer, u8.byteOffset, t.bytes / 4), { dtype: np.uint32 }).reshape(t.shape);
        else
          T[name] = np.array(new Float32Array(u8.buffer, u8.byteOffset, t.bytes / 4)).reshape(t.shape);
      };
      const order = Object.keys(m.tensors).sort((a, b) => m.tensors[a].offset - m.tensors[b].offset);
      let pieces = [], have = 0, next = 0;
      const span = (o, n) =>
      {
        const out = new Uint8Array(n);
        for (const p of pieces)
        {
          const a = Math.max(o, p.start), b = Math.min(o + n, p.start + p.u8.length);
          if (a < b)
            out.set(p.u8.subarray(a - p.start, b - p.start), a - o);
        }
        return out;
      };
      for (let i = 0; i < arg.pieces; i++)
      {
        const res = await fetch(`${arg.base}/piece_${String(i).padStart(3, '0')}`);
        if (!res.ok)
          throw new Error(`piece ${i}: HTTP ${res.status}`);
        const u8 = new Uint8Array(await res.arrayBuffer());
        pieces.push({ start: have, u8 });
        have += u8.length;
        while (next < order.length && m.tensors[order[next]].offset + m.tensors[order[next]].bytes <= have)
        {
          const t = m.tensors[order[next]];
          take(order[next++], span(t.offset, t.bytes));
        }
        const keepFrom = next < order.length ? m.tensors[order[next]].offset : have;
        pieces = pieces.filter((p) => p.start + p.u8.length > keepFrom);
        advance(LOAD_SHARE * (i + 1) / arg.pieces);
      }

      const layerWeights = (i) =>
      {
        const o = {};
        for (const n of Object.keys(PROJ))
          o[`W_${n}`] = T[`L${i}.S_${n}`] ? { p: T[`L${i}.W_${n}`], s: T[`L${i}.S_${n}`] } : T[`L${i}.W_${n}`];
        for (const n of ['input_layernorm', 'post_attention_layernorm', 'q_norm', 'k_norm'])
          o[`norm_${n}`] = T[`L${i}.norm_${n}`];
        return o;
      };
      const lower = [], top = [];
      for (let i = 0; i < m.layers; i++)
        (i < m.layers - m.top ? lower : top).push(layerWeights(i));
      const rowsOf = (table, ids, len) =>
      {
        const out = new Float32Array(len * H);
        for (let r = 0; r < ids.length; r++)
          for (let c = 0; c < H; c++)
            out[r * H + c] = lut[table[ids[r] * H + c]];
        return np.array(out).reshape([len, H]);
      };
      const embedRows = (ids, len) => rowsOf(embed16, ids, len);
      /* untied models score the codes with the output head; only those rows are kept */
      const codeRows = rowsOf(head16 || embed16, arg.codeTokens, arg.codeTokens.length);
      const q3 = makeQwen3(jax, { hidden: H, heads: m.heads, kvHeads: m.kvHeads, headDim: m.headDim, eps: m.eps, scale: m.scale, ropeTheta: m.ropeTheta });
      const rms = (t, w) => t.ref.div(np.sqrt(np.square(t).mean(-1, { keepdims: true }).add(m.eps))).mul(w);

      /* Frozen lower layers, forward only */
      const lowerFwd = jax.jit((W, x, cos, sin, mask) =>
      {
        for (let i = 0; i < W.length; i++)
        {
          const last = i === W.length - 1;
          x = q3.layer(null, W[i], x, last ? cos : cos.ref, last ? sin : sin.ref, last ? mask : mask.ref);
        }
        return x;
      });
      /* Top layers with LoRA, final norm, the last real position (one-hot sel), scores for the codes */
      const scoresOf = (p, W, x, cos, sin, mask, sel, norm, rows) =>
      {
        const lr = unflat(p);
        for (let i = 0; i < W.length; i++)
        {
          const last = i === W.length - 1;
          x = q3.layer(lr[i], W[i], x, last ? cos : cos.ref, last ? sin : sin.ref, last ? mask : mask.ref);
        }
        return np.matmul(np.matmul(sel, rms(x, norm)), rows.transpose([1, 0]));
      };
      const lossOf = (p, ...rest) => jax.nn.logSoftmax(scoresOf(p, ...rest.slice(0, -1)), -1).mul(rest[rest.length - 1]).sum().mul(-1);
      return {
        base: arg.base, lower, top, finalNorm: T.final_norm, embedRows, q3, lowerFwd,
        codeRows,
        scores: jax.jit(scoresOf), step: jax.jit(jax.valueAndGrad(lossOf)),
        tables: {}, cache: new Map(), cacheBytes: 0,
      };
    }

    const t0 = Date.now();
    if (!globalThis.__flModel || globalThis.__flModel.base !== arg.base)
      globalThis.__flModel = await loadModel();
    const S = globalThis.__flModel;
    const loadMs = Date.now() - t0;
    advance(LOAD_SHARE);

    /* The notes stay on the internal data server; the slice carries only a reference. Cached per sandbox */
    globalThis.__flData = globalThis.__flData || {};
    if (!globalThis.__flData[datum.data.url])
    {
      const res = await fetch(datum.data.url);
      if (!res.ok)
        throw new Error(`${datum.data.url}: HTTP ${res.status}`);
      globalThis.__flData[datum.data.url] = await res.json();
    }
    const d = globalThis.__flData[datum.data.url];
    const examples = datum.data.dev ? d.dev : d.shards[datum.data.index];

    const dropCache = () =>
    {
      for (const h of S.cache.values())
        h.dispose();
      S.cache.clear();
      S.cacheBytes = 0;
    };
    /* A sandbox that moves to another site's shard drops the previous shard's cached states */
    if (datum.mode === 'train')
    {
      if (S.shard !== undefined && S.shard !== datum.data.index)
        dropCache();
      S.shard = datum.data.index;
    }

    /* Pad a prompt to its bucket length (right padding cannot affect earlier positions under a causal mask).
       The frozen layers' output depends only on the prompt, so it is cached on the GPU up to arg.cacheMB and
       reused by later epochs, rounds and evals; the oldest entries go first */
    const prep = (ids) =>
    {
      const L = arg.buckets.find((b) => b >= ids.length);
      if (!L)
        throw new Error(`prompt of ${ids.length} tokens is longer than the largest bucket`);
      if (!S.tables[L])
      {
        const r = S.q3.ropeTables(L);
        S.tables[L] = { cos: np.array(r.cos).reshape([L, m.headDim]), sin: np.array(r.sin).reshape([L, m.headDim]), mask: S.q3.causalMask(L) };
      }
      const t = S.tables[L];
      const sel = new Float32Array(L);
      sel[ids.length - 1] = 1;
      const key = ids.join(',');
      let h = S.cache.get(key), fresh = false;
      if (!h)
      {
        const padded = new Int32Array(L);
        padded.set(ids);
        h = S.lowerFwd(refs(S.lower), S.embedRows(padded, L), t.cos.ref, t.sin.ref, t.mask.ref);
        const bytes = L * H * 4;
        for (const [k0, h0] of S.cache)
        {
          if (S.cacheBytes + bytes <= arg.cacheMB * 1048576)
            break;
          S.cacheBytes -= h0.shape[0] * h0.shape[1] * 4;
          h0.dispose();
          S.cache.delete(k0);
        }
        S.cache.set(key, h);
        S.cacheBytes += bytes;
        fresh = true;
      }
      /* fresh: a new cache entry must be computed before reuse, or every later use recomputes it */
      return { h: h.ref, fresh, args: [t.cos.ref, t.sin.ref, t.mask.ref, np.array(sel).reshape([1, L]), S.finalNorm.ref, S.codeRows.ref] };
    };
    const t1 = Date.now();

    if (datum.mode === 'eval')
    {
      const p = toParams(await adapterIn());
      const preds = [];
      for (const ex of examples)
      {
        const { h, fresh, args } = prep(ex.ids);
        if (fresh)
          await h.ref.data();
        const s = Array.from(await S.scores(p.ref, refs(S.top), h, ...args).data());
        preds.push(s.indexOf(Math.max(...s)));
        advance(LOAD_SHARE + (1 - LOAD_SHARE) * preds.length / examples.length);
      }
      p.dispose();
      return { mode: 'eval', preds, n: examples.length, correct: examples.filter((ex, i) => ex.y === preds[i]).length,
               loadMs, computeMs: Date.now() - t1 };
    }

    /* train: Adam over the shard with a fresh optimizer state each round (FedAvg) */
    let p = toParams(await adapterIn());
    const solver = optax.adam(arg.lr);
    let state = solver.init(p.ref);
    const update = jax.jit((g, st, pp) => { const [u, st2] = solver.update(g, st); return [optax.applyUpdates(pp, u), st2]; });
    const yHot = (y) => { const v = new Float32Array(arg.codeTokens.length); v[y] = 1; return np.array(v).reshape([1, v.length]); };

    /* One discarded step at the longest bucket first, so the buffers the memory pool keeps fit every shorter one */
    if (!S.warmed)
    {
      const ids = new Array(arg.buckets[arg.buckets.length - 1]).fill(examples[0].ids[0]);
      const { h, args } = prep(ids);
      const [l, g] = S.step(p.ref, refs(S.top), h, ...args, yHot(0));
      await l.data();
      g.dispose();
      const h0 = S.cache.get(ids.join(','));
      S.cacheBytes -= h0.shape[0] * h0.shape[1] * 4;
      h0.dispose();
      S.cache.delete(ids.join(','));
      S.warmed = true;
    }

    const losses = [];
    let seed = datum.seed || 1;
    for (let e = 0; e < arg.epochs; e++)
    {
      const order = examples.map((_, i) => i);
      for (let i = order.length - 1; i > 0; i--)
      {
        seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
        const j = seed % (i + 1);
        [order[i], order[j]] = [order[j], order[i]];
      }
      for (const idx of order)
      {
        const { h, fresh, args } = prep(examples[idx].ids);
        if (fresh)
          await h.ref.data();
        const [l, g] = S.step(p.ref, refs(S.top), h, ...args, yHot(examples[idx].y));
        [p, state] = update(g, state, p);
        losses.push((await l.data())[0]);
        advance(LOAD_SHARE + (1 - LOAD_SHARE) * losses.length / (arg.epochs * examples.length));
      }
    }
    return { mode: 'train', n: examples.length, steps: losses.length, meanLoss: losses.reduce((a, b) => a + b, 0) / losses.length,
             adapter: await fromParams(p), loadMs, computeMs: Date.now() - t1 };
  }
  finally
  {
    clearInterval(keepAlive);
  }
}
module.exports = flWork;
