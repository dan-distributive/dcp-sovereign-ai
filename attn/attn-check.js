/* Fused attention vs a float64 CPU reference (sampled rows) and vs the score-matrix composition; then timing. */
module.exports = async function attnCheck(jax, out)
{
  const np = jax.numpy;
  let s = 3;
  const rnd = (n) => Float32Array.from({ length: n }, () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return s / 4294967296 * 2 - 1; });
  for (const [L, N, KV, H] of [[256, 16, 8, 128], [448, 16, 8, 128], [130, 16, 8, 128], [448, 32, 8, 128], [512, 8, 8, 64]])
  {
    const q = rnd(L * N * H), k = rnd(L * KV * H), v = rnd(L * KV * H);
    const Q = () => np.array(q).reshape([L, N, H]), K = () => np.array(k).reshape([L, KV, H]), V = () => np.array(v).reshape([L, KV, H]);
    const run = async (fused, jit) =>
    {
      globalThis.__jaxFusedAttention = fused;
      const f = (a, b, c) => jax.nn.dotProductAttention(a, b, c, { isCausal: true });
      const y = (jit ? jax.jit(f) : f)(Q(), K(), V());
      return y.data();
    };
    const yF = await run(true, true), yE = await run(true, false), yC = await run(false, true);
    /* CPU reference on 24 sampled (row, head) pairs */
    let ref = 0, comp = 0;
    const sc = 1 / Math.sqrt(H), G = N / KV;
    for (let t = 0; t < 24; t++)
    {
      const r = (t * 97 + 13) % L, n = (t * 5) % N, kv = Math.floor(n / G);
      const w = [];
      let mx = -Infinity;
      for (let j = 0; j <= r; j++)
      {
        let d = 0;
        for (let a = 0; a < H; a++) d += q[(r * N + n) * H + a] * k[(j * KV + kv) * H + a];
        w.push(d * sc); mx = Math.max(mx, d * sc);
      }
      const e = w.map((x) => Math.exp(x - mx)), z = e.reduce((a, b) => a + b, 0);
      for (let a = 0; a < H; a++)
      {
        let acc = 0;
        for (let j = 0; j <= r; j++) acc += e[j] / z * v[(j * KV + kv) * H + a];
        const i = (r * N + n) * H + a;
        ref = Math.max(ref, Math.abs(yF[i] - acc), Math.abs(yE[i] - acc));
      }
    }
    for (let i = 0; i < yF.length; i++) comp = Math.max(comp, Math.abs(yF[i] - yC[i]));
    /* timing: queued calls under jit, fused vs composition */
    const t = {};
    for (const fused of [true, false])
    {
      globalThis.__jaxFusedAttention = fused;
      const f = jax.jit((a, b, c) => jax.nn.dotProductAttention(a, b, c, { isCausal: true }));
      const Qa = Q(), Ka = K(), Va = V();
      await f(Qa.ref, Ka.ref, Va.ref).data();
      const t0 = (globalThis.performance ? performance.now() : Date.now());
      let y;
      for (let i = 0; i < 20; i++) { if (y) y.dispose(); y = f(Qa.ref, Ka.ref, Va.ref); }
      await y.data();
      t[fused ? 'fusedMs' : 'scoreMatrixMs'] = +(((globalThis.performance ? performance.now() : Date.now()) - t0) / 20).toFixed(2);
    }
    out({ L, N, KV, H, maxErrVsCpu: +ref.toExponential(2), maxDiffVsComposition: +comp.toExponential(2), ...t });
  }
  globalThis.__jaxFusedAttention = true;
};
