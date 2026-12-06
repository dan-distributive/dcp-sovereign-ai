/* ms per frozen Qwen3 layer (random weights), fused attention vs our composition, plus output agreement */
module.exports = async function layerBench(jax, makeQwen3, cfg)
{
  const np = jax.numpy;
  const { H, NH, KV, HD, F, K, S } = cfg;
  let s = 1;
  const rnd = (n, sc) => Float32Array.from({ length: n }, () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s / 4294967296 - 0.5) * sc; });
  const W = [];
  for (let i = 0; i < K; i++)
    W.push({ W_q: np.array(rnd(H * NH * HD, 0.06)).reshape([H, NH * HD]), W_k: np.array(rnd(H * KV * HD, 0.06)).reshape([H, KV * HD]),
             W_v: np.array(rnd(H * KV * HD, 0.06)).reshape([H, KV * HD]), W_o: np.array(rnd(NH * HD * H, 0.04)).reshape([NH * HD, H]),
             W_gate: np.array(rnd(H * F, 0.04)).reshape([H, F]), W_up: np.array(rnd(H * F, 0.04)).reshape([H, F]), W_down: np.array(rnd(F * H, 0.04)).reshape([F, H]),
             norm_input_layernorm: np.ones([H]), norm_post_attention_layernorm: np.ones([H]), norm_q_norm: np.ones([HD]), norm_k_norm: np.ones([HD]) });
  const q3 = makeQwen3(jax, { hidden: H, heads: NH, kvHeads: KV, headDim: HD, eps: 1e-6, scale: 2, ropeTheta: 1e6 });
  const r = q3.ropeTables(S);
  const cos = np.array(r.cos).reshape([S, HD]), sin = np.array(r.sin).reshape([S, HD]), mask = q3.causalMask(S);
  const x0 = rnd(S * H, 1);
  const out = { ...cfg }, ys = {};
  const fwd = {}, times = { false: [], true: [] };
  for (const fused of [false, true])
    fwd[fused] = jax.jit((Ws, x, c, sn, m) => { for (let i = 0; i < Ws.length; i++) { const last = i === Ws.length - 1; x = q3.layer(null, Ws[i], x, last ? c : c.ref, last ? sn : sn.ref, last ? m : m.ref); } return x; });
  /* alternate base and fused each rep so load spikes hit both */
  for (let rep = 0; rep < 9; rep++)
    for (const fused of rep % 2 ? [true, false] : [false, true])
    {
      globalThis.__qwenFused = fused;
      const t0 = performance.now();
      const y = fwd[fused](W.map((w) => Object.fromEntries(Object.entries(w).map(([k, v]) => [k, v.ref]))), np.array(x0).reshape([S, H]), cos.ref, sin.ref, mask.ref);
      const d = await y.data();
      if (rep === 0) ys[fused] = d; else times[fused].push(performance.now() - t0);
    }
  for (const fused of [false, true])
  {
    const t = times[fused].sort((a, b) => a - b);
    out[fused ? 'fusedMsPerLayer' : 'baseMsPerLayer'] = +(t[t.length >> 1] / K).toFixed(2);
  }
  let rel = 0, nrm = 0;
  for (let i = 0; i < ys[true].length; i++) { rel = Math.max(rel, Math.abs(ys[true][i] - ys[false][i])); nrm = Math.max(nrm, Math.abs(ys[false][i])); }
  out.maxRelDiff = +(rel / nrm).toExponential(2);
  out.speedup = +(out.baseMsPerLayer / out.fusedMsPerLayer).toFixed(2);
  globalThis.__qwenFused = true;
  return out;
};
