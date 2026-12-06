/**
 * @file    qwen3-jax.js
 *          Qwen3 decoder layer in jax-js, with optional LoRA on all seven projections: RMSNorm, per-head q/k
 *          RMSNorm, rotary embeddings, grouped-query attention, causal softmax and a SiLU-gated MLP.
 *          Every function consumes its array arguments (jax-js ownership rules); pass .ref for anything reused.
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
module.exports = function makeQwen3(jax, cfg)
{
  const np = jax.numpy;
  const { hidden: H, heads: NH, kvHeads: KV, headDim: HD, eps, scale } = cfg;
  const theta = cfg.ropeTheta || 1e6;

  /* RoPE tables as transformers builds them: inv_freq over half the head, duplicated */
  function ropeTables(S)
  {
    const cos = new Float32Array(S * HD), sin = new Float32Array(S * HD);
    for (let p = 0; p < S; p++)
      for (let i = 0; i < HD / 2; i++)
      {
        const f = p * (1 / Math.pow(theta, (2 * i) / HD));
        cos[p * HD + i] = cos[p * HD + i + HD / 2] = Math.cos(f);
        sin[p * HD + i] = sin[p * HD + i + HD / 2] = Math.sin(f);
      }
    return { cos, sin };
  }

  function causalMask(S)
  {
    const m = new Float32Array(S * S);
    for (let i = 0; i < S; i++)
      for (let j = i + 1; j < S; j++)
        m[i * S + j] = -1e9;
    return np.array(m).reshape([S, S]);
  }

  const rms = (t, w) => t.ref.div(np.sqrt(np.square(t).mean(-1, { keepdims: true }).add(eps))).mul(w);
  /* Frozen weights are float32, float16 or 4-bit {p, s}; activations stay float32. No A means no LoRA */
  const shifts = new Uint32Array([0, 4, 8, 12, 16, 20, 24, 28]);
  const f32 = (W) =>
  {
    if (W.p)
    {
      /* p: uint32 [in/8, out], nibble k of row i holds input row 8i+k as q+8; s: float32 [in/64, out] */
      const [r8, out] = W.p.shape;
      const sh = np.array(shifts, { dtype: np.uint32 }).reshape([1, 8, 1]);
      const q = np.bitwiseAnd(np.rightShift(np.broadcastTo(np.expandDims(W.p, 1), [r8, 8, out]), sh), 15);
      return q.astype(np.float32).sub(8).reshape([r8 / 8, 64, out]).mul(np.expandDims(W.s, 1)).reshape([r8 * 8, out]);
    }
    return W.dtype === np.float16 ? W.astype(np.float32) : W;
  };
  const proj = (t, W, A, B) => (A ? np.matmul(t.ref, f32(W)).add(np.matmul(np.matmul(t, A), B).mul(scale)) : np.matmul(t, f32(W)));
  const rotHalf = (t) => { const [t1, t2] = np.split(t, 2, -1); return np.concatenate([t2.mul(-1), t1], -1); };
  const rope = (t, cos, sin) => t.ref.mul(cos).add(rotHalf(t).mul(sin));
  /* the sigmoid gradient is NaN below about -88 (exp overflows float32); clipping to +-80 keeps it finite */
  const silu = (z) => z.ref.mul(jax.nn.sigmoid(np.clip(z, -80, 80)));
  const repeatKV = (t, S) => np.broadcastTo(np.expandDims(t, 1), [KV, NH / KV, S, HD]).reshape([NH, S, HD]);

  /** One decoder layer. fz: frozen weights, lr: LoRA {A_q, B_q, ...} or null for a frozen layer, x: [S, H] */
  function layer(lrIn, fz, x, cos, sin, mask)
  {
    const lr = lrIn || {};
    const S = x.shape[0];
    const h = rms(x.ref, fz.norm_input_layernorm);
    let q = proj(h.ref, fz.W_q, lr.A_q, lr.B_q).reshape([S, NH, HD]).transpose([1, 0, 2]);
    let k = proj(h.ref, fz.W_k, lr.A_k, lr.B_k).reshape([S, KV, HD]).transpose([1, 0, 2]);
    const v = proj(h, fz.W_v, lr.A_v, lr.B_v).reshape([S, KV, HD]).transpose([1, 0, 2]);
    q = rope(rms(q, fz.norm_q_norm), cos.ref, sin.ref);
    k = rope(rms(k, fz.norm_k_norm), cos, sin);
    let att;
    if (lrIn || globalThis.__qwenFused === false)
    {
      const scores = np.matmul(q, repeatKV(k, S).transpose([0, 2, 1])).mul(1 / Math.sqrt(HD)).add(mask);
      att = np.matmul(jax.nn.softmax(scores, -1), repeatKV(v, S)).transpose([1, 0, 2]).reshape([S, NH * HD]);
    }
    else
    {
      /* frozen layer: fused causal attention over grouped heads, no score matrix (mask unused) */
      mask.dispose();
      att = jax.nn.dotProductAttention(q.transpose([1, 0, 2]), k.transpose([1, 0, 2]), v.transpose([1, 0, 2]), { isCausal: true }).reshape([S, NH * HD]);
    }
    const x2 = x.add(proj(att, fz.W_o, lr.A_o, lr.B_o));
    const h2 = rms(x2.ref, fz.norm_post_attention_layernorm);
    const mlp = silu(proj(h2.ref, fz.W_gate, lr.A_gate, lr.B_gate)).mul(proj(h2, fz.W_up, lr.A_up, lr.B_up));
    return x2.add(proj(mlp, fz.W_down, lr.A_down, lr.B_down));
  }

  return { layer, ropeTables, causalMask };
};
