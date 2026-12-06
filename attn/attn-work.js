/** Work function: fused attention correctness (vs CPU) and per-layer speed, in a DCP sandbox on WebGPU */
async function attnWork(which)
{
  /* Report every 15 s (the scheduler wants 15-30 s); `done` is the fraction of the slice finished */
  let done = 0;
  const advance = (f) => { done = Math.max(done, Math.min(1, f)); };
  progress(0);
  const keepAlive = setInterval(() => progress(done), 15000);
  try
  {
    const { jax } = require('./jax-js-attn');
    await jax.init();
    jax.defaultDevice('webgpu');
    const res = [];
    let gpu = null;
    try { const a = await navigator.gpu.requestAdapter(); gpu = a.info ? `${a.info.vendor} ${a.info.architecture} ${a.info.device || ''}`.trim() : null; } catch (e) { gpu = String(e); }
    res.push({ gpu });
    /* progress: the correctness check is the first 20%, then one share per layer bench */
    if (which !== 'layers')
      await require('./attn-check')(jax, (r) => res.push(r));
    advance(which === 'layers' ? 0 : which === 'check' ? 1 : 0.2);
    if (which !== 'check')
    {
      const lb = require('./layer-bench'), mk = require('./qwen3-fused');
      const base = which === 'layers' ? 0 : 0.2;
      const benches = [256, 448, 512].map((S) => ({ model: '0.6B', H: 1024, NH: 16, KV: 8, HD: 128, F: 3072, K: 6, S }))
        .concat([{ model: '8B', H: 4096, NH: 32, KV: 8, HD: 128, F: 12288, K: 1, S: 448 }]);
      for (let i = 0; i < benches.length; i++)
      {
        res.push(await lb(jax, mk, benches[i]));
        advance(base + (1 - base) * (i + 1) / benches.length);
      }
    }
    return res;
  }
  finally
  {
    clearInterval(keepAlive);
  }
}
module.exports = attnWork;
