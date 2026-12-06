/** Runs attn-work.js as one DCP job in the private group; prints each result line */
'use strict';
const { connect, computeGroup } = require('../lib/dcp');
(async () =>
{
  const compute = await connect();
  const job = compute.for([process.argv[2] || 'all'], require('./attn-work'));
  job.computeGroups = [computeGroup()];
  job.public.name = 'jax-js fused attention test';
  job.requires(['./jax-js-attn', './qwen3-fused', './attn-check', './layer-bench']);
  job.requirements.environment = { webgpu: true };
  job.on('accepted', () => console.log('job', job.id));
  job.on('error', (e) => console.log('[slice error]', e.message));
  const results = await job.exec();
  for (const r of Array.from(results)) for (const line of r) console.log(JSON.stringify(line));
  process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
