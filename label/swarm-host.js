#!/usr/bin/env node
/**
 * @file    swarm-host.js
 *          Label every note with its discharge barrier: the fine-tuned model runs in DCP sandboxes, 100 notes per
 *          slice. Workers fetch the model and the tokenized notes from the internal data server; a slice carries
 *          only a note range, and a result only the label numbers. Writes work/labels.json ({ note_id: code }).
 *          Usage: node label/swarm-host.js --server http://10.0.0.5:8000 [--poll-min 3]
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { WORK, connect, prepareJob, option, dataServer } = require('../lib/dcp');

const PER_SLICE = 100;
const read = (file) => JSON.parse(fs.readFileSync(path.join(WORK, file), 'utf8'));

async function main()
{
  const SERVER = dataServer();
  const P = read('prompt.json');
  const pieces = read('serve/model-ft/pieces.json');
  const decoder = read('serve/model-ft/genai_config.json').model.decoder;
  const arg = {
    base: `${SERVER}/model-ft`, graph: `${SERVER}/model-ft/model.onnx`, pieces: pieces.pieces, total: pieces.total,
    kvHeads: decoder.num_key_value_heads, headDim: decoder.head_size,
    prefixIds: P.prefixIds, suffixIds: P.suffixIds, codeTokens: P.codeTokens,
  };
  const url = `${SERVER}/data/notes-tokens.json`;
  const slices = [];
  for (let i = 0; i < P.noteIds.length; i += PER_SLICE)
    slices.push({ url, start: i, end: Math.min(i + PER_SLICE, P.noteIds.length) });

  const compute = await connect();
  const job = compute.for(slices, String(require('./swarm-work')), [arg]);
  await prepareJob(job);
  job.public.name = `Swarm labelling: ${P.noteIds.length} notes`;
  job.requires(['ort-webgpu-dcp/ort-jspi.js']);
  job.requirements.environment = { webgpu: true };
  const t0 = Date.now();
  const got = new Map();
  let allIn;
  const complete = new Promise((resolve) => { allIn = resolve; });
  const keep = (n, value) =>
  {
    if (got.has(n))
      return;
    got.set(n, value);
    if (got.size % 10 === 0)
      console.log(`  ${got.size}/${slices.length} slices, ${((Date.now() - t0) / 60000).toFixed(1)} min`);
    if (got.size === slices.length)
      allIn();
  };
  job.on('result', (ev) => keep(ev.sliceNumber, ev.result));
  job.on('error', (e) => console.log('[slice error]', e.message));

  /* Temporary, as in train/fl-host.js: result events can be lost on long jobs, so also poll the scheduler for
     stored results every --poll-min minutes. Remove once the platform guarantees result delivery. */
  let poll;
  job.on('accepted', () =>
  {
    console.log(`job ${job.id}: ${slices.length} slices`);
    const { fetchResults } = require('dcp/job');
    let busy = false;
    poll = setInterval(async () =>
    {
      if (busy)
        return;
      busy = true;
      try
      {
        for (const r of await fetchResults(job.id))
          keep(r.slice, r.value);
      }
      catch (e)
      {
        console.log('[result poll]', e.message);
      }
      busy = false;
    }, Number(option('poll-min', 3)) * 60000);
  });
  const exec = job.exec();
  const first = await Promise.race([exec.then((rs) => Array.from(rs)), complete.then(() => null)]);
  clearInterval(poll);
  const results = first || slices.map((_, i) => got.get(i + 1));

  const labels = {};
  results.forEach((r, s) => r.labels.forEach((c, i) => { labels[P.noteIds[s * PER_SLICE + i]] = P.codes[c]; }));
  fs.writeFileSync(path.join(WORK, 'labels.json'), JSON.stringify(labels));
  const ms = results.flatMap((r) => r.noteMs);
  console.log(`labelled ${ms.length} notes in ${((Date.now() - t0) / 60000).toFixed(1)} min, ${Math.round(ms.reduce((a, b) => a + b, 0) / ms.length)} ms per note in the sandbox`);
  process.exit(0);
}
main().catch((e) => { console.error(e); process.exit(1); });
