#!/usr/bin/env node
/**
 * @file    fl-host.js
 *          Federated LoRA fine-tuning on DCP. Each round, every site's shard trains the shared adapter in its
 *          own slice, a dev slice scores the adapter going in, and the returned adapters are averaged by shard
 *          size (FedAvg). All rounds run in one open job, so sandboxes keep the model loaded between rounds.
 *          Slices carry only the adapter and a reference into fl-data.json on the internal data server: the
 *          notes never pass through the scheduler.
 *          Usage: node train/fl-host.js --server http://10.0.0.5:8000 [--rounds 3] [--epochs 1] [--lr 3e-4]
 *                 [--resume work/adapters/round-1.json --start-round 1]
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { WORK, connect, prepareJob, option, dataServer } = require('../lib/dcp');

const SERVER = dataServer();
const pollMin = Number(option('poll-min', 3));
/* --adapter-url: slices carry the URL of the adapter going into round r, <url>/round-<r>.f32, instead of the adapter.
   The data server must serve the ADAPTERS directory there (copy each round's .f32 if the host runs elsewhere) */
const ADAPTER_URL = option('adapter-url');
/* Raw float32 in the work function's SPEC order: layer, then q k v o gate up down, A before B */
function saveF32(ad, file)
{
  const keys = [];
  for (let j = 0; j < manifest.top; j++)
    for (const n of ['q', 'k', 'v', 'o', 'gate', 'up', 'down'])
      keys.push(`${j}.A_${n}`, `${j}.B_${n}`);
  const fd = fs.openSync(file, 'w');
  for (const k of keys)
  {
    const a = Float32Array.from(ad[k]);
    fs.writeSync(fd, new Uint8Array(a.buffer));
  }
  fs.closeSync(fd);
}
const DATA_URL = `${SERVER}/data/fl-data.json`;
const rounds = Number(option('rounds', 3));
const manifest = JSON.parse(fs.readFileSync(path.join(WORK, 'weights.json'), 'utf8'));
const data = JSON.parse(fs.readFileSync(path.join(WORK, 'serve/data/fl-data.json'), 'utf8'));
const ADAPTERS = path.join(WORK, 'adapters');

/* Prompts are padded to one of a few lengths (64 apart), so each compiled program is reused */
const longest = Math.max(...data.shards.flat().concat(data.dev).map((e) => e.ids.length));
const buckets = [256];
while (buckets[buckets.length - 1] < longest)
  buckets.push(buckets[buckets.length - 1] + 64);

const arg = {
  manifest, buckets, codeTokens: data.codeTokens,
  base: `${SERVER}/model`, pieces: Math.ceil(manifest.total / (10 * 1024 * 1024)),
  lr: Number(option('lr', 3e-4)), epochs: Number(option('epochs', 1)),
  cacheMB: Number(option('cache-mb', 300)),
};

/* LoRA init as peft does it: A uniform in +-1/sqrt(in), B zero */
function initAdapter()
{
  const H = manifest.hidden, R = manifest.rank, Q = manifest.heads * manifest.headDim, KV = manifest.kvHeads * manifest.headDim;
  const dims = { q: [H, Q], k: [H, KV], v: [H, KV], o: [Q, H], gate: [H, manifest.ffn], up: [H, manifest.ffn], down: [manifest.ffn, H] };
  let s = 2026;
  const ad = {};
  for (let j = 0; j < manifest.top; j++)
    for (const [n, [din, dout]] of Object.entries(dims))
    {
      const A = new Float32Array(din * R), bound = 1 / Math.sqrt(din);
      for (let i = 0; i < A.length; i++)
      {
        s = (Math.imul(s, 1103515245) + 12345) >>> 0;
        A[i] = (s / 4294967296 * 2 - 1) * bound;
      }
      ad[`${j}.A_${n}`] = A;
      ad[`${j}.B_${n}`] = new Float32Array(R * dout);
    }
  return ad;
}

/* FedAvg: mean of the sites' adapters weighted by their number of examples */
function average(results)
{
  const total = results.reduce((a, r) => a + r.n, 0);
  const out = {};
  for (const k of Object.keys(results[0].adapter))
  {
    const acc = new Float32Array(results[0].adapter[k].length);
    for (const r of results)
    {
      const a = Float32Array.from(Object.values(r.adapter[k]));
      for (let i = 0; i < acc.length; i++)
        acc[i] += a[i] * (r.n / total);
    }
    out[k] = acc;
  }
  return out;
}

/* One open job for all rounds; slices are added per round and results matched by slice number (from 1) */
async function openJob(compute, name)
{
  const { addSlices, fetchResults } = require('dcp/job');
  const job = compute.for([], String(require('./fl-work')), [arg]);
  job.autoClose = false;
  await prepareJob(job);
  job.public.name = name;
  job.requires(['jax-js/jax-js.js', './qwen3-jax']);
  job.requirements.environment = { webgpu: true };
  const pending = new Map();
  let next = 1;
  const deliver = (n, value) =>
  {
    const done = pending.get(n);
    pending.delete(n);
    if (done)
      done(value);
  };
  job.on('result', (ev) => deliver(ev.sliceNumber, ev.result));
  job.on('error', (e) => console.log('[slice error]', e.message));
  let exec;
  await new Promise((resolve, reject) =>
  {
    job.on('accepted', () => { console.log('job', job.id); resolve(); });
    exec = job.exec().catch(reject);
  });

  /* Temporary: a lost result event used to stall a run for hours, so also poll the scheduler for stored
     results every pollMin minutes. Fetching does not remove a result; a slice is delivered once, by whichever path is first.
     Remove once the platform guarantees result delivery. */
  let polling = false;
  const poll = setInterval(async () =>
  {
    if (polling || !pending.size)
      return;
    polling = true;
    try
    {
      for (const r of await fetchResults(job.id))
        if (pending.has(r.slice))
        {
          console.log(`slice ${r.slice} result fetched by polling`);
          deliver(r.slice, r.value);
        }
    }
    catch (e)
    {
      console.log('[result poll]', e.message);
    }
    polling = false;
  }, pollMin * 60000);

  /* The scheduler reassigns a slice whose worker stops reporting progress */
  async function one(datum)
  {
    const n = next++;
    const result = new Promise((resolve) => pending.set(n, resolve));
    await addSlices([datum], job.id);
    return result;
  }
  return {
    run: (slices) => Promise.all(slices.map(one)),
    close: async () => { clearInterval(poll); job.close(); await exec; },
  };
}

async function main()
{
  const compute = await connect();
  const load = (file) => Object.fromEntries(Object.entries(JSON.parse(fs.readFileSync(file, 'utf8'))).map(([k, v]) => [k, Float32Array.from(v)]));
  const save = (ad, file) => fs.writeFileSync(file, JSON.stringify(Object.fromEntries(Object.entries(ad).map(([k, v]) => [k, Array.from(v)]))));
  let adapter = option('resume') ? load(option('resume')) : initAdapter();
  fs.mkdirSync(ADAPTERS, { recursive: true });
  const job = await openJob(compute, `Federated fine-tune: ${data.sites.length} sites, ${rounds} rounds`);

  /* Round r trains on every shard and scores the adapter going in; the last round only scores */
  for (let r = Number(option('start-round', 0)); r <= rounds; r++)
  {
    const t0 = Date.now();
    if (ADAPTER_URL)
      saveF32(adapter, path.join(ADAPTERS, `round-${r}.f32`));
    const given = ADAPTER_URL ? { adapterUrl: `${ADAPTER_URL}/round-${r}.f32` } : { adapter };
    const train = r < rounds ? data.shards.map((_, i) => ({ mode: 'train', data: { url: DATA_URL, index: i }, ...given, seed: 1000 * r + i + 1 })) : [];
    const res = await job.run([...train, { mode: 'eval', data: { url: DATA_URL, dev: true }, ...given }]);
    const ev = res.pop();
    console.log(JSON.stringify({ afterRounds: r, devAccuracy: +(ev.correct / ev.n).toFixed(3),
      sites: data.sites, examples: res.map((x) => x.n), trainLoss: res.map((x) => +x.meanLoss.toFixed(3)),
      msPerStep: res.map((x) => Math.round(x.computeMs / x.steps)), wallSec: Math.round((Date.now() - t0) / 1000) }));
    if (res.length)
    {
      adapter = average(res);
      save(adapter, path.join(ADAPTERS, `round-${r + 1}.json`));
    }
  }
  await job.close();
  console.log(`adapter: ${path.join(ADAPTERS, `round-${rounds}.json`)}`);
  process.exit(0);
}
main().catch((e) => { console.error(e); process.exit(1); });
