#!/usr/bin/env node
/**
 * @file    ask.js
 *          The analyst step: answer "what is keeping ALC patients in our beds, by site and quarter?" Selects the
 *          ALC episodes and their notes, takes one barrier label per note, rolls notes up to one barrier per
 *          episode, attributes ALC days and writes work/answer.md. The episode table's own barrier column is used
 *          only at the end, to score the answer.
 *          Usage: node answer/ask.js [--labels work/labels.json | --labels oracle]
 *          (oracle uses the hidden true labels: the answer a perfect labeller would give)
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
'use strict';
const fs = require('fs');
const path = require('path');
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };
const WORK = path.join(__dirname, '..', 'work');
const DATA = path.join(WORK, 'data');
const BARRIERS = ['LTC', 'HOMECARE', 'REHAB', 'HOUSING', 'FAMILY', 'SDM', 'FINANCIAL', 'EQUIPMENT', 'TRANSPORT', 'DECLINES', 'OTHER'];
const SITE_NAMES = { A: 'Site A', B: 'Site B', C: 'Site C', D: 'Site D' };

function readCsv(file)
{
  const [head, ...rows] = fs.readFileSync(path.join(DATA, file), 'utf8').trim().split('\n');
  const cols = head.split(',');
  return rows.map((r) => Object.fromEntries(r.split(',').map((v, i) => [cols[i], v])));
}
const readJsonl = (file) => fs.readFileSync(path.join(DATA, file), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const quarter = (iso) => 'Q' + (Math.floor((Number(iso.slice(5, 7)) - 1) / 3) + 1);
const pct = (x) => (100 * x).toFixed(0) + '%';

function labelNotes(source)
{
  if (source === 'oracle')
    return Object.fromEntries(readJsonl('note_labels.hidden.jsonl').map((l) => [l.note_id, l.primary]));
  return JSON.parse(fs.readFileSync(source, 'utf8'));
}

/* One barrier per episode: the most frequent active barrier across its notes; ties go to the later note.
   NONE and MEDICAL say nothing about why a patient is waiting, so they do not vote. */
function episodeBarrier(epNotes, labels)
{
  const votes = {}, last = {};
  epNotes.sort((a, b) => a.note_date.localeCompare(b.note_date)).forEach((n, i) =>
  {
    const c = labels[n.note_id];
    if (BARRIERS.includes(c)) { votes[c] = (votes[c] || 0) + 1; last[c] = i; }
  });
  const best = Object.keys(votes).sort((a, b) => votes[b] - votes[a] || last[b] - last[a])[0];
  return best || 'UNKNOWN';
}

/* ALC days by site x quarter x barrier, and each barrier's share of a site-quarter's days */
function rollup(episodes, barrierOf)
{
  const days = {};
  for (const e of episodes)
  {
    const k = `${e.site}|${quarter(e.alc_start)}`, b = barrierOf(e);
    days[k] = days[k] || {};
    days[k][b] = (days[k][b] || 0) + Number(e.alc_days);
  }
  const share = (site, q, b) => { const d = days[`${site}|${q}`] || {}; const t = Object.values(d).reduce((a, x) => a + x, 0); return t ? (d[b] || 0) / t : 0; };
  return { days, share };
}

function findings(episodes, R)
{
  const out = [];
  const total = {};
  for (const e of episodes) total[R.barrier(e)] = (total[R.barrier(e)] || 0) + Number(e.alc_days);
  const all = Object.values(total).reduce((a, x) => a + x, 0);
  const ranked = Object.keys(total).sort((a, b) => total[b] - total[a]);
  out.push({ kind: 'top', text: `${ranked[0]} accounts for ${pct(total[ranked[0]] / all)} of ALC days across all sites, then ${ranked[1]} (${pct(total[ranked[1]] / all)}).` });
  for (const site of Object.keys(SITE_NAMES))
  {
    let best = null;
    for (const b of BARRIERS.filter((x) => x !== ranked[0]))
    {
      const q1 = R.roll.share(site, 'Q1', b), q4 = R.roll.share(site, 'Q4', b);
      if (!best || q4 - q1 > best.rise) best = { b, q1, q4, rise: q4 - q1 };
    }
    if (best && best.rise >= 0.1)
      out.push({ kind: 'rise', site, barrier: best.b,
                 text: `${SITE_NAMES[site]}: ${best.b} rose from ${pct(best.q1)} of ALC days in Q1 to ${pct(best.q4)} in Q4.` });
  }
  return out;
}

function main()
{
  const source = opt('labels', path.join(WORK, 'labels.json'));
  /* 1. Structured data: the year's ALC episodes and their notes */
  const episodes = readCsv('alc_episodes.csv');
  const epIds = new Set(episodes.map((e) => e.episode_id));
  const notes = readJsonl('notes.jsonl').filter((n) => epIds.has(n.episode_id));
  /* 2. One barrier code per note, from the swarm */
  const labels = labelNotes(source);
  /* 3. Roll up to episodes and ALC days */
  const byEp = {};
  for (const n of notes) (byEp[n.episode_id] = byEp[n.episode_id] || []).push(n);
  const inferred = Object.fromEntries(episodes.map((e) => [e.episode_id, episodeBarrier(byEp[e.episode_id] || [], labels)]));
  const R = { barrier: (e) => inferred[e.episode_id] };
  R.roll = rollup(episodes, R.barrier);
  const found = findings(episodes, R);
  /* 4. Score against the episode table's ground truth (never used above) */
  const T = { barrier: (e) => e.primary_barrier };
  T.roll = rollup(episodes, T.barrier);
  const truth = findings(episodes, T);
  const epAcc = episodes.filter((e) => inferred[e.episode_id] === e.primary_barrier).length / episodes.length;
  const truthNotes = Object.fromEntries(readJsonl('note_labels.hidden.jsonl').map((l) => [l.note_id, l.primary]));
  const noteAcc = notes.filter((n) => labels[n.note_id] === truthNotes[n.note_id]).length / notes.length;

  const L = [];
  L.push('# What is keeping ALC patients in our beds?', '');
  L.push(`Answered from ${notes.length.toLocaleString()} discharge-planning notes for ${episodes.length.toLocaleString()} ALC episodes in 2026 (simulated data). Labels: \`${path.basename(source)}\`.`, '');
  L.push('## Findings', '', ...found.map((f) => '- ' + f.text), '');
  L.push('## Share of ALC days by barrier, site and quarter', '');
  const shown = ['LTC', 'HOMECARE', 'REHAB', 'HOUSING', 'SDM', 'FAMILY', 'TRANSPORT'];
  L.push('| Site | Quarter | ' + shown.join(' | ') + ' | ALC days |', '| --- | --- |' + shown.map(() => ' ---: |').join('') + ' ---: |');
  for (const site of Object.keys(SITE_NAMES))
    for (const q of ['Q1', 'Q2', 'Q3', 'Q4'])
    {
      const d = R.roll.days[`${site}|${q}`] || {};
      const tot = Object.values(d).reduce((a, x) => a + x, 0);
      L.push(`| ${SITE_NAMES[site]} | ${q} | ` + shown.map((b) => pct(R.roll.share(site, q, b))).join(' | ') + ` | ${tot.toLocaleString()} |`);
    }
  L.push('', '## How good is this answer?', '');
  L.push(`- Note labels correct: ${pct(noteAcc)}; episode barrier correct: ${pct(epAcc)}.`);
  const matched = truth.filter((t) => found.some((f) => f.kind === t.kind && f.site === t.site && f.barrier === t.barrier));
  L.push(`- Ground-truth findings recovered: ${matched.length} of ${truth.length}.`);
  for (const t of truth) L.push(`  - truth: ${t.text}`);
  const out = path.join(WORK, source === 'oracle' ? 'answer-oracle.md' : 'answer.md');
  fs.writeFileSync(out, L.join('\n') + '\n');
  console.log(L.slice(0, 12).join('\n'));
  console.log(`... note accuracy ${pct(noteAcc)}, episode accuracy ${pct(epAcc)}, findings recovered ${matched.length}/${truth.length}; wrote ${out}`);
}
main();
