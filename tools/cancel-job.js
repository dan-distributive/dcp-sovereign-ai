#!/usr/bin/env node
/**
 * @file    cancel-job.js
 *          Cancel jobs you own. Stopping a client does not cancel its job, so an orphaned job keeps its slices on
 *          the workers until cancelled.
 *          Usage: node tools/cancel-job.js <jobId>...
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
'use strict';
const { connect } = require('../lib/dcp');

async function main()
{
  const compute = await connect();
  const owner = await require('dcp/identity').get();
  for (const id of process.argv.slice(2))
  {
    try
    {
      await compute.cancel(id, owner, 'cancelled by owner');
      console.log(id, 'cancelled');
    }
    catch (e)
    {
      console.log(id, 'cancel failed:', e.message);
    }
  }
  process.exit(0);
}
main().catch((e) => { console.error(e); process.exit(1); });
