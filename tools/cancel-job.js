#!/usr/bin/env node
/**
 * @file    cancel-job.js
 *          Cancel jobs you own. Stopping a client does not cancel its job, so an orphaned job keeps its slices on
 *          the workers until cancelled. Signs with the bank account that paid (DCP_PAYMENT_KEYSTORE or
 *          ~/.dcp/default.keystore): the scheduler accepts the payer or the owning account's key, and ignores the
 *          owner field. Prints the scheduler's reply: an unknown job id is not reported as an error,
 *          so check that the reply names the escrow released, or look the job up in the Portal.
 *          Usage: node tools/cancel-job.js <jobId>...
 * @author  Dan Desjardins
 * @date    2026-12-03
 */
'use strict';
const { connect, paymentKeystore } = require('../lib/dcp');

async function main()
{
  const compute = await connect();
  const owner = await paymentKeystore();
  for (const id of process.argv.slice(2))
  {
    try
    {
      const reply = await compute.cancel(id, owner, 'cancelled by owner');
      console.log(id, 'scheduler replied:', JSON.stringify(reply));
    }
    catch (e)
    {
      console.log(id, 'cancel failed:', e.message);
    }
  }
  process.exit(0);
}
main().catch((e) => { console.error(e); process.exit(1); });
