#!/usr/bin/env node
/**
 * @file    whoami.js
 *          Shows which DCP identity deploys the jobs and which bank account pays, as the host scripts resolve them,
 *          without deploying anything or asking for a passphrase. Prints public addresses only.
 *            identity (signs requests, owns the connection): DCP_API_KEY, else DCP_IDENTITY_KEY (a keystore path),
 *              else ~/.dcp/id.keystore
 *            bank account (pays for and owns the jobs): DCP_PAYMENT_KEYSTORE, else ~/.dcp/default.keystore
 *          Compare the addresses with the Portal: API keys show their proxy key address, Bank accounts theirs.
 *          Usage: node tools/whoami.js
 * @author  Dan Desjardins
 * @date    2026-12-15
 */
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');

function keystoreAddress(file)
{
  try
  {
    const ks = JSON.parse(fs.readFileSync(file, 'utf8'));
    const address = ks.address || (ks.keystore && ks.keystore.address);
    const label = ks.label ? ` (label "${ks.label}")` : '';
    return address ? `0x${String(address).replace(/^0x/i, '')}${label}` : 'no address in file';
  }
  catch (e)
  {
    return e.code === 'ENOENT' ? 'file not found' : `unreadable: ${e.message}`;
  }
}

const dir = path.join(os.homedir(), '.dcp');
if (process.env.DCP_API_KEY)
  console.log('identity:     an API key from DCP_API_KEY (its proxy key address is on the Portal\'s API keys page)');
else if (process.env.DCP_IDENTITY_KEY && !fs.existsSync(process.env.DCP_IDENTITY_KEY))
  console.log('identity:     a keystore or private key given inline in DCP_IDENTITY_KEY');
else
{
  const file = process.env.DCP_IDENTITY_KEY || path.join(dir, 'id.keystore');
  console.log(`identity:     ${keystoreAddress(file)}  [${file}]`);
}
const bank = process.env.DCP_PAYMENT_KEYSTORE || path.join(dir, 'default.keystore');
console.log(`bank account: ${keystoreAddress(bank)}  [${bank}]`);
console.log(`compute group: ${process.env.DCP_GROUP ? process.env.DCP_GROUP.split(':')[0] + ' (attach key)' : 'DCP_GROUP not set'}`);
