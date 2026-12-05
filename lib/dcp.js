/**
 * @file    dcp.js
 *          DCP setup shared by the job scripts. Configured from the environment:
 *            DCP_GROUP    compute group the workers joined, as <attachKey>:<attachSecret> (required)
 *            DCP_API_KEY  API key that owns the jobs (default: your ~/.dcp identity keystore)
 *          The bank account that pays for the jobs is ~/.dcp/default.keystore.
 * @author  Dan Desjardins
 * @date    2026-12-05
 */
'use strict';
const path = require('path');

const ROOT = path.join(__dirname, '..');
const WORK = path.join(ROOT, 'work');

/** Initialize dcp-client and return the compute API */
async function connect()
{
  await require('dcp-client').init();
  if (process.env.DCP_API_KEY)
    await require('dcp/identity').set(process.env.DCP_API_KEY);
  return require('dcp/compute');
}

/** The compute group to run in; jobs never go to the public group, since workers must reach the data server */
function computeGroup()
{
  const [attachKey, attachSecret] = (process.env.DCP_GROUP || '').split(':');
  if (!attachKey || !attachSecret)
    throw new Error('set DCP_GROUP=<attachKey>:<attachSecret> for the compute group your workers joined');
  return { attachKey, attachSecret };
}

/** Command-line option --name value, or a default */
function option(name, dflt)
{
  const i = process.argv.indexOf('--' + name);
  return i >= 0 ? process.argv[i + 1] : dflt;
}

/** Base URL of the internal data server (--server or DATA_SERVER) */
function dataServer()
{
  const url = option('server', process.env.DATA_SERVER);
  if (!url)
    throw new Error('set --server or DATA_SERVER to the internal data server, e.g. http://10.0.0.5:8000');
  return url.replace(/\/$/, '');
}

module.exports = { ROOT, WORK, connect, computeGroup, option, dataServer };
