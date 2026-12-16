# Sovereign AI on DCP

Fine-tune an open AI model on your own data and put it to work, using computers you already own. The data
never leaves your network.

This repository runs the whole pipeline from the blog post
**[Sovereign AI inside the building](https://people.distributive.network/dandesjardins/sovereign-ai/)** on
[DCP](https://distributive.network), Distributive's compute platform. It uses a fictional four-site hospital
network and its synthetic patient notes. It answers a real operational question:
**what is keeping ALC (alternate level of care) patients in our beds, by site and by quarter?**

1. **Data.** Generate one year of synthetic admissions, ALC episodes and 8,071 discharge-planning notes.
2. **Federated fine-tune.** Each site trains a LoRA adapter for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
   on its own notes, inside DCP worker sandboxes on WebGPU ([jax-js](https://github.com/ekzhang/jax-js)). The host
   averages the adapters (FedAvg) and repeats for 3 rounds.
3. **Build.** Merge the adapter into the model, compress it to int4 ONNX and score it on held-out notes.
4. **Swarm labelling.** The fine-tuned model labels every note with its discharge barrier, 100 notes per slice,
   across all the workers (onnxruntime-web on WebGPU).
5. **Answer.** The labels are rolled up with the structured data into ALC days by barrier, site and quarter.

The notes stay on an internal data server that only your workers can reach. Workers fetch the model and data from
it directly. The DCP scheduler only ever sees the work function, the LoRA adapters, data references and the
resulting labels. It never sees note text or token ids.

## Results

This code, run end to end on two AWS g4dn.xlarge workers (NVIDIA T4):

- **Fine-tune:** dev accuracy 8% (base model) -> 86% -> 95% -> 96% over 3 rounds, about 14 minutes.
  Federated training matched central training on the pooled data in our tests.
- **Held-out test, int4 ONNX:** accuracy 92.3%, macro F1 0.82.
- **Swarm:** 8,071 notes labelled in 13 minutes, about 145 ms per note.
- **Answer:** 96% of notes and 93% of episodes labelled correctly. Both true findings were recovered:
  - LTC accounts for 61% of ALC days (truth: 62%).
  - At Site B, home care rose from 11% of ALC days in Q1 to 40% in Q4 (truth: 41%).

Single runs vary by a few points. The run in the blog post reached 97% dev and 95% held-out accuracy.

Fine-tuning a 0.6B model in a web sandbox takes about 4.3 GB per worker (GPU plus host memory), down from 11.2 GB.
How that was done:
[Fine-tuning an LLM in a web sandbox: jax-js on WebGPU, 3x faster with 62% less memory](https://people.distributive.network/dandesjardins/jax-js-webgpu/).

## What you need

- **Workers:** machines with a WebGPU-capable GPU running `dcp-worker`, joined to a private compute group. This
  was tested with 16 GB NVIDIA T4s on Ubuntu. Provisioning scripts are in `deploy/`.
- **An admin box inside the network:** runs the Python steps and the data server.
  - Python 3.12, `pip install -r requirements.txt` (a CPU-only torch is enough)
  - about 16 GB of RAM for the ONNX build
- **A host for the job scripts:** Node 22+ and `npm install`. This can be the admin box.
- **A DCP account** with compute credits, and a compute group (below).

### DCP keys

The job scripts use two keys, both in `~/.dcp/` by default:

- **Identity** (`id.keystore`): signs the requests. Use an API key from the Portal instead with
  `DCP_API_KEY`, or another keystore file with `DCP_IDENTITY_KEY=<path>`. Some DCP tools create a random
  `id.keystore` if none exists, so an unfamiliar address there is usually one of those. An API key with the
  `job-creation` purpose is enough: it deploys, and a key with `job.exec` may also fetch results, pause and
  cancel the jobs it deployed. To cancel or fetch from a different key, give that one `job-management`. See
  [Identity and access](https://docs.dcp.dev/api/jnu/access.html).
- **Bank account** (`default.keystore`): pays for the jobs, and can cancel any job it paid for. To use another
  account, download its keystore from the Portal's Bank page and point `DCP_PAYMENT_KEYSTORE` at it. Its
  passphrase is asked for when a job is deployed. If you have lost it, the Bank page can download the account's
  keystore again with a new passphrase.

`node tools/whoami.js` prints which identity and bank account the scripts will use, without deploying anything;
compare the addresses with the Portal.

### Compute group

Jobs run only in a private compute group, never the public one, because only your workers can reach the data
server. Compute groups are created by Distributive: ask for one, and you get a join key and secret for the
workers and an attach key and secret for the jobs (`DCP_GROUP`).

Using an existing group whose workers were not set up with `deploy/provision-worker.sh`: every worker must be able
to reach the data server on the network, and must allow its origin (`allowOrigins.any` in the worker's
`dcp-config.js`, as `provision-worker.sh` writes it), or every slice fails on its first fetch. Distributive can
instead allow the origin for the whole group, for workers configured to trust their group's origins.

**Browser workers** (the Portal's Worker page) need `deploy/data-server.py`, which sends the CORS and
Private Network Access headers a web page needs; it allows the Portal's origin only (`ALLOW_ORIGINS` to change).
A browser also refuses plain `http://` from an HTTPS page unless the server is on the same machine
(`127.0.0.1`), so without HTTPS and a trusted certificate this works only with the data server on the worker's
own machine. Joining a compute group
from the Worker page is not in the Portal's interface yet.

The job scripts are configured from the environment:

| Variable | Meaning |
|---|---|
| `DCP_GROUP` | your compute group, as `attachKey:attachSecret` (required) |
| `DATA_SERVER` | base URL of the internal data server, e.g. `http://10.0.0.5:8000` (or pass `--server`) |
| `DCP_API_KEY` | API key to use as the identity (optional; default `~/.dcp/id.keystore`) |
| `DCP_PAYMENT_KEYSTORE` | keystore file of the bank account that pays (optional; default `~/.dcp/default.keystore`) |

The sandboxes load two libraries from DCP's package manager with `job.requires`: `jax-js` (training) and
`ort-webgpu-dcp` (labelling). Both are published there already; nothing to install.

## Run it

Everything the pipeline makes goes under `work/`.

```bash
# Admin box: data, base model, training inputs
python3 -m venv .venv && . .venv/bin/activate   # Ubuntu: sudo apt install python3.12-venv first
pip install -r requirements.txt
python3 data/generate.py
hf download Qwen/Qwen3-0.6B --local-dir work/base   # hf comes with huggingface_hub
python3 train/export_weights.py          # weights in 10 MiB pieces -> work/serve/model/
python3 train/make_shards.py             # one shard per site (A, B, C+D) + dev set -> work/serve/data/
deploy/data-server.sh 10.0.0.5           # private address only; leave running

# Workers (each machine, once)
deploy/provision-driver.sh               # fresh GPU servers only (pins the 570 driver); then reboot
DCP_JOIN_KEY=... DCP_JOIN_SECRET=... DATA_SERVER=http://10.0.0.5:8000 PAYMENT_ADDRESS=0x... deploy/provision-worker.sh

# Host: federated fine-tune
npm install
export DCP_GROUP=... DATA_SERVER=http://10.0.0.5:8000
node train/fl-host.js                    # -> work/adapters/round-3.json

# Admin box: merge, int4 ONNX, held-out score, publish to the data server
build/build_onnx.sh work/adapters/round-3.json
python3 label/tokenize_notes.py

# Host: swarm labelling and the answer
node label/swarm-host.js                 # -> work/labels.json
node answer/ask.js                       # -> work/answer.md
```

On a single machine, use `127.0.0.1` everywhere: `deploy/data-server.sh 127.0.0.1` and
`DATA_SERVER=http://127.0.0.1:8000`. Not `localhost`, which often resolves to the IPv6 address `::1` first, so
the sandboxes cannot reach a server listening on `127.0.0.1`.

If the host is not the admin box, copy these files to it, keeping their paths under `work/`:

- for `fl-host.js`: `work/weights.json` and `work/serve/data/fl-data.json`
- for `swarm-host.js`: `work/prompt.json`, `work/serve/model-ft/pieces.json` and
  `work/serve/model-ft/genai_config.json`
- for `ask.js`: `work/data/`

and copy `work/adapters/round-3.json` from the host back to the admin box before `build/build_onnx.sh`.

To see the answer a perfect labeller would give, run `node answer/ask.js --labels oracle`.

`onnxruntime` and `onnxruntime-genai` send usage telemetry to Microsoft by default. `build/eval_labels.py` turns it
off; the ONNX builder (`build/build_onnx.sh`) does not offer a switch, so block `mobile.events.data.microsoft.com`
on the admin box if nothing may leave the network. Nothing breaks without it.

`tools/cancel-job.js <jobId>` cancels a job left running after a host is stopped. It prints the scheduler's reply;
an unknown job id is not reported as an error, so check the job in the Portal.

## Qwen3-8B on 16 GB GPUs

The same fine-tune runs on Qwen3-8B, with the frozen layers in 4-bit and LoRA on the top 4 layers. On two NVIDIA
T4s (16 GB), three federated rounds took dev accuracy from 87.3% to 88.7%, 91.3% and then 93.0%. Each worker used
8.4 GB of GPU memory at 1.7 s per step, and a round took 52 to 62 minutes.

```
python3 train/export_weights.py --base <Qwen3-8B dir> --bits 4      # 9 GB of pieces in work/serve/model/
node train/fl-host.js --server <data server> --rounds 3 --adapter-url <data server>/adapters
```

- `--adapter-url`: an 8B adapter is about 19 MB of float32 per round, too big to send inline (`addSlices` hangs on
  ~105 MB of JSON, and parsing it runs the sandbox out of heap). The host writes `work/adapters/round-<r>.f32`, and
  the work function fetches it from `<url>/round-<r>.f32`. If the host does not run on the data server, copy the
  file into the data server's `serve/adapters/` before each round.
- `--resume work/adapters/round-<r>.json --start-round <r>` restarts from a saved round.
- The host also polls `fetchResults` every `--poll-min` minutes (default 3), because result events can stop
  arriving on long open jobs. This is temporary, until DCP delivers them reliably.
- `train/bench-host.js` measures memory and step time without a full run; `--only-top` measures the top stage of
  the split (4.2 GB peak, 0.32 s per step on a T4).
- Not yet working: 8B on 8 GB machines, and LoRA on all 36 layers (crashes while loading on a 16 GB GPU).

## Where next

What model sizes fit on which machines, and the path to 8B models and beyond:
[How big a model can your own machines train?](https://people.distributive.network/dandesjardins/training-capacity/)

## Layout

```
data/      generate.py          synthetic hospital network: admissions, ALC episodes, notes, hidden labels
train/     export_weights.py    Qwen3 as pieces for the sandboxes (frozen layers float16, or 4-bit with --bits 4)
           make_shards.py       per-site training shards and a dev set
           fl-host.js           federated rounds in one open DCP job, FedAvg
           fl-work.js           work function: LoRA training and scoring with jax-js on WebGPU
           qwen3-jax.js         Qwen3 decoder layer in jax-js
           bench-host.js        8B memory and step-time benchmark (--only-top for the split top stage)
           bench-work.js        work function for the benchmark
           jax-js-attn.js, qwen3-fused.js   copies of attn/'s, loaded by bench-host.js --lib attn
build/     build_onnx.sh        merge, int4 ONNX, held-out score, publish
           merge_adapter.py, eval_labels.py
label/     tokenize_notes.py    notes -> token ids for the data server
           swarm-host.js        labelling job, 100 notes per slice
           swarm-work.js        work function: onnxruntime-web on WebGPU, cached prompt prefix
attn/      attn-host.js         fused attention: correctness vs CPU and per-layer speed, as one DCP job
           attn-work.js, attn-check.js, layer-bench.js
           qwen3-fused.js, jax-js-attn.js   decoder layer and jax-js bundle with fused attention
answer/    ask.js               roll labels up into the answer, and score it against the truth
deploy/    provision-driver.sh, provision-worker.sh, data-server.sh (runs data-server.py)
lib/       dcp.js, common.py, pieces.py, prompt.json
tools/     whoami.js            which identity and bank account the scripts will use
           cancel-job.js        cancel an orphaned job
```

## Notes

- **The sandboxes stay warm.** A sandbox loads the model once and reuses it in later slices. This applies to the
  base weights, compiled kernels and cached activations during training, and to the ONNX session and prompt cache
  during labelling. The fine-tune keeps all its rounds in one open job for that reason.
- **Private group only.** A worker outside your network cannot reach the data server, so it would fail any slice
  it picked up. Jobs always target `DCP_GROUP`.
- **Stopping a host does not cancel its job.** Use `tools/cancel-job.js <jobId>`.
- **A worker that ends every slice in seconds** (log shows `Terminated` with no `Slice Completed`, `nvidia-smi`
  shows no memory in use): run `sudo systemctl restart dcp-evaluator dcp-worker`. Seen once on dcp-worker 8.0.1,
  on the next job after the fine-tune.
- **A worker that restarts in a loop** (`journalctl -u dcp-worker` shows `Must initWorker before posting
  messages`, then `shutdown, exit code = 25`, and the restart counter climbs): the evaluator on port 9000 is stale,
  often left from an earlier install. Run `sudo systemctl restart dcp-evaluator dcp-worker`. If that does not
  stop it, `sudo ss -ltnp | grep ':9000'` shows what holds the port; stop that process and restart both again.
- **The data is synthetic.** It does not describe any real patient, staff member or facility. The barrier mix
  differs by site and drifts by quarter, so there is a real answer to find.

## License

MIT
