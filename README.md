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
  - Python 3.12, `pip install -r requirements.txt`
  - about 16 GB of RAM for the ONNX build
- **A host for the job scripts:** Node 22+ and `npm install`. This can be the admin box.
- **A DCP account:** credits in `~/.dcp/default.keystore` pay for the jobs.

The job scripts are configured from the environment:

| Variable | Meaning |
|---|---|
| `DCP_GROUP` | your compute group, as `attachKey:attachSecret` (required; jobs never go to the public group) |
| `DCP_API_KEY` | API key that owns the jobs (optional; defaults to your `~/.dcp` identity) |
| `DATA_SERVER` | base URL of the internal data server, e.g. `http://10.0.0.5:8000` (or pass `--server`) |

## Run it

Everything the pipeline makes goes under `work/`.

```bash
# Admin box: data, base model, training inputs
pip install -r requirements.txt
python3 data/generate.py
hf download Qwen/Qwen3-0.6B --local-dir work/base
python3 train/export_weights.py          # weights in 10 MiB pieces -> work/serve/model/
python3 train/make_shards.py             # one shard per site (A, B, C+D) + dev set -> work/serve/data/
deploy/data-server.sh 10.0.0.5           # private address only; leave running

# Workers (each machine, once)
deploy/provision-driver.sh               # then reboot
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

If the host is not the admin box, copy these files to it:

- for `fl-host.js`: `work/weights.json` and `work/serve/data/fl-data.json`
- for `swarm-host.js`: `work/prompt.json` and `work/serve/model-ft/{pieces.json,genai_config.json}`
- for `ask.js`: `work/data/`

To see the answer a perfect labeller would give, run `node answer/ask.js --labels oracle`.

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
build/     build_onnx.sh        merge, int4 ONNX, held-out score, publish
           merge_adapter.py, eval_labels.py
label/     tokenize_notes.py    notes -> token ids for the data server
           swarm-host.js        labelling job, 100 notes per slice
           swarm-work.js        work function: onnxruntime-web on WebGPU, cached prompt prefix
attn/      attn-host.js         fused attention: correctness vs CPU and per-layer speed, as one DCP job
           attn-work.js, attn-check.js, layer-bench.js
           qwen3-fused.js, jax-js-attn.js   decoder layer and jax-js bundle with fused attention
answer/    ask.js               roll labels up into the answer, and score it against the truth
deploy/    provision-driver.sh, provision-worker.sh, data-server.sh
lib/       dcp.js, common.py, pieces.py, prompt.json
tools/     cancel-job.js        cancel an orphaned job
```

## Notes

- **The sandboxes stay warm.** A sandbox loads the model once and reuses it in later slices. This applies to the
  base weights, compiled kernels and cached activations during training, and to the ONNX session and prompt cache
  during labelling. The fine-tune keeps all its rounds in one open job for that reason.
- **Private group only.** A worker outside your network cannot reach the data server, so it would fail any slice
  it picked up. Jobs always target `DCP_GROUP`.
- **Stopping a host does not cancel its job.** Use `tools/cancel-job.js <jobId>`.
- **The data is synthetic.** It does not describe any real patient, staff member or facility. The barrier mix
  differs by site and drifts by quarter, so there is a real answer to find.

## License

MIT
