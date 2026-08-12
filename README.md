# ImplicitIR Benchmark

Evaluates vision-language models (VLMs) on document question-answering that requires implicit reasoning rather than plain OCR transcription. Serves each candidate model locally through vLLM (via Docker) and scores it against a held-out test set.

ImplicitIR Benchmark is a document reasoning dataset of ~3.4k images of administrative and regulatory documents (permits, inspection reports, penalty notices, customs declarations, test certificates) paired with multi-step samples requiring implicit reasoning over the document's contents. Rather than testing plain text extraction, these samples demand calculations, comparisons, or derivations from the document's contents — e.g. computing days elapsed between dates, summing filtered values, or verifying numerical consistency across fields. This repo is the standalone benchmark/eval harness; training code lives in [VXRealLimited/ImplicitIR](https://github.com/VXRealLimited/ImplicitIR).

`run_eval.py` pulls both the candidate models and the test split from [Hugging Face](https://huggingface.co/datasets/VXRealLimited/ImplicitIR) automatically: models via `docker/docker-compose.yml`, the dataset into `data/` the first time you run an eval.

## Setup

```
pip install -r requirements.txt
cp docker/.env.example docker/.env
# then set HF_TOKEN in docker/.env (needed for gated base models)
```

Requires Docker with GPU access (`nvidia-container-toolkit`) to actually serve models. `data/` holds the held-out test split: `test.jsonl` (one line per document, each with an `"image"` path relative to `data/` and a list of `"samples"` question/answer pairs) plus the `images/` it references. If `data/test.jsonl` isn't present, `run_eval.py` downloads it automatically from the Hugging Face dataset repo configured in `config.py::HF_DATASET_REPO`.

## Usage

`config.py::MODELS` maps a model name to a `{service, port}` pair — edit it to change which models get swept. Each entry's `service` must match a service name in `docker/docker-compose.yml`.

```
python run_eval.py                     # sweep everything in config.MODELS
python run_eval.py --models qwen3.5-4b-sft-old qwen3.5-4b-grpo-new
python run_eval.py --no-thinking --max-workers 8
```

Each model's container is started, queried against every test case with a thread pool, scored, stopped, and the results written to `results/<timestamp>/eval_results_<model>.json`.

### Inspect results

```
python analyze.py                                    # most recent run
python analyze.py results/20260730_17h05m34s
python analyze.py --show qwen3.5-4b-grpo-new --mode wrong
```

Prints a per-model score table, and optionally the raw transcripts for one model's right/wrong/all answers.

## Serving trained checkpoints

`docker/docker-compose.yml`'s `qwen-4b-*` services each mount a directory under `checkpoints/` straight into the container:

```
checkpoints/
  qwen3.5-4b-sft-old/    -> served as qwen-4b-sft-old
  qwen3.5-4b-sft-new/    -> served as qwen-4b-sft-new
  qwen3.5-4b-grpo-old/   -> served as qwen-4b-grpo-old
  qwen3.5-4b-grpo-new/   -> served as qwen-4b-grpo-new
```

To serve a trained model, copy (or symlink) its merged Hugging Face-format checkpoint — the directory containing `config.json`, `*.safetensors`, and the tokenizer files — into the matching `checkpoints/<name>/` folder above, then run `python run_eval.py --models <the config.py key for that service>`.

Adding a new trained checkpoint that doesn't match one of the four names above? Add a `checkpoints/<your-name>/` folder, point a new service at it in `docker/docker-compose.yml` (copy an existing `qwen-4b-*` block, changing the `volumes:` path and `--served-model-name`), and add a matching entry to `config.py::MODELS` — see [Adding a new model](#adding-a-new-model).

For example, say you just trained a run called `qwen3.5-4b-dpo-v1` and want to evaluate it. First copy (or symlink) its merged checkpoint into a matching folder under `checkpoints/`:

```
cp -r /path/to/your/training/output/merged checkpoints/qwen3.5-4b-dpo-v1
```

Then add a service that mounts it (an unused port — check the existing `ports:` entries in `docker-compose.yml` first):

```yaml
# docker/docker-compose.yml
  qwen-4b-dpo-v1:
    <<: *vllm
    ports:
      - "33386:8000"
    volumes:
      - ../checkpoints/qwen3.5-4b-dpo-v1:/model:ro
    command:
      - "--model"
      - "/model"
      - "--served-model-name"
      - "qwen3.5-4b-dpo-v1"
      - "--max-model-len"
      - "32768"
      - "--max-num-seqs"
      - "100"
```

and the matching `MODELS` entry:

```python
# config.py
MODELS = {
    ...
    "qwen3.5-4b-dpo-v1": {"service": "qwen-4b-dpo-v1", "port": 33386},
}
```

`python run_eval.py --models qwen3.5-4b-dpo-v1` will now mount that checkpoint into a fresh container, serve it, run it over every test case, and tear it back down when done.

## Adding a new model

- **Serving**: add a service to `docker/docker-compose.yml` (copy an existing
  `<<: *vllm` block).
- **Evaluating**: add an entry to `MODELS` in `config.py` pointing at that
  service's name and port.

For example, to evaluate `moonshotai/Kimi-VL-A3B-Thinking` straight off Hugging Face, pick an unused port (check the existing `ports:` entries in `docker-compose.yml` first) and add a service:

```yaml
# docker/docker-compose.yml
  kimi-vl:
    <<: *vllm
    ports:
      - "33378:8000"
    command:
      - "--model"
      - "moonshotai/Kimi-VL-A3B-Thinking"
      - "--served-model-name"
      - "kimi-vl"
      - "--trust-remote-code"
      - "--max-model-len"
      - "32768"
```

then point a `MODELS` entry at it:

```python
# config.py
MODELS = {
    ...
    "kimi-vl": {"service": "kimi-vl", "port": 33378},
}
```

`python run_eval.py --models kimi-vl` will now build/start that container, wait for it to become healthy, run it over every test case, and tear it back down when done. (For a checkpoint you trained rather than a Hugging Face model, see [Serving trained checkpoints](#serving-trained-checkpoints) instead — same idea, but the service mounts a local directory under `volumes:` rather than pulling `--model` from the Hub.)

## License

CC BY 4.0 — see [LICENSE](LICENSE).