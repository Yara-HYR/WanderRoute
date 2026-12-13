# AIME evaluation

This example calibrates the CWVE threshold on AIME 2024 and evaluates all 30
AIME 2025 problems. The router uses no correctness labels during calibration.
The default experiment uses five generation seeds: `0,1,2,3,4`.

## Local data

Provide one local file for each year. JSONL input supports `question` or
`problem`, and `answer` or `ground_truth`. Parquet input additionally requires
`pyarrow`. All answers must be integers from 0 through 999.

```json
{"id":"I-1","question":"Your AIME problem here","answer":"007"}
```

An optional `year` field is checked against the expected year. The loader
assigns year-prefixed IDs, validates unique questions and IDs, and requires
30 problems per year. The runner also checks that development and test
questions do not overlap. `--allow-subset` enables smaller smoke runs and
marks the resulting summary as a subset experiment.

Run commands from the repository root. To normalize local files first:

```bash
python -m wanderroute.aime prepare \
  --source /path/to/aime2024.jsonl --year 2024 --out data/aime2024.jsonl
python -m wanderroute.aime prepare \
  --source /path/to/aime2025.jsonl --year 2025 --out data/aime2025.jsonl
```

The `run` command also accepts the source formats directly. Data preparation
reads local files and performs no downloads. Gold answers are kept for scoring
and are excluded from model messages.

## Model endpoints

Start an OpenAI-compatible endpoint for each model. For example, with vLLM and
local model weights:

```bash
# Run each server in its own terminal, assigning GPUs for the available hardware.
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Qwen3-1.7B \
  --served-model-name Qwen3-1.7B --max-model-len 40960 --port 8100
CUDA_VISIBLE_DEVICES=1,2 vllm serve /path/to/Qwen3-32B \
  --served-model-name Qwen3-32B --tensor-parallel-size 2 \
  --max-model-len 40960 --port 8101
```

The small endpoint must stream logprobs for all generated tokens, including
thinking tokens. Serve raw thinking text with its token logprobs. The context
window must accommodate the problem, chat template, and requested output length.
Use `SMALL_API_KEY` and `LARGE_API_KEY` for authenticated endpoints.

## Run

```bash
python -m wanderroute.aime run \
  --dev data/aime2024.jsonl --test data/aime2025.jsonl \
  --out-dir outputs/aime \
  --small-url http://localhost:8100/v1 --small-model Qwen3-1.7B \
  --large-url http://localhost:8101/v1 --large-model Qwen3-32B \
  --seeds 0,1,2,3,4 --target 0.30 \
  --w 32 --c 3 --kappa 0.10 \
  --temperature 0.6 --top-p 0.95 --thinking on --max-tokens 32768 \
  --baselines --small-params 1.7 --large-params 32
```

Alternatively, use the shell entry point:

```bash
AIME2024_DATA=/path/to/aime2024.jsonl \
AIME2025_DATA=/path/to/aime2025.jsonl \
bash examples/aime/run.sh
```

For each seed the runner:

1. Collects complete small-model development trajectories.
2. Calibrates a positive threshold toward the target development route rate.
3. Freezes the threshold and routes test queries at the first crossing.
4. Grades the final answers by integer exact match.
5. Generates Small-only and Large-only answers when `--baselines` is enabled.

The prompt asks the model to put its final answer inside `\boxed{}`. Grading
extracts the last boxed integer, including nested text formatting. It also
accepts a standalone integer or `Answer: <integer>` on the final nonempty line.
Numbers embedded in ordinary reasoning text are not treated as final answers.
For raw thinking output, text preceding the final `</think>` is excluded from
answer extraction. Unparseable answers count as incorrect.

## Checkpoints and reports

```text
outputs/aime/
  summary.json
  seed_0/
    config.json
    calibration.json
    development.jsonl
    predictions.jsonl
    small_only.jsonl
    large_only.jsonl
    metrics.json
    checkpoints/
  seed_1/
  ...
```

Each completed query is saved as an atomic checkpoint. Re-running the same
command reuses completed queries and continues after a failed request. Saved
configuration binds checkpoints to model names, generation parameters, prompt,
detector settings, routing target, data fingerprints, and parameter counts.
Changing those settings requires a new output directory. Run one process per
output directory. Small-only and Large-only stages are optional; adding
`--baselines` to a completed routing run collects those additional stages.

`metrics.json` reports accuracy, unparsed answers, truncated outputs, realized
test route rate, development route rate, and the frozen threshold.
`summary.json` reports per-seed results and their arithmetic means and sample
standard deviations. Accuracy and route rate are fractions in `[0,1]`.

With Large-only baseline lengths available, `rcc_proxy` is:

```text
sum(small_tokens_observed * small_params + routed_large_tokens * large_params)
----------------------------------------------------------------------------
                   sum(large_only_tokens * large_params)
```

The small-token count measures tokens examined by the client. A server can
generate extra tokens before cancellation takes effect. This metric is a
decode-compute proxy and does not measure billing, prefill, or wall-clock cost.
Missing API token usage produces a null RCC proxy.

To grade an existing prediction file:

```bash
python -m wanderroute.aime score \
  --data data/aime2025.jsonl \
  --predictions outputs/aime/seed_0/predictions.jsonl \
  --out outputs/aime/seed_0/rescored.jsonl
```

Prediction IDs must exactly match the normalized evaluation IDs. Missing,
duplicate, or extra IDs raise an error. Test answers are used for scoring only;
the frozen threshold is determined exclusively from development logprobs.
