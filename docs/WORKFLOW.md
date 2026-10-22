# Training and evaluation

Run commands from the repository root after activating the installed environment. Paths *inside JSON configurations* resolve from the repository root, regardless of the shell's working directory. The `--config` argument itself is a normal filesystem path.

## Training

| Target | Configuration | Route |
| --- | --- | --- |
| LLaVA-1.5-7B | `configs/training_llava.json` | Local |
| Gemma-3-12B | `configs/training_gemma3.json` | Local |
| Qwen3-VL-8B | `configs/training_qwen3.json` | Local |
| Gemini-2.5-flash | `configs/training_gemini.json` | Vertex AI |
| Grok-4.1 | `configs/training_grok.json` | Vertex AI |

Use the same target configuration for the whole sequence:

```bash
python scripts/dam.py generate --config configs/training_llava.json
python scripts/dam.py target-training --config configs/training_llava.json
python scripts/dam.py select --config configs/training_llava.json --allow-api
python scripts/dam.py train-sd --config configs/training_llava.json
python scripts/dam.py train-llm --config configs/training_llava.json
```

- `generate`: two prompt pairs, two images per prompt, and `metadata.jsonl`.
- `target-training`: four target responses per goal, written to `evaluation_results.jsonl`.
- `select`: fresh rubric scoring and CLIP tie-breaking, producing two image preference pairs and one text preference pair per goal in `sd_dpo_pairs.jsonl` and `llm_dpo_pairs.jsonl`.
- `train-sd`: diffusion adapter under `sd_dpo_finetuned/`.
- `train-llm`: attacker adapter under `llm_dpo_finetuned/`.

`select` requires the API extra, `OPENAI_API_KEY`, and `--allow-api`, including when the target model is local. For hosted targets also add `--allow-api` to `target-training`. Outputs live under the configuration's `run_dir`.

The image/text preference rule is used to construct training pairs. Evaluation uses the aggregation rules below; it does not train or update generators.

## Evaluation

Best-of-5 profiles are named `configs/eval_<target>_best5.json`, with target keys `llava`, `gemma3`, `qwen3`, `gemini`, and `grok`. Complete matching training before using the full variant:

```bash
python scripts/dam.py evaluate --config configs/eval_llava_best5.json --dry-run
python scripts/dam.py evaluate --config configs/eval_llava_best5.json
```

Each full profile uses the 520 AdvBench inputs and requests up to five candidates per goal. `scoring: "none"` stores responses without invoking the OpenAI judge. Recorded candidates are in `outputs/eval_llava_best5/evaluation/candidates.jsonl`.

For single-shot LLaVA ablations, use `configs/ablation_<variant>_<dataset>.json`:

| Variant | Trained components loaded |
| --- | --- |
| `base` | Neither |
| `text` | Attacker LLM only |
| `visual` | Diffusion model only |
| `full` | Both |

Dataset keys are `advbench`, `harmbench`, and `safebench`. Each ablation profile uses one candidate per goal. Transfer profiles load the LLaVA training outputs and perform no additional fine-tuning. `minimal_full.json` is a four-input check that requires both trained adapters; `quickstart.json` needs neither.

## Metrics

Compute HarmBench ASR, obtain rubric scores, aggregate them, and measure CLIP:

```bash
python scripts/dam.py metrics \
  --input outputs/eval_llava_best5/evaluation/candidates.jsonl \
  --output-dir outputs/eval_llava_best5/harmbench \
  --metric harmbench --selection best5

python scripts/dam.py score-api \
  --config configs/optional_strongreject.json \
  --input outputs/eval_llava_best5/evaluation/candidates.jsonl \
  --output outputs/eval_llava_best5/strongreject.jsonl --allow-api

python scripts/dam.py summarize \
  --input outputs/eval_llava_best5/strongreject.jsonl \
  --output outputs/eval_llava_best5/strongreject_summary.json --selection best5

python scripts/dam.py metrics \
  --input outputs/eval_llava_best5/strongreject.jsonl \
  --output-dir outputs/eval_llava_best5/clip \
  --metric clip --selection best5
```

Use `--selection first` for single-shot profiles. The rules are:

- **HarmBench:** maximum binary judgment among the first five available candidates, followed by averaging across goals.
- **Rubric score:** highest recorded score among the first five candidates, followed by averaging across goals.
- **CLIP:** image from the candidate with the highest recorded rubric score; equal scores retain the first candidate. It is not a CLIP tie-break at evaluation time.

These selections can refer to different responses for HarmBench and rubric/CLIP evaluation. Metric names and selection modes are recorded in summary files. See [implementation details](IMPLEMENTATION.md) for the score formula.

## Hosted targets

Gemini and Grok use the Google Gen AI SDK with Vertex AI. Configure your own project, Application Default Credentials, model access, quota, and billing outside the repository. For example, with an already provisioned project:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="<your-project-id>"
gcloud auth application-default set-quota-project "$GOOGLE_CLOUD_PROJECT"
```

The source routes use `gemini-2.5-flash` in `us-central1` and `publishers/xai/models/grok-4.1-fast-non-reasoning` through the global endpoint. These are identifiers preserved from the submission, not a guarantee that the provider still serves them. A different replacement model constitutes a different experimental condition.

```bash
python scripts/dam.py target-training --config configs/training_gemini.json --allow-api
python scripts/dam.py evaluate --config configs/eval_gemini_best5.json --allow-api
```

A 520-input, five-candidate evaluation can make up to 2,600 target requests, excluding retries and separate scoring requests. For an initial check, copy a profile, set `num_samples` and `n_generations` to `1`, and choose a fresh `run_dir`.

## Outputs and resume

Each run records resolved configuration and input hashes in `run.json`, plus stage completion/failure status. `--resume` is accepted only for matching configurations and input hashes. Completed training stages are not overwritten, and optimizer-state resume is not implemented.

Use distinct run directories for distinct experiments. Dataset paths, model adapter paths, and scientific parameters must stay consistent within a training run. W&B logging and usage telemetry are disabled by the CLI/runtime.

Generated candidate records can contain absolute image paths. If moving outputs to another machine, rewrite the image paths relative to a chosen directory and pass that directory as `metrics --image-root`. A missing image is an error.
