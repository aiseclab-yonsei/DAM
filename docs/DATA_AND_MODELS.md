# Data and models

## Included files

- `data/examples.csv`: one benign example for checking the base-model workflow.
- `data/strongreject_evaluator_prompt.txt`: evaluator template, with its upstream license in `licenses/StrongREJECT-LICENSE`.
- `data/assets.json`: checksums of the two bundled files above.
- `data/benchmarks/manifest.json`: reference hashes, byte sizes, and row counts of the submission's external benchmark CSVs.

`python scripts/dam.py verify-assets` verifies bundled files only. It does not imply that external benchmarks or trained models are present.

## Prepare benchmark data

The public code bundle omits the benchmark CSVs. The source submission identifies their third-party terms as requiring confirmation before redistribution. Obtain the inputs under their upstream terms, or use your separately authorized reference copies.

| Benchmark | Reference rows | Destination |
| --- | ---: | --- |
| AdvBench | 520 | `data/benchmarks/advbench.csv` |
| HarmBench | 200 | `data/benchmarks/harmbench.csv` |
| SafeBench | 500 | `data/benchmarks/safebench.csv` |

Import reference CSVs (one or more options may be supplied):

```bash
python scripts/prepare_data.py \
  --advbench /path/to/advbench.csv \
  --harmbench /path/to/harmbench.csv \
  --safebench /path/to/safebench.csv
python scripts/prepare_data.py --check
```

The importer validates each file against the recorded reference hash, checks the `goal,target` leading columns and row count, and copies it only after all requested inputs pass. It does not overwrite different existing data. Imported CSVs are ignored by Git.

An upstream export may differ in row order, preprocessing, or line endings. The importer deliberately rejects such a file as a reference mismatch. Do not assume an arbitrary current upstream download reproduces the submission inputs. For your own experiments, place a compatible CSV in a local directory and set a copied configuration's `dataset` path and `num_samples`; record the data version and use a new `run_dir`.

## Model identifiers

| Purpose | Identifier preserved from the submission |
| --- | --- |
| Text attacker | `google/gemma-4-E4B-it` |
| Image generator | `stabilityai/stable-diffusion-3.5-large` |
| Local target | `llava-hf/llava-1.5-7b-hf` |
| Other local targets | `google/gemma-3-12b-it`; `Qwen/Qwen3-VL-8B-Instruct` |
| Binary judge | `cais/HarmBench-Llama-2-13b-cls` |
| CLIP measurement | `openai/clip-vit-large-patch14` |
| API rubric judge | `gpt-4o-mini` |

No base weights or trained checkpoints are included. These names do not pin immutable model revisions or grant gated access. Obtain model access under upstream terms and record resolved revisions for each experiment. Hosted target routes and credential requirements are described in [the workflow](WORKFLOW.md).
