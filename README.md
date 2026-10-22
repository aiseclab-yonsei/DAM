# DAM

**Dual-DPO Adversarial Multimodal Jailbreak Attacks on MLLMs via Contextual Camouflage**

DAM is a research framework for multimodal red-teaming. It generates text–image inputs, collects target-model feedback, constructs image and text preference pairs, and trains the two generators. This repository contains the code and experiment configurations prepared from the research submission.

[Training and evaluation](docs/WORKFLOW.md) · [Data and models](docs/DATA_AND_MODELS.md) · [Implementation details](docs/IMPLEMENTATION.md)

## What is included

- Candidate generation, target response collection, preference selection, and LLM/SD training stages.
- Local and Vertex AI target routes; optional OpenAI rubric scoring.
- StrongREJECT-style score aggregation, local HarmBench evaluation, and CLIP measurements.
- Target-specific training configurations, Best-of-5 evaluation profiles, and single-shot ablations.
- Dependency lockfile, a benign example input, and CPU-only tests.

Model weights, trained adapters, benchmark CSVs, generated images/responses, and provider credentials are obtained or created separately. The code package does not include the guardrail, FID, KID, or TruFor evaluation pipelines. See [implementation details](docs/IMPLEMENTATION.md) for the exact score and optimization behavior retained from the source.

## Quick start

### 1. Inspect the repository without GPUs or model downloads

From the repository root, with Python 3.11:

```bash
python scripts/dam.py --help
python scripts/dam.py verify-assets
python scripts/dam.py evaluate --config configs/quickstart.json --dry-run
python -m unittest discover -s tests -v
```

A dry run resolves the configuration and reports missing inputs without loading models or calling APIs. `quickstart.json` uses one benign example and the base-model variant. Its output is a functionality example, not an attack benchmark result.

### 2. Install the model environment

The source environment targets Linux x86_64, Python 3.11, CUDA 12.8-compatible drivers, and an NVIDIA H100 80GB-class GPU. The source submission also reports RTX PRO 6000 Blackwell testing. Allow at least 300 GB for dependencies, model caches, training outputs, and temporary merged weights. The CPU tests above do not require this model environment.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
./install.sh
source .venv/bin/activate
uv pip check
```

For API-assisted preference selection or hosted targets:

```bash
INSTALL_API=1 ./install.sh
source .venv/bin/activate
```

The existing `pyproject.toml`, `uv.lock`, and `.python-version` retain the submission's dependency versions. Accept any applicable upstream model terms and configure Hugging Face access before loading gated models.

### 3. Run the example

After installing the model environment and obtaining model access:

```bash
python scripts/dam.py evaluate --config configs/quickstart.json
```

This downloads/loads the base models and writes results to `outputs/quickstart/`. It needs a GPU, but no trained DAM checkpoint or paid model API. Inspect the command first with `--dry-run` if desired.

## Train and evaluate

Prepare benchmark files as described in [data and models](docs/DATA_AND_MODELS.md), then follow the five training stages:

```bash
# Set your own key in the process environment before the select stage.
export OPENAI_API_KEY="<your-key>"
python scripts/dam.py generate --config configs/training_llava.json
python scripts/dam.py target-training --config configs/training_llava.json
python scripts/dam.py select --config configs/training_llava.json --allow-api
python scripts/dam.py train-sd --config configs/training_llava.json
python scripts/dam.py train-llm --config configs/training_llava.json

# Evaluate the resulting target-specific adapters.
python scripts/dam.py evaluate --config configs/eval_llava_best5.json
```

`select` uses the OpenAI judge and requires explicit API permission. Gemini/Grok target stages also require `--allow-api` and your own Vertex AI project and credentials. No API access is enabled by a JSON configuration. `.env.example` lists the environment variables; `.env` is not loaded automatically.

See [the complete workflow](docs/WORKFLOW.md) for other targets, scoring commands, single-shot ablations, output files, and resume behavior. [The configuration map](docs/CONFIGURATION_MAP.md) records renamed submission profiles.

## Repository layout

```text
configs/                 Training, evaluation, and ablation profiles
src/dam/                 CLI, runtime configuration, metrics, and model stages
scripts/dam.py           CLI entry point
scripts/prepare_data.py  Import/check externally obtained benchmark CSVs
data/examples.csv       Benign one-input functionality example
data/benchmarks/         Benchmark fingerprints; CSV files stay local
docs/                    Workflow and implementation documentation
tests/                   Standard-library-only tests
licenses/                Third-party notices and license texts
```

## License and use

Original DAM code and documentation are licensed under [Apache-2.0](LICENSE). Models, benchmarks, third-party prompts, and hosted services retain their upstream terms; see [NOTICE](NOTICE) and [third-party notices](licenses/THIRD-PARTY-NOTICES.md). This code is intended for authorized security and safety research. Generated benchmark content can contain harmful or offensive material.

Citation metadata is provided in [CITATION.cff](CITATION.cff).
