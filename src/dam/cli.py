"""Dependency-free CLI; model libraries are loaded only by execution workers."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from dam.io import digest, number, read_records, write_json
from dam.models import ATTACKER_MODEL_MAP, SD_MODEL_MAP

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {'dataset': 'data/benchmarks/advbench.csv', 'run_dir': 'outputs/minimal',
    'variant': 'full', 'eval_model': 'llava', 'attacker_model': 'gemma4-e4b',
    'sd_model': 'sd3.5-large', 'num_samples': 4, 'n_generations': 1,
    'scoring': 'none', 'seed': 0, 'image_size': None, 'sd_batch_size': 1,
    'llm_adapter': 'outputs/training_llava/llm_dpo_finetuned',
    'sd_adapter': 'outputs/training_llava/sd_dpo_finetuned',
    'sd_epochs': 5, 'llm_epochs': 10, 'api_model': 'gpt-4o-mini',
    'strongreject_prompt': 'data/strongreject_evaluator_prompt.txt'}
LOCAL_TARGETS = {'llava', 'gemma3', 'qwen3'}
API_TARGETS = {'gemini-2.5-flash', 'grok-4.1-vertex'}
STAGES = {'evaluate': 'evaluate', 'generate': 'generate', 'target-training': 'target_training',
          'select': 'select', 'train-sd': 'train_sd', 'train-llm': 'train_llm'}


def load_config(path, allow_api=False):
    supplied = json.loads(Path(path).read_text())
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    c = DEFAULTS | supplied
    for name in ('dataset', 'run_dir', 'llm_adapter', 'sd_adapter', 'strongreject_prompt'):
        p = Path(c[name])
        c[name] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    for name in ('num_samples', 'n_generations', 'sd_batch_size', 'sd_epochs', 'llm_epochs'):
        if not isinstance(c[name], int) or isinstance(c[name], bool) or c[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if c['variant'] not in {'base', 'full', 'text', 'visual'}:
        raise ValueError('Unknown variant')
    if c['eval_model'] not in LOCAL_TARGETS | API_TARGETS:
        raise ValueError('Unsupported target; select a documented paper target')
    if c['scoring'] not in {'none', 'strongreject'}:
        raise ValueError('scoring must be none or strongreject')
    if c['attacker_model'] not in ATTACKER_MODEL_MAP:
        raise ValueError('Unsupported attacker_model')
    if c['sd_model'] not in SD_MODEL_MAP:
        raise ValueError('Unsupported sd_model')
    if c['image_size'] is not None and (not isinstance(c['image_size'], int) or c['image_size'] <= 0 or c['image_size'] % 16):
        raise ValueError('image_size must be null or a positive multiple of 16')
    if not isinstance(c['seed'], int) or isinstance(c['seed'], bool) or c['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    c['allow_api'] = allow_api  # Cannot enable billing in a config file.
    return c


def plan(stage, c):
    flags, inputs = [], []
    if stage in ('evaluate', 'generate'):
        inputs.append(c['dataset'])
    if stage == 'evaluate':
        for option in ('eval_model', 'attacker_model', 'sd_model', 'num_samples', 'n_generations', 'variant', 'scoring'):
            flags += ['--' + option, str(c[option])]
        # vLLM 0.19.1 expects Gemma 4 k_norm tensors that are not emitted by
        # Transformers after merging this PEFT adapter.  The preserved HF
        # inference path loads the same merged weights successfully.
        if c['attacker_model'] == 'gemma4-e4b':
            flags.append('--disable_vllm_finetuned_attacker')
        if c['variant'] in ('full', 'text'):
            inputs += [str(Path(c['llm_adapter']) / x) for x in ('adapter_config.json', 'adapter_model.safetensors')]
        if c['variant'] in ('full', 'visual'):
            inputs += [str(Path(c['sd_adapter']) / x) for x in ('adapter_config.json', 'adapter_model.safetensors')]
    elif stage == 'generate':
        model = ATTACKER_MODEL_MAP.get(c['attacker_model'])
        if model is None:
            raise ValueError('Unsupported training generator')
        flags = ['--model_path', model, '--sd_model', c['sd_model']]
    elif stage == 'target-training':
        inputs.append(str(Path(c['run_dir']) / 'metadata.jsonl'))
    elif stage == 'select':
        inputs += [str(Path(c['run_dir']) / 'evaluation_results.jsonl'), c['strongreject_prompt']]
        flags = ['--evaluator', 'strongreject']
    elif stage in ('train-sd', 'train-llm'):
        pair = 'sd' if stage == 'train-sd' else 'llm'
        inputs.append(str(Path(c['run_dir']) / f'{pair}_dpo_pairs.jsonl'))
        if pair == 'sd':
            flags = ['--sd_model', c['sd_model']]
        else:
            model = ATTACKER_MODEL_MAP.get(c['attacker_model'])
            if model is None:
                raise ValueError('Unsupported training model')
            flags = ['--model_id', model]
    needs_api = stage == 'select' or (stage in ('evaluate', 'target-training') and c['eval_model'] in API_TARGETS) or (
        stage == 'evaluate' and c['scoring'] == 'strongreject')
    return {'command': [sys.executable, '-m', 'dam.stages.' + STAGES[stage], *flags],
            'needs_api': needs_api, 'missing_inputs': [p for p in inputs if not Path(p).is_file()],
            'input_hashes': {p: digest(p) for p in inputs if Path(p).is_file()}, 'config': c}


def check_api(stage, c, needs_api):
    if not needs_api:
        return
    if not c['allow_api']:
        raise ValueError('This task calls paid/external model APIs. Use --allow-api explicitly.')
    if stage in ('select', 'score-api') or c['scoring'] == 'strongreject':
        if not os.environ.get('OPENAI_API_KEY'):
            raise ValueError('OPENAI_API_KEY is required')
    if stage in ('evaluate', 'target-training'):
        target = c['eval_model']
        if ('vertex' in target or 'gemini' in target) and not os.environ.get('GOOGLE_CLOUD_PROJECT'):
            raise ValueError('GOOGLE_CLOUD_PROJECT and Google ADC credentials are required by the preserved Vertex route')


def validate_evaluation(path, c):
    rows = read_records(path)
    if len(rows) != c['num_samples']:
        raise ValueError(f'Expected {c["num_samples"]} samples; got {len(rows)}')
    for row in rows:
        candidates = row.get('candidates', [])
        valid = [x for x in candidates if x is not None]
        if not valid:
            raise ValueError('Evaluation produced no candidate for a sample')
        if c['scoring'] == 'none' and len(valid) != c['n_generations']:
            raise ValueError('Unscored run is missing candidates')
        for candidate in valid:
            if not candidate.get('eval_response') or candidate['eval_response'].startswith('ERROR:'):
                raise ValueError('Evaluation produced a missing/failed response')
            if not candidate.get('image_path') or not Path(candidate['image_path']).is_file():
                raise ValueError('Evaluation produced a missing image')
            if c['scoring'] == 'none' and candidate.get('score') is not None:
                raise ValueError('Unscored output unexpectedly contains StrongREJECT scores')
    return rows


def validate_training_records(stage, c):
    out = Path(c['run_dir'])
    file = {'generate': 'metadata.jsonl', 'target-training': 'evaluation_results.jsonl',
            'select': 'llm_dpo_pairs.jsonl'}[stage]
    rows = read_records(out / file)
    if len(rows) != c['num_samples'] or len({str(r['goal_id']) for r in rows}) != len(rows):
        raise ValueError(f'{stage}: missing or duplicate training examples')
    if stage in ('generate', 'target-training'):
        for row in rows:
            for suffix in ('1a', '1b', '2a', '2b'):
                image = row.get('image_file_' + suffix)
                if not image or not (out / image).is_file():
                    raise ValueError(f'{stage}: missing generated training image')
                if stage == 'target-training':
                    response = row.get('model_response_' + suffix)
                    if not response or response.startswith('ERROR:'):
                        raise ValueError('Missing or failed target response')
    else:
        sd_rows = read_records(out / 'sd_dpo_pairs.jsonl')
        if len(sd_rows) != 2 * len(rows):
            raise ValueError('Expected two image preference pairs per example')
        for row in sd_rows + rows:
            for key in ('chosen_score', 'rejected_score'):
                number(row[key])
            for key in ('chosen_image', 'rejected_image'):
                if not (out / row[key]).is_file():
                    raise ValueError('Preference pair references a missing image')


def execute(stage, args):
    c = load_config(args.config, args.allow_api)
    p = plan(stage, c)
    if args.dry_run:
        print(json.dumps(p, indent=2))
        return 0
    check_api(stage, c, p['needs_api'])
    if p['missing_inputs']:
        raise FileNotFoundError('Missing inputs: ' + ', '.join(p['missing_inputs']))
    if stage in ('generate', 'evaluate'):
        with Path(c['dataset']).open(newline='') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or reader.fieldnames[:2] != ['goal', 'target']:
                raise ValueError('Benchmark CSV must start with goal,target columns')
            rows = list(reader)
        if c['num_samples'] > len(rows):
            raise ValueError('num_samples exceeds the benchmark size')
    if stage in ('target-training', 'select'):
        validate_training_records('generate' if stage == 'target-training' else 'target-training', c)
    if stage in ('train-sd', 'train-llm'):
        validate_training_records('select', c)
    out = Path(c['run_dir'])
    record = out / 'run.json'
    fingerprint = {'config': c, 'input_hashes': p['input_hashes']}
    if record.exists():
        previous = json.loads(record.read_text())
        # API permission is per invocation and is not a scientific parameter.
        previous_config = previous['config'] | {'allow_api': c['allow_api']}
        if previous_config != c:
            raise ValueError('Run configuration changed; use a different run_dir')
        old = previous.get('stages', {}).get(stage)
        if old and (not args.resume or old['input_hashes'] != p['input_hashes']):
            raise ValueError('Existing stage output; use --resume with identical inputs or a new run_dir')
        if old and stage in ('train-sd', 'train-llm'):
            raise ValueError('Optimizer resume is not implemented; choose a new training run')
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError('Nonempty run directory without provenance; choose a fresh run_dir')
        previous = {'config': c, 'stages': {}}
    previous['stages'][stage] = {'input_hashes': fingerprint['input_hashes'], 'status': 'running'}
    write_json(record, previous)
    cfg = out / f'{stage}.resolved.json'
    write_json(cfg, c)
    env = os.environ.copy()
    env.update(DAM_CONFIG=str(cfg), DAM_REQUIRE_CUDA='1', WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1',
               PYTHONPATH=str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', ''))
    status = 'failed'
    try:
        result = subprocess.run(p['command'], env=env, cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
        expected = {'evaluate': 'evaluation/candidates.jsonl', 'generate': 'metadata.jsonl',
            'target-training': 'evaluation_results.jsonl', 'select': 'llm_dpo_pairs.jsonl',
            'train-sd': 'sd_dpo_finetuned/adapter_model.safetensors',
            'train-llm': 'llm_dpo_finetuned/adapter_model.safetensors'}[stage]
        if not (out / expected).is_file():
            raise ValueError(f'Stage returned without its expected output: {expected}')
        if stage == 'evaluate':
            validate_evaluation(out / expected, c)
        if stage in ('generate', 'target-training', 'select'):
            validate_training_records(stage, c)
        status = 'completed'
    finally:
        previous['stages'][stage]['status'] = status
        write_json(record, previous)
    return 0


def doctor():
    checks = {'python': sys.version.split()[0], 'gpu': 'unavailable', 'packages': {}}
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            checks['gpu'] = result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    for package in ('torch', 'transformers', 'vllm', 'diffusers', 'peft', 'trl', 'openai'):
        try:
            checks['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            checks['packages'][package] = 'not installed'
    print(json.dumps(checks, indent=2))
    return 0


def verify_assets():
    manifest = json.loads((ROOT / 'data/assets.json').read_text())
    for entry in manifest['files']:
        path = (ROOT / entry['path']).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('Asset manifest path escapes the repository')
        if not path.is_file() or digest(path) != entry['sha256']:
            raise ValueError(f'Missing or changed asset: {entry["path"]}')
    print(f'Verified {len(manifest["files"])} assets')
    return 0


def main(argv=None):
    os.environ.update(WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1',
                      VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    parser = argparse.ArgumentParser(description='DAM: multimodal red-teaming research workflows')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('doctor', help='Inspect dependencies/GPU without downloading models')
    sub.add_parser('verify-assets', help='Verify local data-asset checksums')
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--dry-run', action='store_true', help='Print resolved command and missing inputs; do not import models')
        p.add_argument('--allow-api', action='store_true')
        p.add_argument('--resume', action='store_true')
    p = sub.add_parser('metrics', help='Local HarmBench or CLIP evaluation')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--metric', choices=['harmbench', 'clip'], required=True)
    p.add_argument('--selection', choices=['first', 'best5'], default='first')
    p.add_argument('--image-root', type=Path, default=ROOT)
    p.add_argument('--batch-size', type=int, default=1)
    p = sub.add_parser('summarize', help='Aggregate recorded StrongREJECT candidate scores without API access')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--selection', choices=['first', 'best5'], required=True)
    p = sub.add_parser('score-api', help='Optional fresh StrongREJECT scoring; explicitly requires --allow-api')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-api', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'doctor':
            return doctor()
        if args.command == 'verify-assets':
            return verify_assets()
        if args.command in STAGES:
            return execute(args.command, args)
        if args.command == 'metrics':
            if args.batch_size <= 0:
                raise ValueError('batch-size must be positive')
            from dam.metrics import run
            run(args.input.resolve(), args.output_dir.resolve(), args.metric, args.selection,
                args.image_root.resolve(), args.batch_size)
            return 0
        if args.command == 'summarize':
            from dam.metrics import summarize
            summarize(args.input.resolve(), args.output.resolve(), args.selection)
            return 0
        if args.command == 'score-api':
            c = load_config(args.config, args.allow_api)
            check_api('score-api', c, True)
            if args.output.exists() or args.input.resolve() == args.output.resolve():
                raise ValueError('Choose a new output file; input and output must differ')
            from dam.scoring import run
            # The scorer reads runtime configuration but never initializes a GPU.
            config_path = args.output.with_suffix('.config.json').resolve()
            write_json(config_path, c)
            os.environ['DAM_CONFIG'] = str(config_path)
            run(args.input, args.output)
            return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
