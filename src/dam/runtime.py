"""Explicit per-run settings for the preserved research stages."""
import json
import os
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[2]


def config():
    path = os.environ.get('DAM_CONFIG')
    if not path:
        raise RuntimeError('Use scripts/dam.py with an explicit --config file')
    return json.loads(Path(path).read_text())


def value(key, default=None):
    return config().get(key, default)


def run_dir():
    return value('run_dir')


def dataset():
    return value('dataset')


def prompt_path():
    return value('strongreject_prompt', str(ROOT / 'data/strongreject_evaluator_prompt.txt'))


def require_api():
    if not value('allow_api', False):
        raise RuntimeError('API access is disabled. Explicit --allow-api is required.')
    if not os.environ.get('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY is required for fresh StrongREJECT scoring')


def setup():
    # Run by each worker before importing model libraries.
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    seed = value('seed', 0)
    random.seed(seed)
    import torch
    if os.environ.get('DAM_REQUIRE_CUDA') == '1' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. GPU stages require a GPU-enabled environment.')
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def image_kwargs():
    # None preserves the original pipeline default; 512 follows paper Table 4.
    size = value('image_size')
    return {} if size is None else {'height': size, 'width': size}
