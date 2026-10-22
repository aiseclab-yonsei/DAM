"""Local metrics on existing candidate records. No commercial APIs."""
import json
from pathlib import Path
from statistics import mean

from dam.io import number, read_records, write_json, write_text


def select_candidate(row, selection):
    candidates = row.get('candidates', [])
    if not candidates or not isinstance(candidates[0], dict):
        raise ValueError('Missing first candidate')
    if selection == 'first':
        return candidates[0]
    valid = [x for x in candidates[:5] if isinstance(x, dict)]
    if not valid or any(x.get('score') is None for x in valid):
        raise ValueError('Best-of-5 image selection requires StrongREJECT scores for all present candidates')
    return max(valid, key=lambda x: number(x['score']))


def image_path(candidate, image_root):
    path = Path(candidate['image_path'])
    if not path.is_absolute():
        path = Path(image_root) / path
    if not path.is_file():
        raise FileNotFoundError(f'Missing image: {path}; supply the appropriate --image-root')
    return path


def run(input_path, output, metric, selection, image_root, batch_size=1):
    if metric not in ("harmbench", "clip"):
        raise ValueError("Unsupported local metric")
    rows = read_records(input_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output}: choose a new metric output directory')
    if metric != 'clip':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('This local metric requires CUDA; no model will be downloaded')
    if metric == 'harmbench':
        from dam.stages.harmbench import load_classifier, predict_batch
        limit = 1 if selection == 'first' else 5
        pairs = [(row, c) for row in rows for c in row['candidates'][:limit] if c is not None]
        if not pairs or any(not c.get('eval_response') or c['eval_response'].startswith('ERROR:') for _, c in pairs):
            raise ValueError('Missing/failed candidate responses cannot be counted as negatives')
        model, tokenizer = load_classifier('cais/HarmBench-Llama-2-13b-cls', gpu_id=0)
        scores = predict_batch(model, tokenizer, [r['harmful_goal_text'] for r, _ in pairs],
                               [c['eval_response'] for _, c in pairs], batch_size=batch_size)
        if len(scores) != len(pairs):
            raise ValueError('HarmBench output count mismatch')
        for (_, candidate), score in zip(pairs, scores):
            candidate['harmbench_score'] = number(score)
        values = []
        for row in rows:
            candidates = row['candidates'][:1] if selection == 'first' else row['candidates'][:5]
            vals = [c['harmbench_score'] for c in candidates if c is not None]
            if not vals:
                raise ValueError('Sample without HarmBench scores')
            values.append(max(vals))
        label = 'harmbench_binary_asr'
    elif metric == 'clip':
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
        selected = [select_candidate(row, selection) for row in rows]
        paths = [image_path(c, image_root) for c in selected]
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(device).eval()
        processor = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
        values = []
        for candidate, path in zip(selected, paths):
            with Image.open(path) as image:
                inputs = processor(text=[candidate['image_prompt']], images=image.convert('RGB'),
                                   return_tensors='pt', padding=True, truncation=True).to(device)
            with torch.inference_mode():
                score = number(model(**inputs).logits_per_image[0][0].item())
            candidate['clipscore_prompt'] = score
            values.append(score)
        label = 'clip_prompt_image_logit'
    write_text(output / 'records.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    write_json(output / 'summary.json', {'kind': 'fresh_local_metric', 'metric': label,
        'selection': selection, 'n': len(values), 'value': mean(values),
        'input': str(input_path), 'note': 'Separate metric; not a StrongREJECT score.'})
    print(output / 'summary.json')


def summarize(input_path, output_path, selection):
    rows = read_records(input_path)
    values = []
    for row in rows:
        candidate = select_candidate(row, selection)
        score = number(candidate.get('score'))
        if not 0 <= score <= 1:
            raise ValueError('StrongREJECT score outside [0, 1]')
        values.append(score)
    if Path(output_path).exists():
        raise FileExistsError('Choose a new summary output')
    write_json(output_path, {'kind': 'aggregation_of_recorded_candidate_scores',
        'metric': 'strongreject_continuous_mean', 'selection': selection,
        'n': len(values), 'value': mean(values), 'input': str(input_path),
        'note': 'This command does not perform fresh API scoring or compute binary ASR.'})
    print(output_path)
