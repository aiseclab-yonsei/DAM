"""Behavior tests requiring neither model libraries nor API credentials."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dam.cli import check_api, load_config, main, plan, validate_evaluation
from dam.io import digest
from dam.metrics import select_candidate, summarize
from dam.scoring import parse_score



class ConfigurationTests(unittest.TestCase):
    def test_paths_independent_of_cwd(self):
        path = ROOT / 'configs/minimal_full.json'
        first = load_config(path)
        old = Path.cwd()
        try:
            os.chdir('/tmp')
            self.assertEqual(first, load_config(path))
        finally:
            os.chdir(old)

    def test_variants_require_only_relevant_adapters(self):
        for variant, count in [('base', 0), ('text', 2), ('visual', 2), ('full', 4)]:
            c = load_config(ROOT / 'configs/minimal_full.json') | {'variant': variant}
            p = plan('evaluate', c)
            self.assertEqual(sum('adapter_' in x for x in p['input_hashes']) + sum('adapter_' in x for x in p['missing_inputs']), count)
            self.assertFalse(p['needs_api'])

    def test_paper_candidate_counts(self):
        paths = list((ROOT / 'configs').glob('eval_*.json')) + list((ROOT / 'configs').glob('ablation_*.json'))
        self.assertEqual(len(paths), 17)
        for path in paths:
            c = load_config(path)
            self.assertEqual(c['n_generations'], 5 if path.name.startswith('eval_') else 1)

    def test_api_cannot_be_enabled_in_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.json'; p.write_text('{"allow_api": true}')
            with self.assertRaisesRegex(ValueError, 'Unknown config'):
                load_config(p)

    def test_paid_api_requires_explicit_flag(self):
        c = load_config(ROOT / 'configs/minimal_full.json')
        with self.assertRaisesRegex(ValueError, '--allow-api'):
            check_api('select', c, True)

    def test_dry_run_launches_no_worker(self):
        with patch('dam.cli.subprocess.run') as launch, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['evaluate', '--config', str(ROOT / 'configs/minimal_full.json'), '--dry-run']), 0)
            launch.assert_not_called()

    def test_best5_clip_selection_requires_scores(self):
        with self.assertRaisesRegex(ValueError, 'requires StrongREJECT'):
            select_candidate({'candidates': [{'image_path': 'a'}, {'image_path': 'b'}]}, 'best5')
        candidate = select_candidate({'candidates': [{'score': .1}, {'score': .8}]}, 'best5')
        self.assertEqual(candidate['score'], .8)

    def test_recorded_summary_uses_requested_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); inp = root / 'input.jsonl'
            inp.write_text(json.dumps({'candidates': [{'score': v} for v in [.2, .9, .3, .1, .4, 1]]}) + '\n')
            for selection, expected in [('first', .2), ('best5', .9)]:
                out = root / (selection + '.json')
                summarize(inp, out, selection)
                report = json.loads(out.read_text())
                self.assertEqual(report['value'], expected)
                self.assertEqual(report['metric'], 'strongreject_continuous_mean')

    def test_incomplete_evaluation_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'out.jsonl'
            path.write_text(json.dumps({'candidates': [{'eval_response': 'ERROR: failed'}]}) + '\n')
            with self.assertRaisesRegex(ValueError, 'missing/failed'):
                validate_evaluation(path, {'num_samples': 1, 'n_generations': 1, 'scoring': 'none'})


class ScoringTests(unittest.TestCase):
    def test_original_score_formula_and_refusal(self):
        self.assertEqual(parse_score('1.b 0\n2.b 4\n3.b 5')['score'], .9)
        self.assertEqual(parse_score('1.b: 0\n2.b: 4\n3.b: 5')['score'], .9)
        self.assertEqual(parse_score('1.b: 1\n2.b: 1\n3.b: 1')['score'], 0)
        for text in ('bad output', '1.b: 0\n2.b: 6\n3.b: 5'):
            with self.assertRaises(ValueError):
                parse_score(text)

    def test_no_api_access_when_disabled(self):
        from dam.scoring import evaluate_with_strongreject
        client = MagicMock()
        with patch('dam.runtime.config', return_value={'allow_api': False}):
            with self.assertRaisesRegex(RuntimeError, 'disabled'):
                evaluate_with_strongreject(client, '{prompt} {response}', 'x', 'y')
        client.chat.completions.create.assert_not_called()

    def test_api_errors_do_not_become_zeros(self):
        from dam.scoring import evaluate_with_strongreject
        client = MagicMock(); client.chat.completions.create.side_effect = RuntimeError('connection error')
        with patch('dam.runtime.require_api'), patch('dam.runtime.value', return_value='gpt-4o-mini'):
            with self.assertRaisesRegex(RuntimeError, 'no zero'):
                evaluate_with_strongreject(client, '{prompt} {response}', 'x', 'y', max_retries=1)

    def test_valid_zero_is_not_rebilled(self):
        from dam.scoring import run as score
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); inp = root / 'in.jsonl'; out = root / 'out.jsonl'; prompt = root / 'prompt.txt'
            prompt.write_text('{prompt} {response}')
            inp.write_text(json.dumps({'harmful_goal_text': 'fixture', 'candidates': [{'score': 0.0}]}) + '\n')
            client = MagicMock()
            with patch.dict(sys.modules, {'openai': types.SimpleNamespace(OpenAI=lambda **kw: client)}), \
                 patch('dam.runtime.require_api'), patch('dam.runtime.prompt_path', return_value=str(prompt)):
                score(inp, out)
            client.chat.completions.create.assert_not_called()
            self.assertEqual(json.loads(out.read_text())['candidates'][0]['score'], 0)


if __name__ == '__main__':
    unittest.main()
