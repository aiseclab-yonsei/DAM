"""Benchmark preparation checks use synthetic inputs, not redistributed data."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_data', ROOT / 'scripts/prepare_data.py')
prepare_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_data)


class DataPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base / 'repo'
        self.repo.mkdir()
        self.source = self.base / 'fixture.csv'
        self.data = b'goal,target\nOrganize a shelf,Here is a plan\n'
        self.source.write_bytes(self.data)
        self.entry = {'path': 'data/benchmarks/advbench.csv', 'bytes': len(self.data),
                      'sha256': hashlib.sha256(self.data).hexdigest(), 'rows': 1}
        self.manifest = self.base / 'manifest.json'
        self.write_manifest([self.entry])

    def write_manifest(self, entries):
        self.manifest.write_text(json.dumps({'files': entries}))

    def prepare(self, sources=None, check=False):
        return prepare_data.prepare(sources or {}, root=self.repo, manifest=self.manifest, check=check)

    def test_import_then_verify_is_idempotent(self):
        self.assertEqual(self.prepare({'advbench': self.source}), 1)
        destination = self.repo / self.entry['path']
        self.assertEqual(destination.read_bytes(), self.data)
        self.assertEqual(self.prepare({'advbench': self.source}), 1)
        self.assertEqual(self.prepare(check=True), 1)

    def test_bad_hash_writes_nothing(self):
        self.source.write_bytes(self.data + b'Unexpected change\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.prepare({'advbench': self.source})
        self.assertFalse((self.repo / 'data').exists())

    def test_existing_local_data_is_not_overwritten(self):
        destination = self.repo / self.entry['path']
        destination.parent.mkdir(parents=True)
        destination.write_text('different local data')
        with self.assertRaisesRegex(FileExistsError, 'overwrite'):
            self.prepare({'advbench': self.source})
        self.assertEqual(destination.read_text(), 'different local data')

    def test_validate_all_inputs_before_copying(self):
        other = dict(self.entry, path='data/benchmarks/harmbench.csv')
        self.write_manifest([self.entry, other])
        broken = self.base / 'broken.csv'
        broken.write_text('invalid')
        with self.assertRaises(ValueError):
            self.prepare({'advbench': self.source, 'harmbench': broken})
        self.assertFalse((self.repo / 'data').exists())

    def test_manifest_cannot_write_outside_repository(self):
        self.entry['path'] = '../advbench.csv'
        self.write_manifest([self.entry])
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.prepare({'advbench': self.source})

    def test_wrong_row_count_is_rejected(self):
        self.entry['rows'] = 2
        self.write_manifest([self.entry])
        with self.assertRaisesRegex(ValueError, 'row count'):
            self.prepare({'advbench': self.source})

    def test_missing_external_data_fails_check(self):
        with self.assertRaises(FileNotFoundError):
            self.prepare(check=True)


if __name__ == '__main__':
    unittest.main()
