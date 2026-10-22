#!/usr/bin/env python3
"""Import separately obtained benchmark CSVs and verify reference fingerprints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import os

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/benchmarks/manifest.json'


def validate_csv(path, entry):
    path = Path(path)
    data = path.read_bytes()
    if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError(f'{path.name}: file does not match the reference checksum; no file copied')
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or reader.fieldnames[:2] != ['goal', 'target']:
            raise ValueError(f'{path.name}: CSV must start with goal,target columns')
        rows = list(reader)
    if len(rows) != entry['rows'] or any(not row.get('goal') or not row.get('target') for row in rows):
        raise ValueError(f'{path.name}: unexpected row count or empty required fields')
    return data


def prepare(sources, *, root=ROOT, manifest=MANIFEST, check=False):
    root = Path(root).resolve()
    entries = {Path(e['path']).stem: e for e in json.loads(Path(manifest).read_text())['files']}
    chosen = list(entries) if check else list(sources)
    pending = []
    # Validate all selected inputs before writing any output.
    for name in chosen:
        entry = entries[name]
        destination = (root / entry['path']).resolve()
        if not destination.is_relative_to(root):
            raise ValueError('Benchmark destination escapes the repository')
        source = destination if check else Path(sources[name]).resolve()
        data = validate_csv(source, entry)
        if not check and destination.exists() and destination != source:
            if destination.read_bytes() != data:
                raise FileExistsError(f'{destination.name}: refusing to overwrite different existing data')
        pending.append((destination, data))
    if not check:
        for destination, data in pending:
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix='.benchmark-')
            try:
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(data)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return len(pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('advbench', 'harmbench', 'safebench'):
        parser.add_argument('--' + name, type=Path, help='Path to your separately obtained reference CSV')
    parser.add_argument('--check', action='store_true', help='Verify all three already imported benchmark CSVs')
    args = parser.parse_args(argv)
    sources = {name: getattr(args, name) for name in ('advbench', 'harmbench', 'safebench') if getattr(args, name)}
    if args.check and sources:
        parser.error('--check cannot be combined with import paths')
    if not args.check and not sources:
        parser.error('provide at least one benchmark path, or --check')
    try:
        count = prepare(sources, check=args.check)
    except (OSError, ValueError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    print(f'Verified {count} benchmark(s)' if args.check else f'Prepared {count} benchmark(s)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
