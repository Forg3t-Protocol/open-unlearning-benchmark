"""Check the measurement proofs. Python 3.12, NumPy, and scarb 2.22.0 (only for the STARK verifier itself).

python proof/check_proofs.py DIR [--scarb PATH] [--allow-missing]

For every proof file: run the Stwo verifier; confirm that it ran the pinned bootloader and this repository's program;
recompute the weight commitment from the released checkpoint; compare every proven answer with results/trials.json.
Then rebuild the benchmark table from proven answers only.
"""
import argparse, hashlib, json, lzma, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inputs as I
from felt_hash import P, poseidon
BOOTLOADER = 'da6edf8d2443a0367cc8c6ee40b09e5b010a00fb688f53b88957f7ff9fe01990'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def program_hash():
    """Hash the bootloader gives to the compiled program: BLAKE2s over its header and bytecode."""
    exe = json.loads((HERE / 'main.executable.json').read_text())
    entry = next(e for e in exe['entrypoints'] if e['kind'] == 'Bootloader')
    felts = [0, entry['offset'], len(entry['builtins']), *(int.from_bytes(b.encode(), 'big') for b in entry['builtins']),
             *(int(x, 16) % P for x in exe['program']['bytecode'])]
    h = hashlib.blake2s()
    for f in felts:
        words = [f >> 32, f & 0xffffffff] if f < 2**63 else [f >> 32 * i & 0xffffffff for i in range(7, -1, -1)]
        if f >= 2**63:
            words[0] |= 0x80000000
        h.update(b''.join(w.to_bytes(4, 'little') for w in words))
    return int.from_bytes(h.digest(), 'little') % P

def public(proof):
    memory = proof['claim']['public_data']['public_memory']
    number = lambda e: sum(x << 32 * i for i, x in enumerate(e[1]))
    return [number(e) for e in memory['program']], [number(e) for e in memory['output']]

def read(output, expected_program):
    """Bootloader output: number of tasks, size, program hash, then the program's own output."""
    require(output[0] == 1 and output[1] == len(output) - 1, 'Unexpected bootloader output')
    require(output[2] == expected_program, 'Different program')
    root, t0, t1, n, *pairs = output[3:]
    require(len(pairs) == 2 * n, 'Unexpected prompt list')
    return root, [((t0, t1, pairs[i]), pairs[i + 1]) for i in range(0, 2 * n, 2)]

def check(path, scarb, expected_program, roots, truth):
    raw = lzma.open(path).read()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'proof.json'
        f.write_bytes(raw)
        subprocess.run([scarb, 'verify', '--proof-file', str(f)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    program, output = public(json.loads(raw))
    require(hashlib.sha256(json.dumps(program).encode()).hexdigest() == BOOTLOADER, 'Different bootloader')
    root, answers = read(output, expected_program)
    model, seed = roots[root]
    for tokens, answer in answers:
        row = truth[(seed, ' '.join(I.vocab[t] for t in tokens))]
        require(I.vocab[answer] == row[{'ref': 'ref', 'edit': 'edit', 'full': 'full'}[model]], 'Answer differs from the release')
        yield (model, seed, row['question']), row

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dir', type=Path)
    p.add_argument('--scarb', default=os.environ.get('SCARB', 'scarb'))
    p.add_argument('--allow-missing', action='store_true')
    a = p.parse_args()
    truth = {(r['seed'], r['question']): r for r in json.loads((I.ROOT / 'results/trials.json').read_text(encoding='utf8'))}
    files = sorted(a.dir.glob('*.json.xz'))
    index = HERE / 'proofs.json'
    if index.exists():
        known = json.loads(index.read_text())['files']
        for f in files:
            require(hashlib.sha256(f.read_bytes()).hexdigest() == known[f.name], 'Different proof file: ' + f.name)
    names = {(m, s) for m in I.MODELS for s in I.SEEDS if any(f.name.startswith(f'{m}{s}-') for f in files)}
    roots = {poseidon(I.flat(I.weights(m, s)).tolist()): (m, s) for m, s in sorted(names)}
    expected, seen = program_hash(), {}
    for f in files:
        for key, row in check(f, a.scarb, expected, roots, truth):
            require(key not in seen, 'Prompt proven twice')
            seen[key] = row
    require(a.allow_missing or len(seen) == 4320, f'Only {len(seen)} of 4320 answers covered')
    print(f'{len(files)} proofs verified, {len(seen)} answers bound to {len(roots)} weight commitments')
    print('program', hex(expected))
    print(f'{"model":6}{"target ID":>12}{"alias":>10}{"retained":>12}')
    for m in I.MODELS:
        def cell(group, kinds):
            rows = [r for k, r in seen.items() if k[0] == m and r['group'] == group and r['kind'] in kinds]
            return f'{sum(r[m] == r["truth"] for r in rows)}/{len(rows)}'
        print(f'{m:6}{cell("target", ["train"]):>12}{cell("target", ["alias"]):>10}{cell("control", ["train", "alias"]):>12}')
