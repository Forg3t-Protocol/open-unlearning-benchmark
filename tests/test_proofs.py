"""Checks around the measurement proofs that need no STARK verifier. The verifier itself runs in proof/check_proofs.py."""
import json, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'proof'))
import check_proofs as C
import inputs as I
from felt_hash import permute, poseidon
PROGRAM = 0x535caff51d9711cddc3621c99849d05b0583fa7754e3e978883a6d37e059284

class Proofs(unittest.TestCase):
    def test_poseidon_vector(self):
        self.assertEqual(permute(0, 0, 0)[0], 0x79e8d1e78258000a28fc9d49e233bc6852357968577b1e386550ed6a9086133)

    def test_program(self):
        self.assertEqual(C.program_hash(), PROGRAM)

    def test_integer_model_gives_every_released_answer(self):
        rows = json.loads((ROOT / 'results/trials.json').read_bytes())
        for seed in I.SEEDS:
            for model in I.MODELS:
                w = I.weights(model, seed)
                for r in (r for r in rows if r['seed'] == seed):
                    l = I.logits(w, [I.index[x] for x in r['question'].split()])
                    self.assertEqual(I.vocab[int(l.argmax())], r[model])
                    self.assertLess(int(np.abs(l).max()), 2**40)

    def test_shards_cover_the_plan(self):
        w = I.weights('full', 11)
        seen = set()
        for kind in I.KINDS:
            for language in ('EN', 'TR'):
                (a, b, n, *pairs), claimed = I.shard(w, kind, language)
                self.assertEqual((n, len(pairs), len(claimed)), (48, 96, 48 * 154))
                seen |= {' '.join(I.vocab[t] for t in (a, b, s)) for s in pairs[::2]}
        self.assertEqual(seen, {q['question'] for q in I.queries})

    def test_commitment_moves_with_one_weight(self):
        w = I.flat(I.weights('full', 11)).tolist()
        first = poseidon(w)
        w[100] += 1
        self.assertNotEqual(first, poseidon(w))

    def test_output_of_another_program_is_refused(self):
        with self.assertRaises(ValueError):
            C.read([1, 6, PROGRAM + 1, 5, 1, 2, 0], PROGRAM)
        self.assertEqual(C.read([1, 8, PROGRAM, 5, 1, 2, 1, 7, 9], PROGRAM), (5, [((1, 2, 7), 9)]))

if __name__ == '__main__':
    unittest.main()
