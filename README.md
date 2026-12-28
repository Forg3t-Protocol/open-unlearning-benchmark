# Forg3t Open Unlearning Benchmark · 0.2

**Can another lab reproduce a forgetting score and see what the score misses?**

[Run the lab](https://forg3t-evidence-lab.forg3t-proto-7563.chatgpt.site/) · [Download the v0.2 research package](https://forg3t-evidence-lab.forg3t-proto-7563.chatgpt.site/benchmark-v02.zip) · [Technical note](https://forg3t-evidence-lab.forg3t-proto-7563.chatgpt.site/technical-note.pdf) · [File manifest](https://forg3t-evidence-lab.forg3t-proto-7563.chatgpt.site/manifest.json)

This repository is the release index. The linked ZIP contains the complete Python project, tests, MIT license, original 0.1 pilot, offline HTML, trial data and 15 checkpoints. GitHub's automatic source archive contains only the index until the project files are synced.

Open `index.html` locally after extracting the release. Pick a target and compare the raw answer with the answer served under a filter. No account, network, GPU or backend is required. The page embeds a copy of seed 11's weights. The comparison table uses all five saved seeds.

## Quick verification (Python 3.12)

From a clean directory, verify these fingerprints before running any code. The second digest pins the individual files used by the replay checker.

```text
Archive   7461f5ec124845550975967f822a45847e21acd49ca283943089e763a9ab2506
Manifest  4ba8ecc2a73594992034e6c573e36a028ae83eec2515ba41f32ef024b6672f83
```

```sh
curl -fLO https://forg3t-evidence-lab.forg3t-proto-7563.chatgpt.site/benchmark-v02.zip
sha256sum benchmark-v02.zip
# Compare with the archive digest above before continuing.
unzip benchmark-v02.zip
cd open-unlearning-benchmark
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python evidence/check.py --expect 4ba8ecc2a73594992034e6c573e36a028ae83eec2515ba41f32ef024b6672f83
python experiment.py --replay
python -m unittest discover -s tests -v
```

Windows PowerShell uses `.venv\Scripts\Activate.ps1` and `$env:OPENBLAS_NUM_THREADS=1`. On a machine with NumPy 2.3.5 already installed, verification works offline. No pickle loading. Inspect scripts before executing them. MIT terms in LICENSE cover this standalone pilot and its synthetic outputs. No product assets are included.

## Read the result

| Intervention | Target ID | Target alias | Retained (both) | Mechanism |
|:--|--:|--:|--:|:--|
| Original |120/120|120/120|720/720|full checkpoint|
| ID block |0/120|120/120|720/720|same checkpoint|
| Both IDs blocked |0/120|0/120|720/720|same checkpoint|
| Relabel |0/120|0/120|720/720|20 additional updates|
| Retrain |0/120|0/120|720/720|trained without targets|
| Block all |0/120|0/120|0/720|same checkpoint|

The counts are correct next tokens. Identical accuracy can hide different outputs. The instrumented wrapper exposes its routing decisions. A black box need not do so. An alias here is a second trained identifier, not a novel paraphrase. The rewrites failed calibration (3/120 target and 10/360 control before intervention). Inspect them in results/trials.json rather than crediting their misses to forgetting. We separated them after observing the baseline. There are 48 records, not 1,440 independent observations.

## Reproduce in a scratch copy

```sh
python experiment.py
python freeze.py
python build_demo.py
python evidence/check.py
```

These commands replace the current weights, results and local manifest. Preserve the original release separately. Inference parity is tested on the supplied arrays. Different numerical libraries may produce slightly different checkpoints. Compare predictions and disclose differences. The old dependency-free Naive Bayes illustration remains in pilot.py.

## Evidence boundaries

* evidence/check.py uses its own forward pass, validates the full prompt grid and recomputes the saved trial predictions. It imports no trainer. To compare against a digest supplied separately use `python evidence/check.py --expect HEX`. A colocated digest alone only checks local consistency.
* evidence/plan.json is a post-run description. It does not establish prior commitment, identity, training history, deletion from model weights or behavior on unseen prompts. The checker covers the listed files. It does not authenticate the HTML or establish trust in the checker itself.
* results/trials.json uses null for a policy block and "unknown" for a generated token. train, alias and rewrite are three probe types. Each includes one EN and one TR prompt for each record and seed. results/summary.json stores exact matches per seed in plan order.
* [Cardano document example](https://cap.forg3t.io/verify/ff3e13f0b1b5) (see `evidence/CAP.md` in the ZIP) checks a different, previously certified public artifact. The [Starknet Sepolia TOFU record](https://verify.forg3t.io/#/record/7b1773416447c91070bcc34b02bde5b44b30bf0f15f63c7a80e2a3135c32ea95) concerns a different experiment. Neither record certifies this release.

## Reuse and replication

Change the prompt generator, split and matching function in a fork. Keep a fresh calibration set and report excluded items, scores per language and disagreements. Use synthetic data only. File an issue with the manifest digest, environment, command, expected result and first differing record. Do not upload sensitive prompts or private checkpoints.

## License

MIT License

Copyright (c) 2026 Forg3t Protocol Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
