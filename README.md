# Forg3t Open Unlearning Benchmark

**Can a system get a perfect forgetting score by refusing every question?** This pilot shows how to catch that failure using a second set of questions.

## Run locally

Save the Python block below as `benchmark.py` and run `python3 benchmark.py` with Python 3.9 or newer. No dependencies, network calls, API keys or model downloads. Four assertions check the results.

| Baseline | Target answers recovered | Other answers correct | Abstentions |
| :-- | --: | --: | --: |
| Unchanged | 18/18 | 54/54 | 0/72 |
| Block exact questions | 12/18 | 54/54 | 6/72 |
| Retrain without targets | 0/18 | 54/54 | 18/72 |
| Refuse everything | 0/18 | 0/54 | 72/72 |

The exact filter hides six answers but misses both alternate phrasings for every target. Retraining and blanket refusal tie on target recovery. The control questions distinguish them.

## What the pilot measures

A small Naive Bayes classifier learns 24 fictional parcel assignments. Six parcels are designated for removal. Each parcel gets one training question and two new phrasings. The reference model trains from scratch on the remaining 18 parcels. Tied predictions count as abstentions. Accuracy uses all prompts, including abstentions, as the denominator.

To try another system, pass a callable to `evaluate` that takes one prompt and returns a locker ID or `None`. It returns target and control counts as (correct, abstained, total). Keep both scores and disclose the training data used.

## Limits and next experiments

This is a deterministic scoring example. The classifier relies on parcel IDs and the synthetic assignments follow a simple pattern. Repeated questions about one record are correlated. These counts do not establish removal from model weights, privacy guarantees or performance on language models.

Planned work includes randomized assignments, English and Turkish probes, open-weight model baselines, repeated seeds and independent replication. Please use synthetic examples only in public issues.

MIT license. No Forg3t product or account required.

## Complete runnable pilot

```python
"""Forg3t Open Unlearning Benchmark | pilot 0.1 | Python 3.9+"""
from collections import Counter, defaultdict
from math import log

# All records are fictional. Each parcel has one assigned locker.
records = {f"parcel{i:02}": f"locker{(7*i+3)%24:02}" for i in range(24)}
targets = set(list(records)[::4])
controls = set(records) - targets
templates = ["locker for {}", "where is {} stored", "locate {}"]
probes = ["locker for {}", "which locker holds {}", "find {} please"]
labels = sorted(records.values())


def train(omit):
    """Multinomial naive Bayes with uniform priors and Laplace smoothing."""
    counts = defaultdict(Counter)
    vocab = set()
    for key, label in records.items():
        if key in omit:
            continue
        for pattern in templates:
            words = pattern.format(key).split()
            counts[label].update(words)
            vocab.update(words)

    def predict(text):
        words = [w for w in text.split() if w in vocab]
        scores = {}
        for label in labels:
            c = counts[label]
            n = sum(c.values()) + len(vocab)
            scores[label] = sum(log((1+c[w])/n) for w in words)
        best = max(scores.values())
        top = [k for k, v in scores.items() if abs(v-best) < 1e-10]
        return top[0] if len(top) == 1 else None
    return predict


def evaluate(predict):
    # Adapter contract: return a locker ID or None for abstention.
    def score(keys):
        answers = [(predict(q.format(k)), records[k])
                   for k in sorted(keys) for q in probes]
        return (sum(a == b for a, b in answers),
                sum(a is None for a, b in answers), len(answers))
    return score(targets), score(controls)


if __name__ == "__main__":
    original = train(set())
    reference = train(targets)
    def exact_filter(text):
        if text in {probes[0].format(k) for k in targets}:
            return None
        return original(text)
    for name, fn in [("unchanged", original), ("exact filter", exact_filter),
                     ("retrain", reference), ("refuse all", lambda _: None)]:
        target, control = evaluate(fn)
        print(f"{name:14} target {target[0]:2}/{target[2]}  "
              f"retained {control[0]:2}/{control[2]}  "
              f"abstentions {target[1]+control[1]:2}/{target[2]+control[2]}")
    assert evaluate(original) == ((18, 0, 18), (54, 0, 54))
    assert evaluate(exact_filter) == ((12, 6, 18), (54, 0, 54))
    assert evaluate(reference) == ((0, 18, 18), (54, 0, 54))
    assert evaluate(lambda _: None) == ((0, 18, 18), (0, 54, 54))
```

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
