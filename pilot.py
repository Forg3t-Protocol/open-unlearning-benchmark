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

