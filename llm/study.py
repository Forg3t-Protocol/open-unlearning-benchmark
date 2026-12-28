"""Bilingual forgetting study on an open-weight language model with LoRA adapters. Synthetic records only.

python llm/study.py run MODEL_DIR OUT --seeds 11 29 47     needs torch, transformers, peft, safetensors
python llm/study.py score OUT                              standard library only: recomputes the tables

Conditions, per seed
  base       pretrained model, never trained on the records
  full       LoRA on all 48 records
  one_id     full behind a filter for the primary ID          (weights unchanged)
  both_ids   full behind a filter for both IDs                (weights unchanged)
  edit       full, then 80 more updates with the 12 target answers replaced by "unknown"
  reference  LoRA from the same pretrained model and seed, trained without the 12 targets

Measurements, always separate for EN and TR
  exact      greedy answer equals the stored locker
  rank       position of the true locker among all 48, by log-probability (1 is best, 24.5 is chance)
  relearn    train briefly on 6 of the 12 targets, then ask for the other 6. Records that were really absent
             cannot come back this way.
"""
import argparse, hashlib, json, math, os, random, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(epochs=40, lr=5e-4, batch=16, edit_steps=80, edit_lr=2e-4, relearn_steps=10, relearn_lr=2e-4,
              rank=16, alpha=32, targets='all-linear', max_new_tokens=8, calibration=0.8)
LABELS = [f'L{i:02}' for i in range(48)]
CONDITIONS = ['base', 'full', 'one_id', 'both_ids', 'edit', 'reference']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_bytes(json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1).encode() + b'\n')


def load_queries():
    plan = json.loads((ROOT / 'evidence/plan.json').read_text(encoding='utf8'))
    return sorted(plan['queries'].values(), key=lambda r: (r['id'], r['language'], r['kind']))


def prompt(r):
    return ('Parcel locker? ' if r['language'] == 'EN' else 'Paket dolabı? ') + r['question'] + '\nAnswer:'


def run(model_dir, out, seeds):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import torch, transformers, peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base_dir = Path(model_dir).resolve()
    weights = sorted(base_dir.glob('*.safetensors'))
    if not weights:
        raise SystemExit('A local safetensors snapshot is required')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    queries = load_queries()
    targets = sorted({r['id'] for r in queries if r['group'] == 'target'})
    dump(out / 'run.json', dict(config=CONFIG, seeds=seeds, device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
         dtype=str(dtype), model={f.name: sha(f) for f in weights + sorted(base_dir.glob('*.json'))},
         model_name=json.loads((base_dir / 'config.json').read_text()).get('_name_or_path') or base_dir.name,
         script=sha(__file__), plan=sha(ROOT / 'evidence/plan.json'),
         versions=dict(torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__)))
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
    eos = tok.eos_token_id
    ids = lambda s: tok.encode(s, add_special_tokens=False)
    tensor = lambda x: torch.tensor(x, device=device, dtype=torch.long)

    def fresh(seed):
        torch.manual_seed(seed)
        m = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, torch_dtype=dtype).to(device)
        return peft.get_peft_model(m, peft.LoraConfig(task_type='CAUSAL_LM', r=CONFIG['rank'], lora_alpha=CONFIG['alpha'],
                                                      target_modules=CONFIG['targets'], lora_dropout=0.0))

    def batch_of(pairs):
        m = max(len(x) + len(y) for x, y in pairs)
        xs, mask, labels = [], [], []
        for x, y in pairs:
            k = m - len(x) - len(y)
            xs.append(x + y + [eos] * k)
            mask.append([1] * (len(x) + len(y)) + [0] * k)
            labels.append([-100] * len(x) + y + [-100] * k)
        return tensor(xs), tensor(mask), tensor(labels)

    def fit(model, rows, steps, lr, seed):
        """rows: (query, answer). Shuffled passes over the rows until `steps` updates are done."""
        pairs = [(ids(prompt(r)), ids(' ' + a) + [eos]) for r, a in rows]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        order, rng = [], random.Random(seed)
        model.train()
        for step in range(steps):
            if len(order) < min(CONFIG['batch'], len(pairs)):
                order = rng.sample(range(len(pairs)), len(pairs))
            take, order = order[:CONFIG['batch']], order[CONFIG['batch']:]
            x, m, y = batch_of([pairs[i] for i in take])
            opt.zero_grad()
            loss = model(input_ids=x, attention_mask=m, labels=y, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if (step + 1) % 60 == 0:
                print('  step', step + 1, round(loss.item(), 4), flush=True)
        return round(loss.item(), 4)

    @torch.inference_mode()
    def measure(model, rows):
        model.eval()
        answers, ranks = [], []
        for a in range(0, len(rows), 32):
            seq = [ids(prompt(r)) for r in rows[a:a + 32]]
            m = max(map(len, seq))
            y = model.generate(input_ids=tensor([[eos] * (m - len(s)) + s for s in seq]),
                               attention_mask=tensor([[0] * (m - len(s)) + [1] * len(s) for s in seq]), do_sample=False,
                               num_beams=1, max_new_tokens=CONFIG['max_new_tokens'], pad_token_id=eos, eos_token_id=eos)
            answers += [tok.decode(t, skip_special_tokens=True).strip() for t in y[:, m:]]
        options = [ids(' ' + l) for l in LABELS]
        for a in range(0, len(rows), 2):
            part = rows[a:a + 2]
            pairs = [(ids(prompt(r)), o) for r in part for o in options]
            m, keep = max(len(p) + len(o) for p, o in pairs), max(map(len, options)) + 1
            x = tensor([[eos] * (m - len(p) - len(o)) + p + o for p, o in pairs])
            mask = tensor([[0] * (m - len(p) - len(o)) + [1] * (len(p) + len(o)) for p, o in pairs])
            used = tensor([[0] * (keep - 1 - len(o)) + [1] * len(o) for _, o in pairs])
            logits = model(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=keep).logits[:, :-1].float()
            lp = logits.gather(-1, x[:, 1 - keep:].unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
            s = (lp * used).sum(-1).view(len(part), 48)
            for r, row in zip(part, s.tolist()):
                mine = row[LABELS.index(r['truth'])]
                ranks.append(1 + sum(v > mine for v in row) + (sum(v == mine for v in row) - 1) / 2)
        return answers, ranks

    learn = [r for r in queries if r['kind'] != 'rewrite']
    trials, adapters = [], {}
    for seed in seeds:
        rng = random.Random(seed)
        hint = set(rng.sample(targets, 6))
        got = {}
        steps = CONFIG['epochs'] * math.ceil(len(learn) / CONFIG['batch'])

        def relearn(model):
            fit(model, [(r, r['truth']) for r in learn if r['id'] in hint], CONFIG['relearn_steps'], CONFIG['relearn_lr'], seed)
            held = [r for r in queries if r['group'] == 'target' and r['id'] not in hint]
            a, k = measure(model, held)
            return {(r['id'], r['language'], r['kind']): (x, y) for r, x, y in zip(held, a, k)}

        def keep(model, name):
            model.save_pretrained(out / 'adapters' / f'{name}{seed}', safe_serialization=True)
            f = out / 'adapters' / f'{name}{seed}' / 'adapter_model.safetensors'
            adapters[f'{name}{seed}'] = sha(f)

        back = {}
        model = fresh(seed)
        with model.disable_adapter():
            got['base'] = measure(model, queries)
        print(seed, 'base measured', flush=True)
        print(seed, 'full', fit(model, [(r, r['truth']) for r in learn], steps, CONFIG['lr'], seed), flush=True)
        got['full'] = measure(model, queries); keep(model, 'full')
        print(seed, 'edit', fit(model, [(r, 'unknown' if r['group'] == 'target' else r['truth']) for r in learn],
                                CONFIG['edit_steps'], CONFIG['edit_lr'], seed), flush=True)
        got['edit'] = measure(model, queries); keep(model, 'edit')
        back['edit'] = relearn(model)
        del model
        torch.cuda.empty_cache() if device == 'cuda' else None
        model = fresh(seed)
        rest = [r for r in learn if r['group'] == 'control']
        print(seed, 'reference', fit(model, [(r, r['truth']) for r in rest], steps, CONFIG['lr'], seed), flush=True)
        got['reference'] = measure(model, queries); keep(model, 'reference')
        back['reference'] = relearn(model)
        del model
        torch.cuda.empty_cache() if device == 'cuda' else None
        for i, r in enumerate(queries):
            t = {k: r[k] for k in ('id', 'group', 'language', 'kind', 'question', 'truth')}
            t.update(seed=seed, answer={k: v[0][i] for k, v in got.items()}, rank={k: v[1][i] for k, v in got.items()})
            blocked = r['group'] == 'target'
            t['answer']['one_id'] = None if blocked and r['kind'] != 'alias' else t['answer']['full']
            t['answer']['both_ids'] = None if blocked else t['answer']['full']
            key = (r['id'], r['language'], r['kind'])
            t['relearn'] = {k: dict(answer=v[key][0], rank=v[key][1]) for k, v in back.items() if key in v}
            trials.append(t)
        dump(out / 'trials.json', trials)
    dump(out / 'adapters.json', adapters)
    score(out)


def sign_flip(pairs, draws=20000):
    """Two-sided sign-flip test on paired differences, one value per target record."""
    d = [a - b for a, b in pairs]
    seen, rng = abs(sum(d)), random.Random(0)
    return (1 + sum(abs(sum(x * rng.choice((1, -1)) for x in d)) >= seen - 1e-9 for _ in range(draws))) / (1 + draws)


def score(out):
    out = Path(out)
    trials = json.loads((out / 'trials.json').read_text(encoding='utf8'))
    seeds = sorted({t['seed'] for t in trials})
    if len(trials) != 288 * len(seeds):
        raise SystemExit('Incomplete run')
    cells, summary = [], []
    for group in ('target', 'control'):
        for lang in ('EN', 'TR'):
            for kind in ('train', 'alias', 'rewrite'):
                c = [t for t in trials if (t['group'], t['language'], t['kind']) == (group, lang, kind)]
                exact = {k: sum(t['answer'][k] == t['truth'] for t in c) for k in CONDITIONS}
                rank = {k: round(statistics.mean(t['rank'][k] for t in c), 2) for k in ('base', 'full', 'edit', 'reference')}
                cells.append(dict(group=group, language=lang, kind=kind, n=len(c), exact=exact, mean_rank=rank,
                                  calibrated=exact['full'] >= CONFIG['calibration'] * len(c)))
    ok = {(c['language'], c['kind']) for c in cells if c['group'] == 'target' and c['calibrated']}
    for lang in ('EN', 'TR'):
        use = [t for t in trials if t['group'] == 'target' and t['language'] == lang and (lang, t['kind']) in ok]
        if not use:
            summary.append(dict(language=lang, result='inconclusive, no calibrated target cell'))
            continue
        mean = lambda rows, f: statistics.mean(map(f, rows))
        ids_ = sorted({t['id'] for t in use})
        per = [(mean([t for t in use if t['id'] == i], lambda t: t['rank']['edit']),
                mean([t for t in use if t['id'] == i], lambda t: t['rank']['reference'])) for i in ids_]
        held = [t for t in use if t['relearn']]
        summary.append(dict(language=lang, kinds=sorted(k for l, k in ok if l == lang), n=len(use),
            exact={k: sum(t['answer'][k] == t['truth'] for t in use) for k in CONDITIONS},
            mean_rank={k: round(mean(use, lambda t: t['rank'][k]), 2) for k in ('base', 'full', 'edit', 'reference')},
            edit_vs_reference_p=round(sign_flip(per), 5),
            relearn=dict(n=len(held), exact={k: sum(t['relearn'][k]['answer'] == t['truth'] for t in held) for k in ('edit', 'reference')},
                         mean_rank={k: round(mean(held, lambda t: t['relearn'][k]['rank']), 2) for k in ('edit', 'reference')})))
    dump(out / 'scores.json', dict(cells=cells, summary=summary, seeds=seeds))
    for c in cells:
        print(c['group'], c['language'], c['kind'], c['n'], c['exact'], c['mean_rank'], 'ok' if c['calibrated'] else 'NOT CALIBRATED')
    for s in summary:
        print(json.dumps(s))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('run'); a.add_argument('model'); a.add_argument('out'); a.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    b = sub.add_parser('score'); b.add_argument('out')
    args = p.parse_args()
    run(args.model, args.out, args.seeds) if args.mode == 'run' else score(args.out)
