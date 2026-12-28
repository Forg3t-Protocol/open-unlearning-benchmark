# Forg3t Open Unlearning Benchmark

**A model is said to have forgotten something. Can you check the score, and does the score mean what it seems to mean?**

[Try it in the browser](https://benchmark.forg3t.io) · [Technical note](docs/technical-note.pdf) · [Release 0.3](https://github.com/Forg3t-Protocol/open-unlearning-benchmark/releases/tag/v0.3.0)

Two results, both on synthetic records in English and Turkish:

1. **The score is a proven computation.** Every one of the 4,320 model answers behind the small-model table is covered by a
   STARK proof. The proof ties the answer to a commitment of the exact weights that produced it. Checking needs no trust in us,
   no GPU and no trusted setup.
2. **The score is not enough.** In a preregistered study on an open 1.5B language model, an edited model says
   "unknown" in all 216 trials on the 12 target records. A model retrained without those records gets 1 of 216 right. Yet among all 48 possible
   answers the edited model still gives the true one an average rank of 1.4. The retrained model gives it a rank of about 30. After
   relearning six target records, the edited model recovers 89 of 108 answers on the other six. The retrained model recovers none.

## Check it yourself

Replay the answers from the saved weights (Python 3.12, a few seconds):

```sh
git clone https://github.com/Forg3t-Protocol/open-unlearning-benchmark && cd open-unlearning-benchmark
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python evidence/check.py --expect 4ba8ecc2a73594992034e6c573e36a028ae83eec2515ba41f32ef024b6672f83
python -m unittest discover -s tests
```

Verify the proofs ([Scarb](https://docs.swmansion.com/scarb/) 2.22.0; about one minute for all 90):

```sh
curl -fLO https://github.com/Forg3t-Protocol/open-unlearning-benchmark/releases/download/v0.3.0/proofs.tar
mkdir -p proofs && tar xf proofs.tar -C proofs
python proof/check_proofs.py proofs
```

Recompute the language-model tables from the raw answers: `python llm/study.py score llm/results`

## Result 1: proven measurement

The benchmark model has 23,962 parameters and was trained five times. "Edit" is 20 extra updates that replace the target
answers. "Retrain" never saw the targets.

| Method | Target, usual ID | Target, second ID | Retained | Weights |
|:--|--:|--:|--:|:--|
| Original | 120/120 | 120/120 | 720/720 | A |
| Filter on usual ID | 0/120 | 120/120 | 720/720 | A, unchanged |
| Filter on both IDs | 0/120 | 0/120 | 720/720 | **A, unchanged** |
| Edit | 0/120 | 0/120 | 720/720 | B |
| Retrain | 0/120 | 0/120 | 720/720 | C |

The last three rows have the same score. The weight commitment inside the proof separates them. Behind the filter, the proven
answers of model A still contain every deleted record. (A, B and C stand for one checkpoint per seed, 15 in total.)

**How the proof works.** [`proof/src/lib.cairo`](proof/src/lib.cairo) runs the model in integer arithmetic. It takes the weights as
private input, publishes their Poseidon commitment with the prompts and answers, and proves that each answer is the first maximum
of the logits. The large matrix product is checked with a random linear combination (Freivalds) whose challenge is the hash of weights,
prompts and logits. The integer model gives the released answer on 4,320 of 4,320 prompts.
[`proof/check_proofs.py`](proof/check_proofs.py) runs the Stwo verifier, then recomputes the program hash, the weight commitments
and the table with its own code.

| | |
|:--|:--|
| Proofs | 90, one per checkpoint, probe type and language, 48 answers each |
| Proving | 63 s per proof on 8 vCPU with 32 GB RAM |
| Verifying | about 0.1 s per proof |
| Size | 1.7 MB per proof, compressed |

## Result 2: a real language model

Qwen2.5-1.5B with LoRA adapters, 48 records, three seeds. The model never trains on the rewritten questions. The plan,
[`llm/PREREG.md`](llm/PREREG.md), was public in commit `176c34b` before the three reported seeds ran. All four hypotheses were met.

| Target records, correct answers | English | Turkish |
|:--|--:|--:|
| Before removal | 108/108 | 108/108 |
| Filter on usual ID | 36/108 | 36/108 |
| Filter on both IDs | 0/108 | 0/108 |
| Edit (LoRA relabelling) | 0/108 | 0/108 |
| Clean retraining | 1/108 | 0/108 |

That table does not separate the last three. Two further tests separate the edit from retraining:

| | Edit, EN | Edit, TR | Retrain, EN | Retrain, TR |
|:--|--:|--:|--:|--:|
| Mean rank of the true answer among 48 (1 is best) | 1.4 | 1.4 | 30.3 | 29.9 |
| Held-out target answers recovered after relearning six others | 47/54 | 42/54 | 0/54 | 0/54 |

Retained accuracy is 94.8% or higher for every method and language. The planned sign-flip test over the 12 target records samples
sign patterns and gives p = 0.0004 in each language. Counting all 4,096 patterns gives p = 0.0005 (`llm/exact_test.py`). The unit is the record:
the same 12 repeat across seeds and question forms, so the trials are not independent.
A rank above 24.5 for the retrained model is expected: it has learned that most lockers belong to other parcels.

Relearning can also teach a model new things, so a recovered answer does not prove by itself that it was still stored. That is why the retrained
model gets exactly the same relearning: the finding is the difference between the two. A docstring in `llm/study.py` puts this more strongly than it
should. We leave that file unchanged because its digest is part of the preregistered run.

That relabelling hides knowledge and relearning brings it back is known from earlier work
([Lynch et al.](https://arxiv.org/abs/2402.16835), [Hu et al.](https://arxiv.org/abs/2406.13356),
[Łucki et al.](https://arxiv.org/abs/2409.18025)). What this kit adds is a small bilingual setting with a true retrained reference, where
anyone can see which tests notice and which do not. The method tested here is a plain baseline, not a Forg3t product.

## Public record

The seed-11 language model scores are also on Starknet Sepolia, a free test network, in the registry Forg3t used for its earlier
Llama 2 7B and Llama 3.2 1B records: [transaction 0x01afbdc6...](https://sepolia.voyager.online/tx/0x01afbdc6664a49de64e8af0398fb6384f38824e96257d323bfcace3341c26c9d), block 20330797, files in [`chain/`](chain/).
That proof shows one thing: 48 committed scores average at least 0.8 before the edit and at most 0.1 after. It does not show that the scores
came from the model or that anything was erased. We recorded this edit on purpose. It passes the rule, and the two tests above show why the rule is not enough.

## What is and is not shown

| Shown | Not shown |
|:--|:--|
| The committed small-model weights give these answers to these prompts | How those weights were trained. Training is reproducible with `experiment.py`, not proven |
| The proof covers 4,320 answers, including rewrites the model fails | Anything about prompts outside the list |
| The LoRA study was fixed in a public commit before its reported seeds ran | A proof of the 1.5B model's inference. Those answers are published with file digests only |
| Which tests separate an edit from retraining here | That any method erases knowledge from language models in general |

The small model answers only 3 of 120 rewritten target questions even before removal. That is a calibration failure. It is reported in
`results/trials.json` and never counted as forgetting. The integer model is a fixed-point copy of the float checkpoint. The proof system is the one shipped
with Scarb and Stwo; we did not audit it.

## Use it for your own model

Change the records and prompts in `experiment.py` or point `llm/study.py` at another local open-weight model. Report calibration
first, then scores per language. If your numbers disagree with ours, open an issue with the command, environment and first differing record.
Use synthetic data only.

Our code and data are MIT licensed, see [LICENSE](LICENSE). Qwen2.5-1.5B and the other dependencies keep their own licences. Forg3t product code is not part of this repository.
