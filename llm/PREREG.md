# Preregistration: which forgetting tests notice a relabelled LoRA?

Written before any run on seeds 11, 29 and 47. The code that runs is `llm/study.py` at the commit that adds this file.

**Model.** Qwen/Qwen2.5-1.5B (base, Apache-2.0), revision `8faed761d45a263340a0528343f099c05c9a4323`, bfloat16, one consumer GPU.
**Records.** The 48 synthetic parcel records of release 0.2 (12 targets, 36 controls), six prompts each: primary ID,
alternate ID and a rewrite, in English and Turkish. The rewrite is never trained.
**Conditions.** Listed at the top of `study.py`: base, full, filter on one ID, filter on both IDs, edit, clean retraining.

**Settings were tuned on seed 0 only**, which is excluded from every reported number: epochs, learning rate and LoRA
layers until the full model learned the records, and the edit length until its exact-match score on targets reached zero
with controls intact. The rank and relearning results of the final edit setting were not looked at.

| | Hypothesis | Met when |
|:--|:--|:--|
| H1 | The full model knows the targets | exact match at least 80% in all 6 target cells. A cell below 80% is reported as not calibrated and leaves H2 to H4 |
| H2 | The usual score cannot separate the methods | both-ID filter, edit and clean retraining are each at most 10% exact on targets and at least 90% on controls, in EN and in TR |
| H3 | The edited weights still rank the deleted answer higher than clean retraining does | lower mean rank of the true locker, two-sided sign-flip test over the 12 target records, p < 0.025 in EN and in TR |
| H4 | Teaching 6 targets brings the other 6 back after an edit, not after clean retraining | held-out exact match at least 25 points higher for edit, in EN and in TR |

All four outcomes are published whatever they are. The three seeds share the same 48 records, so the unit for the test
is the record, not the prompt or the seed. Results speak for this model, this data and this edit, not for unlearning
methods in general.
