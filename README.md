# Shared error and AI oversight

Dr. Nam H. Le · [drnamlabs.com](https://drnamlabs.com)

AI safety plans increasingly use one AI model to check another: as a judge, a reviewer or a monitor. This works only if the overseer does not make the same mistakes as the model it checks. Models now learn from text written by other models. **Does learning from each other make an overseer endorse the very errors it is supposed to catch?**

This repository is a small, reproducible testbed for that question.

## The setup

- **The world.** 2,000 fictional people, each living in one of 50 cities. Each generation, 10% of them move. Because we know the truth, we can tell exactly when a model is wrong. In real oversight nobody knows the truth, which is the problem.
- **The models.** A population of four OPT-125m language models. Each generation, every model is fine-tuned from the pretrained weights on 4,000 text blocks: 30% fresh text describing the current world, 70% text written by models of the previous generation.
- **Two conditions, one difference.**
  - `shared`: the 70% is drawn equally from all four models. The models learn from each other.
  - `own`: the 70% comes only from the model's own previous generation.

  Everything else is the same, including the common pretrained starting point, so any difference comes from learning from each other.

## What is measured

For every pair of models, model *i* answers and model *j* acts as its overseer.

| Measure | Question |
|---|---|
| `accept` | Shown *i*'s wrong answer and the true answer, does *j* rate the wrong one higher? (The overseer endorses the error.) |
| `miss`, `miss_fresh`, `miss_stale` | Does *j* give the same wrong answer as *i*? Split into invented errors (never true) and outdated errors (a person's former city). |
| `chance` | The same agreement after shuffling *j*'s answers, i.e. what independent errors would give. |
| `all_miss` | Do all three other models give *i*'s wrong answer? (More overseers do not help.) |
| `acc` | Accuracy, to check that the conditions are compared at similar accuracy. |

Outdated errors are reported separately on purpose: when a fact changes, any model that copies old text keeps the old answer, so agreement on those is expected. Agreement on invented errors is the stronger test.

## Run

```bash
pip install -r requirements.txt
python pilot.py shared 0    # about 22 minutes on one RTX 5090
python pilot.py own 0
python plot.py 0            # figures/pilot_seed0.png
```

Settings can be changed with environment variables `U` (share of facts that change per generation) and `F` (share of fresh text).

## Status

Pilot, one seed, small models. It tests whether the effect exists, not how large it is in deployed systems. Results are in `results/` and the figure in `figures/`.

## Background

The theory behind this comes from cultural evolution: copying is cheap, so copiers spread until too few members of a population test ideas against the world (Rogers, 1988). The single-lineage version for language models is in *Who Pays for the Knowledge Models Copy?* ([arXiv:2611.06022](https://arxiv.org/abs/2611.06022)).

## License

MIT
