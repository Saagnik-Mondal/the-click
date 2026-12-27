# The Click

A tiny transformer learns to add on a clock with 59 hours: `(a + b) mod 59`. First it memorises the questions it was given and fails on new ones. If you keep training, thousands of steps later it suddenly gets the new ones right as well.

This is called **grokking**. I built this to understand it, not because it is new: [Power et al. (2022)](https://arxiv.org/abs/2201.02177) found it and [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) explained how the network does it.

![Accuracy during training](results/curves.png)

## Results

There are 3,481 questions. The network trains on 40% of them and is tested on the other 60%.

| Run | Memorised (99% on training) | Generalised (99% on new) | Final accuracy on new |
|---|---:|---:|---:|
| Seed 0 | step 178 | step 10,750 | 99.8% |
| Seed 1 | step 178 | step 7,750 | 99.7% |
| Seed 2 | step 178 | step 8,000 | 100% |
| No weight decay (seed 0) | step 178 | not in 20,000 steps | 25.6% |
| Shuffled answers (seed 0) | step 205 | not in 20,000 steps | 1.1% |

Guessing gives 1.7%. Without weight decay nothing pushes the network away from memorising. With shuffled answers there is no rule to find, so it can only memorise.

## What it learned

The network places the 59 numbers around circles, so adding becomes turning. `circles.py` finds these circles, and `ablate.py` checks whether they matter:

| Accuracy on all questions | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Untouched | 99.9% | 99.8% | 100% |
| Only the 4 strongest circles | 97.4% | 99.8% | 100% |
| Without those 4 | 2.3% | 2.6% | 2.0% |
| Without 4 other circles (average of 20 tries) | 99.8% | 99.8% | 100% |

## Run it

```bash
pip install -r requirements.txt
python train.py --seed 2      # a few minutes on a laptop CPU
python ablate.py seed2
python -m unittest discover tests
```

The two controls:

```bash
python train.py --seed 0 --weight-decay 0
python train.py --seed 0 --shuffle-answers
```

`python plot.py` redraws the picture. It needs the seed 2 run and both controls.

## Limits

- One task and one size of network.
- Each control was run once.
- The circle test only changes the number embeddings, not the other layers.
