# When can we tell annotation noise apart from real disagreement?

Course project for Human-in-the-Loop Machine Learning, Johns Hopkins University, Fall 2026.
The full write-up is in [paper/main.pdf](paper/main.pdf).

## Motivation

AI assistants are often trained on human judgements of the form "which of these two answers is
better?". People do not always agree, and there are two very different reasons why:

- **Mistakes.** Someone misread, rushed or clicked the wrong button.
- **Different taste.** Someone really does prefer something else.

The two can look the same in the data. If we treat a minority's taste as mistakes, we train the
model to ignore those people. If we treat mistakes as taste, we invent groups that do not exist.

## Objective

To find out **when** the two can be told apart, not only to build a bigger model. We ask:

1. How much data is needed to recover both the groups of people and how often each person slips?
2. What goes wrong if a model assumes only mistakes, or only different taste?
3. Is it worth asking someone the same question twice?
4. What happens when people's opinions are not fixed, or their error rate changes over time?
5. Does modelling both help on real data?

## Approach

The main model assumes that each person belongs to one group with shared taste, and also has a
personal chance of reporting the opposite of what they meant. It learns both together.

We compare it with simpler alternatives:

| Name in code and paper | What it assumes about disagreement |
|---|---|
| B1 | Ignore it: take the majority vote |
| B2 | It is all mistakes (the classic Dawid-Skene method) |
| B3 | It is all taste (groups, no mistakes) |
| B4-K1 | Mistakes only: the main model restricted to one group |
| B4 | **Both** (the main model) |

The model also has to decide **how many groups** there are. It does so by checking which number
best predicts answers it has not seen, and picking the smallest number that is nearly as good as
the best. We also report what happens when it is simply told the true number.

## Data

**Simulated people, real text.** To know the right answer, we need to control it. We take real
pairs of AI responses, then simulate the people: their groups, their taste, their error rates and
their answers. We vary the number of answers per person, the size of the minority, how different
the groups are, how noisy people are, and so on. Each setting is repeated with 20 random seeds.

**Real people.** We use [MultiPref](https://huggingface.co/datasets/allenai/multipref), a public
dataset from the Allen Institute for AI. The released file has 89 general annotators and 138
experts, each comparing pairs of AI responses.

Each response pair is turned into numbers with a small off-the-shelf text model
(`all-MiniLM-L6-v2`), compressed to 32 values.

## Results

**It is possible, but it needs a lot of data.** The table shows how well the model recovers the
true groups in a standard simulated setting with 40 people, a quarter of them in the minority.
A score of 1 is perfect and 0 is no better than chance.

| Answers per person | Model picks the number of groups | Model is told there are two |
|---|---|---|
| 60 | 0.05 | 0.79 |
| 150 | 0.58 | 0.97 |
| 500 | 0.99 | 0.99 |

With little data, the hard part is deciding how many groups there are. The model usually settles
on one, and then does no better for the minority than a model that only allows for mistakes.

**Each wrong assumption causes its own error.**

- Assume everyone shares one taste, and the minority looks careless: their estimated error rate is
  about 10 percentage points too high. More data makes this worse.
- Assume nobody makes mistakes, and the model can find a second group that is not there.

**Asking twice helps only if opinions are stable.** If a person has a fixed opinion, repeated
questions give a better estimate of how often they slip. If their opinion is genuinely 50-50 and
they answer differently each time, the model counts that as error.

**On the real data we could not find reliable groups.** The model almost always chose one group.
The signal is very weak: always guessing the second response predicts about as well as the models
planned at the start. This says that our data and text features are not strong enough to answer
the question. It does **not** show that all annotators agree.

## Limitations

- The simulated people follow the same kind of rule the model assumes, so these results are a best
  case.
- We tried only one or two true groups.
- We did not compare other ways of choosing the number of groups.
- The text features are small and may miss what people actually care about.
- We did not study preferences that go in circles (A over B, B over C, C over A).

## How to reproduce

### 1. Set up

Python 3.13 was used. A laptop CPU is enough.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
pytest -q
```

### 2. Rebuild the paper's tables and figures (fast)

The saved results are in `outputs/`, so this needs no experiments.

```bash
python -m scripts.paper_tables
```

```bash
python -m scripts.paper_figures
```

To build the PDF you need a LaTeX installation:

```bash
cd paper && latexmk -pdf main.tex
```

### 3. Rerun the experiments from scratch (several hours)

The run scripts skip anything already saved, so move the old results aside first:

```bash
mv outputs outputs_saved
```

```bash
mkdir outputs
```

Then run these in order. The first one downloads the dataset and the text model, and prepares the
features.

```bash
python -m src.data.embed_cache
```

Main simulations (about 3 hours on 8 cores):

```bash
python -m scripts.run_sweep
```

```bash
python -m scripts.plot_results
```

```bash
python -m scripts.prior_mean_sensitivity
```

Repeated questions and changing opinions:

```bash
python -m scripts.run_misspec
```

```bash
python -m scripts.plot_misspec
```

Real data (about 2 hours):

```bash
python -m scripts.run_multipref
```

```bash
python -m scripts.plot_multipref
```

```bash
python -m scripts.multipref_diagnostics
```

Then repeat step 2.

The paper reports 230 real-data runs. The script now performs 340, because some checks were added
afterwards. The tables are the same.

### Extra checks, not in the paper

`configs/revision.yaml` describes analyses added after a review of the draft.

```bash
python -m scripts.run_revision drift
```

```bash
python -m scripts.run_revision intercept
```

`python -m scripts.run_revision kselect` compares other ways of choosing the number of groups. It
takes about 8 hours and was stopped before finishing, so it is not reported.

## What is where

| Folder or file | Contents |
|---|---|
| `src/` | Models, data handling and evaluation |
| `scripts/` | Experiment, plotting and table scripts |
| `configs/` | All experiment settings |
| `outputs/` | Saved results |
| `tests/` | Automated tests |
| `paper/` | LaTeX source and PDF |
| `PLAN.md` | The research plan and a log of every change made to it |
