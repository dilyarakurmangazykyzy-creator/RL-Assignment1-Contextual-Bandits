# Assignment 1 — Contextual and Non-Stationary Multi-Armed Bandits for Dynamic Content Personalization

**Course:** GOOP 3210 Reinforcement Learning for Big Data (Astana IT University)
**Instructor:** Aigul B. Mimenbayeva
**Student:** Dilyara Kurmangazykyzy, Student ID **241777** (this ID is the random seed)

A content recommendation problem is set up as a contextual bandit. Three contextual algorithms are written from scratch in NumPy (**Linear ε-Greedy**, **LinUCB**, **Linear Thompson Sampling**). They are compared with a **classical ε-Greedy** baseline in three environments: stationary, sudden shift and gradual drift. No ready-made bandit libraries are used.

## Repository structure

```
├── Assignment1_RL_241777.ipynb      # main executable notebook (all tasks 1–6)
├── data/
│   └── synthetic_log_shift_run0.csv # generated dataset: contexts, true click probabilities and
│                                    # potential outcomes of every arm (sudden-shift env, run 0)
├── results/
│   ├── table1_final_performance.csv # Table 1: final reward / regret / CTR, mean ± std over 5 runs
│   ├── table2_sensitivity.csv       # Table 2: sensitivity to ε, c, v (sudden shift)
│   └── table3_adaptation.csv        # regret per visit before / after the shift
├── figures/                         # all plots (cumulative reward, regret, average reward,
│                                    # rolling CTR, sensitivity, true vs estimated probabilities)
├── report/
│   └── Assignment1_Report_241777.pdf  # PDF report: settings, plots, results, conclusions
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Assignment1_RL_241777.ipynb      # then "Run All"
```

or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace Assignment1_RL_241777.ipynb
```

A full run takes about 1 minute on a normal laptop. The notebook regenerates everything in `data/`, `results/` and `figures/`. Every seed is derived from the Student ID, so each run gives exactly the same numbers. The run was tested with Python 3.13, NumPy 2.x, pandas 3.x and Matplotlib 3.x.

## Individual configuration (from the starter code, seed 241777)

| K (arms) | D (features) | T | SHIFT | DRIFT | EPSILON | C |
|---|---|---|---|---|---|---|
| 14 | 5 | 20,000 | 10,788 | 0.015 | 0.05 | 2.0 |

λ = 1 and v = 1 (Thompson Sampling scale) are fixed by the assignment. There are 5 runs per setting. The environment seed is `[241777, run]`, and each agent has its own random stream `[241777, run, 1000 + agent_id]`.

## Main results (cumulative expected regret after 20,000 visits, mean ± std over 5 runs; lower is better)

| Environment | Classical ε-Greedy | Linear ε-Greedy | LinUCB | Linear TS |
|---|---|---|---|---|
| Stationary | 961 ± 461 | **562 ± 58** | 619 ± 44 | 1132 ± 56 |
| Sudden shift | 3615 ± 1294 | 2762 ± 603 | **1505 ± 199** | 3178 ± 479 |
| Gradual drift | 2035 ± 824 | 1237 ± 351 | **933 ± 201** | 1648 ± 381 |

**Conclusions (details in the report):**
- Using the context helps. All linear agents beat the context-free baseline, and the baseline's results vary the most between runs.
- In the stationary environment Linear ε-Greedy has the lowest regret. LinUCB is close and learns faster at the end.
- In both changing environments LinUCB (c = 2) is clearly best. Its uncertainty bonus makes it try rarely shown items again after the preferences change.
- No agent forgets old observations, so adaptation after the shift is slow. Even at the end, the old favourite item (arm 4) is estimated at 0.81 while its true click probability is 0.11.
- Sensitivity: smaller ε is better and v = 0.5 is better than v = 1 or 2. For c, the values 1 and 2 are about equal, while c = 0.5 is unstable.
