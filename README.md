# Would you notice when a fraud model breaks?

203,769 Bitcoin transactions in 49 time steps of about two weeks, some of them labelled illicit or licit by Elliptic, with a break at step 43 that the papers using the data report defeating trained models. Four questions:
- how well does a fraud model hold up on the steps after the ones it was trained on;
- when the market changes and the model stops working, which of the usual monitors (a drifting score, a changing flag rate, drifting inputs, falling F1) raise an alarm, and how soon;
- how many false alarms do the same monitors raise on the steps before anything breaks;
- does retraining on the newest labels repair the model.

The questions follow DataCamp's "Monitoring a Financial Fraud Detection Model" (watch a deployed fraud model for drift and decay), answered on real, publicly released transactions that contain a genuine break, not a simulated one. The DataCamp list names no data set, and the best-known public fraud file (the ULB credit-card transactions) covers only two days, too short to show drift. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/fraud-model-monitoring/

## Data

The Elliptic data set of Bitcoin transactions (Weber et al., 2019), fetched from the PyTorch Geometric mirror, https://data.pyg.org/datasets/elliptic/. One row per transaction: a time step (1 to 49), 165 anonymised features (93 about the transaction itself, 72 summarising its neighbours), and a label of illicit, licit or unknown, from Elliptic. Licence, as stated on the data set's Kaggle page: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International. Nothing from the data is committed or republished here: only counts, scores and summaries made from it, and this is a non-commercial portfolio piece. The two files are about 690 MB and are fetched by `download.py` (checksums in `results/pull.json`). The transaction graph (edge list) is not used and not downloaded.

Cite: M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson and C. E. Leiserson, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD Workshop on Anomaly Detection in Finance, 2019 (arXiv:1908.02591).

```
./venv/bin/pip install pandas numpy scipy scikit-learn matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/*
./venv/bin/python analyze.py     # results/*   (about 7 minutes)
./venv/bin/python check.py
./venv/bin/python charts.py
```

## Steps

1. **Download** the two files, with their checksums.
2. **Audit.** Counts, blanks, duplicate ids, and the share of transactions with a label per step.
3. **Train once, then freeze.** A random forest (100 trees, a flag at a score of 0.5) and an L2 logistic regression (penalty 1/C with C = 0.1, scored by its log-odds, flag above 0), both fitted on the labelled transactions of steps 1 to 29 (26,381 transactions, 2,871 illicit) and never refitted. Steps 30 to 34 are the validation steps: the monitors learn what normal looks like there. Steps 35 to 49 are deployment.
4. **Watch.** For each step: the population stability index (PSI) of the model's score against the validation steps (ten bins from the validation deciles, 0.25 and above is the usual alarm), the share of transactions flagged, the number of the 165 inputs whose own PSI is above 0.25, and precision, recall, F1, average precision and AUC on the step's labelled transactions. Four alarm rules, fixed in advance: score PSI above 0.25; flag rate outside the range seen in validation; F1 below half the validation mean (this one needs labels); more drifting inputs than any validation step.
5. **Retrain.** Four policies for the forest from step 35 on: never; refit every step on all labels so far; the same with labels that arrive two steps late; refit every step on the last ten steps only.
6. **Check.** `check.py` parses the 203,769 x 167 file by hand in plain Python (the csv and math modules and loops: no pandas or scipy), proves the stored logistic coefficients are the optimum of the penalised likelihood (the gradient, w/C + X'(p - y) for the weights and sum(p - y) for the intercept, is zero on the training rows, and the objective is strictly convex), then recomputes every score, count, precision, recall, Wilson interval, F1, average precision, AUC, flag rate, score PSI, per-input PSI, alarm and retraining result from the files and compares it with `results/`. The random forests are the one library step: it hands the matrix it parsed to scikit-learn (same settings and seed) to refit all 46 of them, and does everything after the fit by hand. In all it compares 1,457 numbers.
7. **Charts.**

## Results

- **The data.** 203,769 transactions in 49 steps (1,089 to 7,880 per step). Only 22.9% have a label: 4,545 illicit and 42,019 licit; 77.1% are unknown. The labelled share of a step runs from 11.2% to 42.9%. In the deployment steps there are 16,670 labelled transactions, 1,083 of them illicit.
- **Before the break.** The random forest holds up: mean F1 0.938 on the validation steps and 0.879 on steps 35 to 42 (lowest 0.730, at step 37), mean average precision 0.902, mean AUC 0.963. The logistic regression is a weak baseline: mean F1 0.394 on steps 35 to 42, because it flags 48% to 67% of all transactions.
- **The break.** At step 43 the forest's F1 falls to 0.000: of the step's 1,370 labelled transactions, 24 of them illicit, it flags 4 and catches 0 of the illicit ones. Over steps 43 to 49 its mean F1 is 0.036 and its mean AUC 0.712 (against 0.963 before), so the ranking degrades too, not only the cut-off. The logistic regression's mean F1 goes from 0.394 to 0.134; it had less to lose.
- **The score monitor did not notice the forest breaking.** The forest's score PSI stays at or below 0.207 in every deployment step, never reaches 0.25, and is 0.148 at step 43. Its flag rate after the break (5.1% to 9.5%) lies inside the range seen in validation (3.8% to 19.6%). The model's output looked normal while it was missing the fraud.
- **Which alarms rang.**
  - Forest: score index above 0.25: 0 false alarms before the break; 0 of the 7 steps from the break on
  - Forest: flag rate out of range: 0 false alarms before the break; 0 of the 7 steps from the break on
  - Forest: F1 under half (needs labels): 0 false alarms before the break; 7 of the 7 steps from the break on, the first at step 43
  - Logistic: score index above 0.25: 1 false alarm before the break (step 40); 6 of the 7 steps from the break on, the first at step 44
  - Logistic: flag rate out of range: 1 false alarm before the break (step 41); 2 of the 7 steps from the break on, the first at step 44
  - Logistic: F1 under half (needs labels): 1 false alarm before the break (step 36); 5 of the 7 steps from the break on, the first at step 43
  - Input drift: more features than ever: 2 false alarms before the break (steps 37, 39); 1 of the 7 steps from the break on, the first at step 45
- **Input drift is not model decay.** The number of inputs with a PSI above 0.25 was 48 at step 37 and 44 at step 39, both before the break, and 24 at step 43, with a validation maximum of 34. Many inputs move from one fortnight to the next without the model breaking, and the break does not stand out in the count. Whether the inputs changed or the link between the inputs and the label did cannot be told from the inputs' own distributions.
- **Retraining.** Mean F1 over steps 43 to 49 is 0.036 if the forest is never refitted, 0.157 refitting on all labels so far, 0.087 if the labels arrive two steps late and 0.113 using only the last ten steps (mean average precision 0.133, 0.425, 0.295 and 0.364). Retraining helps, most when it uses every label so far and least when the labels are late, but none of the policies restores the F1 of before the break: the F1 is still zero at steps 43, 45, 47, 48 under every policy, and the gains come from steps 44, 46, 49.
- **Why the labels are the bottleneck.** After the break the steps hold 24, 24, 5, 2, 22, 36 and 56 labelled illicit transactions, so one step's F1 rests on very few cases (the 95% Wilson interval of each recall is in `results/performance.csv`).

## Not done, and caveats

- One data set and one break. That step 43 is the dark-market shutdown is how the data set's literature describes it; this project takes step 43 as the known break and does not test the cause.
- The thresholds were fixed in advance, not tuned. 0.25 is the usual rule of thumb for the PSI; "outside the validation range" and "half the validation mean F1" are my choices, from five validation steps. Other thresholds would give other alarms, and the false alarms before the break depend on what those five steps happened to look like.
- The F1 rule needs labels. Here a step's labels are used as soon as the step ends; in a real fraud operation they arrive late, if at all. Only the retraining policy tests a delay (two steps), not the alarm.
- The F1 is on the labelled 23% only; the unknown transactions are not scored, and nothing is known about how the model does on them. The score, flag-rate and input monitors use every transaction.
- The random forest and the logistic regression are untuned (100 trees and a 0.5 flag; C = 0.1) and use only the 165 features, not the transaction graph. The logistic regression flags about half of everything, so it is a baseline rather than a rival.
- Retraining refits the same model on the same features. Drift-aware methods, a changed feature set or the graph were not tried.
- The licence is CC BY-NC-ND 4.0: nothing from the data is committed, and results here are aggregates.
