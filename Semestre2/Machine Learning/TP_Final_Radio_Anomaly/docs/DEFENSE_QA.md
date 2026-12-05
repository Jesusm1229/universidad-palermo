# Oral defense — questions this TP is built to answer

Professor: Ing. Marcelo Bozunovsky  
Project: radio-segment anomaly detection (DSRH 2026)

These questions come from (a) what you asked while building the TP in chat,
(b) the course consigna evaluation axes, and (c) typical oral probes on metrics,
training, and model choice. Short answers first; numbers are from the frozen
holdout / CV run in `data/processed/*_no_id.json`.

---

## 1. What problem does this solve (purpose / value)?

**Answer:** Operators cannot review every radio segment. Most traffic is normal
(~80%). The detector ranks rare segments so humans review a short queue first,
without missing too many true anomalies.

**One line:** prioritization under imbalance, not “maximize accuracy.”

---

## 2. Was there real training, or only plotting?

**Answer:** Yes. `src/train_models.py` fits Dummy, class-weighted logistic
regression, Random Forest, HistGradientBoosting, and Isolation Forest (normals
only), with stratified 75/25 holdout, F1 threshold search, and 5-fold stratified
CV. Artifacts: `data/processed/model_results_no_id.json`,
`cv_results_no_id.json`, figures under `figures/`.

Reproduce:

```bash
.venv/bin/python src/eda.py
.venv/bin/python src/train_models.py
```

---

## 3. Why not a more complex model (deep net / spectrogram CNN)?

**Answer:** Inputs are ~20 engineered scalars per segment, not raw waveforms.
With N=1698, a deep net would mostly memorize without a stronger scientific
claim. The syllabus concepts we justify are imbalance metrics, linear scores
$w^\top x$, tree ensembles, and unsupervised novelty (Isolation Forest).

---

## 4. Did you use logistic regression?

**Answer:** Yes — `LogisticRegression(class_weight=balanced)`. It is the
transparent linear baseline: $p=\sigma(w^\top x)$. Holdout F1=0.8786; CV mean
F1=0.8321. It loses to the forest because peak features interact (nonlinear
geometry), but it stays in the paper as the inner-product baseline.

---

## 5. What is ROC / ROC-AUC here?

**Answer:** ROC plots TPR (recall) vs FPR while moving the score threshold.
ROC-AUC integrates that curve (0.5 = chance). Our RF holdout ROC-AUC≈0.9886.
Under imbalance, ROC can look strong while precision is weak, so we also report
PR-AUC and rank models by F1 at a chosen threshold.

---

## 6. How do I read the confusion matrix?

**Answer (RF, thr=0.49):** TN=336, FP=2, FN=10, TP=77.

- **FP=2:** only two false tickets on holdout (high precision 0.9747).
- **FN=10:** ten missed anomalies (recall 0.8851).
- **Trade-off:** we accepted a few misses to keep the review queue short.

“Delta” vs dummy: dummy has TP=0, FN=all anomalies, Acc≈0.80, F1=0 — accuracy
looks fine while the detector is useless.

---

## 7. Why F1 instead of accuracy?

**Answer:** Constant “always normal” already gets Acc≈1−π≈0.796 with recall 0.
F1 = harmonic mean of precision and recall on the anomaly class. That is the
ranking metric; accuracy is reported only as a trap diagnostic.

---

## 8. Why drop `id`?

**Answer:** An identifier is not a physical measurement. Early importance ranked
`id` non-trivially → leakage / memorizing row identity. All reported models
exclude `id`.

---

## 9. Why search the threshold instead of 0.5?

**Answer:** Scores $s(x)$ become hard labels via $\hat y=\mathbf{1}\{s(x)\ge t\}$.
Default $t=0.5$ is arbitrary under imbalance. We set
$t^\star=\arg\max_t \mathrm{F1}(t)$ on validation ($t\in\{0.05,\ldots,0.95\}$).

---

## 10. Why Isolation Forest if the forest wins?

**Answer:** Labels exist, so supervised learning should win — and it does
(IF holdout F1≈0.47 vs RF≈0.93). IF is the unsupervised contrast: fit only on
normals, score novelty in feature space. It shows (i) we understand anomaly
detection beyond “call a classifier,” and (ii) with these aggregated features and
available labels, supervised trees are the right operational choice.

---

## 11. What classroom concept did you apply?

**Answer (pick one and defend):** class imbalance + metric choice; or linear
model as $w^\top x$ / logistic; or bagging / feature randomness in RF; or
novelty detection with Isolation Forest. The paper’s process section locks the
decision chain for each.

---

## 12. Main limitations (say them before they ask)

1. Features are pre-aggregated (no raw waveform).
2. No large hyperparameter search.
3. Public test labels unavailable; scores use holdout/CV on train.
4. Moderate N; means/std over folds, not bootstrap CIs.
5. IF is weak here — expected when labels are informative.

---

## 13. What do class weights do (math)?

**Answer:** In the empirical risk we multiply each row’s loss by
$\alpha_c \propto N/(C n_c)$. Rare anomalies ($c{=}1$) get a larger $\alpha$, so
gradient steps care more about mistakes on the minority class without synthesizing
rows (no SMOTE in the reported pipeline). In the forest,
`balanced_subsample` reweights within each bootstrap sample.

---

## 14. Why stratified holdout / CV?

**Answer:** With $\pi\approx 0.2$, a random split can put almost no anomalies in a
fold by chance. Stratification keeps the anomaly rate roughly constant across
train/valid folds so F1 is comparable and not an accident of the split.

---

## 15. PR-AUC vs ROC-AUC — which one do you trust more here?

**Answer:** Both are reported. ROC-AUC can look excellent because the large
true-negative mass keeps FPR small. PR-AUC conditions on predicted positives and
tracks the operator queue better under imbalance. We still **rank** models by
F1 at $t^\star$, not by AUC alone.

---

## 16. How do you know the Random Forest is not just memorizing?

**Answer:** (i) `id` was removed after it showed leakage importance;
(ii) stratified 5-fold CV mean F1≈0.893 stays close to holdout 0.9277;
(iii) we also ran CV without `channel` and F1 stayed high, so it is not only
memorizing channel base rates; (iv) `min_samples_leaf=2` and bagging reduce
pure leaf memorization. Still: $N$ is moderate — no bootstrap CIs claimed.

---

## 17. Is one-hot `channel` leakage?

**Answer:** No. Channel is legitimate metadata of the segment (which radio
channel produced it), not a row identifier. Rates differ by channel, so the
model may use that. We stress-tested CV without `channel`; performance stayed
strong, so the claim is not “only memorize channel priors.”

Contrast with `id`: `id` names the row itself → invalid for the scientific claim.

---

## 18. How does Isolation Forest work in one minute?

**Answer:** It grows random trees that isolate points with axis-aligned cuts.
Points that need few cuts (short path length) are treated as anomalous.
We fit **only on normals**, invert sklearn’s `decision_function` so high score =
more anomalous, then apply the same F1 threshold search. On DSRH that yields
F1≈0.47 — weaker than the supervised forest because labels carry real signal.

---

## 19. Correlation / importance ≠ causation

**Answer:** Pearson corr and RF importances rank association with `anomaly` in
this sample (corr = cosine of centered columns; importance = impurity decrease).
They do **not** prove that changing a feature would cause an anomaly. For the
TP that is enough to prioritize review; causal claims would need interventions
or domain experiments we do not have.

---

## 20. How would you size the human review queue in production?

**Answer:** The threshold $t$ sets the queue. Lower $t$ → more alerts → higher
recall, longer queue. We chose $t^\star$ by max F1 on validation (RF: 0.49 →
FP=2, FN=10 on holdout). In ops you could instead fix a budget (e.g. “review at
most $k$ segments/day”) and pick the top-$k$ scores, or fix a minimum recall and
accept the resulting precision.

---

## Numbers card (memorize)

| Model | Holdout F1 | Holdout thr | CV F1 mean |
|---|---:|---:|---:|
| RF balanced | 0.9277 | 0.49 | 0.8930 |
| HistGB | 0.9167 | 0.47 | 0.8839 |
| LogReg balanced | 0.8786 | 0.53 | 0.8321 |
| Isolation Forest | 0.4732 | 0.45 | 0.5079 |
| Dummy | 0.0000 | — | — |
