# Oral script — Radio anomaly TP (DSRH)

**Course:** Machine Learning · Universidad de Palermo  
**Professor:** Ing. Marcelo Bozunovsky  
**Student:** Jesús Medina  
**Target length:** ~10–11 minutes + Q&A (includes 1 min code + paper math block)  

Spanish twin: `docs/PRESENTATION_SCRIPT.md`.

Learn the **numbers card** first, then the **spoken script**, then the **Q&A**. Do not invent numbers.

Frozen metrics: `data/processed/model_results_no_id.json`, `cv_results_no_id.json`.  
Code: `src/train_models.py`, `src/eda.py`.

---

## Numbers card (memorize)

| Fact | Value |
|---|---|
| Labeled train \(N\) | 1698 |
| Unlabeled test | 425 |
| Anomaly rate \(\pi\) | ≈ 20.4% (1351 normal, 347 anomaly) |
| Channels | 9 (`CADC0872`, …) |
| Dummy accuracy | ≈ 0.80 |
| Dummy F1 / recall | 0 / 0 |
| **RF holdout** threshold \(t^\star\) | **0.49** |
| **RF F1 / P / R** | **0.9277 / 0.9747 / 0.8851** |
| RF confusion matrix | TN 336, FP 2, FN 10, TP 77 |
| RF CV mean F1 | 0.893 |
| Logistic holdout F1 | 0.8786 |
| Isolation Forest F1 | ≈ 0.47 |
| Dropped feature | `id` |
| Useful features | peaks (`n_peaks`, `diff2_peaks`, `smooth10_n_peaks`) |

---

## F1 — what it is, where it comes from, why we use it (“genius” block)

Say this **in full** when you reach metrics. If asked later, repeat only the missing piece.

### What it is

**Precision** \(P\) = “of the alarms I raised, how many were true anomalies?”

\[
P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}
\]

**Recall** \(R\) = “of all real anomalies, how many did I catch?”

\[
R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}
\]

**F1** = **harmonic** mean of \(P\) and \(R\) (classic information-retrieval \(F\)-measure with \(\beta=1\); we did not invent it; scikit-learn implements the same definition):

\[
\mathrm{F1} = \frac{2\,P\,R}{P+R}
\]

The harmonic mean **punishes** either side going to zero. The arithmetic mean \((P+R)/2\) with \(P=1\), \(R=0\) would give 0.5 and **hide** “I detected nothing.”

### Where the formulas come from (for the professor)

Neither this TP nor sklearn invented them from scratch.

1. **Precision and recall** come from **information retrieval** (IR): finding relevant documents.  
   - Precision = of what I returned, how much was relevant?  
   - Recall = of all relevant items that existed, how much did I retrieve?  
   In binary classification that maps through the confusion matrix: relevant ↔ positive class (here `anomaly=1`).

2. **F1 / F-measure** is the **harmonic mean** of P and R with equal weight (\(\beta=1\)). Classic van Rijsbergen / IR \(F\)-measure; in ML it is called F1.  
   General form: \(F_\beta=(1+\beta^2)PR/(\beta^2 P+R)\). With \(\beta=1\) you get \(2PR/(P+R)\).

3. **Why we use them here:** the job is “flag the rare class well,” not “be right on the majority.” Accuracy is dominated by massive TNs; P/R/F1 look at the alert queue and the real anomalies. Sklearn only **implements** the standard definitions (`precision_score`, `recall_score`, `f1_score`).

**Short line:** *“P, R, and F1 are standard IR/ML metrics; we apply them to the holdout confusion matrix.”*

### Where *our* numbers come from

Not from the telescope. From the **confusion matrix** on the **holdout** (25% of `train.csv`, stratified):

- TP = 77, FP = 2, FN = 10  
- \(P = 77/(77+2) = 0.9747\)  
- \(R = 77/(77+10) = 0.8851\)  
- \(\mathrm{F1} = 2PR/(P+R) = 0.9277\)

### Why F1 and not accuracy

With \(\pi \approx 0.20\), the constant predictor \(\hat y \equiv 0\) (always normal) gets

\[
\mathrm{Acc} \approx 1-\pi \approx 0.80
\]

and **recall = 0**, **F1 = 0**. Accuracy looks fine and the detector is useless. That is why we **rank models and choose threshold \(t^\star\)** by maximizing F1 on validation.

---

## Spoken script (learn by heart)

### 1. Opening — domain (~45 s)

Hello. This work is **supervised anomaly detection** on radio-signal segments, with **class imbalance**.

**This is not FM music radio.** The public dataset is **DSRH 2026** on Kaggle, built with **DARA — Development in Africa with Radio Astronomy**. In radio astronomy a telescope records voltages over time; sometimes there is **interference (RFI)** or a rare event. At an observatory that shows up in **spectrograms** / waterfalls (time × frequency).

**Important:** we do **not** have spectrograms or the raw waveform. Each row of `train.csv` is a **window** (a short cut of one channel) already compressed to **statistics**: mean, variance, kurtosis, peak counts, etc. One window = one row.

**Visual references (for a slide or browser demo — NOT the dataset):**
- VLA / NRAO RFI plots: https://www.vla.nrao.edu/astro/RFI/rfi_plots/
- Green Bank / NRAO RFI archive: https://www.gb.nrao.edu/IPG/rfiarchivepage.orig.html  
Say: *“That is how interference looks at an observatory; we only classify the tabular summary.”*

### 2. Problem we solve (~70–80 s)

First, **what a good segment and an anomalous segment mean** in this TP:

- **Good / normal segment** (`anomaly = 0`): the window behaves like a calm sky + instrument — soft noise, no rare bursts. On an observatory spectrogram it would look even, without hard streaks. In our CSV that becomes few extreme peaks and label 0.
- **Anomalous segment** (`anomaly = 1`): someone labeled that window as **rare**. In practice that is often **radio-frequency interference (RFI)** — TV, cell, satellite, spark, radar — or an atypical channel event. On a spectrogram: **horizontal** streaks (persistent transmitter) or **vertical** ones (short burst). In our CSV: more peaks / odd shape in the stats, label 1.

We are **not** “finding galaxies.” We are **prioritizing review**: flagging doubtful windows for a human.

Almost everything is normal (~**80%**; \(\pi \approx 0.204\)). An operator cannot inspect all **1698** windows one by one.

**Accuracy** = fraction of correct predictions:

\[
\mathrm{Acc} = \frac{\mathrm{TP}+\mathrm{TN}}{\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN}}
\]

The **“always normal” rule** (dummy \(\hat y \equiv 0\)): never raise an alarm. Because ~80% of rows are normal, Acc ≈ **0.80**, but **recall = 0** and **F1 = 0**: you catch **zero** anomalies. Accuracy **lies**; the detector is useless.

What I want to deliver is a **short review queue**: few false alarms (high precision) without missing too many rare cases (decent recall). That is why we rank by **F1**, not accuracy.

### 3. Research question (~30–35 s)

With that in mind, the question is:

*Can we reliably detect an anomalous segment — versus a normal one — from statistical variables of the segment alone (no spectrogram, no raw waveform), beat the “always normal” / simple linear baseline, and not miss too many rare cases?*

In one line: **does the tabular summary suffice to prioritize anomalies better than the dumb rule?**

### 4. Data and pipeline (~40 s)

**1698** labeled rows, **425** unlabeled test rows, **9** channels (`CADC…`).  
We drop **`id`** (leakage). One-hot `channel`, standardize numerics. Stratified 75/25 split, 5-fold CV. Models: dummy, logistic \(p=\sigma(w^\top x)\), Random Forest, HistGradientBoosting, Isolation Forest fit on normals only.

### 4b. Show code (~60–75 s)  ★ open this file on screen

**File to show:** `src/train_models.py`  
(This is the experiment. The paper summarizes; **this file is the reproducible piece**.)

Optional, 10 s: `src/eda.py` — “EDA figures come from here.”  
Do **not** show `export_paper_pdf.py` or the notebooks.

**What to say while scrolling (in this order):**

1. **`build_preprocessor`** — “Here: imputation, `StandardScaler` on numerics, one-hot on `channel`. All inside the pipeline so we do not leak info into the holdout.”
2. **`supervised_registry` + `fit_isolation_forest`** — “Dummy, balanced logistic, Random Forest, HistGradientBoosting; Isolation Forest is fit **only on normal rows**.”
3. **`score_from_scores` / `anomaly_scores`** — “Sweep threshold \(t\in\{0.05,\ldots,0.95\}\) and keep the one that **maximizes F1**. For Isolation Forest I invert `decision_function`.”
4. **`main`** — “I read `data/raw/train.csv` and `test.csv`, drop `id`, 75/25 split, write metrics to `data/processed/*_no_id.json`, refit the best model on all train, export `data/predictions/submission_*.csv`.”

**Code closing line:**  
*“To reproduce the paper: `python src/eda.py` and `python src/train_models.py`.”*

### 5. Metrics — F1 with equations (~90 s)  ★ key block

Here I use the standard metric for imbalanced classification.

We define:

\[
P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad
R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\qquad
\mathrm{F1} = \frac{2PR}{P+R}.
\]

\(P\) = alarm reliability. \(R\) = coverage of real anomalies. F1 = harmonic mean: if one collapses, F1 collapses.

Always-normal dummy: Acc≈0.80 and **F1=0**. So I do **not** rank by accuracy. Threshold \(t=0.5\) is arbitrary: I choose

\[
t^\star = \arg\max_t \mathrm{F1}(t)
\]

on validation. For the forest, \(t^\star=0.49\).

### 6. Paper math (~90–110 s)  ★ CS229 algebra + decision

Say this like the paper (“Linear algebra of the feature space” + “Metrics…”). If time is tight, jump to the closing line at the end of the block.

**6a. A segment is a vector**

After dropping `id` and one-hot encoding `channel`, each row is

\[
x\in\mathbb{R}^{d},\qquad x=(x_1,\ldots,x_d)^\top.
\]

Coordinates are statistics (mean, peaks, kurtosis, …) plus channel dummies.  
Train is the **design matrix** \(X\in\mathbb{R}^{N\times d}\) (\(N=1698\)) with labels \(y\in\{0,1\}^N\).  
A linear score is the matrix–vector product \(Xw\) (or the scalar \(w^\top x\) per row): an **inner product** between weights and the segment. That is Kolter / CS229 language, not code magic.

**6b. Pearson = cosine of centered columns**

Inner product and \(\ell_2\) norm:

\[
\langle u,v\rangle = u^\top v,\qquad \|u\|_2=\sqrt{u^\top u}.
\]

If \(\tilde u,\tilde v\) are centered columns (mean removed),

\[
\mathrm{corr}(u,v)=\frac{\tilde u^\top\tilde v}{\|\tilde u\|_2\,\|\tilde v\|_2}.
\]

“Top correlations with `anomaly`” = ranking features by **alignment** of vectors in \(\mathbb{R}^{N}\). **Corr ≠ causation.**

**6c. Standardization**

\[
z_j=\frac{x_j-\mu_j}{\sigma_j}
\]

with \((\mu_j,\sigma_j)\) from train only (inside the pipeline). Without that, a large-scale feature would dominate \(w^\top x\) in logistic regression even if it carries little label information. Trees barely need it; we still share one preprocessor.

**6d. Logistic = sigmoid of an inner product**

\[
p_w(x)=\sigma(w^\top x),\qquad \sigma(t)=\frac{1}{1+e^{-t}}.
\]

We fit \(w\) with **class-weighted** binary cross-entropy (imbalance) + ridge \(\|w\|_2^2\).  
This is **not** linear regression: the target is binary; the output is a **probability**.

**6e. What a Random Forest is (Breiman)**

A **decision tree** partitions \(\mathbb{R}^{d}\) with axis-aligned cuts (“if `n_peaks` > …”) into boxes that predict 0/1 (or a probability). A single tree **memorizes** noise easily.

**Random Forest** (Breiman, 2001) = **many** trees + average/vote:

1. Each tree trains on a **bootstrap** sample (sampling with replacement from train).  
2. At each split it only sees a **random feature subset** (bagging + feature subsample).  
3. The final prediction is the **vote** (or the average of the trees’ \(p\)). In sklearn: `predict_proba` → our score \(s(x)\).

In this TP: `RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", …)`.  
Weights help with imbalance; threshold \(t^\star\) is chosen afterward by F1.

**Why here:** peaks **interact**; a forest approximates nonlinear regions that a single hyperplane \(w^\top x=t\) cannot cut well. That is why RF beats logistic (F1 0.9277 vs 0.8786).

**6f. Why a linear score is not enough — hyperplane, \(\mathbb{R}^{d}\), IF**  
(Paper § “Why a linear score is not enough here”. Say this if they ask about geometry.)

**What \(\mathbb{R}^{d}\) is:** feature space. Each segment is a point \(x\) with \(d\) coordinates (means, peaks, channel dummies, …).  
- \(d=2\) → a plane (sheet of paper)  
- \(d=3\) → ordinary 3D space  
- here \(d\) is large → same idea, more axes  

**What a hyperplane is:** a flat cut of dimension \(d-1\).  
- in \(\mathbb{R}^{2}\) it is a **line**  
- in \(\mathbb{R}^{3}\) it is a **plane**  
- in \(\mathbb{R}^{d}\) it is a flat wall of dimension \(d-1\)

**The equation** \(\{x : w^\top x = t\}\) means:

\[
w_1 x_1 + w_2 x_2 + \cdots + w_d x_d = t
\]

\(w\) = weights, \(x\) = segment features, \(t\) = cut threshold.  
Logistic uses exactly that score \(w^\top x\) (then sigmoid): deciding is “which **side** of the hyperplane are you on?” → only **two** regions.

**Why it “cuts \(\mathbb{R}^{d}\) only once”:** one linear equation = **one** flat wall. In 2D, a line splits the paper into left/right; it **cannot** draw a rectangle or “high peaks AND high diffs but not this channel.”  
Useful regions here are **boxes and unions of boxes** (interactions of raw, smoothed, and difference peaks). That needs **many** axis-aligned cuts → trees / Random Forest. Boosting = additive sum of shallow trees.

**Isolation Forest:** also partitions \(\mathbb{R}^{d}\) with random cuts, but it does **not use \(y\)** at fit time: it only measures how easily a point isolates from the normal cloud.

**Paper chain:** logistic = transparent inner-product baseline; IF = label-free geometry; **supervised RF ranks** because, with labels, the problem is **nonlinear in \(x\)** and label-aware.

**Ready line:** *“\(x\) lives in \(\mathbb{R}^{d}\). The hyperplane \(w^\top x=t\) is one flat cut — only two sides. Peaks interact; we need boxes; that is why the forest beats the linear score.”*

**6g. Threshold as part of the classifier**

Score \(s(x)\in[0,1]\); prediction \(\hat y=\mathbf{1}\{s(x)\ge t\}\).  
\(t=0.5\) is arbitrary under imbalance. We choose

\[
t^\star=\arg\max_{t\in\{0.05,\ldots,0.95\}}\mathrm{F1}(t)
\]

on validation (for RF: \(t^\star=0.49\)).

**Math-block closing line:**  
*“The whole detector is algebra + threshold: vector \(x\), linear score or Random Forest, and \(t^\star\) by F1. The code only implements that.”*

### 7. Results (~50 s)

Holdout, Random Forest, \(t=0.49\): **F1 0.9277**, precision **0.9747**, recall **0.8851**.  
Matrix: **TN 336, FP 2, FN 10, TP 77** → short queue, few misses.  
CV mean F1 **0.893**.  
Logistic F1 **0.8786** (solid linear baseline).  
Isolation Forest F1 **≈0.47**: labels **do** help; unsupervised loses. That is a result, not a failure.

### 8. Conclusion (~40 s)

**What we understood:** the dataset is a tabular summary of channel windows (radio-astronomy / RFI style), not spectrograms or audio. Accuracy lies; F1 does not. `id` is not physics.

**Conclusion:** with these features we **can** prioritize anomalies usefully. Random Forest with class weights and an F1-chosen threshold is the best measured compromise. The course contribution is the **decision chain**: metric, leakage hygiene, linear baseline, nonlinear model, unsupervised contrast, and threshold as part of the classifier.

Limits: pre-aggregated features, modest \(N\), no large hyperparameter search, public test unlabeled.

I am happy to take questions.

---

## Slides

Spanish Marp deck: `docs/slides/PRESENTACION_ES.md`  
Open with Marp / `npx @marp-team/marp-cli docs/slides/PRESENTACION_ES.md --pdf`

### Outline

1. Domain: radio astronomy / RFI; NRAO links (example spectrograms)  
2. Normal vs anomalous segment + accuracy / “always normal” rule  
3. Research question (tabular vs dumb baseline)  
4. **Equations \(P\), \(R\), F1** + dummy Acc≈0.80  
5. **Algebra + RF:** \(x\in\mathbb{R}^d\), \(w^\top x\), Pearson, logistic, **what Random Forest is**, \(t^\star\)  
6. Decisions: drop `id`, weights, \(t^\star\)  
7. **Live code:** `src/train_models.py`  
8. Results table + confusion matrix  
9. Isolation Forest as contrast  
10. Conclusion + limits  
11. Questions  

## Quick code map (if they ask “where is X?”)

| Looking for | Where it is |
|---|---|
| Full training | `src/train_models.py` → `main` |
| Preprocessing | `build_preprocessor` |
| Supervised model list | `supervised_registry` |
| Isolation Forest (normals only) | `fit_isolation_forest` |
| F1 threshold search | `score_from_scores` |
| EDA figures | `src/eda.py` |
| Frozen metrics | `data/processed/model_results_no_id.json` |
| Test predictions | `data/predictions/submission_*.csv` |

---

## Defense Q&A

| If they ask… | You say… |
|---|---|
| Music radio? | No. Radio-astronomy proxy / DSRH–DARA. Channel windows. |
| Spectrograms? | At an observatory RFI shows in spectrograms; **our** data is the time series already summarized into columns. |
| What is a window? | A short cut of one channel = one row. `duration` is between 35 and 1335; they did **not** publish the unit in seconds. |
| What is F1? | Harmonic mean of precision and recall: \(2PR/(P+R)\). Standard definition, not invented here. |
| What are P and R? | \(P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})\); \(R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})\). |
| Where does the equation come from? | IR / ML literature (F-measure); sklearn computes it; we plug in holdout TP, FP, FN. |
| Why not deep learning? | ~20 scalars, not waveforms; small \(N\). |
| Linear regression? | Binary target → **logistic** \(p=\sigma(w^\top x)\), not linear regression. |
| What is \(w^\top x\)? | Inner product: linear score of segment \(x\) with weights \(w\). |
| Pearson in the paper? | Cosine of centered columns: \(\tilde u^\top\tilde v/(\|\tilde u\|_2\|\tilde v\|_2)\). |
| Why standardize? | Without \(z_j=(x_j-\mu_j)/\sigma_j\), raw scale dominates logistic. |
| What is Random Forest? | Tree ensemble (Breiman): bootstrap + feature subsample; vote / average of \(p\). |
| Why RF not only logistic? | Peak interactions; one hyperplane is not enough; RF F1 0.9277 > log 0.8786. |
| What is \(\mathbb{R}^{d}\)? | Feature space: each segment is a point with \(d\) coordinates. |
| What is a hyperplane? | Flat cut \(\{x:w^\top x=t\}\); in 2D a line; only two sides. |
| Why isn’t a hyperplane enough? | One linear equation cuts once; peaks interact → boxes; RF partitions. |
| Where do P, R, F1 come from? | Standard IR / F-measure; sklearn implements; we apply them to the matrix. |
| Clustering? | Ignores labels. Unsupervised contrast is Isolation Forest (F1≈0.47). |
| Why drop `id`? | Leakage: identifier, not a measurement. |
| Memorization? | No `id`; CV≈holdout; CV without `channel` stays high. |
| Corr = cause? | No. Association in the sample (vector alignment). |
| Where is the code? | `src/train_models.py`. EDA in `src/eda.py`. |
| How do I run it? | `python src/eda.py` and `python src/train_models.py`. |

Longer: `docs/DEFENSE_QA.md`.  
Papers: `docs/latex/paper_en.pdf` (main), `docs/latex/paper_es.pdf`.

---

## How to rehearse

1. Numbers card out loud until it is automatic.  
2. **F1 + equations** block twice.  
3. **§6 paper math** block (6a→6g, including what RF is) once with a timer.  
4. Full script with timer (~10 min).  
5. Oral self-check: **Comprehension questions** section (no peeking at answers).  
6. Have someone fire Q&A at random.  
7. If you freeze: say **dummy trap** → **F1 equation** → **matrix FP=2, FN=10, TP=77** → **\(w^\top x\) + hyperplane**.

---

## Comprehension questions (oral drill — no answer key)

Answer out loud. If you stall, go back to the script or the numbers card. **No** answers here on purpose.

### Domain

1. Is this FM music radio? What are DSRH and DARA in this work?
2. What is one row of `train.csv`? What does `anomaly = 1` mean?
3. Do you have spectrograms or a raw waveform? What do you actually have per row?

### Problem and metric

4. Why is ~80% accuracy a trap here?
5. Define precision, recall, and F1 in one sentence each (and the formulas).
6. Why harmonic mean, not arithmetic?
7. From the RF matrix (TP=77, FP=2, FN=10), compute P, R, and F1 without looking at the card.
8. Why choose \(t^\star\) by maximizing F1 instead of using 0.5?

### Data and method

9. Train size, test size, anomaly rate, number of channels?
10. Why did we drop `id`?
11. What does preprocessing inside the pipeline do (`build_preprocessor`)?
12. Which models are supervised? How is Isolation Forest different (fit on normals only)?
13. What does `score_from_scores` do with the threshold sweep?

### Results (numbers you must own)

14. RF holdout: \(t^\star\), F1, P, R, confusion matrix.
15. Dummy F1? Logistic F1? Isolation Forest F1? What does the IF gap show?
16. Name 2–3 useful features (peaks family).

### Paper math

17. What is \(x\in\mathbb{R}^{d}\) and what is \(w^\top x\)?
18. Why is Pearson a cosine? Does it imply causation?
19. Why standardize before logistic regression?
20. Why is a single hyperplane not enough, and why does the forest work?

### Code map (if they ask “where?”)

21. Where is training, threshold search, IF fit, frozen metrics, and how do you reproduce?
