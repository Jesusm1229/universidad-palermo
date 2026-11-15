# Lesson 1 — TensorFlow / Keras from zero

Goal: understand enough Keras to defend your denoising autoencoder tomorrow.

You do **not** need all of TensorFlow. You need **Keras** (the friendly API inside TensorFlow).

---

## Step 0 — What is what?

| Name | Role |
|------|------|
| **TensorFlow** | Library that runs math on tensors (CPU/GPU). |
| **Keras** | High-level API to build neural nets: `Input`, `Conv2D`, `Dense`, `Model`, `fit`. |
| **Tensor** | Multidimensional array. An image batch is a 4D tensor `(N, H, W, C)`. |
| **Layer** | One transform: Conv2D, Dense, Flatten, … |
| **Model** | Graph of layers: inputs → … → outputs. |
| **Weights / params** | Numbers the model learns. |
| **Loss** | How wrong the prediction is. Training minimizes it. |
| **Optimizer** | How weights are updated (Adam). |
| **Epoch** | One full pass over the training set. |
| **Batch** | Subset of samples used in one update (e.g. 128). |

Import pattern you already use:

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
```

---

## Step 1 — Tensors and image shapes

A grayscale Fashion-MNIST image:

```text
(28, 28)        # height, width
(28, 28, 1)     # + channel (Keras Conv2D likes this)
(128, 28, 28, 1) # batch of 128 images
```

Pixels are often scaled to `[0, 1]`:

```python
x = x.astype("float32") / 255.0
x = x[..., None]   # add channel axis
```

`None` in a shape from Keras means “batch size not fixed yet”.

---

## Step 2 — Build a model (Functional API)

Your TP uses the **Functional API** (not only `Sequential`):

```python
entrada = keras.Input(shape=(28, 28, 1), name="imagen")
x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(entrada)
z = layers.Dense(32, activation=None, name="codigo")(layers.Flatten()(x))
encoder = keras.Model(entrada, z, name="encoder")
```

Ideas:

1. `Input` declares the shape of one sample (without batch).
2. Each layer is **called** on a tensor: `layer(previous_tensor)`.
3. `Model(inputs, outputs)` packages the graph.

`Sequential` is a straight stack. Functional API allows encoder/decoder as separate models glued later — what your TP needs.

---

## Step 3 — Dense (fully connected)

```python
layers.Dense(units, activation=...)
```

- Every input value connects to every output unit.
- Needs a **vector** input, shape `(batch, features)`.
- If you have a map `(batch, 7, 7, 64)`, use `Flatten` first (or start from a vector).

| Activation | Use |
|------------|-----|
| `relu` | Hidden layers (nonlinearity). |
| `None` / linear | Bottleneck code; free +/− values. |
| `sigmoid` | Output in ~`[0, 1]` (pixels or binary probs). |
| `softmax` | Mutually exclusive classes (classifier, not your AE). |

---

## Step 4 — Conv2D (the sliding window)

```python
layers.Conv2D(filters, kernel_size, strides=..., padding=..., activation=...)
```

Purpose: learn **local** patterns (edges, textures) by sliding small filters.

| Argument | Meaning |
|----------|---------|
| `filters` | How many different detectors (output channels). |
| `kernel_size` | Window size, e.g. `3` → 3×3. |
| `strides` | Jump size. `2` ≈ halves height/width (with `same`). |
| `padding="same"` | Pad borders so size math stays clean. |
| `padding="valid"` | No pad; size shrinks with kernel too. |
| `activation="relu"` | Nonlinearity after the convolution. |

Your encoder:

```text
28×28×1 --Conv2D(32,s=2)--> 14×14×32
14×14×32 --Conv2D(64,s=2)--> 7×7×64
```

More channels as space shrinks: compensate lost resolution with more feature types.

---

## Step 5 — Flatten and Reshape

**Flatten:** map → vector.

```text
(batch, 7, 7, 64) → (batch, 3136)
```

No learning. Only layout change.

**Reshape:** vector → map (you choose the shape).

```text
(batch, 3136) → (batch, 7, 7, 64)
```

Usually after a `Dense` that created the right number of units (`7*7*64`).

---

## Step 6 — Conv2DTranspose (go bigger again)

```python
layers.Conv2DTranspose(filters, kernel_size, strides=2, padding="same", ...)
```

Rough inverse of strided Conv2D for upsampling:

```text
7×7 --stride 2--> 14×14 --stride 2--> 28×28
```

Alternative allowed in the TP: `UpSampling2D` + `Conv2D`.

---

## Step 7 — Autoencoder idea

```text
noisy image → encoder → small code → decoder → clean image
```

Why a small code? Forces compression. The network cannot copy every noisy pixel; it must keep structure.

**Denoising AE:** train with

```python
autoencoder.fit(X_noisy, X_clean, ...)
```

Input ≠ target. Target is the clean image.

---

## Step 8 — Your architecture (memorize this)

```text
INPUT  28×28×1  (noisy)
  Conv2D 32, k=3, stride=2, relu     → 14×14×32
  Conv2D 64, k=3, stride=2, relu     → 7×7×64
  Flatten                              → 3136
  Dense(32), activation=None, name="codigo"  → CODE
  Dense(7*7*64), relu                  → 3136
  Reshape(7,7,64)                      → 7×7×64
  Conv2DTranspose 32, stride=2, relu   → 14×14×32
  Conv2DTranspose 1, stride=2, sigmoid → 28×28×1  (clean)
```

**Your shortcut:** last ConvT both upsamples and outputs. A more symmetric design would upsample with ConvT, then `Conv2D(1, sigmoid)` only for the pixel head.

---

## Step 9 — Why Dense + Reshape (oral question 2)

- Code is a **vector** `(32,)`.
- Conv2DTranspose needs a **map** `(H, W, C)`.
- Dense expands 32 → 3136; Reshape lays out `7×7×64`.
- `7×7×64` matches the encoder map before Flatten.
- Mirror of: Flatten + Dense in the encoder.

---

## Step 10 — compile, fit, predict

```python
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")
autoencoder.fit(X_noisy, X_clean, epochs=8, batch_size=128)
rec = autoencoder.predict(X_test_noisy)
```

| Call | Needs compile? | Learns? |
|------|----------------|---------|
| `fit` | Yes | Yes |
| `predict` | No | No |

Compile the **autoencoder** (the model you train). Encoder/decoder share those weights if you build:

```python
autoencoder = keras.Model(x, decoder(encoder(x)))
```

Same objects → Parts E/F use the trained encoder. New copied layers → silent bug.

---

## Step 11 — Activations in your TP (oral)

| Place | Activation | Why |
|-------|------------|-----|
| Conv layers | ReLU | Nonlinearity for features. |
| `codigo` | None | Keep +/− in the tiny bottleneck. |
| Final image | Sigmoid | Pixels in `[0,1]`; pairs with BCE. |

---

## Step 12 — Metrics you must know

**EMC (MSE):** mean of `(pred - target)²` over pixels. Lower = closer images.

- Baseline: `EMC(noisy, clean)` — error with no model.
- AE: `EMC(reconstruction, clean)` — should be lower.

**Anomaly idea:** Bags never seen in train → higher reconstruction error → detector. AUC ~0.9 in your run = strong ranking of Bag vs normal by error.

**PCA note:** linear baseline at dim 32 can be close in EMC. AE still wins because you also get a latent space + anomaly score.

---

## Step 13 — AE vs GAN (oral question 20)

| | Autoencoder | GAN |
|--|-------------|-----|
| Input | Given image (noisy) | Random noise |
| Target per sample | Yes (clean image) | No (fool discriminator) |
| Training | Minimize explicit loss | Adversarial game |
| Typical look | Softer / blurrier | Sharper, less stable |
| Your TP | Fits denoising + EMC anomalies | Not the assigned tool |

---

## Step 14 — Mini checklist before sleep

Say out loud without notes:

1. What TensorFlow vs Keras is.
2. Shape journey `28→14→7→32→7→14→28`.
3. Why Flatten; why Dense+Reshape to `7×7×64`.
4. Why no activation on `codigo`; why sigmoid out; why ReLU in the middle.
5. Why compile only the autoencoder; why reuse encoder/decoder objects.
6. What EMC baseline vs AE means.
7. How Bag detection works without labels.
8. AE vs GAN in three sentences.
9. What your decoder shortcut is (last layer does two jobs).

Then open `02_exam.md`.
