# Oral self-test — answer key

Use with the practice questions (Rounds 1–3 + quick fire).  
Check yourself after answering without notes.

---

## Round 1 — Your two assigned questions

### 1. Why Dense + Reshape before Conv2DTranspose?

After the encoder you have a **vector of 32** (the code / cuello).  
`Conv2DTranspose` needs a **spatial map** `(height, width, channels)`, not a vector.

So:
1. `Dense(7×7×64)` expands 32 → 3136 activations  
2. `Reshape((7,7,64))` turns that into a map  

`7×7×64` matches the encoder’s last map **before** Flatten.  
It mirrors: encoder `mapa → Flatten → Dense(32)` / decoder `Dense → Reshape → mapa`.  
Without this bridge there is no grid for `7→14→28`.

**Short line:** Dense + Reshape = required bridge vector → map.

---

### 2. Autoencoder vs GAN — why AE in this TP?

| | Autoencoder (yours) | GAN |
|--|---------------------|-----|
| Input | A given image (noisy) | Random noise |
| Goal | Reconstruct / clean it | Invent a new image |
| Training | Explicit loss vs clean target (BCE) | Generator vs discriminator game |
| Typical result | More stable, often softer | Sharper, less stable (mode collapse risk) |

Your TP needs denoising, a latent code, and Bag detection via **reconstruction error** → that fits an **AE**, not an adversarial GAN.

**Short line:** AE reconstructs with a known target; GAN competes without a per-sample pixel target.

---

## Round 2 — Your architecture

### 3. Shape path `(28,28,1)` → code

```text
(28, 28, 1)
  → Conv2D(32, stride=2) → (14, 14, 32)
  → Conv2D(64, stride=2) → (7, 7, 64)
  → Flatten             → (3136,)
  → Dense(32, activation=None, name="codigo") → (32,)
```

---

### 4. What is the cuello? Why no ReLU on `codigo`?

**Cuello** = bottleneck = the latent **vector of 32** from layer `codigo`.

`activation=None` (linear) so values can be **positive or negative**.  
`relu` would set negatives to 0 and waste capacity in only 32 dimensions.  
Also required by the TP contract.

---

### 5. Why sigmoid + binary_crossentropy?

Pixels are normalized to **[0, 1]**.  
Sigmoid keeps outputs in that range.  
BCE is the TP loss for that setup (consistent with sigmoid outputs).

---

### 6. Decoder shortcut + alternative

**Shortcut (professor feedback):** the last `Conv2DTranspose(1, sigmoid)` does **two jobs**: upsample to 28×28 **and** produce the output. That breaks perfect encoder↔decoder symmetry but saves parameters (~241k) and still meets ≥2 expansions.

**More symmetric alternative:**
```text
Conv2DTranspose(64) → Conv2DTranspose(32) → Conv2D(1, sigmoid)
```
(final layer only projects to 1 channel, no upsample there)

---

## Round 3 — Training & transfer

### 7. Why noisy → clean (not clean → clean)?

You are training a **denoising** autoencoder.  
Noisy input + clean target forces the net to separate structure from noise, not just copy pixels.

---

### 8. Why reuse the same encoder/decoder objects?

```python
autoencoder = Model(x, decoder(encoder(x)))
```

Training updates **those** weights.  
If you build new similar layers, `fit` trains other weights; later latente/anomalías use an **untrained** encoder.  
Check: `params(enc) + params(dec) == params(ae)`.

---

### 9. EMC baseline vs AE

- **Baseline EMC:** error of noisy vs clean **with no model** (~0.068).  
- **AE EMC:** error of reconstruction vs clean (~0.016).  

The AE should be **smaller** (it cleaned a lot of the noise).

---

### 10. How detect Bags never seen?

Bags (`CLASE_ANOMALA=8`) were **excluded** from training.  
The AE reconstructs them **worse** → higher per-image reconstruction error → use that score as anomaly detector (your AUC ≈ **0.90**; Bag error ~**1.9×** normals).

---

## Quick fire

### 11. Why filters 32 then 64?

As spatial size shrinks, more channels keep representation capacity (more pattern types).

### 12. Why `7×7×64` after Dense+Reshape?

It mirrors the encoder’s last feature map before Flatten.

### 13. Why not Reshape alone?

32 does not form a useful `7×7×64` map. Dense must **expand** 32 → 3136 first.

### 14. Rough numbers

| Metric | ≈ value |
|--------|---------|
| AE EMC | 0.016 |
| Baseline EMC | 0.068 |
| PCA EMC | 0.017 |
| AUC Bags | 0.90 |
| Params | 241k |

---

## Scoring

- **12–14:** strong for the oral  
- **9–11:** review weak items in `defensa_oral_respuestas_profesor.md`  
- **&lt; 9:** re-read Q2/Q20 section and the opening script in `defensa_oral_TP_Final.md`

Focus first if short on time: **1, 2, 4, 6, 8**.
