# Practice exam — TensorFlow / Keras + your TP

**Rules:** no notes, no ChatGPT, no peeking at `03_answers.md`.  
Time box: 45–60 minutes. Write short answers.

---

## Part A — Theory (2–5 sentences each)

**A1.** What is the difference between TensorFlow and Keras?

**A2.** What is a tensor? Give the shape of one Fashion-MNIST grayscale image ready for `Conv2D`, and of a batch of 128 such images.

**A3.** What does a `Dense` layer do? Why can it not take a `(7, 7, 64)` map directly?

**A4.** What does `Conv2D` do in one sentence? Explain `filters`, `kernel_size`, `strides`, and `padding="same"`.

**A5.** What is the difference between `Flatten` and `Reshape`?

**A6.** When do you use ReLU, linear (`None`), sigmoid, and softmax?

**A7.** What does `model.compile(...)` set? Which of `fit` / `predict` needs it?

**A8.** What is an epoch? What is a batch?

**A9.** What is a denoising autoencoder? Why use a bottleneck (small latent code)?

**A10.** Autoencoder vs GAN: training signal, typical image quality, stability.

---

## Part B — Your architecture (write the path + why)

**B1.** Write the spatial shapes through your encoder from `(28, 28, 1)` to the code. Name each layer type.

**B2.** Why is the latent layer `Dense(32, activation=None, name="codigo")` without ReLU?

**B3.** Why does the decoder need `Dense(7*7*64)` + `Reshape((7,7,64))` before transposed convolutions? (This is oral question 2.)

**B4.** Why `7×7×64` specifically, not `14×14×32` or `28×28×1`?

**B5.** How does your decoder go from `7×7` back to `28×28`? What is the “shortcut” the professor mentioned?

**B6.** Why sigmoid + `binary_crossentropy` for the output?

**B7.** Why must `autoencoder = Model(x, decoder(encoder(x)))` reuse the **same** encoder/decoder objects?

**B8.** Parameter budget: your total was about 241k. What is the TP limit? What happens if you add a symmetric extra ConvT stage (conceptually)?

---

## Part C — Numbers and transfer

**C1.** What is EMC? What does a lower value mean?

**C2.** What is the “baseline” EMC in your TP (no model)?

**C3.** If AE EMC is much lower than baseline, what did you prove?

**C4.** How can the same AE detect Bags never seen in training?

**C5.** Your AE only slightly beats PCA on EMC. Why can the AE still be the better choice for this module?

**C6.** Roughly recall: your AE EMC, PCA EMC, AUC for Bags (order of magnitude is enough).

---

## Part D — Code reading (no computer needed)

```python
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy")
```

**D1.** Is this an autoencoder? What task is it for?

**D2.** What does the final `Dense(10, softmax)` mean?

**D3.** How is downsampling done here vs in your TP encoder?

**D4.** Would `binary_crossentropy` + sigmoid output be appropriate for this classifier? Why or why not?

---

## Part E — Rapid oral drills (say out loud, 30–45 s each)

**E1.** Explain Dense + Reshape.

**E2.** Explain code without activation + sigmoid out.

**E3.** Explain encoder/decoder reuse.

**E4.** Explain AE vs GAN.

**E5.** Name your decoder shortcut and one alternative you could try.

---

When finished, open `03_answers.md` and score:  
2 = solid, 1 = partial, 0 = missing/wrong. Aim for ≥ 80% before tomorrow.
