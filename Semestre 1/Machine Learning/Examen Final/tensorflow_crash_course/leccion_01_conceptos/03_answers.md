# Answers — practice exam

Score each item 0 / 1 / 2. Total possible ≈ 70. Target ≥ 56 (80%).

---

## Part A — Theory

**A1.** TensorFlow is the engine (tensors, grads, CPU/GPU). Keras is the high-level API to define layers/models and call `fit`. In TF2 you usually write Keras on top of TensorFlow.

**A2.** A tensor is a multidimensional array. One image for Conv2D: `(28, 28, 1)`. Batch of 128: `(128, 28, 28, 1)`.

**A3.** Dense connects every input feature to every output unit. It expects a vector `(batch, features)`. A map `(7,7,64)` must be Flattened (or already reshaped) first.

**A4.** Conv2D slides learnable filters over the image to extract local features.  
`filters` = number of detectors / output channels.  
`kernel_size` = window size (e.g. 3×3).  
`strides` = step; 2 shrinks spatial size.  
`padding="same"` pads so size math stays controlled (with stride 2: 28→14→7).

**A5.** Flatten always unwraps to 1D features (fixed by input volume). Reshape rearranges to a shape you choose (must match element count).

**A6.** ReLU: hidden layers. Linear/None: free outputs / latent code. Sigmoid: `[0,1]` outputs. Softmax: exclusive multi-class probabilities.

**A7.** Compile sets optimizer + loss (+ metrics). Needed for `fit`. Not required for `predict`.

**A8.** Epoch = one full pass over the training set. Batch = number of samples per weight update.

**A9.** Denoising AE maps noisy input → clean target, usually through a small code. Bottleneck forces compression so the net learns structure, not identity copy of noise.

**A10.** AE: explicit reconstruction loss, stabler, often blurrier. GAN: generator vs discriminator, no clean per-sample target, sharper but unstable / mode collapse risk.

---

## Part B — Your architecture

**B1.**  
`(28,28,1)` → Conv2D 32 stride2 → `(14,14,32)` → Conv2D 64 stride2 → `(7,7,64)` → Flatten → `(3136,)` → Dense 32 linear → `(32,)`.

**B2.** ReLU zeros negatives. With only 32 dims, that throws away capacity. Linear keeps +/− values. Contract also asks no activation on `codigo`.

**B3.** Code is 1D; Conv2DTranspose needs H×W×C. Dense creates `7*7*64` activations; Reshape forms the map. Bridge vector → map (mirror of Flatten+Dense).

**B4.** Encoder’s last spatial map before Flatten was `7×7×64`. Starting the decoder there mirrors that cut point. Jumping to 28×28 with Dense alone wastes the conv decoder structure.

**B5.** Two stride-2 expansions: `7→14→28`. Your shortcut: last `Conv2DTranspose(1, sigmoid)` both upsamples to 28 and emits the image. Alternative: ConvT stages then `Conv2D(1, sigmoid)` only for output (symmetric).

**B6.** Pixels in `[0,1]`; sigmoid bounds outputs; BCE is the TP loss for that setup.

**B7.** Shared weights. If you stack new layers, `fit` trains those copies; later `encoder` in E/F is not the trained one. Check: `params(enc)+params(dec)==params(ae)`.

**B8.** Limit &lt; 400 000. Your ~241k. Extra symmetric stage (e.g. Alt A) raises params (~278k), often slightly better EMC, more compute. Still valid if under 400k.

---

## Part C — Numbers and transfer

**C1.** Mean squared error over pixels. Lower = reconstruction closer to target.

**C2.** EMC between noisy test images and clean test images (no network). Yours ≈ 0.068.

**C3.** The model removes a large part of the noise (your AE ≈ 0.016).

**C4.** Bags excluded from train → reconstructed worse → high per-image error used as anomaly score → AUC.

**C5.** EMC gap vs PCA can be small; AE also gives a nonlinear latent code and an anomaly detector without a second labeled model.

**C6.** Order of magnitude from your delivery: AE EMC ~0.016, PCA ~0.017, AUC ~0.90, Bag error ~1.9× normals. (Exact digits optional if order is right.)

---

## Part D — Code reading

**D1.** No. It is a **classifier** (10-way), not an AE.

**D2.** 10 class logits/probs; softmax = distribution over classes; argmax = predicted class.

**D3.** Example uses MaxPooling2D. Your TP uses Conv2D with `strides=2` to downsample.

**D4.** Not appropriate as written. Multi-class exclusive labels need softmax + categorical (or sparse categorical) crossentropy. BCE+sigmoid is for independent binary outputs or your AE pixels in `[0,1]`.

---

## Part E — Oral drills (model answers)

**E1.** “After the encoder I have a vector of 32. Transposed convolutions need a map. Dense expands to 7×7×64 units; Reshape builds that map — mirror of Flatten.”

**E2.** “Code is linear so I don’t kill negatives in 32 dims. Output is sigmoid because pixels are in `[0,1]` and I train with BCE. Hidden convs use ReLU.”

**E3.** “AE is `decoder(encoder(x))` with the same objects. Otherwise training updates other weights and the encoder I reuse later is wrong.”

**E4.** “AE reconstructs a given input with an explicit loss — stable, softer images. GAN generates from noise with an adversarial game — sharper, less stable. This TP is reconstruction and EMC anomalies, so AE.”

**E5.** “My last ConvT upsamples and outputs together (shortcut). I could use ConvT 64 then ConvT 32 then Conv2D sigmoid for symmetry; I checked it costs more params for a small EMC gain.”

---

## After grading

Missed items → re-read the matching step in `01_lesson_basics.md`.  
Then redo only those exam questions.  
Tonight finish with E1–E5 spoken twice without notes.
