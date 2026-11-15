#!/usr/bin/env python3
"""Train and compare 3 alternative AE solutions (same TP constants)."""
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEMILLA = 42
DIM_LATENTE = 32
NIVEL_RUIDO = 0.35
CLASE_ANOMALA = 8
EPOCAS = 8
LOTE = 128
N_ENTREN = 12000

keras.utils.set_random_seed(SEMILLA)

(x_ent, y_ent), (x_pru, y_pru) = keras.datasets.fashion_mnist.load_data()
x_ent = (x_ent.astype("float32") / 255.0)[..., None]
x_pru = (x_pru.astype("float32") / 255.0)[..., None]
X_ent = x_ent[y_ent != CLASE_ANOMALA][:N_ENTREN]
X_pru = x_pru[y_pru != CLASE_ANOMALA][:2000]
X_anom = x_pru[y_pru == CLASE_ANOMALA][:500]
rng = np.random.default_rng(SEMILLA)

def ensuciar(A):
    return np.clip(A + rng.normal(0, NIVEL_RUIDO, A.shape).astype("float32"), 0.0, 1.0)

X_ent_ruido = ensuciar(X_ent)
X_pru_ruido = ensuciar(X_pru)
X_anom_ruido = ensuciar(X_anom)

def emc(a, b):
    return float(np.mean((a - b) ** 2))

def auc_anomalias(err_n, err_a):
    scores = np.concatenate([err_n, err_a])
    labels = np.concatenate([np.zeros(len(err_n)), np.ones(len(err_a))])
    orden = np.argsort(scores)
    labels = labels[orden]
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    ranks = np.arange(1, len(labels) + 1)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def build_A(dim_latente=DIM_LATENTE):
    keras.backend.clear_session(); keras.utils.set_random_seed(SEMILLA)
    entrada = keras.Input(shape=(28, 28, 1), name="imagen")
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(entrada)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    z = layers.Dense(dim_latente, activation=None, name="codigo")(x)
    encoder = keras.Model(entrada, z, name="encoder")
    entrada_z = keras.Input(shape=(dim_latente,), name="codigo_entrada")
    y = layers.Dense(7 * 7 * 64, activation="relu")(entrada_z)
    y = layers.Reshape((7, 7, 64))(y)
    y = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(y)
    y = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(y)
    recon = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(y)
    decoder = keras.Model(entrada_z, recon, name="decoder")
    entrada_ae = keras.Input(shape=(28, 28, 1), name="entrada_ae")
    ae = keras.Model(entrada_ae, decoder(encoder(entrada_ae)), name="autoencoder")
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return encoder, decoder, ae

def build_B(dim_latente=DIM_LATENTE):
    keras.backend.clear_session(); keras.utils.set_random_seed(SEMILLA)
    entrada = keras.Input(shape=(28, 28, 1), name="imagen")
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(entrada)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    z = layers.Dense(dim_latente, activation=None, name="codigo")(x)
    encoder = keras.Model(entrada, z, name="encoder")
    entrada_z = keras.Input(shape=(dim_latente,), name="codigo_entrada")
    y = layers.Dense(7 * 7 * 64, activation="relu")(entrada_z)
    y = layers.Reshape((7, 7, 64))(y)
    y = layers.UpSampling2D(2)(y)
    y = layers.Conv2D(32, 3, padding="same", activation="relu")(y)
    y = layers.UpSampling2D(2)(y)
    recon = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(y)
    decoder = keras.Model(entrada_z, recon, name="decoder")
    entrada_ae = keras.Input(shape=(28, 28, 1), name="entrada_ae")
    ae = keras.Model(entrada_ae, decoder(encoder(entrada_ae)), name="autoencoder")
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return encoder, decoder, ae

def build_C(dim_latente=DIM_LATENTE):
    keras.backend.clear_session(); keras.utils.set_random_seed(SEMILLA)
    entrada = keras.Input(shape=(28, 28, 1), name="imagen")
    x = layers.Conv2D(16, 5, strides=2, padding="same", activation="relu")(entrada)
    x = layers.Conv2D(32, 5, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    z = layers.Dense(dim_latente, activation=None, name="codigo")(x)
    encoder = keras.Model(entrada, z, name="encoder")
    entrada_z = keras.Input(shape=(dim_latente,), name="codigo_entrada")
    y = layers.Dense(7 * 7 * 32, activation="relu")(entrada_z)
    y = layers.Reshape((7, 7, 32))(y)
    y = layers.Conv2DTranspose(16, 5, strides=2, padding="same", activation="relu")(y)
    recon = layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="sigmoid")(y)
    decoder = keras.Model(entrada_z, recon, name="decoder")
    entrada_ae = keras.Input(shape=(28, 28, 1), name="entrada_ae")
    ae = keras.Model(entrada_ae, decoder(encoder(entrada_ae)), name="autoencoder")
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return encoder, decoder, ae

def build_medina(dim_latente=DIM_LATENTE):
    keras.backend.clear_session(); keras.utils.set_random_seed(SEMILLA)
    entrada = keras.Input(shape=(28, 28, 1), name="imagen")
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(entrada)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    z = layers.Dense(dim_latente, activation=None, name="codigo")(x)
    encoder = keras.Model(entrada, z, name="encoder")
    entrada_z = keras.Input(shape=(dim_latente,), name="codigo_entrada")
    y = layers.Dense(7 * 7 * 64, activation="relu")(entrada_z)
    y = layers.Reshape((7, 7, 64))(y)
    y = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(y)
    recon = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(y)
    decoder = keras.Model(entrada_z, recon, name="decoder")
    entrada_ae = keras.Input(shape=(28, 28, 1), name="entrada_ae")
    ae = keras.Model(entrada_ae, decoder(encoder(entrada_ae)), name="autoencoder")
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return encoder, decoder, ae

builders = [
    ("Medina_entrega", build_medina),
    ("Alt_A_simetrico", build_A),
    ("Alt_B_upsample", build_B),
    ("Alt_C_16_32_k5", build_C),
]

results = []
baseline = emc(X_pru_ruido, X_pru)
print("EMC baseline:", baseline)

for name, builder in builders:
    print("\n" + "=" * 60, name, flush=True)
    enc, dec, ae = builder()
    t0 = time.time()
    ae.fit(X_ent_ruido, X_ent, validation_data=(X_pru_ruido, X_pru),
           epochs=EPOCAS, batch_size=LOTE, verbose=2)
    dt = time.time() - t0
    rec = ae.predict(X_pru_ruido, verbose=0)
    rec_a = ae.predict(X_anom_ruido, verbose=0)
    err_n = np.mean((rec - X_pru) ** 2, axis=(1, 2, 3))
    err_a = np.mean((rec_a - X_anom) ** 2, axis=(1, 2, 3))
    row = {
        "name": name,
        "params": int(ae.count_params()),
        "emc_baseline": baseline,
        "emc_ae": emc(rec, X_pru),
        "ratio": float(np.median(err_a) / np.median(err_n)),
        "auc": auc_anomalias(err_n, err_a),
        "seconds": dt,
    }
    results.append(row)
    print(row, flush=True)
    del enc, dec, ae
    keras.backend.clear_session()

out = Path(__file__).resolve().parent / "alternativas_resultados.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nSAVED", out)
print(f"{'name':20} {'params':>8} {'EMC':>8} {'AUC':>7} {'ratio':>6} {'sec':>7}")
for r in results:
    print(f"{r['name']:20} {r['params']:8d} {r['emc_ae']:8.5f} {r['auc']:7.4f} {r['ratio']:6.2f} {r['seconds']:7.1f}")
