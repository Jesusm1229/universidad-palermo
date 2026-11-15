# Defensa oral — TP Final (Autoencoders)

**Alumno:** Medina, Jesús  
**Notebook:** `TP_Final_Medina_Jesus.ipynb`  
**Turno:** miércoles 14 oct · **20:34 ART** (= **19:34 Venezuela**)  
**Preguntas asignadas:** **2** y **20**

**Objetivo:** mostrar *por qué* elegiste cada cosa. El profesor ya vio el notebook: quiere dominio, no un resumen del código.

---

## Feedback del profesor (punto de partida)

Lo que **ya valoró**:
- Buena entrega técnica (EMC y AUC).
- Encoder estándar 28→14→7, filtros 32/64: bien resuelto.
- Conclusión: código sin activación, `sigmoid` en salida, y qué se rompe si no reutilizás `encoder`/`decoder`.
- Diferencia con PCA + argumento de latente usable y detector de anomalías: correcto.

Lo que **te marcó para defender**:
> En el decoder tomaste un atajo: una sola etapa oculta de expansión y la capa final hace dos cosas a la vez (subir a 28×28 **y** producir la salida). Ahorra parámetros pero **rompe la simetría**.

Eso no es un “error”: es una decisión. Tenés que nombrarla vos antes de que te la pregunten.

---

## Tus números (anclaje)

| Concepto | Valor |
|----------|--------|
| Parámetros enc / dec / total | 119 200 / 122 241 / **241 441** |
| EMC “no hacer nada” | 0.06817 |
| EMC autoencoder | **0.01596** (−76.6%) |
| EMC PCA (mejor lineal) | 0.01690 |
| AE vs PCA | AE gana ~**5.5%** |
| Error mediano normales / Bolso | 0.01723 / 0.03278 (**1.90×**) |
| AUC anomalías | **0.9009** |
| Ablación dim 4 / 32 / 128 | 0.02636 / 0.01741 / 0.01569 |
| Autoevaluación | **7 / 7** |

---

# Apertura — tu selección (decilo vos primero)

Armé un **denoising autoencoder**: entra la prenda **con ruido** (σ=0.35) y sale **limpia**, sin usar etiquetas de clase. El **encoder** es el camino estándar: `28→14→7` con Conv **32** y **64**, Flatten, y un **cuello de 32 sin activación**.

En el **decoder** tomé un **atajo a propósito**. Después del puente Dense+Reshape a `7×7×64`, subo a `14×14` con una traspuesta, y la **última** `Conv2DTranspose` hace **dos cosas a la vez**: sube a `28×28` y produce el canal de salida con **sigmoid**. Eso **rompe la simetría** con el encoder, ahorra parámetros (~241k) y igual cumple el contrato de al menos dos expansiones. EMC **0.016** vs **0.068** sin hacer nada; le gano poco a PCA (~5%), pero el mismo modelo me deja latente usable y detector de bolsos con AUC **0.90**.

Si preguntan “¿qué cambiarías?”: pondría una etapa intermedia más (tipo `14×14×64`) y una `Conv2D` final solo para sigmoid, para recuperar espejo; lo mediría con EMC y AUC.

---

# Flujo completo (una imagen)

```text
ruidosa 28×28×1
  → Conv2D 32, stride 2, relu     → 14×14×32
  → Conv2D 64, stride 2, relu     →  7×7×64
  → Flatten                       → 3136
  → Dense(32), sin act., "codigo" → 32          ← CUELLO
  → Dense(7×7×64), relu           → 3136
  → Reshape                       →  7×7×64     ← MAPA otra vez
  → Conv2DTranspose 32, s2, relu  → 14×14×32
  → Conv2DTranspose 1, s2, sigmoid→ 28×28×1     ← atajo: upsample + salida
```

---

# Solución línea por línea (`construir_autoencoder`)

## Encoder

```python
entrada = keras.Input(shape=(28, 28, 1), name="imagen")
```
**Qué:** puerta de entrada.  
**Por qué:** Fashion-MNIST es 28×28 en escala de grises → 1 canal.

```python
x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(entrada)
```
**Qué:** primera convolución.  
**Forma:** `28×28×1` → `14×14×32`.  
**Por qué cada argumento:**
- `32` = cantidad de filtros (canales de salida).
- `3` = kernel 3×3.
- `strides=2` = baja la resolución a la mitad.
- `padding="same"` = el tamaño espacial sale limpio con stride 2.
- `relu` = no linealidad en capa oculta.

```python
x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
```
**Qué:** segunda convolución.  
**Forma:** `14×14×32` → `7×7×64`.  
**Por qué 64:** al bajar resolución, suben canales (más tipos de patrón, menos píxeles). Camino estándar del TP: `28→14→7`.

```python
x = layers.Flatten()(x)
```
**Qué:** aplana el mapa.  
**Forma:** `7×7×64` → vector de **3136** (`7×7×64=3136`).  
**Por qué:** la Dense siguiente espera un vector, no una grilla 2D.

```python
z = layers.Dense(dim_latente, activation=None, name="codigo")(x)
```
**Qué:** el **cuello** / bottleneck.  
**Forma:** 3136 → **32**.  
**Por qué sin activación:** ReLU cortaría los negativos; acá quiero 32 reales libres (+/−).  
**Por qué `name="codigo"`:** lo pide el contrato del enunciado.

```python
encoder = keras.Model(entrada, z, name="encoder")
```
**Qué:** modelo imagen → código.

## Decoder

```python
entrada_codigo = keras.Input(shape=(dim_latente,), name="codigo_entrada")
```
**Qué:** entrada = el vector de 32.

```python
y = layers.Dense(7 * 7 * 64, activation="relu")(entrada_codigo)
```
**Qué:** expandir el cuello.  
**Forma:** 32 → **3136**.  
**Por qué `7*7*64`:** mismo volumen que tenía el encoder **antes del Flatten**. Espejo del camino espacial.

```python
y = layers.Reshape((7, 7, 64))(y)
```
**Qué:** vuelve a armar un **mapa**.  
**Forma:** 3136 → `7×7×64`.  
**Por qué:** las `Conv2DTranspose` necesitan ejes espaciales (alto, ancho, canales), no un vector plano.  
→ **Esto responde la pregunta 2.**

```python
y = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(y)
```
**Qué:** primera expansión (upsample).  
**Forma:** `7×7×64` → `14×14×32`.  
**Por qué:** `stride=2` duplica alto y ancho. Cumple “al menos 2 capas de expansión” (esta es la 1ª).

```python
reconstruida = layers.Conv2DTranspose(
    1, 3, strides=2, padding="same", activation="sigmoid")(y)
```
**Qué:** segunda expansión **y** salida (el **atajo**).  
**Forma:** `14×14×32` → `28×28×1`.  
**Por qué `1` canal:** imagen en gris.  
**Por qué `sigmoid`:** píxeles en **[0, 1]**, igual que la imagen normalizada y compatible con BCE.  
**Por qué es atajo:** esta capa hace upsample **y** proyección a 1 canal juntos → rompe simetría con el encoder.

```python
decoder = keras.Model(entrada_codigo, reconstruida, name="decoder")
```
**Qué:** modelo código → imagen.

## Autoencoder

```python
entrada_ae = keras.Input(shape=(28, 28, 1))
autoencoder = keras.Model(
    entrada_ae, decoder(encoder(entrada_ae)), name="autoencoder")
```
**Qué:** composición `decoder(encoder(x))`.  
**Por qué reutilizar los mismos objetos:** si apilás capas nuevas, el `encoder` suelto no se entrena y Partes E/F leen un modelo vacío. Chequeo: params encoder + decoder = params autoencoder (~241k).

```python
autoencoder.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy")
```
**Qué:** Adam lr 1e-3 + BCE.  
**Por qué BCE:** compara reconstrucción vs limpia en [0,1]; encaja con sigmoid.

```python
return encoder, decoder, autoencoder
```

---

# BLOQUE CLAVE — El decoder y la simetría

```
Encoder (simétrico “hacia adentro”):
  28×28×1  → Conv2D 32 stride2 → 14×14×32
           → Conv2D 64 stride2 → 7×7×64
           → Flatten → Dense(32, sin act.) = codigo

Decoder (ATAJO — asimétrico):
  32 → Dense(7×7×64)+Reshape → 7×7×64
     → Conv2DTranspose 32 stride2 relu → 14×14×32     ← única etapa oculta
     → Conv2DTranspose 1  stride2 sigmoid → 28×28×1   ← upsample + salida juntas
```

**Qué dice el profesor:**
1. Solo **una** etapa oculta de expansión (14×14×32).
2. La **última** capa hace dos roles: recuperar resolución **y** emitir el píxel final.
3. Eso **rompe la simetría** respecto del encoder.

## Versión simétrica (espejo)

```
7×7×64
  → Conv2DTranspose 64 stride2 relu → 14×14×64
  → Conv2DTranspose 32 stride2 relu → 28×28×32
  → Conv2D(1, 3, sigmoid)             → 28×28×1  # solo salida
```

## Por qué igual elegí el atajo

1. **Contrato:** ≥2 capas de expansión → tengo dos `Conv2DTranspose`.
2. **Presupuesto:** 241k &lt; 400k; decoder liviano (~122k).
3. **Tarea:** con el atajo ya EMC 0.016 y AUC 0.90.
4. **Trade-off:** sacrifico espejo a cambio de simplicidad. Si preguntan qué cambiaría → etapa intermedia + Conv2D final solo sigmoid; medir EMC/AUC.

**Frase corta:**  
> “Sí, el decoder no es espejo: la última traspuesta hace upsample y salida juntos. Fue un atajo de parámetros. Cumple el contrato, da buenos números; si hubiera que simetrizar, separaría upsample de la proyección a 1 canal.”

---

# ★ Pregunta 2 — Dense + Reshape antes de las Conv2DTranspose

**Enunciado:** ¿Por qué Dense + Reshape antes de las convoluciones traspuestas?

### Qué decir (~45 s)

El encoder deja un **cuello**: un **vector de 32**. Ahí ya no hay imagen.

El decoder usa **convoluciones traspuestas**. Esas capas no operan sobre un vector: necesitan un **mapa** `(alto, ancho, canales)`, en mi caso `7×7×64`.

Por eso:
1. `Dense(7×7×64)` expande 32 → 3136,
2. `Reshape((7,7,64))` arma otra vez la grilla.

Elegí `7×7×64` porque es donde cortó el encoder **antes del Flatten** (`28→14→7` con 64 filtros). Espejo:
- encoder: mapa → Flatten → Dense(32)
- decoder: Dense → Reshape → mapa

Sin ese puente no hay grilla para subir `7→14→28`. El atajo del decoder es **después**; Dense+Reshape sigue siendo obligatorio.

| Si profundizan | Respuesta corta |
|----------------|-----------------|
| ¿Qué es el cuello? | Vector de 32 de la capa `codigo`. No es una imagen: 32 floats (+/−). |
| ¿Por qué no solo Reshape? | 32 no llena un `7×7×64`; hace falta expandir. |
| ¿Por qué no Dense directo a 28×28? | Se puede, pero casi no usás el decoder convolucional del enunciado. |

**Frase 20 s:**  
> “Después del código de 32 necesito Dense+Reshape a 7×7×64 porque las traspuestas piden un mapa; es el espejo del Flatten del encoder.”

---

# ★ Pregunta 20 — Autoencoder vs GAN

**Enunciado:** Un AE y una GAN son modelos generativos. ¿Qué genera cada uno y en qué se diferencia el entrenamiento?

### Qué decir (~45–60 s)

Los dos pueden producir imágenes, pero no hacen lo mismo.

**Mi AE** genera una **reconstrucción condicionada a una entrada**: prenda ruidosa → limpia. Entreno con pérdida **explícita** (BCE) contra un objetivo conocido. Estable; a veces un poco suave.

Una **GAN** genera una imagen **nueva desde ruido** (un vector al azar, no una foto concreta). El generador inventa; el discriminador dice real/falso. No hay target píxel a píxel: es un juego **adversarial**. Más nítida posible, más inestable (mode collapse).

En este TP el AE encaja: reconstrucción, latente usable, anomalías por **error de reconstrucción** (bolsos, AUC ~0.90).

**“Crear una imagen desde el ruido” (GAN):** no le pasás una remera; le pasás números random y el generador **inventa** una imagen. En mi TP el ruido (σ=0.35) es **suciedad sobre una imagen que ya existe** — otra idea.

**Frase 20 s:**  
> “Un AE reconstruye una entrada con pérdida contra un objetivo; una GAN inventa desde ruido contra un discriminador. Mi TP pide reconstrucción y anomalías por error → AE.”

| | **Autoencoder (el mío)** | **GAN** |
|--|--------------------------|---------|
| Qué genera | Reconstrucción de una entrada | Imagen nueva desde ruido |
| Entrena | Minimizar distancia vs limpia | Generador vs discriminador |
| Típico | Estable, más suave | Más nítida, más frágil |

---

# Glosario — definiciones para revisar

| Concepto | Definición corta | En tu modelo |
|----------|------------------|--------------|
| **Denoising AE** | AE que recibe entrada sucia y aprende a sacar la limpia | Ruido σ=0.35 → limpia |
| **Sin etiquetas de clase** | Target = imagen limpia, no “pantalón/vestido” | No supervisado respecto de categorías |
| **Encoder** | Comprime hasta el código | `28→14→7→32` |
| **Decoder** | Reconstruye desde el código | `32→7×7×64→14→28` |
| **Cuello / bottleneck / `codigo`** | Punto más angosto: resume la prenda | **32** reales, sin activación |
| **Forma del cuello** | `(32,)` por imagen; no se “ve” como prenda | Lista de floats +/− |
| **Mapa (feature map)** | Tensor `(alto, ancho, canales)` | `7×7×64`, `14×14×32` |
| **Vector** | Lista 1D sin grilla espacial | 3136 post-Flatten; 32 en cuello |
| **Flatten** | Mapa → vector | `7×7×64` → 3136 |
| **Dense** | Fully-connected: combina entradas en N salidas | Dense(32); Dense(3136) |
| **Reshape** | Reorganiza los mismos números en otra forma | 3136 → `(7,7,64)` |
| **Conv2D** | Filtros locales; puede bajar resolución | Encoder, stride 2 |
| **Filtros 32 / 64** | Canales / mapas de características (no “32 píxeles”) | 1ª Conv 32, 2ª 64 |
| **Kernel 3** | Ventana 3×3 | Tus Conv / ConvT |
| **Stride 2** | Salto de 2 → resolución ×½ (Conv) o ×2 (ConvT) | `28→14→7` y `7→14→28` |
| **padding="same"** | Relleno para tamaño espacial predecible | Capas conv |
| **Conv2DTranspose** | Upsample aprendido | Decoder |
| **ReLU** | `max(0,x)`: **corta negativos a 0** | Ocultas; **no** en el cuello |
| **Sin activación / linear** | Valor crudo de la Dense | Capa `codigo` |
| **Sigmoid** | Compacta a (0,1) | Última capa + BCE |
| **binary_crossentropy** | Pérdida predicción vs target en [0,1] | `compile` del AE |
| **Atajo del decoder** | Última ConvT = upsample **y** salida 1 canal | Rompe simetría |
| **EMC** | Error medio de reconstrucción | AE ~0.016 |
| **PCA** | Mejor mapa **lineal** código→imagen | ~0.017 |
| **AUC anomalías** | Separación Bolso vs normales por error | ~0.90 |
| **CLASE_ANOMALA = 8** | Bolso fuera del train | Detector por error alto |
| **GAN** | Generador vs discriminador | Contraste Q20 |
| **Ruido GAN vs denoising** | GAN: semilla random → inventar; TP: suciedad sobre foto real | No confundir |
| **Reutilizar encoder/decoder** | Mismos objetos Model en el AE | Params iguales; E/F válidos |

**ReLU:** `max(0,x)` → si x &lt; 0 sale 0. Útil en ocultas; en el cuello no, porque quiero códigos con signo.

**Sigmoid final:** imagen en [0,1]. Lineal puede salir del rango; ReLU no limita por arriba. BCE asume [0,1].

**Dense + Reshape:** Dense **expande** (32→3136); Reshape **organiza** en mapa. Sin Dense, 32 no llena `7×7×64`. Sin Reshape, las traspuestas no tienen grilla.

---

# Si te muestran una imagen (Fashion-MNIST)

| # | Nombre | Tip visual |
|---|--------|------------|
| 0 | Remera/top | torso corto |
| 1 | Pantalón | dos piernas |
| 2 | Pulóver | manga larga, cerrado |
| 3 | Vestido | una pieza, se abre abajo |
| 4 | Abrigo | más largo / abierto |
| 5 | Sandalia | abierto, tiras |
| 6 | Camisa | torso + mangas / cuello |
| 7 | Zapatilla | zapato cerrado |
| 8 | **Bolso** | asa / bolsa — **anomalía** |
| 9 | Botín | caña sobre el tobillo |

Si es bolso: “Clase 8, no estuvo en train; error ~1.9×; por eso la detecto (AUC 0.90).”

---

# Por qué hicimos lo que hicimos (decisiones vs alternativas)

## A. ¿Por qué convolucional y no Dense puro?

| Opción | Pros | Contras |
|--------|------|---------|
| MLP que aplana 784 | Simple | Ignora localidad espacial |
| **CNN (la mía)** | Filtros locales; camino 28→14→7 | Un poco más de diseño |

El enunciado pide Conv2D / Conv2DTranspose.

## B. ¿Por qué exactamente dos Conv2D en el encoder?

- 1 sola: no cumple contrato (≥2).
- **2 con stride 2 (28→14→7):** cumple + camino del material.
- 3+: más params; overkill posible en 8 épocas.

## C. ¿Por qué 32 y 64 filtros?

- 16/32: puede faltar capacidad.
- **32/64:** estándar Fashion/MNIST.
- 64/128: hincha el Dense(7×7×C) y el tope de 400k.

## D. ¿Por qué `codigo` sin activación?

| Opción | Efecto |
|--------|--------|
| **Sin act.** | Código +/−; cuello flexible |
| `relu` | Aniquila negativos |
| `tanh` / `sigmoid` | Comprime el código a un rango chico |

## E. ¿Por qué Dense(7×7×64) + Reshape?

Sin eso no pasás de vector a mapa. Alternativas peores: Dense(28×28) directo (casi no usás conv del decoder); empezar en 14×14 (peor alineado con el encoder).

## F. ¿Por qué sigmoid + BCE?

| Combo | Comentario |
|-------|------------|
| **sigmoid + BCE** | Píxeles [0,1]; contrato |
| lineal + MSE | Puede salir de [0,1] |
| relu + MSE | relu no acota superior |

## G. ¿Por qué reutilizar `encoder` y `decoder`?

```python
autoencoder = Model(x, decoder(encoder(x)))  # mismos objetos
```

Si apilás capas nuevas: entrenás pesos A, en E/F usás pesos B. Chequeo: params enc+dec = params ae → 241 441.

## H. ¿Por qué denoising y no copiar?

Copiar con código grande → identidad. Denoising (ruido→limpio) fuerza representar la estructura. Vincent et al. (2008/2010).

## I. ¿Por qué comparar con PCA así?

Le dan a PCA la **mejor reconstrucción lineal** a dim 32. AE gana poco (~5%) → problema bastante lineal-friendly; el valor real es latente + detector.

## J. ¿Por qué el detector de anomalías funciona?

Lo nunca visto se reconstruye peor. Bolso fuera de train → error 1.9× → AUC 0.90. Transferencia sin segundo entrenamiento.

---

# Alternativas “peores” vs esta

| Alternativa | Por qué la descarté / es peor acá |
|-------------|----------------------------------|
| Solo Dense 784↔32↔784 | Ignora espacio; espíritu conv del TP |
| 1 Conv2D en encoder | Rompe contrato |
| Decoder espejo completo | Más params; yo prioricé simplicidad (atajo) |
| `relu` en `codigo` | Recorta el latente |
| AE sin reutilizar encoder/decoder | Rompe E/F en silencio |
| Copiar sin ruido | Identidad |
| Confiar solo en EMC vs PCA | Ganancia chica; valor = latente + AUC |

---

# Preguntas 1–22 (respaldo breve)

Las **2** y **20** están arriba en detalle. El resto, corto:

1. **Encoder capa a capa** — ver flujo y línea por línea.  
2. **Dense + Reshape** — ★ sección dedicada.  
3. **Código sin act.** — cuello lineal; ReLU cortaría negativos.  
4. **Sigmoid final** — salida [0,1] + BCE.  
5. **BCE sin clasificación** — píxeles como Bernoulli [0,1].  
6. **Reutilizar objetos** — si no, E/F leen encoder vacío.  
7. **Denoising vs copiar** — evitar identidad (Vincent).  
8. **Sin etiquetas pero hay target** — target = imagen limpia, no la clase.  
9. **Qué se pierde en el cuello** — detalle fino; 784→32.  
10. **EMC vs baselines** — nada 0.068 / AE 0.016.  
11. **PCA mejor lineal** — equidad de comparación.  
12. **AE vs PCA chico** — no linealidad poca; igual latente + AUC.  
13. **Colores en E** — agrupan por forma; confusiones Remera/Camisa etc.  
14. **Error como detector** — OOD → peor reconstrucción; Bolso 1.9×.  
15. **Transferencia** — reuso del criterio de reconstruir lo “normal”.  
16. **Anomalías que no detecta** — las que se reconstruyen bien.  
17. **100 labels** — encoder congelado + cabeza chica.  
18. **Ablación cuello** — dim↑ → EMC↓ con rendimientos decrecientes.  
19. **Elegir dim en prod** — EMC + AUC + costo + downstream.  
20. **AE vs GAN** — ★ sección dedicada.  
21. **Hacia VAE** — media/varianza + KL (Kingma & Welling).  
22. **Fine-tune vs congelar** — pocos labels → congelar; más datos → fine-tune.

Más detalle narrativo del profesor: `defensa_oral_respuestas_profesor.md`.

---

# Orden en la mesa

1. Apertura con el **atajo**.  
2. Si piden recorrido: flujo + línea por línea + glosario.  
3. **Pregunta 2**.  
4. **Pregunta 20**.  
5. Números EMC / PCA / AUC si sobra.

---

# Checklist día de la defensa

- [ ] Nombrás el **atajo del decoder** vos solo  
- [ ] Dibujás 28→14→7→32 y el decoder asimétrico  
- [ ] Sabés cuello, mapa, Flatten, Dense, Reshape  
- [ ] Q2: puente vector → mapa `7×7×64`  
- [ ] Q20: AE reconstruye; GAN inventa desde ruido  
- [ ] Sigmoid = [0,1] + BCE; código sin ReLU  
- [ ] EMC / PCA / AUC / 1.9×  
- [ ] 20:34 ART = 19:34 Venezuela  
- [ ] Documento / cámara / notebook ejecutado  

---

# Bibliografía

### Cursada
- Miguez — Módulo 7 (autoencoders, transfer, VAE).
- Notebook del TP Final (este trabajo).

### Papers / refs
- Vincent et al. (2008). *Denoising Autoencoders*. ICML.  
  https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf
- Vincent et al. (2010). *Stacked Denoising Autoencoders*. JMLR.  
  https://www.jmlr.org/papers/volume11/vincent10a/vincent10a.pdf
- Kingma & Welling (2014). *VAE*. https://arxiv.org/abs/1312.6114
- Goodfellow et al. (2014). *GANs*. https://arxiv.org/abs/1406.2661
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
