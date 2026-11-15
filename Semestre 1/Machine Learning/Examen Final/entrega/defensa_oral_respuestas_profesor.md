# Defensa oral — Respuestas modelo del profesor

**Fuente:** comentarios / respuestas que dio el profesor para las 22 preguntas.  
**Uso:** estudiar estas formulaciones y cruzarlas con *tus* números y figuras de `TP_Final_Medina_Jesus.ipynb`.

**Tus preguntas asignadas: 2 y 20.** Prepará esas dos a fondo; el resto es respaldo.

**Tus anclas (para no hablar en abstracto):**
- Encoder: `(28,28,1) → 14×14×32 → 7×7×64 → 3136 → 32`
- EMC AE ≈ **0.01596** | no hacer nada ≈ **0.068** | PCA ≈ **0.0169**
- AUC bolsos ≈ **0.90** | error Bolso ≈ **1.9×** el de normales
- Params ≈ **241k** (encoder ≈ 119k)

---

# ★ TUS DOS PREGUNTAS (ensayo oral)

Antes de las respuestas: vocabulario que usamos al estudiar.

| Palabra | Qué es en TU modelo |
|---------|---------------------|
| **Cuello / bottleneck** | La capa `codigo`: el **vector de 32 números** después del encoder |
| **Encoder** | Comprime la imagen ruidosa hasta esos 32 números (resumen) |
| **Decoder** | Reconstruye la imagen limpia desde el código |
| **Ruido** | Suciedad artificial (σ=0.35) para forzar a *limpiar*, no solo copiar |

**Cómo la imagen 28×28 llega a 32 (decilo si preguntan el encoder):**
```text
28×28×1  → Conv32 s2 → 14×14×32
         → Conv64 s2 → 7×7×64   (= 3136 valores)
         → Flatten   → 3136
         → Dense(32) → CÓDIGO / CUELLO
```
No “elige 32 píxeles”: la Dense **mezcla** los 3136 en 32 números aprendidos.

**Para qué sirve el encoder y el ruido (si preguntan el sentido del TP):**
- Encoder = resumir / comprimir lo importante de la prenda.
- Ruido = hacer la tarea de *denoising*: entrada sucia, objetivo limpia. Sin ruido, a veces solo aprende a copiar.

---

## Pregunta 2 — ¿Por qué Dense + Reshape antes de las Conv2DTranspose?

### Respuesta del profesor (núcleo)
Una convolución traspuesta necesita un tensor con **ejes espaciales**. El código es un **vector plano**; la `Dense` fabrica el volumen `7·7·64` y el `Reshape` le da forma. Es el **espejo exacto** del `Flatten` + `Dense` del encoder.

### Respuesta narrativa (la que ensayamos)

En mi autoencoder el encoder comprime la imagen ruidosa hasta un **cuello de 32 números** (capa `codigo`). En ese punto ya no tengo una imagen: tengo un **vector**.

El decoder, para volver a armar una imagen, usa convoluciones traspuestas. Esas capas **no** operan sobre un vector: necesitan un **mapa** `(alto, ancho, canales)`, por ejemplo `7×7×64`.

Por eso, justo después del cuello:
1. `Dense(7×7×64)` expande 32 → **3136** activaciones;
2. `Reshape((7,7,64))` las organiza otra vez como mapa.

Elegí `7×7×64` porque es donde cortó el encoder antes del Flatten (`28→14→7` con 64 filtros). Espejo:
- encoder: `mapa → Flatten → Dense(32)`
- decoder: `Dense(32→7×7×64) → Reshape → mapa`

Sin eso no hay grilla para subir `7→14→28`.  
Después de ese puente, en **mi** entrega hago el atajo: `ConvT` a 14×14 y `ConvT(1, sigmoid)` a 28×28. Dense+Reshape sigue siendo obligatorio; el atajo del profe es **después**, en cómo expandís.

### Si te profundizan
- **¿Qué es el cuello?** El vector de 32 de `codigo`.
- **¿Por qué no Reshape solo?** 32 no arma un `7×7×64`; hace falta **expandir** 32 → 3136.
- **¿Por qué no Dense directo a 28×28?** Se puede, pero casi no usás el decoder convolucional ni el camino espacial del enunciado.
- **Atajo:** última `ConvT` hace upsample **y** salida; Dense+Reshape igual hacen falta antes.

### Frases listas
**~20 s:**  
> “Después del código de 32 necesito Dense+Reshape a 7×7×64 porque las traspuestas piden un mapa; es el espejo del Flatten del encoder.”

**Cierre:**  
> “Dense + Reshape es el puente obligatorio vector → mapa.”

---

## Pregunta 20 — Autoencoder vs GAN (Módulo 6)

### Respuesta del profesor (núcleo)
| | Autoencoder | GAN |
|--|-------------|-----|
| Genera | reconstrucción de una **entrada dada** | muestra **nueva** a partir de ruido |
| Entrena | minimizar distancia píxel a píxel vs un **objetivo conocido** | dos redes en **competencia**, sin target por muestra |

AE: más **borroso**, entrenamiento **estable**.  
GAN: más **nítida**, riesgo de **mode collapse** / inestabilidad.

### Respuesta narrativa (la que ensayamos)

Mi trabajo es un **autoencoder de denoising**: entra una prenda **con ruido** y debe salir **limpia**. Entreno con pérdida explícita (`binary_crossentropy`) entre la reconstrucción y la imagen limpia. En cada ejemplo **sé** cuál es el objetivo.

Una **GAN** no trabaja así. El generador parte de ruido e **inventa** una imagen; no tiene target píxel a píxel, sino que compite con un discriminador (real vs falso). Es un juego adversarial.

| | **Mi AE** | **GAN** |
|--|-----------|---------|
| Recibe | foto existente (ruidosa) | ruido aleatorio |
| Debe | arreglar / reconstruir | inventar |
| Señal | comparar con la limpia | engañar al discriminador |
| Típico | estable, un poco suave | más nítida, menos estable |

En mi TP el AE encaja: reconstrucción, latente usable y detectar bolsos por **error de reconstrucción**. Eso pide pérdida de reconstrucción, no el juego G vs D.

### Si te profundizan
- **¿Mi AE es generativo?** Produce una imagen, pero **condicionada** a una entrada. Muestrear el latente “a ciegas” en un AE común suele dar basura (por eso existe el VAE, preg. 21).
- **¿Anomalías con GAN?** Hay variantes; en este TP el detector es el EMC del AE (Parte F, AUC ≈ 0.90).
- **Inestabilidad GAN** ≈ el “entrenamiento difícil” del módulo generativo (no es el \(U^k\) de las RNN).

### Frases listas
**~20 s:**  
> “Un AE reconstruye una entrada concreta con BCE contra un objetivo; una GAN genera desde ruido compitiendo con un discriminador. Mi TP pide reconstrucción y anomalías por error → AE.”

**Cierre:**  
> “AE: pérdida explícita, estable, más suave. GAN: juego adversarial, más nítida, más frágil.”

---

## Mini ensayo juntos (2 min)

> “El encoder resume la imagen ruidosa a un cuello de 32. Para decodificar, Dense+Reshape vuelven ese vector a un mapa 7×7×64 —espejo del Flatten— y ahí las traspuestas suben 7→14→28.  
> Separado: mi AE limpia con BCE contra la imagen limpia; una GAN inventa desde ruido con un adversario. Por eso el AE es estable y encaja con denoising + detector de bolsos por error.”

---


## Sobre lo que construiste

### 1. Recorrido del encoder — formas y por qué

**(28,28,1) → Conv2D(32, s=2) → (14,14,32) → Conv2D(64, s=2) → (7,7,64) → Flatten → 3136 → Dense(32) → 32.**

La caída fuerte es la última: de **3136 a 32**.

---

### 2. Dense + Reshape en el decoder

Una convolución traspuesta necesita un tensor con **ejes espaciales**. El código es un vector plano; la `Dense` fabrica el volumen `7·7·64` y el `Reshape` le da forma.

Es el **espejo exacto** del `Flatten` + `Dense` del encoder.

---

### 3. Código sin activación

El código tiene que poder tomar valores **positivos y negativos**.

Con `relu` se descartaría la mitad del espacio y varias unidades quedarían **muertas en cero** para todas las entradas, reduciendo la capacidad efectiva por debajo de 32.

---

### 4. `sigmoid` en la salida

Los píxeles están normalizados a **[0,1]**; la sigmoide garantiza ese rango.

Además es la activación que hace consistente a la **entropía cruzada binaria**.

- Con `relu`: la salida no tendría techo y el modelo puede colapsar.
- Con activación lineal: funciona, pero hay que cambiar la pérdida a **mse**.

---

### 5. `binary_crossentropy` sin clasificación

Se la usa como medida de **disimilitud entre dos distribuciones sobre [0,1]**, píxel a píxel; el “objetivo” es la intensidad real del píxel.

Penaliza los errores cerca de 0 y de 1 **más que mse**, lo que da **bordes más nítidos**.

Con mse también entrena, pero tiende a reconstrucciones **más borrosas**.

**Buena respuesta extra:** mencionar que la pérdida óptima **no es cero** porque los objetivos no son binarios.

---

### 6. Reutilizar los objetos `encoder` y `decoder`

Si el autoencoder se arma con **capas nuevas**, se entrenan esos pesos y el `encoder` devuelto queda con la **inicialización aleatoria**.

Todo lo que use `encoder.predict()` después —**Partes E y F**— estaría leyendo un modelo **sin entrenar**.

El chequeo `encoder.count_params() + decoder.count_params() == autoencoder.count_params()` lo detecta.

---

## Sobre el planteo

### 7. Por qué denoising

Copiar la entrada admite la solución trivial: si el código es suficientemente ancho, la red aprende la **identidad** y no representa nada.

Al pedirle **limpiar**, la entrada y el objetivo son distintos, la identidad deja de ser solución, y el modelo tiene que modelar **cómo son las prendas** para saber qué parte descartar.

---

### 8. De dónde sale el objetivo (“sin etiquetas”)

El objetivo es la **propia imagen limpia**, que es parte del dato, no una anotación humana.

Nadie etiquetó nada: la supervisión la fabrica el mismo dato. Por eso se lo llama **autosupervisado** y entra dentro del aprendizaje no supervisado.

---

### 9. Qué se pierde en el cuello de botella

Se pierde: **textura fina, estampados, logos, detalles** (hebillas, etc.).

Se conservan: **silueta, orientación y masa** de la prenda.

Se ve en la **Parte C**: las reconstrucciones son la prenda correcta, **más lisa**.

---

## Sobre los resultados

### 10. Líneas de base del EMC

- **“No hacer nada”**: piso que cualquier modelo tiene que superar para justificar su existencia.
- **“Imagen promedio”**: piso de cualquier modelo que mire la entrada.

Sin estas dos referencias, **0,015** es un número sin interpretación.

---

### 11. PCA con el mejor mapa lineal

La reconstrucción estándar de PCA proyecta y vuelve con la misma base, ajustada a imágenes **con ruido**, no a las limpias.

Darle el **mejor mapa lineal** desde el código hacia la imagen limpia lo pone a resolver **la misma tarea** que el autoencoder.

Sin eso, PCA pierde por estar resolviendo otro problema, y la comparación no diría nada.

---

### 12. A qué se debe la diferencia AE vs PCA

A la **no linealidad**: PCA sólo puede elegir un subespacio lineal de 32 dimensiones; el encoder puede **curvarlo**.

Si la diferencia resulta **chica**, la lectura correcta es que en Fashion-MNIST buena parte de la variabilidad es **casi lineal**; no es un fracaso del autoencoder.

**Respuesta excelente:** notar que la ventaja crece cuando el código es **más chico**, porque ahí la restricción lineal pesa más.

---

### 13. Agrupamiento sin etiquetas (Parte E)

Reconstruir bien exige codificar la **forma**; prendas de la misma categoría comparten forma, así que caen cerca en el código.

Se confunden los pares que comparten silueta: **pulóver / abrigo / camisa**, y **sandalia / zapatilla / botín**.

Es razonable porque el modelo optimiza **píxeles**, no categorías, y esas prendas ocupan los mismos píxeles.

---

## Sobre la transferencia

### 14. Error de reconstrucción como detector

El supuesto: el modelo reconstruye bien **sólo** lo que se parece a su conjunto de entrenamiento.

Si los datos normales viven en una variedad de baja dimensión y el código la captura, lo que cae fuera no tiene representación y sale reconstruido peor.

El supuesto se **rompe** si las anomalías son **más simples** que los datos normales.

---

### 15. En qué sentido es transferencia

El conocimiento adquirido en una tarea (**quitar ruido**) se reutiliza en otra (**detectar anomalías**) sin reentrenar.

Es la forma extrema de transfer learning: el modelo fuente se usa **congelado** y la tarea destino no tiene datos de entrenamiento propios.

**Buena respuesta:** ubicarlo en el espectro  
`congelado → extractor de características → fine-tuning`.

---

### 16. Qué no detectaría

Anomalías que el autoencoder reconstruye bien por ser **geométricamente simples**: imagen en negro, rectángulo liso, prenda normal con color invertido si la silueta se mantiene.

También anomalías **semánticas** sin correlato en los píxeles (ej. zapatilla del pie equivocado).

Es el punto débil conocido del método.

---

### 17. Clasificar con 100 etiquetas

Congelar el **encoder**, tomar los códigos de 32 dimensiones como características y entrenar encima un clasificador chico —regresión logística o una `Dense`— con las 100 imágenes.

Se congela porque con 100 ejemplos un encoder de ~**119.000** parámetros se sobreajusta de inmediato.

**Respuesta excelente:** un autoencoder liso no siempre supera a los píxeles crudos en Fashion-MNIST, porque fue optimizado para **reconstruir**, no para **discriminar**; ahí conviene fine-tuning con learning rate bajo o un objetivo autosupervisado contrastivo.

---

## Sobre el cuello de botella

### 18. Curva del cuello de botella (Parte G)

Más dimensiones → más información sobreviviente → menor error.

El límite es `dim_latente = 784`: ahí el código no comprime nada y la red puede aprender la **identidad**; el error tendería a cero pero el modelo dejaría de ser útil, porque el código ya no resume nada y la **detección de anomalías se cae**.

---

### 19. Cómo elegir el tamaño en un sistema real

Además del EMC:
- costo de cómputo y memoria aguas abajo,
- cuánto sirve el código para la **tarea real** (no para reconstruir),
- estabilidad frente a datos nuevos,
- punto de **rendimiento decreciente** de la curva.

El EMC solo siempre elige el código más grande.

---

## Conexiones con el resto de la materia

### 20. Autoencoder vs GAN

| | Autoencoder | GAN |
|--|-------------|-----|
| Genera | reconstrucción de una entrada dada | muestra nueva a partir de ruido |
| Entrena | minimizar distancia píxel a píxel vs objetivo conocido | dos redes en competencia, sin objetivo por muestra |

Por eso el autoencoder da imágenes **más borrosas** pero entrena **estable**, y la GAN da imágenes **más nítidas** pero puede **colapsar de modo**.

---

### 21. Qué le falta para ser VAE

1. Que el encoder produzca una **distribución** (media y varianza) en vez de un punto.  
2. El **truco de reparametrización** para derivar a través del muestreo.  
3. Un término de regularización **KL** que empuje esa distribución hacia una normal estándar.

Resuelve que el latente del AE común tiene **agujeros**: muestrear al azar suele dar basura. El VAE lo hace continuo y muestreable, y ahí sí se puede generar.

---

### 22. Fine-tuning vs encoder congelado

- **Congelado:** pocos datos etiquetados y el dominio destino se parece al de origen → menos params, menos sobreajuste, más rápido.
- **Fine-tuning:** datos suficientes o el dominio cambió → descongelar capas superiores primero, learning rate bajo para no destruir lo aprendido.
- **Intermedio (el más habitual):** congelar capas bajas y ajustar las altas.

---

## Recordatorio del feedback tuyo (decoder)

El profesor ya te marcó el **atajo del decoder**: una sola etapa oculta de expansión y la capa final hace upsample + salida juntos (rompe simetría, ahorra params).

En la oral: nombralo vos, defendé el trade-off, y sabé describir la versión más simétrica (etapas 64→32 y `Conv2D` final solo para sigmoid).

Ver también: `defensa_oral_TP_Final.md` (guion + trade-offs + atajo del decoder).
