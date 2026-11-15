# Práctica oral — Ronda 2 (con respuestas)

Temas: CNN (padding/stride), splits honestos, series temporales, GAN.

---

## 1. What is padding in a CNN, and why do we use it?

**Tu respuesta:** *the padding allows to not lose the edges of the images that is being trained*

**Respuesta correcta:**  
**Padding** = agregar un borde (casi siempre **ceros**) alrededor de la imagen **antes** de convolucionar.

Sirve para:
1. Que el filtro pase **más veces** por los bordes (sin padding, el centro se usa mucho y el borde poco).
2. Controlar el tamaño de salida (con padding `same` podés mantener alto × ancho ≈ igual).

**Verdict:** Idea correcta (bordes). Sumá: son ceros alrededor + también controla el tamaño.

**Frase corta:** *Padding = borde de ceros para no “maltratar” los bordes y poder mantener el tamaño.*

---

## 2. What is stride? 7×7 image, 3×3 filter, stride = 2, no padding — output size?

**Tu respuesta:** *is the path covered? im not sure*

**Respuesta correcta:**  
**Stride** = de a cuántos píxeles **salta** el filtro cada vez.

- Stride **1** = se mueve de a 1 → más ventanas → salida más grande.  
- Stride **2** = salta de a 2 → menos ventanas → salida más chica (downsample).

Fórmula:

```text
O = floor( (I + 2P − K) / S ) + 1
```

Acá: `I=7`, `K=3`, `P=0`, `S=2` →

```text
O = floor( (7 − 3) / 2 ) + 1 = floor(2) + 1 = 3
```

Salida **3×3** (con stride 1 sería **5×5**).

**Verdict:** No era “path covered”; es el **paso** del filtro.

**Frase corta:** *Stride = salto del filtro; más salto → mapa más chico.*

---

## 3. Why validation from train, not test during `fit`?

**Tu respuesta:** *with validation we ensure it works; if we validate with test it might take it as the correct value*

**Respuesta correcta:**  
- **Train** = aprender pesos.  
- **Validation** = mirar durante el entrenamiento (curvas, EarlyStopping, elegir hiperparámetros).  
- **Test** = nota final **una sola vez**, datos “nunca vistos”.

Si usás **test como validation** en `fit`, estás **mirando el examen mientras estudiás**. La exactitud de test deja de ser una medida honesta de generalización.

**Verdict:** Dirección correcta. Decílo más fuerte: *test leakage / no es evaluación honesta*.

**Frase corta:** *Val = para decidir mientras entrenás; test = solo al final, una vez.*

---

## 4. Time series: why not shuffle and split at random?

**Tu respuesta:** *we should maintain consistency?*

**Respuesta correcta:**  
En imágenes mezclás y partís está bien. En **series temporales** el tiempo importa: el futuro no puede filtrarse al pasado.

Si mezclás al azar, puntos del **futuro** pueden caer en train y del **pasado** en test → **fuga de datos**. El modelo parece buenísimo (RMSE baja mucho) sin haber aprendido de verdad.

**Qué hacer:** partir **por tiempo** (ej. primero 70% cronológico = train, luego val, luego test). Escalado solo con estadísticas del train.

**Verdict:** “Consistency” es vago; la palabra clave es **partir por tiempo / no filtrar el futuro**.

**Frase corta:** *Series: split temporal; nunca shuffle como en imágenes.*

---

## 5. GAN: what does the generator see? What is mode collapse?

**Tu respuesta:** *i don't know* (la numeraste como 6)

**Respuesta correcta:**  

- **Generator (G):** recibe **ruido / vector latente `z`**. **Nunca ve datos reales.** Solo intenta engañar al discriminador.  
- **Discriminator (D):** ve reales y falsas y dice cuál es cuál.  
- **Mode collapse:** G genera muestras que **se ven bien pero se repiten** (cubre 1 modo de muchos). En clase: 8 nubes → colapso a 1 con ~99% concentración. Suele pasar si D es mucho más fuerte que G.

**Nota:** en GAN las pérdidas **oscilan**; no “bajan limpio” como en clasificación.

**Frase corta:** *G solo ve ruido; mode collapse = buenas pero siempre iguales.*

---

## Score aproximado Round 2

| # | Resultado |
|---|-----------|
| 1 | Bien (faltó “ceros / tamaño”) |
| 2 | A estudiar (stride + fórmula) |
| 3 | Bien (refinar: test solo al final) |
| 4 | Débil (split temporal / leakage) |
| 5 | A estudiar (G + mode collapse) |

---

## Cómo estudiar

1. Tapá “Respuesta correcta”.  
2. Decí la **frase corta** en voz alta.  
3. Pedí **Ronda 3** cuando quieras (loss vs accuracy, pooling, confusión, EarlyStopping).
