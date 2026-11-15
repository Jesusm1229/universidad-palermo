# Práctica oral — Ronda 1 (con respuestas)

Preguntas de repaso (Clases 1–3). Usá esto para estudiar: primero intentá sin mirar la respuesta.

---

## 1. Why can one neuron implement AND but not XOR?

**Tu respuesta:** *because a neuron only deals with one function*

**Respuesta correcta:**  
Una neurona calcula \(z = w\cdot x + b\) y dibuja una **recta** (hiperplano). AND es **linealmente separable** (una recta separa bien las clases). XOR **no** lo es: los 1s quedan en diagonal y ninguna recta los separa de los 0s. El límite es **estructural**, no de entrenamiento. Hace falta **capa oculta** (componer varias rectas / no linealidad).

**Frase corta:** *Una neurona = una frontera lineal; XOR no es linealmente separable.*

---

## 2. Gradient-descent update for `w`. What if `η` is too large?

**Tu respuesta:** *not sure… if too large it might take longer and generate error*

**Respuesta correcta:**

```text
w ← w − η · (∂J / ∂w)
```

Also for the bias:

```text
b ← b − η · (∂J / ∂b)
```

- `η` = **tasa de aprendizaje** (hiperparámetro).
- **`η` demasiado grande** → el paso se pasa del mínimo: el costo **diverge** / explota (en clase: `η = 0.40` → `J ~ 10^12`). No “tarda más”.
- **`η` demasiado chica** → avanza muy lento (casi no se mueve).

**Frase corta:** *Bajamos el costo restando el gradiente escalado por η; η grande hace divergir.*

---

## 3. Why nonlinear activations when stacking layers? Problem with sigmoid max derivative 0.25?

**Tu respuesta:** *not sure*

**Respuesta correcta:**  
Sin no linealidad, varias capas densas se **colapsan en una sola transformación lineal** (en clase: diferencia \(10^{-16}\)). La profundidad no aporta poder de representación.

La derivada de la sigmoide vale **como máximo 0,25**. En backprop se multiplica **una vez por capa**. En redes profundas: \(0{,}25^n\) → el gradiente se **desvanece** (*vanishing gradient*). Por eso en ocultas suele usarse **ReLU** (derivada 0 o 1).

**Frase corta:** *No linealidad = profundidad útil; sigmoide \(f'\le 0{,}25\) apaga el gradiente en profundidad.*

---

## 4. Forward vs backpropagation (one sentence each)

**Tu respuesta:** *forward moves the understanding to the front…*

**Respuesta correcta:**  

- **Forward:** calcula la predicción **capa a capa** (\(z = Wx+b\), \(a=f(z)\)) y guarda activaciones intermedias.  
- **Backpropagation:** reparte el **error hacia atrás** con la regla de la cadena y \(f'(z)\), para obtener \(\partial J/\partial W\) y \(\partial J/\partial b\) de cada capa.

Luego el descenso de gradiente **usa** esos gradientes para actualizar pesos.

**Frase corta:** *Forward predice; backprop calcula cómo culpar a cada peso.*

---

## 5. Why does a CNN need far fewer parameters than a dense net on 224×224×3?

**Tu respuesta:** *don't know*

**Respuesta correcta:**  
La capa densa conecta **cada píxel con cada neurona** → \(224\cdot224\cdot3\cdot N\) pesos.  
La convolución usa un **filtro pequeño compartido** en toda la imagen (weight sharing): p. ej. un filtro 3×3×3 + sesgo = 28 parámetros; 64 filtros ≈ miles, no millones. Además detecta patrones **locales** (bordes, texturas).

**Frase corta:** *CNN reutiliza el mismo kernel en todas las posiciones; densa no.*

---

## Cómo estudiar

1. Tapá la sección “Respuesta correcta”.  
2. Respondé en voz alta en 3–5 frases.  
3. Compará.  
4. Memorizá la **frase corta**.

Cuando quieras, pedí **Ronda 2** (padding/stride, train/val/test, RNN split, GAN).
