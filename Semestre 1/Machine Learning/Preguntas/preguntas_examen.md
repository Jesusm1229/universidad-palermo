# Preguntas de examen — Redes Neuronales

## Enfoque prioritario del examen (Módulo 2)

Concentrarse en estos **tres pilares**:

1. **Descenso por gradiente**
2. **Función de activación**
3. **Backpropagation**

### 1. Descenso por gradiente
- Entrenar = minimizar el costo \(J(w)\) moviendo pesos: \(w \leftarrow w - \eta \nabla J\)
- \(\eta\) (learning rate) es **hiperparámetro**: muy grande → diverge; muy chica → lento
- Variantes: **batch** (todos), **mini-batch** (grupo), **estocástico/SGD** (1 ejemplo)
- Parámetros (\(w,b\)) se aprenden; hiperparámetros (\(\eta\), épocas, batch size) los elegís vos
- Converger = el error baja y se estabiliza; divergir = el error explota

### 2. Función de activación
- Introduce **no linealidad** (sin ella, apilar capas = una sola capa lineal)
- Debe ser **derivable** para poder entrenar con gradiente (el escalón casi no sirve)
- Sigmoide/tanh: derivadas acotadas → riesgo de **vanishing gradient**
- ReLU: pasa gradiente si \(z>0\); riesgo de **neuronas muertas** (siempre \(a=0\))
- Típico: ReLU en ocultas + sigmoid/softmax/lineal en salida

### 3. Backpropagation
- Forward: calcula predicciones capa a capa y guarda intermedios (`cache`)
- Backward: reparte el error hacia atrás usando \(f'(z)\) y la regla de la cadena
- Sirve para obtener \(\partial J/\partial W\) y \(\partial J/\partial b\) de **todas** las capas
- Verificación: gradiente analítico vs numérico (error relativo muy chico)
- Keras `Dense` + `fit` hace esto por debajo

### Frase-resumen para el examen
> *El descenso por gradiente actualiza los pesos para bajar el error; la activación da no linealidad y su derivada permite el gradiente; backpropagation calcula ese gradiente en toda la red.*

---

## Examen: pregunta sobre un gráfico (sin variables)

El profesor pone **una imagen** (gráfico). **No hay variables etiquetadas** y no vas a poder consultar.
Tenés que **reconocer el concepto a ojo** y explicar qué está pasando.

### Método en 30 segundos
1. **¿Qué ejes/forma veo?** (recta, curva S, costo que baja, camino zigzag, dos nubes…)
2. **¿Qué concepto del curso es?** (frontera, activación, gradiente, convergencia…)
3. **Respondo en 3–5 frases:** qué es + qué implica + límite o consecuencia

---

### Catálogo visual (sin nombres de variables)

| Si ves esto… | Es… | Qué decir |
|---|---|---|
| Dos grupos de puntos + una **recta** que los separa + flecha perpendicular | **Frontera de decisión** de una neurona / perceptrón | Un lado clase 1, el otro clase 0; la flecha es la dirección de los pesos; solo sirve si es linealmente separable |
| Puntos tipo XOR (diagonales) y **ninguna recta** los separa bien | **Límite del perceptrón** / no separable | Una sola neurona no alcanza; hace falta capa oculta |
| Salto duro 0→1 vs curva en S suave | **Escalón vs sigmoide** | Escalón: decisión dura, casi sin gradiente; sigmoide: suave, entrenable, da “probabilidad” |
| Varias curvas: S, tanh, ReLU (rompe en 0) y abajo sus pendientes | **Activaciones y derivadas** | Sin no linealidad no hay profundidad útil; hay que derivar para backprop |
| Curva que se aplana cerca de 0 al aumentar “capas” (sobre todo la chica) | **Vanishing gradient** (sigmoide ~0.25^n) | En redes profundas el gradiente se apaga; por eso ReLU |
| Error/costo que baja y se aplana | **Convergencia** | El entrenamiento encontró un mínimo (o se estabilizó) |
| Costo que **explota** hacia arriba | **Divergencia** (η demasiado grande) | El paso del gradiente es demasiado grande |
| Errores por época: baja, sube, baja… y luego llega a 0 | **Perceptrón** (curva no monótona) | Puede subir errores entre épocas y aun así converger si es separable |
| Tres caminos al mínimo: liso / zigzag suave / muy torcido | **Batch / mini-batch / SGD** | Misma idea de bajar el error; cambia con cuántos datos estimás el gradiente |
| Frontera **circular/curva** alrededor de puntos | Red con **capa(s) oculta(s)** + no linealidad | Una sola neurona no traza eso; es composición de varias |
| Puntos + recta de ajuste que no pasa exacta por todos | **Regresión / cuadrados mínimos** | Minimizar error al cuadrado; ≈ no igualdad exacta |
| Recta de regresión / nube con pendiente | Modelo \(\hat{y} \approx wx+b\) | Parámetros = pendiente e intercepto; se aprenden con gradiente o fórmula |

---

### Preguntas típicas que puede hacer sobre la imagen
- ¿Qué representa este gráfico?
- ¿Qué está aprendiendo / optimizando el algoritmo?
- ¿Por qué ese camino es suave o ruidoso?
- ¿Converge o diverge? ¿Por qué?
- ¿Qué límite muestra? (XOR, escalón, η grande…)
- ¿Qué cambiarías? (más capas, otra activación, bajar η, mini-batch…)

### Respuesta modelo (plantilla)
1. **Identifico:** “Este gráfico muestra ___.”
2. **Explico:** “Se ve que ___ porque ___.”
3. **Consecuencia:** “Por eso ___ (converge / no alcanza / hace falta ReLU / etc.).”

### Los 3 pilares (siempre útiles aunque el gráfico no diga nombres)
1. **Descenso por gradiente** — mover pesos para bajar el error  
2. **Activación** — no linealidad + derivada  
3. **Backpropagation** — cómo se calcula el gradiente en la red  

Si el gráfico es de costo/caminos → hablá de **gradiente**.  
Si es S / ReLU / derivadas → **activación**.  
Si es red que aprende frontera compleja → **forward + backprop + no linealidad**.

---

## Pregunta clave: ¿Por qué una red no converge?

**Enunciado sugerido:**  
*¿Por qué una red neuronal puede no converger (o parecer que no aprende)? Distinga causas estructurales de causas de optimización/entrenamiento.*

### Respuesta guía (lo que vimos)

No hay una sola causa. Hay que **distinguir**:

| Tipo | Qué pasa | Cómo se detecta | Ejemplo del curso |
|---|---|---|---|
| **Estructural / de representación** | La arquitectura **no puede** representar la función | Entrenar más no ayuda; el loss se estanca | XOR con **1 neurona** (Módulo 1) |
| **Optimización** | Sí puede, pero el entrenamiento **no encuentra** la solución | Otra semilla / más capacidad / otro optimizador sí funciona | XOR con **2 ocultas**: ~9/20 semillas fallan (Módulo 1) |
| **Tasa de aprendizaje** | \(\eta\) demasiado grande → el costo **diverge** | Loss explota (\(10^{12}\), NaN) | GD con \(\eta = 0.40\) (Módulo 2) |
| **\(\eta\) demasiado chica** | Converge muy lento o “casi no se mueve” | Loss baja poquísimo por época | GD con \(\eta\) muy pequeña (Módulo 2) |
| **Activación / profundidad** | Gradientes se **anulan** (vanishing) | Capas profundas con sigmoide/tanh | Máx. derivada sigmoide = 0.25 (Módulo 2) |
| **Inicialización** | Arranque malo → mínimo local / fallo intermitente | Varias semillas: a veces 1.0, a veces no | Lotería de inicialización (Módulo 1) |
| **Falta de no linealidad** | Capas lineales apiladas = **una** capa lineal | Dos capas lineales: diferencia \(10^{-16}\) | Bloque 3 (Módulo 2) |

### Criterio metodológico (importante para el examen)

Para no confundir causas, el curso enseña **controles**:

1. **¿Todavía no aprendió vs no puede?** → entrenar más tiempo; si el loss **se estanca**, es estructural.
2. **¿Bug vs resultado real?** → control positivo (ej. AND sí tiene soluciones; XOR no).
3. **¿Faltó entrenar vs mínimo local?** → duplicar épocas; si no mejora, no era falta de entrenamiento.
4. **¿Gradiente bien implementado?** → comparar analítico vs numérico (error relativo \(< 10^{-6}\)).

### Frase corta para responder en oral/escrito

> *Una red puede no converger porque no tiene capacidad suficiente (límite estructural), porque el optimizador no encuentra la solución (inicialización, mínimos locales), porque la tasa de aprendizaje es inadecuada (diverge o avanza demasiado lento), o porque los gradientes se desvanecen con ciertas activaciones en redes profundas. Hay que diagnosticar con controles: más épocas, otra semilla, otra arquitectura, y verificar el gradiente.*

### Relacionadas (variantes posibles)

- ¿Por qué el perceptrón converge pero su curva de errores no es monótona?
- ¿Qué diferencia hay entre “no puede representar” y “no puede optimizar”?
- ¿Por qué \(\eta\) grande hace divergir el descenso de gradiente?
- ¿Por qué sin activaciones no lineales apilar capas no ayuda?
