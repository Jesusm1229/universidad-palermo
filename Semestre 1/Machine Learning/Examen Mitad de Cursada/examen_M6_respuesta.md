# Examen mitad de cursada — Módulo 6
## Documento de trabajo

**Límite final:** 200 palabras  
**Entrega:** `Apellido_Nombre_M6.pdf` · Blackboard · domingo 27/09/2026 23:59  

**Afirmación del colega (resumen):**  
Si hay teorema de aproximación universal (y análogos para RNN / sistemas dinámicos), LSTM y GRU sobran. Si una RNN simple no captura una dependencia a 50 pasos, alcanza con agregarle neuronas.

**Plan:** abajo está el **borrador largo por ejes**. Después lo vamos a recortar hasta ≤200 palabras.

---

## Borrador LARGO (por eje) — base para recortar

### Eje 1 — Qué garantiza el teorema de aproximación universal, y qué no

El teorema de aproximación universal (en la versión clásica para redes feed-forward) dice, en esencia, que una red con una capa oculta y neuronas suficientes puede aproximar cualquier función continua sobre un **dominio acotado**, con la precisión que se quiera (formulación del material de clase; no usan la palabra “compacto”).

En el enunciado del examen también se alude a resultados análogos para redes recurrentes: la idea de que, en un sentido teórico, una RNN puede representar una clase amplia de sistemas dinámicos / dependencias temporales.

**Qué garantiza:** existencia. Hay (en teoría) una arquitectura y unos pesos capaces de aproximar o representar ese tipo de comportamiento.

**Qué no garantiza:**
- que el descenso por gradiente encuentre esos pesos;
- que una RNN simple concreta, entrenada con BPTT, aprenda bien dependencias de muchos pasos (por ejemplo 50);
- que “más neuronas” baste para arreglar un fallo de entrenamiento.

El material del Módulo 6 lo resume así: una RNN simple **puede representar** dependencias largas, pero el entrenamiento por gradiente **no logra encontrarlas**. La primera mitad de esa frase es la parte “verdadera” de la intuición del colega (capacidad). La segunda mitad es lo que él ignora.

---

### Eje 2 — Distinción: poder representar vs. que el entrenamiento lo encuentre

Son dos preguntas distintas:

1. **Expresividad / representación:** ¿existe alguna configuración de pesos tal que la red realice la función deseada?
2. **Optimización / entrenamiento:** ¿el algoritmo (gradiente + BPTT) llega a esa configuración partiendo de pesos iniciales típicos?

Una arquitectura puede ser expresiva y aun así fallar en la práctica. Eso ya apareció en el curso (Módulo 1–2): XOR no se resuelve con una neurona (límite estructural); con capa oculta a veces falla por inicialización (límite de optimización).

En RNN el patrón es el mismo, pero el obstáculo típico no es “falta de ancho”, sino el camino del gradiente a lo largo del tiempo. El colega confunde (1) con (2): del teorema (existencia) deduce que LSTM/GRU sobran (como si el entrenamiento estuviera resuelto).

---

### Eje 3 — Mecanismo concreto que impide a una RNN simple aprender dependencias largas

Al entrenar una RNN se usa **backpropagation through time (BPTT)**: se despliega la red en el tiempo y se aplica la regla de la cadena.

Porque los pesos recurrentes son **compartidos**, el gradiente respecto del estado pasado atraviesa k pasos multiplicándose, una y otra vez, por algo ligado a la misma matriz de recurrencia \(U\):

\[
\frac{\partial h(t)}{\partial h(t-k)} \approx U^{k}
\]

Si la magnitud efectiva es menor que 1 (ejemplo del PDF: \(|U| = 0{,}8\)), el producto decae exponencialmente:

\[
0{,}8^{50} \approx 0{,}000014
\]

A 50 pasos la señal del pasado lejano casi no mueve los pesos: **vanishing gradient**.  
Si la magnitud es mayor que 1 (ej. \(1{,}2\)), el gradiente **explota** (pérdida NaN / infinito).

Ese es el mecanismo concreto. No es un misterio de “la red es chica”: es la multiplicación repetida de la misma transformación en el eje temporal.

---

### Eje 4 — Por qué agregar neuronas no ataca ese mecanismo

Agregar neuronas aumenta el **ancho** de la capa: más parámetros por paso, más capacidad local en cada instante.

El problema de \(U^{k}\) es **temporal**: el gradiente se multiplica k veces a lo largo de la secuencia. Mientras el factor efectivo sea \(< 1\) (o \(> 1\)), el producto sigue yendo a cero (o a infinito), aunque la matriz sea más grande.

Más ancho no convierte \(0{,}8^{50}\) en algo cercano a 1. Por eso la propuesta del colega (“agrégale neuronas”) no ataca el mecanismo.

---

### Eje 5 — Qué aporta LSTM, y en qué dimensión (expresividad u optimización)

LSTM (Hochreiter y Schmidhuber, 1997) agrega un **estado de celda** \(C\) y **puertas** (olvido, entrada, salida). La idea: hay un camino donde la información puede pasar con menos degradación. Si la puerta de olvido \(f \approx 1\), entonces \(C(t) \approx C(t-1)\) y el gradiente a través de esa cinta se multiplica por un factor cercano a 1, no por una matriz arbitraria \(U\) en cada paso.

GRU es una versión con menos parámetros (3 grupos de pesos frente a 4 de LSTM), mismo espíritu: estabilizar el flujo de información / gradiente.

**Dimensión principal:** **optimización** (hacer entrenable el aprendizaje de dependencias largas).  
No es que el teorema “fallaba” y LSTM lo completa en expresividad. LSTM/GRU no sobran: resuelven (en la práctica) el cuello de botella del entrenamiento que la RNN simple tiene por BPTT.

El propio PDF aclara: no es garantía absoluta; es una **posibilidad** aprendida (si \(f \approx 1\)).

---

### Eje 6 — Ejemplo de clase / práctica con cifras (evidencia propia)

**Del PDF / clase (demostración del mecanismo):**  
Con \(|U|=0{,}8\) y \(k=50\), \(0{,}8^{50} \approx 0{,}000014\). Eso ilustra por qué a ~50 pasos la RNN simple “olvida” en el entrenamiento.

**De la práctica M6A (notebook):**  
- Misma simulación de decaimiento: \(0{,}8^{60} \approx 1{,}5\times 10^{-6}\); con factor tipo puerta \(0{,}99\) el decaimiento es mucho menor.  
- En series temporales, la LSTM mejora al **predictor ingenuo** (mañana = hoy) por un factor del orden de **2,7** (según el resumen del notebook; **reemplazar por tus RMSE** si re-ejecutás: `rmse_ingenuo / rmse_lstm`).

Eso ilustra la distinción: no alcanza con apelar al teorema; hace falta una arquitectura que el gradiente pueda entrenar, y se mide contra una baseline concreta.

---

## Veredicto sobre la afirmación (síntesis)

| Afirmación del colega | Veredicto |
|----------------------|-----------|
| Hay resultados de representación / aproximación | **Verdadero** (existencia / expresividad) |
| Entonces LSTM y GRU son innecesarias | **Falso** (ignora optimización) |
| Si falla a 50 pasos, agregar neuronas alcanza | **Falso** (no ataca \(U^k\)) |

---

## Respuesta CORTA anterior (referencia; ~166 palabras)

Del razonamiento, se puede considerar verdadera la parte de representación: según el material del módulo, una RNN simple puede representar dependencias largas. Eso es capacidad teórica (existencia), no una cuenta que hayamos calculado en el notebook. Indicar que LSTM y GRU sobran es falso, porque esa capacidad no garantiza que el entrenamiento por gradiente encuentre esos pesos. De la misma manera, tampoco alcanza con agregarle neuronas.

El fallo se ve en el backpropagation a través del tiempo. El gradiente se multiplica, en cada paso, por la misma matriz de recurrencia: ∂h(t)/∂h(t−k) ≈ U^k. Con |U| = 0,8 y k = 50, queda 0,8^50 ≈ 0,000014; la señal del pasado lejano casi no actualiza parámetros. Más neuronas ensanchan la capa y no cortan esa cadena.

LSTM y GRU intervienen en la optimización: las puertas, y en LSTM el estado de celda, permiten un camino de gradiente más estable. En la práctica M6A, frente al predictor ingenuo (mañana = hoy), la LSTM redujo el error unas 2,7 veces.

---

## Respuesta ≤200 palabras (incluye los 6 ejes)

### Fórmulas y cuentas (fuera del conteo de párrafos)

**(1)**  ∂h(t) / ∂h(t−k) ≈ U^k  
  (pesos compartidos: la misma U en cada paso)

**(2)**  |U| = 0,8 , k = 50  ⇒  0,8^50 ≈ 0,000014

**(3)**  f ≈ 0,99 , k = 60  ⇒  0,99^60 ≈ 0,55  
  (si f ≈ 1, el gradiente por la celda se multiplica ≈ por 1)

**(4)**  RMSE_ingenuo / RMSE_LSTM ≈ 2,7

*(1)–(2): desvanecimiento en RNN simple. (3): factor tipo LSTM. (4): práctica vs ingenuo.*

### Código (de la práctica M6A — demuestra redes, no solo la cuenta)

El fragmento de abajo es el de la práctica: se entrenan **SimpleRNN**, **GRU** y **LSTM** sobre la misma serie y se comparan contra el predictor ingenuo. Ahí sale el factor ≈ 2,7 de (4). Las cuentas (2) y (3) están en el bloque del gradiente del mismo notebook (`0.8 ** pasos` vs `0.99 ** pasos`).

```python
# Práctica M6A — comparación de arquitecturas (usa X_ent_t, y_ent_t, etc.
# definidos antes en el notebook)

resultados = {}
for tipo in ["SimpleRNN", "GRU", "LSTM"]:
    pred, modelo = entrenar_y_evaluar(
        X_ent_t, y_ent_t, X_pru_t, y_pru_t, tipo=tipo
    )
    resultados[tipo] = {
        "params": modelo.count_params(),
        "rmse": rmse(y_pru_t, pred),
    }

pred_ingenua = X_pru_t[:, -1]  # mañana = hoy
rmse_ingenuo = rmse(y_pru_t, pred_ingenua)

print(f"{'Arquitectura':<14} {'parámetros':>12} {'RMSE':>9}")
print("-" * 40)
for tipo, r in resultados.items():
    print(f"{tipo:<14} {r['params']:>12,} {r['rmse']:>9.3f}")
print(f"{'ingenuo':<14} {0:>12} {rmse_ingenuo:>9.3f}")
print("factor LSTM vs ingenuo:", rmse_ingenuo / resultados["LSTM"]["rmse"])
```

```python
# Mismo notebook — por qué la RNN simple no sostiene el gradiente (→ fórmulas 2 y 3)
import numpy as np

pasos = np.arange(1, 61)
escenarios = {
    "RNN simple |W|=0.8": 0.8 ** pasos,
    "puerta f=0.99":      0.99 ** pasos,
}
for nombre, valores in escenarios.items():
    print(f"{nombre}: k=50 -> {valores[49]:.6g} | k=60 -> {valores[59]:.6g}")
```

### Párrafos

**Conteo (solo párrafos):** 200 / 200

**Jesús Medina · C.I. 24225319**  
**Examen mitad de cursada — Redes Neuronales y Deep Learning**

La parte de representación es la verdadera, pues el teorema garantiza que con una sola capa oculta lo suficientemente ancha y la activación adecuada hay pesos que aproximan cualquier función continua sobre un dominio acotado, y podemos relacionarlo con las RNN porque allí hay capacidad de representación. Sin embargo, indicar que LSTM y GRU son una complicación es falso, porque el teorema asegura la existencia de esos pesos, pero no garantiza que el descenso de gradiente los encuentre durante el entrenamiento. En clase lo vimos así con la RNN simple, que puede representar dependencias largas y el gradiente igual no las encuentra.

Eso se fundamenta con (1) y (2). En el BPTT los pesos son la misma matriz en cada paso, y a k = 50 el gradiente ya casi no mueve parámetros. Por eso no alcanza con agregarle neuronas, porque hacer la capa más ancha no evita que ese producto U^k se vaya a cero. LSTM aporta en la optimización, no en la expresividad. Si el factor está cerca de 1, el gradiente no se apaga como en (2); en (3) a 60 pasos queda ≈ 0,55. Frente al predictor ingenuo (mañana = hoy), el error bajó según (4).

### Mapa rápido ejes ↔ oraciones

| Eje | Dónde está |
|-----|------------|
| 1 Teorema sí/no | P1 (garantiza existencia; no que el gradiente encuentre) |
| 2 Representar ≠ entrenar | P1 (existen ≠ descenso los encuentre + material) |
| 3 Mecanismo | P2 + (1)(2) |
| 4 Más neuronas | P2 “más ancha no evita que U^k → 0” |
| 5 LSTM = optimización | P2 “optimización, no expresividad” + (3) |
| 6 Ejemplo | (2) vs (3) y (4) |

---

## Checklist de ejes

- [x] 1. Teorema: garantiza / no garantiza  
- [x] 2. Representar ≠ encontrar  
- [x] 3. Mecanismo \(U^k\)  
- [x] 4. Por qué más neuronas no alcanza  
- [x] 5. LSTM = optimización  
- [x] 6. Ejemplo numérico: (2)/(3) vanishing vs puerta; (4) vs ingenuo  

---

## Historial

- v1 — borrador corto  
- v2 — borrador LARGO por los 6 ejes  
- v3 — sección **Respuesta ≤200** con los 6 ejes (189 palabras)
- v4 — intuición del teorema (escalón/escalera); recorte a ~140 palabras
- v5 — citar solo “el teorema” (sin “aproximación universal”)
- v6 — wording de la diapositiva: “dominio acotado” (no “compacto”)
- v7 — voz más fluida (oraciones largas); tope exacto 200
- v8 — fórmulas (1)–(4) fuera de los párrafos; ejemplo sin citar notebook/bloque
- v9 — refinamiento con PDF clase: misma matriz, f≈1, posibilidad no garantía
