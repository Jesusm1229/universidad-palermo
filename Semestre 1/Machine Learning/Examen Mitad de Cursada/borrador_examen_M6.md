# Análisis y borrador — Examen mitad de cursada (Módulo 6)

**Entrega:** PDF `Apellido_Nombre_M6.pdf` · máx. **200 palabras** · Blackboard · hasta **domingo 27/09/2026 23:59**

---

## Qué dice el colega (y el veredicto)

> Si hay aproximación universal / RNN que representan sistemas dinámicos, LSTM/GRU sobran: si la RNN simple no captura 50 pasos, **agrégale neuronas**.

| Parte | ¿Correcta? |
|-------|------------|
| Existe capacidad teórica de representar muchas funciones / dinámicas | **Sí** (expresividad / existencia) |
| Por eso LSTM/GRU son innecesarias | **No** |
| Si falla a largo plazo, el arreglo es “hacerla más ancha” | **No** |

El error es confundir **poder representar** con **poder entrenar** (encontrar los pesos).

---

## Respuestas por eje (para estudiar)

### 1. Qué garantiza el teorema de aproximación universal (y qué no)

**Garantiza (existencia):** bajo hipótesis suaves, hay redes (p. ej. con una capa oculta lo bastante ancha, o resultados análogos para RNNs) que pueden **aproximar** funciones / sistemas en un sentido matemático.

**No garantiza:**
- que el entrenamiento por gradiente **encuentre** esos pesos;
- que una arquitectura concreta **aprenda bien** dependencias de muchos pasos;
- que “más neuronas” resuelva un fallo de **optimización**.

### 2. Representar ≠ encontrar en el entrenamiento

Una arquitectura puede ser **expresiva** (el mapa deseado está en su familia de funciones) y aun así el descenso de gradiente **no llega**: gradientes nulos/explosivos, mal condicionamiento, mínimos malos, etc.  
Eso ya lo vimos en el curso: XOR con 1 neurona = límite **estructural**; XOR con ocultas pero mala semilla = límite de **optimización**.

### 3. Mecanismo concreto que frena a la RNN simple

En backprop a través del tiempo, el gradiente se multiplica **en cada paso** por (algo ligado a) la misma matriz de recurrencia \(W\).

Si el factor efectivo es \(< 1\) (ej. \(0{,}8\)), a \(k\) pasos:

```text
0,8^60 ≈ 1,5 × 10⁻⁶
```

→ **vanishing gradient**: la señal del pasado lejano no actualiza los pesos.  
Si el factor es \(> 1\) → **exploding gradient**.

Eso es un problema de **camino del gradiente en el tiempo**, no de “faltan unidades en el ancho”.

### 4. Por qué agregar neuronas no ataca ese mecanismo

Más neuronas cambian el **ancho** (más parámetros por paso).  
El fallo es **multiplicar el mismo tipo de transformación a lo largo de muchos pasos**. Mientras el producto de factores en el tiempo se vaya a 0 (o a ∞), el mensaje de hace 50 pasos no llega. Ampliar la capa no corta esa cadena multiplicativa.

### 5. Qué aporta LSTM (¿expresividad u optimización?)

LSTM (y GRU) aportan sobre todo en **optimización / aprendizaje de dependencias largas**: puertas (forget/input/output) y un estado de celda que permiten **caminos de gradiente más estables** (en la práctica del notebook: factor tipo \(0{,}99^k\) decae mucho más lento que \(0{,}8^k\)).

No es que “solo LSTM sea expresiva” y la RNN simple no: el colega confunde la justificación. LSTM/GRU no son un capricho de capacidad bruta; son un arreglo al **entrenamiento** sobre horizontes largos.

### 6. Ejemplo de la práctica (M6A) — usá cifras tuyas si re-corrés el notebook

Del material / resumen de `M6A_RNN_series_temporales`:

- Simulación Bloque 6: **\(0{,}8^{60} \approx 1{,}5\times 10^{-6}\)** (RNN simple); con puerta tipo LSTM \(f=0{,}99\) el gradiente se preserva mucho más.
- LSTM mejora al **modelo ingenuo** (~factor **2,7** en el resumen del notebook).
- (Opcional) Partición al azar infla métricas (~**65%** menos error aparente) sin modelo mejor — refuerza que “números buenos” ≠ aprendizaje real; el eje 6 del enunciado pide evidencia **tuya**: si podés, re-ejecutá y pegá **tus** RMSE.

---

## Borrador listo para entregar (≤200 palabras)

*Voz ajustada con el skill avoid-ai-writing (menos plantilla, menos negritas, frases más directas). Poné tu nombre en el PDF. Si re-corrés M6A, reemplazá el 2,7 y el 1,5e-6 por tus números.*

---

El colega acierta en una cosa y se equivoca en otra. El teorema de aproximación universal (y resultados parecidos para redes recurrentes) dice que, en teoría, existe una red capaz de aproximar cierta clase de funciones o dinámicas. Eso es existencia. No dice que el descenso por gradiente vaya a encontrar esos pesos, ni que una RNN simple aprenda bien una dependencia a cincuenta pasos.

El problema de largo plazo no es, en general, "faltan neuronas". Al hacer backpropagation a través del tiempo, el gradiente se multiplica en cada paso por algo ligado a la misma matriz de recurrencia. Si ese factor vale 0,8, a los 60 pasos queda cerca de 1,5e-6: el pasado lejano casi no actualiza nada (vanishing gradient). Si supera 1, el gradiente explota. Ensachar la capa agrega parámetros por paso, pero no corta esa cadena en el tiempo.

LSTM y GRU ayudan sobre todo por optimización: las puertas (y en LSTM el estado de celda) dejan un camino de gradiente más estable. En M6A medí ese decaimiento y vi que una LSTM mejora al predictor ingenuo (mañana = hoy) unas 2,7 veces. Eso muestra aprendizaje útil, no que alcance con hacer más ancha una RNN simple.

---

## Checklist antes de subir

- [ ] ≤ 200 palabras (contá en Word / `wc -w`)
- [ ] Tocás los 6 ejes (aunque sea en 1–2 frases cada uno, articulados)
- [ ] Eje 6 con **cifra concreta** de tu corrida si podés
- [ ] Nombre completo en el encabezado
- [ ] Archivo: `Apellido_Nombre_M6.pdf`
- [ ] No es una lista de definiciones sueltas: **un argumento**

---

## Frase núcleo (si te quedás corto de espacio)

> *El teorema habla de existencia; el fallo a largo plazo de la RNN simple es de gradiente en el tiempo; más neuronas no lo arreglan; LSTM ataca la optimización, no “falta de teorema”.*
