# Práctica — Covarianza como producto interno + Fourier de la gaussiana

De la pizarra: \(\mathrm{Cov}(f(x),g(y))\), el reescritura con \(\langle\ ,\ \rangle\), y el dibujo campana ancha en \(t\) → pico flaco en \(f\).

Cómo usarlo: cubrí **Respuesta correcta** (o no scrolleés). Escribí en **Tu respuesta**. Después contrastá. Si fallás una, releé la frase corta y rehacé esa pregunta al día siguiente.

---

## A. Covarianza y producto interno

### 1. Escribí de memoria la definición. ¿Qué hace cada capa?

Definición de \(\mathrm{Cov}(f(x),g(y))\). En una línea: centrar, multiplicar, esperar — ¿qué rol tiene cada paso?

**Tu respuesta:**


**Respuesta correcta:**

\[
\mathrm{Cov}\bigl(f(x),g(y)\bigr)
=
\mathbb{E}\Bigl[\bigl(f(x)-\mathbb{E}[f(x)]\bigr)
\bigl(g(y)-\mathbb{E}[g(y)]\bigr)\Bigr].
\]

(El último término es \(\mathbb{E}[g(y)]\), no \(\mathbb{E}[y]\).)

- **Centrar:** restás la media. Queda “cuánto se desvía cada una de su promedio”.
- **Multiplicar:** mismo signo → aporte positivo (se mueven juntas); signos opuestos → negativo.
- **Esperar:** promediás esos aportes. El número final es la covarianza.

Equivalente (más cómoda para calcular):

\[
\mathrm{Cov}(F,G)=\mathbb{E}[FG]-\mathbb{E}[F]\,\mathbb{E}[G],
\qquad F=f(x),\ G=g(y).
\]

**Frase corta:** *Media → restar → multiplicar → esperar.*

---

### 2. El profesor escribió \(\langle f(x),g(y)\rangle=\langle f-\mathbb{E}f,\ g-\mathbb{E}g\rangle\). ¿Cuándo es legal?

¿Qué producto interno hay a la derecha? ¿La izquierda puede ser el producto crudo \(\mathbb{E}[f(x)g(y)]\)?

**Tu respuesta:**


**Respuesta correcta:**  
La derecha es el producto interno de \(L^2\):

\[
\langle U,V\rangle_{L^2}\ :=\ \mathbb{E}[UV].
\]

Eso, **después de centrar**, *es* la covarianza:

\[
\mathrm{Cov}(F,G)=\langle F-\mathbb{E}F,\ G-\mathbb{E}G\rangle_{L^2}.
\]

Si la izquierda es el producto **crudo** \(\mathbb{E}[FG]\), **no** vale la igualdad, salvo que \(\mathbb{E}F=\mathbb{E}G=0\).

Lo que estaba definiendo es otro producto interno:

\[
\langle F,G\rangle_{\mathrm{cov}}
\ :=\
\langle F-\mathbb{E}F,\ G-\mathbb{E}G\rangle_{L^2}.
\]

**Frase corta:** *\(\mathrm{Cov}\) = \(\langle\ ,\ \rangle\) de \(L^2\) sobre las versiones centradas, no sobre las crudas.*

---

### 3. Demostrá \(\mathrm{Cov}(F,G)=\mathbb{E}[FG]-\mathbb{E}F\,\mathbb{E}G\).

Expandí \(\mathbb{E}[(F-\mathbb{E}F)(G-\mathbb{E}G)]\). ¿Dónde usás que \(\mathbb{E}\) es lineal y que \(\mathbb{E}F\) es un número?

**Tu respuesta:**


**Respuesta correcta:**

\[
\begin{align*}
\mathbb{E}[(F-\mathbb{E}F)(G-\mathbb{E}G)]
&=
\mathbb{E}\bigl[FG-F\,\mathbb{E}G-(\mathbb{E}F)\,G+(\mathbb{E}F)(\mathbb{E}G)\bigr]\\
&=
\mathbb{E}[FG]
-\mathbb{E}[F]\,\mathbb{E}[G]
-\mathbb{E}[F]\,\mathbb{E}[G]
+\mathbb{E}[F]\,\mathbb{E}[G]\\
&=
\mathbb{E}[FG]-\mathbb{E}[F]\,\mathbb{E}[G].
\end{align*}
\]

\(\mathbb{E}F\) y \(\mathbb{E}G\) salen de la esperanza porque son constantes. El término \((\mathbb{E}F)(\mathbb{E}G)\) queda igual porque \(\mathbb{E}[c]=c\).

**Frase corta:** *Expandís, la linealidad saca las medias, sobra \(\mathbb{E}[FG]-\mathbb{E}F\,\mathbb{E}G\).*

---

### 4. Independencia vs \(\mathrm{Cov}=0\).

Si \(F\) y \(G\) son independientes, ¿cuánto vale \(\mathrm{Cov}(F,G)\)? ¿Vale el recíproco? Dá un contraejemplo mental (aunque sea el nombre).

**Tu respuesta:**


**Respuesta correcta:**  
Independencia \(\Rightarrow\) \(\mathbb{E}[FG]=\mathbb{E}F\,\mathbb{E}G\) \(\Rightarrow\) \(\mathrm{Cov}(F,G)=0\).

El recíproco **es falso**. \(\mathrm{Cov}=0\) es solo “no hay relación *lineal*”. Pueden ser dependientes y aun así ortogonales en este producto interno.

Clásico: \(X\sim\mathcal{N}(0,1)\), \(G=X^2\). Entonces \(\mathbb{E}[X\cdot X^2]=\mathbb{E}[X^3]=0=\mathbb{E}X\,\mathbb{E}[X^2]\), covarianza 0, pero \(G\) está determinada por \(X\).

**Frase corta:** *Independencia ⇒ cov 0; cov 0 ⇏ independencia.*

---

### 5. ¿Qué le hace una constante a la covarianza?

Compará \(\mathrm{Cov}(F+3,G)\), \(\mathrm{Cov}(F,G)\) y \(\mathrm{Cov}(F,5)\). ¿Por qué “aniquila constantes”?

**Tu respuesta:**


**Respuesta correcta:**

\[
\mathrm{Cov}(F+3,G)=\mathrm{Cov}(F,G),
\qquad
\mathrm{Cov}(F,5)=0.
\]

Centrar mata cualquier corrimiento: \((F+3)-\mathbb{E}[F+3]=F-\mathbb{E}F\). Una constante ya es su media, así que centrada es 0, y \(\langle 0,\ \cdot\ \rangle=0\).

Por eso \(\mathrm{Cov}\) no ve el valor medio, solo cómo *co-varían* las desviaciones.

**Frase corta:** *Sumar una constante no cambia Cov; Cov con una constante es 0.*

---

### 6. ¿Por qué dicen que es un producto interno? ¿Cuál es el truco?

Listá las propiedades. ¿Es definido positivo o solo semidefinido? ¿Cuándo \(\langle F,F\rangle_{\mathrm{cov}}=0\) sin que \(F\) sea la variable nula?

**Tu respuesta:**


**Respuesta correcta:**

| axioma | en \(\mathrm{Cov}\) |
|---|---|
| bilinear | lineal en cada argumento |
| simétrica | \(\mathrm{Cov}(F,G)=\mathrm{Cov}(G,F)\) |
| PSD | \(\mathrm{Cov}(F,F)=\mathrm{Var}(F)\ge 0\) |

No es definido positivo: \(\mathrm{Var}(F)=0\) si \(F\) es constante casi seguro (aunque no sea la función 0). El núcleo de esta forma son las constantes. Por eso se trabaja con clases “iguales salvo constante”, o se centra de entrada.

Sirve para hablar de **ortogonalidad** (\(\mathrm{Cov}=0\)), **proyección** (mínimos cuadrados, PCA) y, si \(f\) es un proceso, del **núcleo** \(k(x,y)=\mathrm{Cov}(f(x),f(y))\) (matriz \(K_{ij}=k(x_i,x_j)\) PSD).

**Frase corta:** *Es un \(\langle\ ,\ \rangle\) semidefinido; las constantes miden 0.*

---

### 7. Mini cuenta (¿la entendiste o la recitás?)

\(F\) toma \(1,3\) con igual probabilidad. \(G\) toma \(0,2\) con igual probabilidad. Juntas: \((1,0)\) y \((3,2)\), cada una con probabilidad \(1/2\). Calculá \(\mathrm{Cov}(F,G)\).

**Tu respuesta:**


**Respuesta correcta:**  
\(\mathbb{E}F=2\), \(\mathbb{E}G=1\), \(\mathbb{E}[FG]=\tfrac12(1\cdot 0+3\cdot 2)=3\).

\[
\mathrm{Cov}(F,G)=3-2\cdot 1=1.
\]

O centrando: desviaciones \((-1,-1)\) y \((1,1)\); promedio de productos \(=1\). Van juntas, covarianza positiva.

**Frase corta:** *\(\mathbb{E}[FG]-\mathbb{E}F\,\mathbb{E}G\), o promedio de (desvío × desvío).*

---

## B. Fourier de la gaussiana

### 8. ¿Cuál es “la que no sé qué” del dibujo, y cuál es su transformada?

Izquierda: campana ancha en \(t\). Derecha: pico flaco en \(f\). Nombre + fórmula (aunque sea la normalizada \(\mathrm{e}^{-\pi t^2}\)).

**Tu respuesta:**


**Respuesta correcta:**  
Izquierda: **gaussiana** (campana de Gauss) en tiempo.  
Su transformada es **otra gaussiana**, en frecuencia. (Es, esencialmente, la única forma que se transforma en sí misma.)

\[
\mathcal{F}\bigl\{\mathrm{e}^{-\pi t^2}\bigr\}(f)=\mathrm{e}^{-\pi f^2}.
\]

Más general, si \(g(t)=\mathrm{e}^{-t^2/(2\sigma^2)}\),

\[
\hat g(f)\;\propto\;\sigma\,\mathrm{e}^{-2\pi^2\sigma^2 f^2}.
\]

El texto \(x^\top Ax-1\) de esa pizarra era de la diapo anterior: no entra acá.

**Frase corta:** *Fourier de una gaussiana = gaussiana.*

---

### 9. Ancha en tiempo, ¿qué pasa en frecuencia? ¿Por qué el pico está en \(f=0\)?

**Tu respuesta:**


**Respuesta correcta:**  
Ancha en \(t\) \(\Rightarrow\) flaca en \(f\) (y al revés). Eso es \(\sigma\) vs \(1/\sigma\) en la fórmula de la pregunta 8.

El pico está en **cero** porque la campana del dibujo es suave, simétrica y **no oscila**. No hay un seno escondido que la desplace a otra frecuencia. Casi toda la energía es frecuencia baja.

Si la misma campana estuviera multiplicada por \(\mathrm{e}^{2\pi\mathrm{i} f_0 t}\) (o por un coseno de frecuencia \(f_0\)), el pico se **correría** a \(f_0\).

**Frase corta:** *Ancha ↔ flaca; sin oscilación, el espectro vive en \(f=0\).*

---

### 10. Completá la tabla de extremos.

| en tiempo \(t\) | en frecuencia \(f\) |
|---|---|
| gaussiana ancha | ? |
| gaussiana flaca | ? |
| constante (infinitamente ancha) | ? |
| \(\delta(t)\) (un click) | ? |

**Tu respuesta:**


**Respuesta correcta:**

| en tiempo \(t\) | en frecuencia \(f\) |
|---|---|
| gaussiana ancha | gaussiana finísima |
| gaussiana flaca | gaussiana ancha |
| constante | \(\delta(f)\) |
| \(\delta(t)\) | constante (todas las frecuencias) |

Misma historia: cuanto más “tirada” está una, más “apretada” está la otra. El delta y la constante son el límite.

**Frase corta:** *Lo ancho de un lado es lo flaco del otro; constante ↔ delta.*

---

### 11. ¿Fourier de un rectángulo? ¿Por qué no es el dibujo de la clase?

Si \(g\) es un pulso rectangular (1 en un intervalo, 0 afuera), ¿qué forma tiene \(\hat g\)? ¿Por qué el profesor dibujó campanas y no eso?

**Tu respuesta:**


**Respuesta correcta:**  
Rectángulo \(\leftrightarrow\) **sinc** (\(\sin(\omega)/\omega\)), con lóbulos laterales.  
No es el dibujo: ahí las dos curvas son campanas, sin oscilaciones. Eso delata **gaussiana ↔ gaussiana**, no rect ↔ sinc.

**Frase corta:** *Rect ↔ sinc; campana ↔ campana.*

---

### 12. Una en palabras, sin fórmulas.

“Una señal muy suave y larga en el tiempo tiene espectro… ¿por qué?”  
Contestá como si te lo preguntaran oral, 20 segundos.

**Tu respuesta:**


**Respuesta correcta:**  
Espectro **estrecho, concentrado en frecuencias bajas**.  
Suave + larga = casi no cambia, no tiene oscilaciones rápidas → no necesita frecuencias altas. Fourier pone esa energía cerca de \(f=0\), en un pico fino.

(La gaussiana es el ejemplo limpio de esa frase.)

**Frase corta:** *Suave y ancha en \(t\) = estrecha y baja en \(f\).*

---

## Autochequeo (sí / no, sin mirar arriba)

Escribí sí o no, después contrastá.

1. \(\mathrm{Cov}(F,G)=\mathbb{E}[FG]\) siempre.  
2. \(\langle F,G\rangle_{\mathrm{cov}}=\langle F-\mathbb{E}F,\ G-\mathbb{E}G\rangle_{L^2}\).  
3. \(\mathrm{Cov}(F,G)=0\) implica independencia.  
4. \(\mathrm{Cov}(F+c,G)=\mathrm{Cov}(F,G)\).  
5. La transformada de \(\mathrm{e}^{-\pi t^2}\) es \(\mathrm{e}^{-\pi f^2}\).  
6. Gaussiana ancha en \(t\) \(\Rightarrow\) gaussiana ancha en \(f\).  
7. El pico del dibujo está en \(f=0\) porque la campana no oscila.  
8. \(\mathcal{F}\{1\}=\delta\) y \(\mathcal{F}\{\delta\}=1\) (salvo convención de constantes \(2\pi\)).

**Clave:** 1 no · 2 sí · 3 no · 4 sí · 5 sí · 6 no (es flaca) · 7 sí · 8 sí.

Si fallaste 1–4, repasá la sección A. Si fallaste 5–8, la B.
