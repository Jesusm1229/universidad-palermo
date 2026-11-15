# Análisis de resultados — Grupo 1 (US Accidents)

**Fuente:** `proyecto_final_grupo1_runned.ipynb` (Google Colab)  
**Fecha de corrida:** sesión Colab con outputs guardados  
**Entorno oficial de medición**

| Ítem | Valor |
|------|--------|
| Runtime | Google Colab |
| Python / Pandas / Spark | 3.13.15 / 2.2.3 / 4.0.4 |
| CPUs lógicos | **2** |
| RAM | **13.6 GB** total (~5–6 GB disponibles al inicio) |
| Filas | **7,728,394** |
| Particiones Spark | 4 (`shuffle.partitions` = 8) |
| Benchmark | warm-up + **mediana de 3** corridas |
| Persistencia | Drive `MIA_BigData_Clase8_Grupo1/data` y `.../results` |

**Estado de la corrida:** completó carga + C1, C2, C4, C6 y **C7 Pandas**.  
**No ejecutaron** en este archivo: C7 Spark, tabla final de benchmark, Consigna 6 (ML) ni el resumen. Hay que **Run** esas celdas (o Runtime → Run all desde C7 Spark) para cerrar el entregable.

---

## 1. Tiempos de carga (fuera del Speedup)

| Etapa | Tiempo |
|-------|--------|
| CSV → Parquet (1ª vez, a Drive) | 167.4 s |
| Spark `read` + `cache` + `count` | 72.1 s |
| Pandas `read_parquet` | 23.7 s |
| Parse timestamps Pandas | 0.17 s |

NaT en `Start_Time` / `End_Time`: **0** (parseo OK).  
Plan C1 (`explain`): `InMemoryTableScan` → Filter → Project(hour) → HashAggregate + Exchange — confirma lazy evaluation + Catalyst sobre datos cacheados.

---

## 2. Benchmark de consultas (medianas)

Speedup = mediana(Pandas) / mediana(Spark).  
**> 1** ⇒ Spark más rápido; **< 1** ⇒ Pandas más rápido.

| Consulta | Pandas (s) | Spark (s) | Speedup | Runs Pandas | Runs Spark | CHECK |
|----------|------------|-----------|---------|-------------|------------|-------|
| **C1** | 0.405 | 1.826 | **0.22×** | 0.405 / 0.474 / 0.389 | 1.826 / 1.616 / 2.053 | n y top-3 OK |
| **C2** | 15.839 | 4.049 | **3.91×** | 18.657 / 15.785 / 15.839 | 4.049 / 3.877 / 5.364 | líder OK |
| **C4** | 2.414 | 17.840 | **0.14×** | 2.597 / 2.414 / 2.386 | 18.207 / 17.744 / 17.840 | scores OK |
| **C6** | 5.430 | 3.752 | **1.45×** | 5.430 / 6.574 / 4.297 | 5.524 / 3.566 / 3.752 | top-10 OK |
| **C7** | *(Pandas OK; Spark no corrido)* | — | — | — | — | pendiente |

RAM proceso tras consultas ≈ **3.1–3.2 GB**; sistema ~7.7–8.7 / 13.6 GB.

### Lectura del Speedup

1. **C1 y C4 (Speedup &lt; 1):** en 2 vCPU, el overhead de Spark (plan, tasks, JVM) supera a Pandas cuando el trabajo es “simple” y los datos ya están en RAM. No es un error de implementación: es el límite del mononodo chico.
2. **C2 (Speedup ≈ 3.9×):** muchas columnas derivadas + `groupby` multi-clave; aquí Spark gana claramente frente a Pandas.
3. **C6 (Speedup ≈ 1.45×):** regex + filtro Severity≥3 + agregación — Spark algo mejor; runs Spark más variables en la 1ª repetición (5.5 s) y luego ~3.6–3.8 s (efecto warm cache).
4. **Patrón general:** en Colab 2 núcleos, Spark **no siempre** gana; el valor del experimento es mostrar **cuándo** conviene cada motor y argumentar Catalyst / particionado / overhead.

---

## 3. Hallazgos analíticos por consulta

### C1 — Filtro temporal y distribución horaria

- Ventana 2021-01-01 … 2022-12-31: **3,326,205** eventos (Pandas = Spark).
- Horas pico: **16, 17, 15** (tarde), luego 7 y 14 — patrón rush hour.
- Equivalencia total: OK.

### C2 — Condiciones más comunes

- Combinación líder (ambos motores):  
  **Tarde + Fair + visibilidad alta (&gt;6 mi) + sin Traffic_Signal/Junction** → **892,754** siniestros.
- El top 10 está dominado por clima “bueno/claro” y alta visibilidad: el volumen base del dataset no está concentrado en tormentas.
- Equivalencia líder: OK.

### C4 — Hotspots (score = n + 3·graves, celda ~2 km)

| Rank | Centro (lat, lng) | State* | n_total | n_grave | score |
|------|-------------------|--------|---------|---------|-------|
| 1 | 40.851, -73.935 | NY | 5,555 | 2,118 | **11,909** |
| 2 | 33.741, -84.393 | GA | 3,792 | 2,362 | 10,878 |
| 3 | 33.795, -84.393 | GA | 3,905 | 2,228 | 10,589 |
| 4 | 34.155, -118.467 | CA | 5,133 | 1,519 | 9,690 |
| 5 | 33.921, -118.287 | CA | 4,258 | 1,707 | 9,379 |

\*State = etiqueta auxiliar (`first`), no entra al score.

- Scores idénticos Pandas/Spark: OK.
- Ranks 2–3 (GA) son celdas vecinas del mismo foco metropolitano — limitación conocida del grid (posible partición de un hotspot).
- Spark mucho más lento aquí (agregación espacial + shuffle en 2 cores).

### C6 — Autopistas críticas + despeje

Top 10 (conteo Severity≥3; despeje medio solo con duración en [0, 24 h]):

| Highway | n_graves | clear_avg_min |
|---------|----------|---------------|
| I-95 | 62,206 | 75.6 |
| I-10 | 43,915 | 65.7 |
| I-5 | 38,877 | 67.0 |
| I-80 | 31,135 | 71.3 |
| I-75 | 29,478 | 80.4 |
| I-405 | 20,284 | 60.4 |
| I-70 | 17,073 | 92.1 |
| I-90 | 16,234 | 81.0 |
| I-40 | 15,050 | 80.0 |
| I-94 | 14,898 | 89.9 |

- Ranking idéntico en ambos motores; top1 n = 62,206 OK.
- I-95 lidera en volumen; I-70 / I-94 tienen despeje medio más alto (~90 min) entre el top.

### C7 — Infraestructura vs severidad (solo Pandas en esta corrida)

| Elemento | Sev. presente | Sev. ausente | Delta | Prevalencia |
|----------|---------------|--------------|-------|-------------|
| Junction | 2.30 | 2.21 | **+0.093** | 7.4% |
| Railway | 2.16 | 2.21 | -0.054 | 0.9% |
| Stop | 2.08 | 2.22 | -0.140 | 2.8% |
| Traffic_Signal | 2.09 | 2.23 | -0.144 | 14.8% |
| Roundabout | 2.07 | 2.21 | -0.144 | ~0.003% |
| Crossing | 2.06 | 2.23 | **-0.167** | 11.3% |

- Solo **Junction** asocia severidad media *mayor* cuando está presente.
- Crossing / Signal / Stop / Roundabout: severidad media *menor* con el elemento (a menudo zonas urbanas más controladas; Severity = impacto en tráfico, no lesiones).
- Roundabout es rarísimo (249 filas): interpretar con cuidado.
- **Pendiente:** repetir en Spark y CHECK de deltas.

---

## 4. Revisión de calidad (esta corrida)

| Criterio | Estado |
|----------|--------|
| Equivalencia Pandas ↔ Spark (C1–C6) | **OK** en todos los CHECKs |
| Mediana de 3 + runs impresos | **OK** |
| RAM documentada | **OK** (snapshots) |
| `.explain()` / particiones | **OK** |
| Parquet + results en Drive | **OK** (ruta `MIA_BigData_Clase8_Grupo1`) |
| C7 Spark + tabla bench + ML | **Faltan outputs** |
| Speedup &lt; 1 en C1/C4 | Esperable en Colab 2 vCPU; explicar en paper |

### Para el paper / slides (con lo ya medido)

- Tabla Speedup parcial: C1 0.22×, C2 3.91×, C4 0.14×, C6 1.45×.
- Mensaje de arquitectura: *en mononodo pequeño, Spark gana en agregaciones costosas (C2, C6) y pierde en consultas ligeras o con shuffle caro mal amortizado (C1, C4).*
- Hallazgos: pico 16h; contexto “Fair + alta vis”; hotspots NY/GA/CA; I-95; Junction único delta positivo.

### Próximo paso operativo

1. En Colab, ejecutar desde la celda **C7 Spark** hasta el final (o Run all si el Parquet ya está en Drive — reutilizará sin rematerializar CSV).  
2. Pegar/guardar outputs de C7, benchmark y Consigna 6.  
3. Actualizar este MD con Speedup C7 y métricas ML (ROC-AUC, P/R clase 1, confusión).

---

*Generado a partir de los outputs de `proyecto_final_grupo1_runned.ipynb`.*
