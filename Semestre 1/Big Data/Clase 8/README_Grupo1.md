# Proyecto Final — Grupo 1 (Big Data / UP MIA)

## Estructura de la carpeta

| Carpeta | Contenido |
|---------|-----------|
| `entregables/` | Entrega final: notebook v3, paper PDF, presentación (≤10 slides) |
| `notebooks/` | Código de trabajo: v4 clean, v2, scaffolds anteriores |
| `enunciado/` | PDF del enunciado, presentación de clase, `Formato_Investigadores.doc` |
| `notas/` | Borrador del paper y análisis de resultados |
| `data/` | CSV + Parquet locales (**no van a git**; ~3 GB) |

## Consultas (Grupo 1)
- **C4** Hotspots espaciales (común)
- **C1** Filtro temporal + distribución horaria
- **C2** Condiciones contextuales más frecuentes
- **C6** Autopistas críticas + tiempo de despeje
- **C7** Impacto de infraestructura en severidad
- **Consigna 6** Clasificación `Severity >= 3` (RandomForest, Spark MLlib)

## Dataset
Fuente oficial: `data/US_Accidents_March23.csv`  
Drive file id: `1og_Vx42nvTsTtSWYunyT7kCDw5YFTGX7`  
Carpeta curso: https://drive.google.com/drive/folders/151ADwMVgbzx9ZQ0FHKbXrixuEMWnq75q

## Cómo ejecutar (Google Colab = medición oficial)

1. Abrir `entregables/Grupo1_bigdata_v3(final).ipynb` (o `notebooks/Grupo1_bigdata_v4_clean.ipynb` para la versión reordenada).
2. `Runtime → Run all`.
3. Montar Drive cuando lo pida. El notebook:
   - descarga el CSV por **file id** si hace falta;
   - escribe **Parquet** en Drive/`data/us_accidents_grupo1.parquet`;
   - guarda gráficos/tablas en Drive/`results/`.
4. Anotar vCPU, RAM y versiones impresas al inicio (van al paper).
5. Benchmark: **warm-up + mediana de 3** corridas por consulta/motor.

### Rutas Drive reconocidas
- `MyDrive/Clase 8`
- `MyDrive/Universidad Palermo/Semestre 1/Big Data/Clase 8`
- `MyDrive/Big Data/Clase 8`
- o crea `MyDrive/MIA_BigData_Clase8_Grupo1`

## Local (solo desarrollo)
```bash
source ../venv/bin/activate
# CSV/Parquet en Clase 8/data/
```
Los números del paper/slides deben salir de **Colab** (y el M4 del paper); no hace falta re-medir en este PC.

## Entregables
1. Artículo: `entregables/paper_grupo1_v3.pdf` (plantilla en `enunciado/Formato_Investigadores.doc`)
2. Presentación: `entregables/presentacion_grupo1_v3.pdf` (≤ 10 slides)
3. Notebook: `entregables/Grupo1_bigdata_v3(final).ipynb` + `results/` en Drive
