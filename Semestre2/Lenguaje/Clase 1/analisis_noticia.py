#!/usr/bin/env python3
"""Análisis NLP clásico de la noticia del campus (Plan Sombra).

Pipeline deliberadamente transparente: tokenización, frecuencias,
marcadores discursivos, citas, entidades por patrones y polaridad
léxica por actor. Sin librerías externas, para poder explicar cada paso.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXTO = (ROOT / "noticia.txt").read_text(encoding="utf-8").strip()

STOPWORDS = {
    "a", "al", "algo", "ante", "antes", "como", "con", "contra", "cuando",
    "de", "del", "desde", "donde", "durante", "e", "el", "en", "entre",
    "es", "esa", "ese", "eso", "esta", "este", "esto", "ha", "han", "la",
    "las", "lo", "los", "mas", "más", "me", "mi", "mientras", "muy", "no",
    "o", "para", "pero", "por", "porque", "que", "se", "si", "sin", "su",
    "sus", "tambien", "también", "un", "una", "unas", "unos", "y", "ya",
    "sera", "será", "seran", "serán", "fue", "son", "sobre", "todavia",
    "todavía", "ademas", "además",
}

DISCURSO = {
    "contraste": ["sin embargo", "en cambio", "mientras que", "pero", "aunque"],
    "causa": ["por eso", "por lo tanto", "porque"],
    "adicion": ["además", "por su parte"],
    "tiempo": ["antes de", "todavía"],
}

POLARIDAD = {
    "necesaria": 1,
    "beneficio": 1,
    "valioso": 1,
    "mejora": 1,
    "prometedor": 1,
    "beneficios": 1,
    "equitativos": 1,
    "publico": 1,
    "público": 1,
    "gratuito": 1,
    "mejores": 1,
    "independiente": 1,
    "escaso": -1,
    "faltan": -1,
    "reclaman": -1,
    "milagrosa": -1,
    "preliminar": -1,
    "advirtio": -1,
    "advirtió": -1,
    "gradual": 0,
}

# Variantes ya sin tilde: se buscan sobre el texto normalizado.
# Si se buscan las formas con tilde sobre texto NFD, Benítez y Río Azul
# desaparecen (un error real del primer pase).
ACTORES = {
    "Municipalidad / gobierno": [
        r"municipalidad de puerto del sauce",
        r"\bgobierno\b",
    ],
    "Lucía Benítez": [r"lucia benitez", r"\bbenitez\b", r"intendenta"],
    "Cooperativa Horizonte": [r"cooperativa horizonte"],
    "Martín Rojas": [r"martin rojas", r"su presidente"],
    "Ana Torres": [r"ana torres", r"\btorres\b", r"la investigadora", r"investigadora"],
    "Universidad del Río Azul": [r"universidad del rio azul"],
    "Comerciantes locales": [r"comerciantes locales"],
}


def normalizar(texto: str) -> str:
    nfd = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def oraciones(texto: str) -> list[str]:
    partes = re.split(r"(?<=[\.\!\?])\s+", texto.replace("\n\n", " ").replace("\n", " "))
    return [p.strip() for p in partes if p.strip()]


def tokens(texto: str) -> list[str]:
    return re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+", texto)


def extraer_citas(texto: str) -> list[dict]:
    patrones = [
        (r"«([^»]+)»", "angular"),
        (r"“([^”]+)”", "curvas"),
        (r'"([^"]+)"', "rectas"),
    ]
    citas = []
    for patron, estilo in patrones:
        for match in re.finditer(patron, texto):
            fragmento = match.group(1).strip()
            ventana = texto[max(0, match.start() - 80) : match.end() + 80]
            citas.append(
                {
                    "texto": fragmento,
                    "estilo": estilo,
                    "posicion": match.start(),
                    "contexto": re.sub(r"\s+", " ", ventana).strip(),
                }
            )
    citas.sort(key=lambda c: c["posicion"])
    return citas


def atribuir_cita(contexto: str) -> str:
    ctx = normalizar(contexto)
    reglas = [
        ("lucia benitez", "Lucía Benítez"),
        ("benitez", "Lucía Benítez"),
        ("intendenta", "Lucía Benítez"),
        ("martin rojas", "Martín Rojas"),
        ("presidente", "Martín Rojas"),
        ("ana torres", "Ana Torres"),
        ("torres", "Ana Torres"),
        ("investigadora", "Ana Torres"),
    ]
    for clave, actor in reglas:
        if clave in ctx:
            return actor
    if "milagrosa" in ctx:
        return "Narrador (comillas irónicas)"
    return "Sin atribución automática"


def entidades(texto: str) -> dict[str, list[str]]:
    personas = re.findall(r"\b(?:Lucía Benítez|Benítez|Martín Rojas|Ana Torres|Torres)\b", texto)
    organizaciones = re.findall(
        r"\b(?:Municipalidad de Puerto del Sauce|Cooperativa Horizonte|"
        r"Universidad del Río Azul|gobierno)\b",
        texto,
    )
    lugares = re.findall(r"\b(?:Puerto del Sauce|Río Azul)\b", texto)
    fechas = re.findall(r"\b\d{1,2} de [a-z]+ de \d{4}\b", texto, flags=re.I)
    cantidades = re.findall(
        r"\b(?:120 millones de pesos|seis meses|dos plazas|tres escuelas)\b",
        texto,
        flags=re.I,
    )
    programas = re.findall(r"“Plan Sombra”|Plan Sombra", texto)
    return {
        "personas": sorted(set(personas)),
        "organizaciones": sorted(set(organizaciones)),
        "lugares": sorted(set(lugares)),
        "fechas": fechas,
        "cantidades": cantidades,
        "programas": sorted(set(programas)),
    }


def menciones_actor(texto: str) -> dict[str, dict]:
    """Cuenta menciones y deja visible el overcount por alias (correferencia)."""
    norm = normalizar(texto)
    conteo = {}
    for actor, patrones in ACTORES.items():
        por_alias = {}
        spans = []
        for patron in patrones:
            hits = list(re.finditer(patron, norm))
            por_alias[patron] = len(hits)
            spans.extend((m.start(), m.end()) for m in hits)
        spans.sort()
        unicos = []
        for start, end in spans:
            if unicos and start < unicos[-1][1]:
                unicos[-1] = (unicos[-1][0], max(unicos[-1][1], end))
            else:
                unicos.append((start, end))
        conteo[actor] = {
            "crudo_suma_alias": sum(por_alias.values()),
            "spans_unicos": len(unicos),
            "por_alias": por_alias,
        }
    return conteo


def polaridad_fragmento(texto: str) -> dict:
    toks = [t.lower() for t in tokens(texto)]
    hits = []
    score = 0
    for tok in toks:
        if tok in POLARIDAD:
            valor = POLARIDAD[tok]
            score += valor
            hits.append({"token": tok, "valor": valor})
    if score > 0:
        etiqueta = "positivo"
    elif score < 0:
        etiqueta = "negativo"
    else:
        etiqueta = "mixto / neutro"
    return {"score": score, "etiqueta": etiqueta, "hits": hits}


def polaridad_por_oracion(sents: list[str]) -> list[dict]:
    filas = []
    for i, sent in enumerate(sents, start=1):
        pol = polaridad_fragmento(sent)
        filas.append(
            {
                "n": i,
                "oracion": sent,
                "score": pol["score"],
                "etiqueta": pol["etiqueta"],
                "hits": pol["hits"],
            }
        )
    return filas


def posturas() -> list[dict]:
    return [
        {
            "actor": "Lucía Benítez",
            "rol": "Intendenta",
            "postura": "Defiende el plan: necesario, gradual, con informe público.",
            "demanda": "Ejecutar Plan Sombra; publicar informe final gratis.",
            "tono_lexico": "positivo condicionado",
        },
        {
            "actor": "Municipalidad / gobierno",
            "rol": "Emisor institucional",
            "postura": "Destaca rapidez del anuncio y contrata auditores antes de ampliar.",
            "demanda": "Avanzar la etapa inicial (120 M, 6 meses).",
            "tono_lexico": "institucional / defensivo",
        },
        {
            "actor": "Martín Rojas / Cooperativa Horizonte",
            "rol": "Oposición cívica",
            "postura": "Valora la sombra, critica el presupuesto y pide control previo.",
            "demanda": "Evaluación ambiental independiente antes de firmar contratos.",
            "tono_lexico": "mixto concesivo",
        },
        {
            "actor": "Ana Torres",
            "rol": "Experta académica",
            "postura": "Ensayo previo prometedor, pero preliminar y sin datos de mantenimiento.",
            "demanda": "Beneficios equitativos y más evidencia.",
            "tono_lexico": "cautela epistemológica (no es rechazo)",
        },
        {
            "actor": "Comerciantes locales",
            "rol": "Vecinos / economía local",
            "postura": "El anuncio no cubre su reclamo inmediato.",
            "demanda": "Veredas seguras.",
            "tono_lexico": "queja puntual",
        },
    ]


def hechos() -> list[dict]:
    return [
        {"campo": "Fecha del anuncio", "valor": "18 de octubre de 2026", "tipo": "hecho"},
        {"campo": "Programa", "valor": "Plan Sombra", "tipo": "hecho"},
        {"campo": "Alcance", "valor": "2 plazas nuevas + 3 escuelas públicas", "tipo": "hecho"},
        {"campo": "Presupuesto etapa 1", "valor": "120 millones de pesos", "tipo": "hecho"},
        {"campo": "Duración etapa 1", "valor": "6 meses", "tipo": "hecho"},
        {"campo": "Medidas anunciadas", "valor": "Árboles y refugios", "tipo": "hecho"},
        {"campo": "Condición de ampliación", "valor": "Auditores externos + informe público", "tipo": "compromiso"},
        {"campo": "Pedido Cooperativa", "valor": "Revisión antes de firmar contratos", "tipo": "demanda"},
        {"campo": "Pedido comerciantes", "valor": "Veredas seguras", "tipo": "demanda"},
        {"campo": "Límite del narrador", "valor": "No es «milagrosa»; requiere mantenimiento", "tipo": "marco"},
    ]


def analisis_posibles() -> list[dict]:
    return [
        {
            "tarea": "Clasificación de postura / sentimiento por actor",
            "pregunta": "¿Quién apoya, condiciona o se opone al plan?",
            "metodo": "Léxico + reglas de atribución; luego un clasificador si hay más notas",
            "dificultad": "Alta: una misma oración mezcla apoyo y crítica",
        },
        {
            "tarea": "Extracción de información (IE)",
            "pregunta": "¿Qué se anunció, cuánto cuesta, quién lo dijo y bajo qué condición?",
            "metodo": "Patrones + NER + relaciones (actor–predicado–objeto)",
            "dificultad": "Media: números y fechas son fáciles; condiciones temporales no",
        },
        {
            "tarea": "Atribución de citas y correferencia",
            "pregunta": "¿Qué comillas corresponden a qué persona?",
            "metodo": "Reglas de verbo de habla + ventana; resolver Benítez = intendenta",
            "dificultad": "Alta: tres estilos de comillas y anáforas",
        },
        {
            "tarea": "Análisis de discurso / argumentación",
            "pregunta": "¿Cómo se organiza el contraste entre anuncio, crítica y evidencia?",
            "metodo": "Marcadores (sin embargo, en cambio, por eso) + grafo de argumentos",
            "dificultad": "Alta: el narrador también toma posición",
        },
        {
            "tarea": "Resumen extractivo o abstractivo",
            "pregunta": "¿Se puede condensar sin borrar el disenso?",
            "metodo": "Oraciones con entidades + contraste; o un LLM con restricción de fidelidad",
            "dificultad": "Alta: un resumen “positivo” falsearía la noticia",
        },
        {
            "tarea": "Búsqueda / recuperación sobre un corpus",
            "pregunta": "Si hubiera 200 notas, ¿recuperamos las que piden auditoría previa?",
            "metodo": "TF-IDF o embeddings + consulta “evaluación independiente”",
            "dificultad": "Baja en 1 texto; el valor aparece al escalar",
        },
    ]


def problemas_no_triviales() -> list[dict]:
    return [
        {
            "problema": "Una polaridad de documento es engañosa",
            "por_que": "Hay apoyo, concesión, cautela científica y queja vecinal en el mismo texto.",
            "implicancia": "Hay que puntuar por actor y por cláusula, no un único label positivo/negativo.",
        },
        {
            "problema": "Concesión dentro de la cita",
            "por_que": "Rojas dice que el beneficio es valioso aunque el presupuesto es escaso.",
            "implicancia": "Un bag-of-words suma +1 y −1 y declara “neutro”, perdiendo la estructura aunque.",
        },
        {
            "problema": "Cautela ≠ rechazo",
            "por_que": "Torres usa prometedor + preliminar + faltan datos + advirtió.",
            "implicancia": "Un léxico marca advirtió como negativo; su rol es exigir evidencia, no oponerse al plan.",
        },
        {
            "problema": "Comillas irónicas (scare quotes)",
            "por_que": "«milagrosa» no es una cita de un actor; el narrador marca escepticismo.",
            "implicancia": "Atribuir esa cita a Benítez o a Torres sería un error de IE.",
        },
        {
            "problema": "Correferencia y alias",
            "por_que": "intendenta / Lucía Benítez / Benítez; Su presidente / Martín Rojas; la investigadora / Torres.",
            "implicancia": "Sin resolución de correferencia se inflan o se parten las menciones.",
        },
        {
            "problema": "Orden temporal de las obligaciones",
            "por_que": "El municipio audita antes de ampliar; la cooperativa quiere revisión antes de firmar.",
            "implicancia": "No es el mismo “antes”: hay que extraer el ancla temporal de cada verbo.",
        },
        {
            "problema": "Entidades fuera de gazetteer",
            "por_que": "Puerto del Sauce y Río Azul son nombres construidos para la actividad.",
            "implicancia": "Un NER entrenado en noticias reales puede fallar; los patrones locales son más honestos aquí.",
        },
        {
            "problema": "Evaluación sin gold standard",
            "por_que": "No hay etiquetas humanas de postura ni de entidades.",
            "implicancia": "Hay que definir criterio (acuerdo entre anotadores, rúbrica) antes de elegir modelo.",
        },
    ]


def main() -> None:
    sents = oraciones(TEXTO)
    toks = tokens(TEXTO)
    toks_norm = [normalizar(t) for t in toks]
    contenidos = [t for t in toks_norm if t not in STOPWORDS and not t.isdigit() and len(t) > 2]
    freq = Counter(contenidos).most_common(12)
    citas = extraer_citas(TEXTO)
    for cita in citas:
        cita["atribucion"] = atribuir_cita(cita["contexto"])
        cita["polaridad"] = polaridad_fragmento(cita["texto"])

    marcadores = []
    norm_texto = normalizar(TEXTO)
    for tipo, lista in DISCURSO.items():
        for marca in lista:
            n = len(re.findall(re.escape(normalizar(marca)), norm_texto))
            if n:
                marcadores.append({"tipo": tipo, "marca": marca, "n": n})

    resultado = {
        "metricas": {
            "caracteres": len(TEXTO),
            "oraciones": len(sents),
            "tokens": len(toks),
            "tipos": len(set(toks_norm)),
            "citas": len(citas),
            "actores_detectados": sum(
                1 for n in menciones_actor(TEXTO).values() if n["spans_unicos"]
            ),
        },
        "frecuencias": [{"token": w, "n": n} for w, n in freq],
        "entidades": entidades(TEXTO),
        "menciones_actor": menciones_actor(TEXTO),
        "citas": citas,
        "marcadores": marcadores,
        "polaridad_oraciones": polaridad_por_oracion(sents),
        "hechos": hechos(),
        "posturas": posturas(),
        "analisis_posibles": analisis_posibles(),
        "problemas": problemas_no_triviales(),
        "eleccion": {
            "analisis": "Extracción de hechos + posturas por actor + polaridad léxica por oración/cita",
            "herramientas": "Python 3, expresiones regulares, léxico mínimo, reglas de atribución",
            "por_que": (
                "El texto es corto, argumentativo y multi-voz. Un LLM resumiría bien, "
                "pero ocultaría dónde falla el pipeline. Los métodos clásicos hacen "
                "visibles los problemas no triviales (concesión, scare quotes, correferencia)."
            ),
        },
        "conclusiones": [
            "El texto no tiene un único sentimiento: hay anuncio institucional, apoyo condicionado, crítica presupuestaria, cautela científica y reclamo vecinal.",
            "Los hechos extraíbles (fecha, monto, alcance, duración) son la parte fácil; lo difícil es quién exige qué condición y en qué momento.",
            "Una polaridad léxica sirve como baseline, no como conclusión: Torres queda teñida de negativo por advirtió y preliminar, aunque no rechaza el plan.",
            "Primero se define la tarea (postura por actor, no sentimiento de documento) y el criterio de acierto; después se elige la herramienta.",
            "Para un corpus periodístico mayor, este mismo esquema escala: IE de compromisos + grafo de actores + evaluación con anotación.",
        ],
    }

    salida = ROOT / "resultados_analisis.json"
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultado["metricas"], ensure_ascii=False, indent=2))
    print(f"\nEscrito: {salida}")


if __name__ == "__main__":
    main()
