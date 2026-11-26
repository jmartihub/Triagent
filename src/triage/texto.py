"""Representación del texto de los tickets, compartida por todos los clasificadores.

- normalizar: minúsculas y sin tildes (los estudiantes escriben con y sin ellas).
- marcar_negaciones: las palabras que siguen a una negación llevan el prefijo "neg_", así
  "no tengo otro computador" y "uso otro computador" se representan distinto (técnica
  clásica de alcance de la negación en análisis de sentimiento).
- vectorizador: TF-IDF de palabras (1 a 3, con negación marcada) + n-gramas de letras
  (3 a 5, robustos a errores de tipeo).
"""

import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

NEGADORES = {"no", "sin", "ni", "tampoco", "nunca", "jamas", "ningun", "ninguna", "ninguno", "nada", "nadie"}
ALCANCE_NEGACION = 3
_TOKEN = re.compile(r"\w+|[.,;:!?]")


def normalizar(texto: str) -> str:
    norm = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in norm if unicodedata.category(c) != "Mn").lower()


def marcar_negaciones(texto: str) -> str:
    """'no tengo otro pc, uso el cel' -> 'no neg_tengo neg_otro neg_pc , uso el cel'."""
    salida, restantes = [], 0
    for token in _TOKEN.findall(normalizar(texto)):
        if token in ".,;:!?":
            restantes = 0
            salida.append(token)
        elif token in NEGADORES:
            restantes = ALCANCE_NEGACION
            salida.append(token)
        elif restantes:
            salida.append("neg_" + token)
            restantes -= 1
        else:
            salida.append(token)
    return " ".join(salida)


def marcar_lote(textos):
    return [marcar_negaciones(t) for t in textos]


def vectorizador() -> FeatureUnion:
    palabras = Pipeline([
        ("negacion", FunctionTransformer(marcar_lote)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
    ])
    letras = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                             sublinear_tf=True, strip_accents="unicode")
    return FeatureUnion([("palabras", palabras), ("letras", letras)])
