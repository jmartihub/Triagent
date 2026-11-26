"""Los bancos del generador no deben copiar texto de los conjuntos escritos a mano.

Si una frase del banco comparte 5 palabras seguidas con un ticket de validación o de
prueba, el modelo podría "reconocer" ese ticket en vez de generalizar, y la métrica
quedaría inflada. Esta prueba revisa todas las frases del banco (con sus marcadores
expandidos) contra data/gold_holdout.csv y data/gold_prueba.csv.
"""

import csv
import itertools
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from triage import banks  # noqa: E402
from triage.factor_model import normalizar  # noqa: E402

N = 5
CONJUNTOS_PROTEGIDOS = ("gold_holdout", "gold_prueba")
# Marcadores de banks.py -> lista de valores con que se expanden.
VALORES = {
    "evento": banks.EVENTOS, "tramite": banks.TRAMITES, "tramite_inf": banks.TRAMITES_INF,
    "recurso": banks.RECURSOS, "grupo": banks.GRUPOS, "institucion": banks.GRUPOS_INSTITUCIONALES,
    "accion": banks.ACCIONES, "h": banks.HORAS, "dia": banks.DIAS, "n": ["15"], "d": ["3"],
}


def ngramas(texto, n=N):
    palabras = re.findall(r"\w+", normalizar(texto))
    return {" ".join(palabras[i:i + n]) for i in range(len(palabras) - n + 1)}


def expandir(frase):
    marcadores = sorted({m.lower() for m in re.findall(r"\{(\w+)\}", frase)})
    if not marcadores:
        return [frase]
    resultado = []
    for combinacion in itertools.product(*(VALORES[m] for m in marcadores)):
        valores = dict(zip(marcadores, combinacion))
        valores.update({m.capitalize(): v.capitalize() for m, v in valores.items()})
        resultado.append(frase.format(**valores))
    return resultado


def frases_del_banco():
    for claves in banks.SINTOMAS.values():
        for lista in claves.values():
            yield from lista
    for bloque in (banks.ALCANCE, banks.BLOQUEO, banks.PLAZO, banks.ALTERNATIVA):
        for lista in bloque.values():
            yield from lista
    yield from banks.RESUELTO


def coincidencias():
    protegidos = set()
    for nombre in CONJUNTOS_PROTEGIDOS:
        with (RAIZ / "data" / f"{nombre}.csv").open(encoding="utf-8", newline="") as archivo:
            for fila in csv.DictReader(archivo):
                protegidos |= ngramas(f"{fila['asunto']} {fila['descripcion']}")
    hallazgos = {}
    for frase in frases_del_banco():
        comunes = set().union(*(ngramas(variante) for variante in expandir(frase))) & protegidos
        if comunes:
            hallazgos[frase] = sorted(comunes)
    return hallazgos


def test_bancos_sin_frases_de_los_conjuntos_de_evaluacion():
    hallazgos = coincidencias()
    assert not hallazgos, "Frases del banco que copian 5+ palabras de un gold:\n" + "\n".join(
        f"  {frase!r}: {comunes[:3]}" for frase, comunes in hallazgos.items())


if __name__ == "__main__":
    for frase, comunes in coincidencias().items():
        print(f"{frase!r}: {comunes[:4]}")
