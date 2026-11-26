"""Inferencia probabilística de la urgencia sobre los mundos posibles de factores.

La percepción no entrega un valor seguro por factor sino una distribución
(p. ej. bloquea: sí 0,83 / no 0,17). En lugar de quedarse con el valor más probable de cada
factor y descartar la duda, el agente razona sobre todos los "mundos posibles":

    mundo = (tipo, alcance, bloquea, plazo, alternativa)    -> 2·3·2·3·2 = 72 mundos
    P(mundo) = Π P(factor = valor)                            (independencia entre factores)
    P(urgencia = u) = Σ P(mundo) para los mundos con rúbrica(mundo) = u

Restricción de dominio: una consulta (duda) es siempre individual; una pregunta no es un
incidente que afecte a un grupo.

Las frases explícitas de config/senales.yaml actúan como evidencia: multiplican la
probabilidad del valor que indican (actualización tipo Bayes con una verosimilitud fija) en
vez de reemplazar al modelo.

La distribución resultante se mezcla con la del clasificador directo de urgencia (MLP) y la
decisión final minimiza el costo esperado: subestimar un nivel cuesta 1,5 y sobreestimarlo 1,
y dejar un caso Crítico como Baja o Media tiene un costo adicional, porque es el error más caro.
"""

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .rubric import NIVELES, Factores, urgencia

FACTORES = ("tipo", "alcance", "bloquea", "plazo", "alternativa")

# Parámetros elegidos con los conjuntos de desarrollo (sintético, gold_manual, gold_holdout)
# con `python main.py ajustar` (reports/ajuste.json); gold_prueba no se usó para elegirlos.
FUERZA_FRASE = 12.0        # verosimilitud relativa del valor que indica una frase explícita
PESO_FACTORES = 0.8        # peso de la distribución por factores frente al MLP directo
COSTO_SUBESTIMAR = 1.5     # costo por nivel de subestimación (sobreestimar cuesta 1 por nivel)
COSTO_CRITICA_EXTRA = 2.0  # costo adicional por dejar una Crítica en Baja o Media
UMBRAL_REVISION = 0.5      # si P(urgencia decidida) < umbral -> revisión humana


@dataclass
class Mundo:
    factores: Dict[str, Any]
    probabilidad: float
    urgencia: str


@dataclass
class ResultadoInferencia:
    urgencia: str                              # decisión de costo mínimo
    probabilidad: float                        # P(urgencia decidida)
    distribucion: Dict[str, float]             # P(u) final (mezcla factores + MLP)
    distribucion_factores: Dict[str, float]    # P(u) solo por factores
    mundo_explicativo: Mundo                   # el mundo más probable con esa urgencia
    factores_ajustados: Dict[str, Dict[Any, float]]
    costo_esperado: Dict[str, float]


def ajustar_con_frases(
    distribuciones: Mapping[str, Mapping[Any, float]],
    evidencia_frases: Mapping[str, Any],
    fuerza: float = FUERZA_FRASE,
) -> Dict[str, Dict[Any, float]]:
    """Multiplica por `fuerza` la probabilidad del valor que indica una frase y normaliza."""
    ajustadas = {}
    for factor, dist in distribuciones.items():
        nueva = dict(dist)
        if factor in evidencia_frases and evidencia_frases[factor] in nueva:
            nueva[evidencia_frases[factor]] *= fuerza
        total = sum(nueva.values()) or 1.0
        ajustadas[factor] = {v: p / total for v, p in nueva.items()}
    return ajustadas


def enumerar_mundos(distribuciones: Mapping[str, Mapping[Any, float]]) -> List[Mundo]:
    mundos = []
    for valores in product(*(distribuciones[f].items() for f in FACTORES)):
        factores = {f: v for f, (v, _) in zip(FACTORES, valores)}
        prob = 1.0
        for _, p in valores:
            prob *= p
        if prob <= 0:
            continue
        if factores["tipo"] == "duda":
            # Restricción de dominio: una consulta es individual (no es un incidente grupal).
            factores["alcance"] = "individual"
        u = urgencia(Factores(**factores))
        mundos.append(Mundo(factores, prob, u))
    return mundos


def distribucion_por_factores(mundos: List[Mundo]) -> Dict[str, float]:
    dist = {u: 0.0 for u in NIVELES}
    for m in mundos:
        dist[m.urgencia] += m.probabilidad
    total = sum(dist.values()) or 1.0
    return {u: p / total for u, p in dist.items()}


def matriz_costos(costo_subestimar: float = COSTO_SUBESTIMAR,
                  costo_critica: float = COSTO_CRITICA_EXTRA) -> Dict[Tuple[str, str], float]:
    """costo[(real, predicha)]."""
    costos = {}
    for i, real in enumerate(NIVELES):
        for j, pred in enumerate(NIVELES):
            if j < i:
                c = (i - j) * costo_subestimar
                if real == "Crítica" and pred in ("Baja", "Media"):
                    c += costo_critica
            else:
                c = float(j - i)
            costos[(real, pred)] = c
    return costos


def decidir(distribucion: Mapping[str, float], costos=None) -> Tuple[str, Dict[str, float]]:
    """Urgencia que minimiza el costo esperado y el costo esperado de cada opción."""
    costos = costos or matriz_costos()
    esperado = {
        pred: sum(distribucion.get(real, 0.0) * costos[(real, pred)] for real in NIVELES)
        for pred in NIVELES
    }
    return min(NIVELES, key=lambda u: (esperado[u], NIVELES.index(u))), esperado


def inferir(
    distribuciones: Mapping[str, Mapping[Any, float]],
    evidencia_frases: Optional[Mapping[str, Any]] = None,
    distribucion_ml: Optional[Mapping[str, float]] = None,
    fuerza: float = FUERZA_FRASE,
    peso_factores: float = PESO_FACTORES,
    costos=None,
) -> ResultadoInferencia:
    ajustadas = ajustar_con_frases(distribuciones, evidencia_frases or {}, fuerza)
    mundos = enumerar_mundos(ajustadas)
    p_factores = distribucion_por_factores(mundos)
    if distribucion_ml:
        mezcla = {u: peso_factores * p_factores[u] + (1 - peso_factores) * distribucion_ml.get(u, 0.0)
                  for u in NIVELES}
    else:
        mezcla = dict(p_factores)
    total = sum(mezcla.values()) or 1.0
    mezcla = {u: p / total for u, p in mezcla.items()}
    decision, esperado = decidir(mezcla, costos)
    candidatos = [m for m in mundos if m.urgencia == decision] or mundos
    explicativo = max(candidatos, key=lambda m: m.probabilidad)
    return ResultadoInferencia(
        urgencia=decision,
        probabilidad=mezcla[decision],
        distribucion=mezcla,
        distribucion_factores=p_factores,
        mundo_explicativo=explicativo,
        factores_ajustados=ajustadas,
        costo_esperado=esperado,
    )
