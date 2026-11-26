"""Ajuste de los parámetros de la inferencia probabilística con los conjuntos de DESARROLLO.

Se buscan, en una rejilla pequeña, la fuerza de las frases explícitas, el peso de los factores
frente al MLP y el costo de subestimar. Conjuntos usados: una muestra del sintético de prueba,
gold_manual y gold_holdout. **gold_prueba no se usa aquí**: es el conjunto final, congelado
antes de las mejoras, y solo se mide en `python main.py evaluar`.

Criterio: exactitud media en los tres conjuntos, con una penalización por cada punto de
Críticos subestimados (el error más caro). Los ganadores se copian a mano en inferencia.py
y quedan registrados en reports/ajuste.json.

Uso: python main.py ajustar
"""

from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from triage.agent import AgenteTriaje, MemoriaAgente  # noqa: E402
from triage.evaluate import cargar_conjuntos  # noqa: E402
from triage.inferencia import inferir, matriz_costos  # noqa: E402
from triage.train import subestima_critica  # noqa: E402

CONJUNTOS_DESARROLLO = ("sintetico_prueba", "gold_manual", "gold_holdout")
REJILLA = {
    "fuerza": (1.0, 3.0, 6.0, 12.0),
    "peso_factores": (0.6, 0.8, 1.0),
    "costo_subestimar": (1.0, 1.5, 2.0),
    "costo_critica": (0.0, 2.0),
}
PENALIZACION_CRITICOS = 0.5


def percepciones_de(df, agente):
    resultado = []
    for i, fila in df.iterrows():
        ticket = {"id": f"AJ_{i}", "formulario_elegido": fila["formulario_elegido"], "apoyo": fila["apoyo"],
                  "asunto": fila["asunto"], "descripcion": fila["descripcion"]}
        resultado.append(agente.percibir(ticket))
    return resultado


def predecir(percepciones, fuerza, peso, costos):
    preds = []
    for p in percepciones:
        if p["ya_resuelto"]:
            preds.append("Baja")
            continue
        r = inferir(p["dist_factores"], {f: e["valor"] for f, e in p["evidencia_frases"].items()},
                    p["dist_ml"], fuerza=fuerza, peso_factores=peso, costos=costos)
        preds.append(r.urgencia)
    return preds


def main():
    agente = AgenteTriaje(usar_deep_learning=True)
    with tempfile.TemporaryDirectory() as temporal:
        agente.memoria = MemoriaAgente(Path(temporal) / "f.jsonl")
        conjuntos = cargar_conjuntos()
        datos = {}
        for nombre in CONJUNTOS_DESARROLLO:
            df = conjuntos[nombre]
            if nombre == "sintetico_prueba":
                df = df.sample(600, random_state=0).reset_index(drop=True)
            print(f"Percibiendo {nombre} ({len(df)} tickets)...")
            datos[nombre] = (df["urgencia"].tolist(), percepciones_de(df, agente))

    filas = []
    for fuerza, peso, sub, crit in product(*REJILLA.values()):
        costos = matriz_costos(sub, crit)
        fila = {"fuerza": fuerza, "peso_factores": peso, "costo_subestimar": sub, "costo_critica": crit}
        accs, crits = [], []
        for nombre, (y, percepciones) in datos.items():
            pred = predecir(percepciones, fuerza, peso, costos)
            acc = sum(a == b for a, b in zip(y, pred)) / len(y)
            cs = subestima_critica(y, pred) or 0.0
            fila[f"{nombre}_acc"], fila[f"{nombre}_crit"] = round(acc, 4), round(cs, 4)
            accs.append(acc)
            crits.append(cs)
        fila["puntaje"] = round(sum(accs) / len(accs) - PENALIZACION_CRITICOS * sum(crits) / len(crits), 4)
        filas.append(fila)

    tabla = pd.DataFrame(filas).sort_values("puntaje", ascending=False)
    print(tabla.head(12).to_string(index=False))
    (RAIZ / "reports").mkdir(exist_ok=True)
    (RAIZ / "reports" / "ajuste.json").write_text(
        json.dumps({"criterio": f"exactitud media - {PENALIZACION_CRITICOS} * críticos subestimados medios",
                    "conjuntos": list(CONJUNTOS_DESARROLLO), "mejores": tabla.head(12).to_dict("records")},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
