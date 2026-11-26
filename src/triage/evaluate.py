"""Evaluación comparativa del agente de triaje.

Compara, sobre los mismos tickets, seis formas de decidir la urgencia:
- modelo_clasico: TF-IDF + Regresión Logística (models/urgencia.joblib).
- modelo_mlp: red neuronal MLP (models/urgencia_deep.joblib).
- reglas_solas: rúbrica aplicada a los factores según las frases de config/senales.yaml.
- modelo_factores: rúbrica aplicada al valor más probable de cada modelo por factor.
- agente_v2: combinación determinista anterior (la frase manda; si no, el modelo) + rúbrica.
- agente: ciclo completo percibir -> razonar -> actuar (lo que usa el dashboard), con
  inferencia probabilística sobre los mundos de factores, FOL y decisión de costo mínimo.

Conjuntos:
- sintetico_prueba: el mismo 20 % de prueba que usan train.py y deep_model.py.
- gold_manual: 24 tickets escritos a mano. Desarrollo (las frases se escribieron mirándolos).
- gold_holdout: 80 tickets escritos a mano. Se usó como validación hasta la versión 2; en la
  versión 3 se analizaron sus errores y se ajustaron parámetros con él: ahora es desarrollo.
- gold_prueba: 120 tickets escritos a mano (30 por urgencia), congelados ANTES de las mejoras
  de la versión 3 y nunca usados para ajustar. Es la medida final.

Cuando el conjunto trae apoyo_real, también se mide el enrutamiento (plataforma correcta).

Cuando el conjunto trae los factores etiquetados (tipo, alcance, bloquea, plazo, alternativa),
también se mide qué tan bien los detecta la percepción.

Uso: python main.py evaluar
"""

import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from triage.agent import AgenteTriaje, MemoriaAgente  # noqa: E402
from triage.rubric import NIVELES, Factores, urgencia  # noqa: E402
from triage.train import SEMILLA, subestima_critica, texto_urgencia  # noqa: E402

FACTORES = ("tipo", "alcance", "bloquea", "plazo", "alternativa")
ESTRATEGIAS = ("modelo_clasico", "modelo_mlp", "reglas_solas", "modelo_factores", "agente_v2", "agente")
FUENTES = ("frases", "modelo", "agente")


def _a_bool(valor) -> bool:
    return str(valor).strip().lower() in ("1", "true", "si", "sí")


def cargar_conjuntos() -> Dict[str, pd.DataFrame]:
    conjuntos = {}
    df = pd.read_csv(RAIZ / "data" / "tickets_sinteticos.csv").fillna("")
    df = df.drop_duplicates(subset=["asunto", "descripcion"]).reset_index(drop=True)
    _, test = train_test_split(df, test_size=0.2, stratify=df.urgencia, random_state=SEMILLA)
    conjuntos["sintetico_prueba"] = test.reset_index(drop=True)
    for nombre in ("gold_manual", "gold_holdout", "gold_prueba"):
        ruta = RAIZ / "data" / f"{nombre}.csv"
        if ruta.exists():
            conjuntos[nombre] = pd.read_csv(ruta).fillna("")
    return conjuntos


def metricas(y_true, y_pred) -> Dict[str, float]:
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=NIVELES, average="macro", zero_division=0)), 4),
        "criticos_subestimados": round(float(subestima_critica(y_true, y_pred)), 4),
    }


def evaluar_conjunto(df: pd.DataFrame, agente: AgenteTriaje, modelos: Dict[str, object]) -> Dict:
    """Evalúa todas las estrategias sobre un conjunto; devuelve métricas y predicciones."""
    preds: Dict[str, List[str]] = {e: [] for e in ESTRATEGIAS}
    factores_pred: Dict[str, Dict[str, List]] = {fuente: {f: [] for f in FACTORES} for fuente in FUENTES}
    formulario_pred: List[str] = []
    plataforma_pred: List[str] = []
    revision: List[bool] = []

    for nombre, modelo in modelos.items():
        preds[nombre] = [str(p) for p in modelo.predict(texto_urgencia(df))]

    for i, fila in df.iterrows():
        ticket = {
            "id": f"EVAL_{i}",
            "formulario_elegido": fila["formulario_elegido"],
            "apoyo": fila["apoyo"],
            "asunto": fila["asunto"],
            "descripcion": fila["descripcion"],
        }
        # Cada ticket se evalúa por separado: sin duplicados ni brotes de tickets anteriores.
        agente.clustering.buffer_tickets.clear()
        percepcion = agente.percibir(ticket)
        decision = agente.actuar(ticket, percepcion, agente.razonar(ticket, percepcion))

        preds["agente"].append(decision.urgencia_final)
        formulario_pred.append(decision.formulario_final)
        plataforma_pred.append(decision.plataforma_id)
        revision.append(decision.requiere_revision_humana)
        preds["agente_v2"].append(urgencia(Factores(*(percepcion["factores_v2"][f] for f in FACTORES))))
        fuentes = {
            "frases": percepcion["factores_frases"],
            "modelo": percepcion["factores_modelo"],
            "agente": decision.factores,
        }
        preds["reglas_solas"].append(urgencia(Factores(*(fuentes["frases"][f] for f in FACTORES))))
        if fuentes["modelo"]:
            preds["modelo_factores"].append(urgencia(Factores(*(fuentes["modelo"][f] for f in FACTORES))))
        for fuente, valores in fuentes.items():
            if valores:
                for f in FACTORES:
                    factores_pred[fuente][f].append(valores[f])

    y = df["urgencia"].tolist()
    resultado = {
        "urgencia": {e: metricas(y, preds[e]) for e in ESTRATEGIAS if preds[e]},
        "formulario_agente": round(float(accuracy_score(df["formulario_correcto"], formulario_pred)), 4),
    }
    resultado["revision_humana_pct"] = round(sum(revision) / len(revision), 4)
    if revision and any(revision):
        acierto_rev = [p == r for p, r, rev in zip(preds["agente"], y, revision) if not rev]
        resultado["exactitud_sin_revision"] = round(sum(acierto_rev) / max(1, len(acierto_rev)), 4)
    if "apoyo_real" in df.columns:
        mapeo = agente.ontologia.mapeo_apoyo
        real_plat = [mapeo.get(a) for a in df["apoyo_real"]]
        solo_apoyo = [mapeo.get(a, "accesos_cuentas") for a in df["apoyo"]]
        resultado["enrutamiento"] = {
            "agente": round(sum(a == b for a, b in zip(real_plat, plataforma_pred)) / len(df), 4),
            "solo_apoyo_elegido": round(sum(a == b for a, b in zip(real_plat, solo_apoyo)) / len(df), 4),
        }
    if all(f in df.columns for f in FACTORES):
        resultado["factores_percepcion"] = {}
        for fuente in FUENTES:
            if not factores_pred[fuente]["tipo"]:
                continue
            resultado["factores_percepcion"][fuente] = {}
            for f in FACTORES:
                real = [_a_bool(v) for v in df[f]] if f in ("bloquea", "alternativa") else df[f].tolist()
                acc = accuracy_score(real, factores_pred[fuente][f])
                resultado["factores_percepcion"][fuente][f] = round(float(acc), 4)
    resultado["_predicciones"] = preds
    return resultado


def imprimir(resultados: Dict) -> None:
    for conjunto, r in resultados.items():
        n = next(iter(r["urgencia"].values()))["n"]
        print(f"\n=== {conjunto} (n={n}) ===")
        print(f"{'estrategia':16s} {'exactitud':>9s} {'macro-F1':>9s} {'críticos subest.':>17s}")
        for estrategia, m in r["urgencia"].items():
            print(f"{estrategia:16s} {m['accuracy']:9.3f} {m['macro_f1']:9.3f} {m['criticos_subestimados']:17.1%}")
        print(f"Formulario correcto (agente): {r['formulario_agente']:.3f}")
        print(f"Revisión humana: {r['revision_humana_pct']:.1%} de los tickets"
              + (f" · exactitud en los que no la piden: {r['exactitud_sin_revision']:.3f}" if "exactitud_sin_revision" in r else ""))
        if "enrutamiento" in r:
            e = r["enrutamiento"]
            print(f"Plataforma correcta: agente {e['agente']:.3f} · solo apoyo elegido {e['solo_apoyo_elegido']:.3f}")
        if "factores_percepcion" in r:
            print("Exactitud por factor:")
            for fuente, valores in r["factores_percepcion"].items():
                texto = "  ".join(f"{f}={v:.2f}" for f, v in valores.items())
                print(f"  {fuente:8s} {texto}")


def main():
    modelos = {}
    for nombre, archivo in (("modelo_clasico", "urgencia.joblib"), ("modelo_mlp", "urgencia_deep.joblib")):
        ruta = RAIZ / "models" / archivo
        if ruta.exists():
            modelos[nombre] = joblib.load(ruta)

    agente = AgenteTriaje(usar_deep_learning=True)
    resultados = {}
    with tempfile.TemporaryDirectory() as temporal:
        # La memoria de correcciones locales no debe influir en la evaluación.
        agente.memoria = MemoriaAgente(Path(temporal) / "feedback.jsonl")
        for nombre, df in cargar_conjuntos().items():
            print(f"Evaluando {nombre} ({len(df)} tickets)...")
            resultados[nombre] = evaluar_conjunto(df, agente, modelos)

    for r in resultados.values():
        r.pop("_predicciones")
    imprimir(resultados)
    (RAIZ / "reports").mkdir(exist_ok=True)
    salida = RAIZ / "reports" / "evaluacion.json"
    salida.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados guardados en {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
