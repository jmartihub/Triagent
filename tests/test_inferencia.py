import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.agent import factores_por_frases, limpiar_texto  # noqa: E402
from triage.inferencia import decidir, enumerar_mundos, inferir, matriz_costos  # noqa: E402
from triage.ontology import OntologiaTI  # noqa: E402


def seguro(valores, elegido):
    return {v: (0.98 if v == elegido else 0.02 / (len(valores) - 1)) for v in valores}


def distribuciones(tipo="falla", alcance="individual", bloquea=True, plazo="inmediato", alternativa=False):
    return {
        "tipo": seguro(("falla", "duda"), tipo),
        "alcance": seguro(("individual", "grupo", "institucional"), alcance),
        "bloquea": seguro((True, False), bloquea),
        "plazo": seguro(("inmediato", "cercano", "ninguno"), plazo),
        "alternativa": seguro((True, False), alternativa),
    }


def test_distribucion_suma_uno_y_hay_72_mundos():
    mundos = enumerar_mundos(distribuciones())
    assert len(mundos) == 72
    r = inferir(distribuciones())
    assert abs(sum(r.distribucion.values()) - 1) < 1e-9
    assert r.urgencia == "Crítica"
    assert r.mundo_explicativo.factores["plazo"] == "inmediato"


def test_una_consulta_nunca_es_grupal():
    r = inferir(distribuciones(tipo="duda", alcance="grupo", bloquea=False, plazo="ninguno"))
    assert r.urgencia == "Baja"
    assert r.mundo_explicativo.factores["alcance"] == "individual"


def test_frase_explicita_actua_como_evidencia():
    dudosa = distribuciones()
    dudosa["alternativa"] = {True: 0.6, False: 0.4}
    sin_frase = inferir(dudosa)
    con_frase = inferir(dudosa, {"alternativa": False})
    assert con_frase.factores_ajustados["alternativa"][False] > 0.85
    assert con_frase.distribucion["Crítica"] > sin_frase.distribucion["Crítica"]


def test_costo_hace_preferir_no_subestimar_criticos():
    costos = matriz_costos(1.0, 2.0)
    # Con 40 % de Crítica y 60 % de Media, dejarlo en Media es más caro que subirlo.
    urgencia, _ = decidir({"Baja": 0.0, "Media": 0.6, "Alta": 0.0, "Crítica": 0.4}, costos)
    assert urgencia in ("Alta", "Crítica")


def test_frases_se_buscan_como_palabras_completas():
    frases = factores_por_frases(limpiar_texto("le falta una tecla, se puede usar pero es incómodo"))
    assert frases["evidencia"]["consulta"] is False  # "como" no está dentro de "incómodo"
    assert factores_por_frases(limpiar_texto("¿cómo cambio la clave?"))["evidencia"]["consulta"] is True


def test_enrutamiento_por_texto_corrige_el_apoyo_equivocado():
    ontologia = OntologiaTI()
    plataforma = ontologia.identificar_plataforma(
        "Pagos en línea", "Teams no abre", "La reunión de Teams se queda cargando y no puedo entrar a la clase")
    assert plataforma["id"] == "teams" and plataforma["fuente"] == "texto"
    asignacion = ontologia.enrutar_ticket("Fallas Técnicas TIC", "Banner", "Baja", "Consulta",
                                          "¿Dónde veo mi horario?", tipo="duda")
    assert asignacion.grupo_id == "mesa_ayuda_nivel_1"


def test_el_tecnico_menos_cargado_recibe_el_ticket():
    ontologia = OntologiaTI()
    a = ontologia.seleccionar_tecnico("sistemas_academicos", "banner", "Crítica", {"TEC_02": 5, "TEC_09": 1})
    assert a["nombre"] == "Mariana Ortiz"
    b = ontologia.seleccionar_tecnico("sistemas_academicos", "banner", "Crítica", {"TEC_02": 0, "TEC_09": 3})
    assert b["nombre"] == "Carolina Gómez"


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print(f"[OK] {nombre}")
