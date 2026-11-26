import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage import glpi_sync  # noqa: E402
from triage.agent import AgenteTriaje, MemoriaAgente  # noqa: E402
from triage.glpi_client import ClienteGLPI  # noqa: E402


def test_catalogo_es_idempotente_y_crea_tecnicos_grupos_y_categorias():
    cliente = ClienteGLPI(modo_mock=True)
    cliente.conectar()
    agente = AgenteTriaje(usar_deep_learning=True)
    primero = glpi_sync.asegurar_catalogo(cliente, agente.ontologia)
    assert len(primero.tecnicos) == len(agente.ontologia.tecnicos)
    assert set(primero.grupos) == set(agente.ontologia.grupos)
    assert set(primero.categorias) == set(agente.ontologia.servicios)
    segundo = glpi_sync.asegurar_catalogo(cliente, agente.ontologia)
    assert segundo.creados == [] and segundo.tecnicos == primero.tecnicos


def test_decision_completa_queda_escrita_en_glpi():
    cliente = ClienteGLPI(modo_mock=True)
    cliente.conectar()
    agente = AgenteTriaje(usar_deep_learning=True)
    with TemporaryDirectory() as tmp:
        agente.memoria = MemoriaAgente(Path(tmp) / "f.jsonl")
        catalogo = glpi_sync.asegurar_catalogo(cliente, agente.ontologia)
        id_glpi = cliente.crear_ticket("Teams no me deja entrar", "x")
        decision = agente.procesar_ticket({
            "id": str(id_glpi), "formulario_elegido": "Fallas Técnicas TIC", "apoyo": "Teams",
            "asunto": "Teams no me deja entrar",
            "descripcion": "Tengo la sustentación en 15 minutos por Teams y me sale error al iniciar sesión. "
                           "No tengo otra forma de conectarme.",
        })
        acciones = glpi_sync.escribir_decision(cliente, catalogo, decision, id_glpi)

    ticket = cliente.tickets_mock[id_glpi]
    assert decision.urgencia_final == "Crítica"
    assert ticket["urgency"] == 5 and ticket["status"] == 2 and ticket["impact"] == 2
    assert ticket["itilcategories_id"] == catalogo.categorias["teams"]
    asignados = [e["users_id"] for e in cliente.items_mock["Ticket_User"].values() if e["tickets_id"] == id_glpi]
    assert asignados == [catalogo.tecnicos[decision.tecnico_id]]
    assert cliente.seguimientos_mock[id_glpi] and cliente.notas_privadas_mock[id_glpi]
    assert "Triagent" in cliente.notas_privadas_mock[id_glpi][0]
    assert {a["accion"] for a in acciones} >= {"urgencia", "tecnico", "grupo", "categoria", "respuesta", "nota"}
    assert glpi_sync.carga_tecnicos(cliente, catalogo)[decision.tecnico_id] == 1


if __name__ == "__main__":
    test_catalogo_es_idempotente_y_crea_tecnicos_grupos_y_categorias()
    test_decision_completa_queda_escrita_en_glpi()
    print("glpi_sync ok")
