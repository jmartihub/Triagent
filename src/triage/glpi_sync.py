"""Puente entre la ontología del agente y GLPI.

1. Catálogo (`asegurar_catalogo`): crea en GLPI, si no existen, los grupos de soporte, los
   técnicos (usuarios con perfil Technician, cada uno en su grupo), una categoría ITIL por
   plataforma (con su grupo y técnico por defecto) y un usuario solicitante para los
   tickets que llegan desde Tooli. Es idempotente: se puede ejecutar varias veces.
2. Escritura de la decisión (`escribir_decision`): urgencia, impacto, tipo, categoría,
   técnico y grupo asignados, fecha límite de SLA, respuesta pública al estudiante, nota
   privada con la justificación, vínculo de duplicados y problema para incidentes masivos.
3. Carga real de los técnicos (`carga_tecnicos`), que el agente usa para balancear.
4. Casos de demostración (`sembrar_demo`), para poblar una instalación vacía.

Uso: python main.py glpi-setup   (catálogo)
     python main.py glpi-demo    (catálogo + casos de demostración)
"""

from dataclasses import dataclass, field
import os
import secrets
from datetime import datetime, timedelta
from html import escape
from typing import Any, Dict, List, Optional

from .glpi_client import (MAPA_ALCANCE_IMPACTO, MAPA_TIPO_TICKET, MAPA_URGENCIAS_GLPI,
                          PERFIL_AUTOSERVICIO, ClienteGLPI, GLPIError)
from .ontology import OntologiaTI

SOLICITANTE_LOGIN = "estudiante.tooli"
NIVELES = ("Baja", "Media", "Alta", "Crítica")


@dataclass
class CatalogoGLPI:
    grupos: Dict[str, int] = field(default_factory=dict)        # grupo de la ontología -> id GLPI
    tecnicos: Dict[str, int] = field(default_factory=dict)      # TEC_xx -> users_id GLPI
    categorias: Dict[str, int] = field(default_factory=dict)    # plataforma -> itilcategories_id
    solicitante: Optional[int] = None
    creados: List[str] = field(default_factory=list)
    clave_inicial: str = ""

    @property
    def tecnico_por_usuario(self) -> Dict[int, str]:
        return {v: k for k, v in self.tecnicos.items()}


def _separar_nombre(nombre_completo: str):
    partes = nombre_completo.split()
    return partes[0], " ".join(partes[1:]) or partes[0]


def asegurar_catalogo(cliente: ClienteGLPI, ontologia: OntologiaTI) -> CatalogoGLPI:
    # Clave inicial de los usuarios nuevos: TRIAGENT_CLAVE_TECNICOS o una aleatoria.
    cat = CatalogoGLPI(clave_inicial=os.getenv("TRIAGENT_CLAVE_TECNICOS") or secrets.token_urlsafe(12))
    existentes = {tipo: {str(i.get("name")) for i in cliente.listar_items(tipo)}
                  for tipo in ("Group", "User", "ITILCategory")}

    def registrar(tipo, nombre):
        if nombre not in existentes[tipo]:
            cat.creados.append(f"{tipo}: {nombre}")

    for grupo_id, info in ontologia.grupos.items():
        nombre = info.get("nombre", grupo_id)
        registrar("Group", nombre)
        cat.grupos[grupo_id] = cliente.asegurar_item("Group", nombre, {
            "comment": info.get("descripcion", ""), "is_assign": 1, "is_requester": 0, "is_usergroup": 1,
        })

    for tecnico in ontologia.tecnicos:
        login = tecnico.get("login") or tecnico["id"].lower()
        nombre, apellido = _separar_nombre(tecnico["nombre"])
        registrar("User", login)
        usuario_id = cliente.asegurar_usuario(login, nombre, apellido, tecnico["correo"], cat.clave_inicial)
        cat.tecnicos[tecnico["id"]] = usuario_id
        if tecnico["grupo"] in cat.grupos:
            cliente.asegurar_en_grupo(usuario_id, cat.grupos[tecnico["grupo"]])

    for plataforma_id, info in ontologia.servicios.items():
        nombre = info.get("nombre", plataforma_id)
        grupo = info.get("grupo_responsable")
        especialista = next((t for t in ontologia.tecnicos if plataforma_id in t.get("especialidades", [])), None)
        registrar("ITILCategory", nombre)
        cat.categorias[plataforma_id] = cliente.asegurar_item("ITILCategory", nombre, {
            "comment": f"{info.get('tipo', '')} · criticidad base {info.get('criticidad_base', '')}",
            "groups_id": cat.grupos.get(grupo, 0),
            "users_id": cat.tecnicos.get(especialista["id"], 0) if especialista else 0,
            "is_incident": 1, "is_request": 1,
        })

    registrar("User", SOLICITANTE_LOGIN)
    cat.solicitante = cliente.asegurar_usuario(
        SOLICITANTE_LOGIN, "Estudiante", "Tooli", "estudiante.tooli@universidad.edu.co",
        cat.clave_inicial, perfil=PERFIL_AUTOSERVICIO,
    )
    return cat


def carga_tecnicos(cliente: ClienteGLPI, catalogo: CatalogoGLPI,
                   tickets: Optional[List[Dict[str, Any]]] = None) -> Dict[str, int]:
    """Tickets abiertos asignados a cada técnico de la ontología, leídos de GLPI."""
    por_usuario = cliente.carga_por_tecnico(tickets)
    return {tec: por_usuario.get(uid, 0) for tec, uid in catalogo.tecnicos.items()}


def nota_justificacion(decision) -> str:
    """Nota privada para el técnico: qué decidió el agente y por qué (HTML)."""
    d = decision
    dist = " · ".join(f"{u} {d.distribucion_urgencia.get(u, 0):.0%}" for u in reversed(NIVELES))
    factores = "".join(
        f"<li><strong>{escape(f.capitalize())}:</strong> {escape(_legible(v['valor']))} "
        f"({v['probabilidad']:.0%}, {escape(_fuente(v))})</li>"
        for f, v in d.factores_detalle.items()
    )
    pasos = "".join(f"<li><strong>{escape(p['etapa'])}:</strong> {escape(p['titulo'])}</li>" for p in d.pasos)
    revision = (f"<p><strong>Requiere revisión humana.</strong> {escape(d.motivo_revision)}</p>"
                if d.requiere_revision_humana else "")
    return (
        f"<p><strong>Triagent · decisión del agente</strong></p>"
        f"<p>Urgencia <strong>{escape(d.urgencia_final)}</strong> con probabilidad "
        f"{d.probabilidad_urgencia:.0%} ({escape(dist)}). Reglas: {escape(', '.join(d.reglas_disparadas) or '—')}.</p>"
        f"{revision}"
        f"<p><strong>Factores percibidos</strong></p><ul>{factores}</ul>"
        f"<p><strong>Asignación:</strong> {escape(d.tecnico_asignado)} ({escape(d.tecnico_rol)}) · "
        f"{escape(d.grupo_asignado)} · plataforma {escape(d.plataforma_nombre)}. "
        f"{escape(' '.join(d.motivos_tecnico))}</p>"
        f"<p><strong>Pasos del razonamiento</strong></p><ol>{pasos}</ol>"
        f"<p>SLA {d.tiempo_sla_horas:g} h (límite {escape(d.fecha_limite_sla)}) · estimado "
        f"~{d.horas_estimadas_resolucion:g} h · riesgo {escape(d.nivel_riesgo_sla)}.</p>"
    )


def _legible(valor) -> str:
    return ("sí" if valor else "no") if isinstance(valor, bool) else str(valor)


def _fuente(detalle) -> str:
    if detalle["fuente"] == "frase":
        return f"frase «{detalle['frase']}»"
    if detalle["fuente"] == "regla":
        return detalle["frase"]
    return "modelo"


def escribir_decision(cliente: ClienteGLPI, catalogo: CatalogoGLPI, decision, id_glpi: int) -> List[Dict[str, Any]]:
    """Escribe en GLPI todo lo que decidió el agente y devuelve la lista de acciones hechas."""
    d = decision
    acciones: List[Dict[str, Any]] = []
    tecnico_glpi = catalogo.tecnicos.get(d.tecnico_id)
    grupo_glpi = catalogo.grupos.get(d.grupo_id)
    categoria = catalogo.categorias.get(d.plataforma_id)

    cliente.aplicar_decision(
        id_glpi,
        d.urgencia_final,
        impacto=MAPA_ALCANCE_IMPACTO.get(d.factores.get("alcance", "individual")),
        tipo_ticket=MAPA_TIPO_TICKET.get(d.factores.get("tipo", "falla")),
        categoria_id=categoria,
        tecnico_id=tecnico_glpi,
        grupo_id=grupo_glpi,
        fecha_limite=d.fecha_limite_sla or None,
    )
    acciones.append({"accion": "urgencia", "texto": f"Urgencia {d.urgencia_final} ({MAPA_URGENCIAS_GLPI[d.urgencia_final]})"})
    acciones.append({"accion": "impacto", "texto": f"Impacto según alcance «{d.factores.get('alcance')}»"})
    if categoria:
        acciones.append({"accion": "categoria", "texto": f"Categoría {d.plataforma_nombre}"})
    if tecnico_glpi:
        acciones.append({"accion": "tecnico", "texto": f"Asignado a {d.tecnico_asignado}"})
    if grupo_glpi:
        acciones.append({"accion": "grupo", "texto": f"Grupo {d.grupo_asignado}"})
    acciones.append({"accion": "sla", "texto": f"Fecha límite {d.fecha_limite_sla[:16]}"})
    acciones.append({"accion": "estado", "texto": "Estado En curso (asignado)"})

    cliente.registrar_respuesta_preliminar(id_glpi, d.respuesta_html or d.respuesta_preliminar)
    acciones.append({"accion": "respuesta", "texto": "Respuesta pública al estudiante"})
    cliente.registrar_nota_privada(id_glpi, nota_justificacion(d))
    acciones.append({"accion": "nota", "texto": "Nota privada con la justificación"})

    if d.es_duplicado and str(d.ticket_original_id or "").isdigit():
        cliente.vincular_duplicado(id_glpi, int(d.ticket_original_id))
        acciones.append({"accion": "duplicado", "texto": f"Vinculado como duplicado de #{d.ticket_original_id}"})

    if d.es_incidente_masivo and d.id_incidente_masivo:
        nombre = f"Incidente masivo · {d.plataforma_nombre} · {d.id_incidente_masivo}"
        problema = cliente.asegurar_problema(
            nombre,
            "<p>Problema creado por Triagent al detectar con DBSCAN varios reportes parecidos de falla "
            f"en menos de 3 horas. Términos del brote: {escape(', '.join(d.palabras_clave_incidente))}.</p>",
        )
        ya_vinculados = {int(e.get("tickets_id", 0)) for e in cliente.listar_items("Problem_Ticket", limite=5000)
                         if int(e.get("problems_id", 0)) == problema}
        miembros = {int(m) for m in d.miembros_incidente if str(m).isdigit()} | {id_glpi}
        for ticket in sorted(miembros - ya_vinculados):
            cliente.vincular_problema(problema, ticket)
        acciones.append({"accion": "problema", "texto": f"Vinculado al problema #{problema} con {len(miembros)} reportes"})
    return acciones


# --- Casos de demostración --------------------------------------------------------
CASOS_DEMO = [
    ("Fallas Técnicas TIC", "Teams", "Teams no me deja entrar",
     "Tengo la sustentación de mi proyecto en 15 minutos por Teams y me sale error al iniciar sesión. No tengo otra forma de conectarme."),
    ("Fallas Técnicas TIC", "Banner", "Consulta horario",
     "Hola, quisiera saber dónde veo el horario del próximo semestre en Banner. Gracias."),
    ("Fallas Técnicas TIC", "Pagos en línea", "Error en descuento de matrícula",
     "Mi liquidación no incluye el descuento al que tengo derecho y necesito pagar esta semana en tesorería."),
    ("Salas de Cómputo", "Acceso a software", "AutoCAD no abre en la sala 3",
     "El AutoCAD de la sala 3 no abre y tenemos la entrega del plano el viernes. Mientras tanto estoy usando la sala virtual."),
    ("Fallas Técnicas TIC", "Correo institucional", "correo lento",
     "Los mensajes del correo me están llegando con retraso, igual llegan. No es urgente."),
    ("Fallas Técnicas TIC", "Red / Wi-Fi", "Sin wifi en el bloque C",
     "No hay wifi en el bloque C, ningún computador del laboratorio tiene internet y estamos en el parcial."),
    ("Fallas Técnicas TIC", "Red / Wi-Fi", "wifi bloque C caido",
     "En el bloque C se cayó el wifi para todos, el profe suspendió la clase porque no carga nada."),
    ("Fallas Técnicas TIC", "Red / Wi-Fi", "Internet bloque C",
     "Ningún equipo del bloque C conecta a internet, somos 25 sin poder trabajar en el laboratorio."),
    ("Soporte Durante Matrícula Académica", "Matrícula financiera", "bloqueo financiero",
     "Me aparece una deuda que ya pagué y por eso no puedo matricular; la matrícula cierra mañana y no tengo cómo pagar dos veces."),
    ("Fallas Técnicas TIC", "Accesos y contraseñas", "Usuario bloqueado",
     "Mi usuario quedó bloqueado después de varios intentos y no puedo entrar a ninguna plataforma de la universidad."),
    ("Fallas Técnicas TIC", "Accesos y contraseñas", "usuario bloqueado otra vez",
     "Mi usuario quedó bloqueado después de varios intentos y no puedo entrar a ninguna plataforma de la universidad, ayuda."),
    ("Salas de Cómputo", "Funciones del computador", "teclado sala 2",
     "Al teclado del puesto 7 de la sala 2 le falta una tecla, se puede usar pero es incómodo."),
]


def sembrar_demo(agente, cliente: ClienteGLPI, catalogo: CatalogoGLPI, memoria_glpi=None) -> List[Dict[str, Any]]:
    """Procesa los casos de demostración con el agente y los escribe en GLPI."""
    resultados = []
    inicio = datetime.now() - timedelta(minutes=5 * len(CASOS_DEMO))
    for i, (formulario, apoyo, asunto, descripcion) in enumerate(CASOS_DEMO):
        id_glpi = cliente.crear_ticket(asunto, descripcion, solicitante_id=catalogo.solicitante)
        ticket = {
            "id": str(id_glpi), "formulario_elegido": formulario, "apoyo": apoyo,
            "asunto": asunto, "descripcion": descripcion,
            "fecha_apertura": (inicio + timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M"),
        }
        agente.carga_tecnicos = carga_tecnicos(cliente, catalogo)
        decision = agente.procesar_ticket(ticket)
        try:
            acciones = escribir_decision(cliente, catalogo, decision, id_glpi)
        except GLPIError as error:
            acciones = [{"accion": "error", "texto": str(error)}]
        if memoria_glpi:
            memoria_glpi(str(id_glpi), acciones)
        resultados.append({"id": id_glpi, "asunto": asunto, "urgencia": decision.urgencia_final,
                           "tecnico": decision.tecnico_asignado, "acciones": len(acciones)})
    return resultados
