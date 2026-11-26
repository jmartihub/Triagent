"""Panel web del agente de triaje (Tooli / GLPI).

Servidor HTTP en Python (sin dependencias externas) que sirve la interfaz de
src/triage/static/index.html y una API JSON:

- Simulador: el técnico escribe una solicitud como en Tooli; el agente la crea en GLPI, la
  procesa y escribe toda su decisión (urgencia, impacto, categoría, técnico y grupo
  asignados, fecha límite, respuesta pública, nota privada, duplicados, problemas).
- Cola: tickets de GLPI con la decisión del agente, el técnico asignado y correcciones.
- Especialistas: técnicos de la ontología con su usuario real en GLPI y su carga actual.
- Rendimiento: métricas de evaluación (reports/*.json).
"""

from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from typing import Optional
import urllib.parse

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from triage.agent import AgenteTriaje, MemoriaAgente  # noqa: E402
from triage.glpi_client import ClienteGLPI, GLPIError  # noqa: E402
from triage import glpi_sync  # noqa: E402


SIN_CLIENTE_GLPI = "No hay un cliente de GLPI configurado."

URGENCIAS_GLPI = {
    1: "Baja",
    2: "Baja",
    3: "Media",
    4: "Alta",
    5: "Crítica",
}
ESTADOS_GLPI = {
    1: "Nuevo",
    2: "En curso / Asignado",
    3: "Planificado",
    4: "En espera",
    5: "Resuelto",
    6: "Cerrado",
}
CAMPOS_DECISION = (
    "urgencia_final", "formulario_final", "hubo_cambio_formulario", "tecnico_asignado", "tecnico_id",
    "tecnico_rol", "grupo_asignado", "plataforma_nombre", "fuente_plataforma", "requiere_revision_humana",
    "motivo_revision", "confianza_ml_urgencia", "probabilidad_urgencia", "distribucion_urgencia",
    "urgencia_modelo_directo", "seguridad_ml_activada", "aprendizaje_humano_aplicado", "es_duplicado",
    "ticket_original_id", "es_incidente_masivo", "id_incidente_masivo", "justificacion_fol", "factores",
    "factores_detalle", "pasos", "reglas_disparadas", "tiempo_sla_horas", "horas_estimadas_resolucion",
    "nivel_riesgo_sla", "fecha_limite_sla", "motivos_tecnico", "candidatos_tecnico", "respuesta_preliminar",
    "escalamiento_inmediato", "grupo_id", "urgencia_inferida", "miembros_incidente",
)
REPORTES = ("evaluacion", "linea_base_gold_prueba", "ajuste")
ESPECIALIDADES_SIN_PLATAFORMA = {
    "dudas_generales": "Dudas generales", "orientacion": "Orientación",
    "matricula_academica": "Matrícula académica", "matricula_financiera": "Matrícula financiera",
}


def _urgencia_ticket(ticket):
    urgencia = ticket.get("urgency")
    try:
        return URGENCIAS_GLPI.get(int(urgencia))
    except (TypeError, ValueError):
        if isinstance(urgencia, str):
            urgencia_normalizada = urgencia.strip().casefold()
            return next(
                (nombre for nombre in URGENCIAS_GLPI.values() if nombre.casefold() == urgencia_normalizada),
                None,
            )
        return None


def _estado_ticket(ticket):
    estado = ticket.get("status")
    try:
        return int(estado)
    except (TypeError, ValueError):
        if isinstance(estado, str):
            estado_normalizado = estado.strip().casefold()
            return next(
                (codigo for codigo, nombre in ESTADOS_GLPI.items() if nombre.casefold() == estado_normalizado),
                None,
            )
        return None


def _fecha_glpi(valor):
    if not isinstance(valor, str) or not valor.strip():
        return None
    try:
        fecha = datetime.fromisoformat(valor.strip().replace("Z", "+00:00"))
        if fecha.tzinfo:
            fecha = fecha.astimezone(timezone.utc).replace(tzinfo=None)
        return fecha
    except ValueError:
        return None


def resumir_tickets(tickets):
    """Calcula métricas únicamente con los datos que GLPI devuelve."""
    urgencias = {"Crítica": 0, "Alta": 0, "Media": 0, "Baja": 0}
    activos = 0
    resueltos = 0
    sla_evaluados = 0
    sla_cumplidos = 0

    for ticket in tickets:
        estado = _estado_ticket(ticket)
        if estado in (5, 6):
            resueltos += 1
            fecha_limite = _fecha_glpi(ticket.get("time_to_resolve"))
            fecha_resolucion = _fecha_glpi(ticket.get("solvedate"))
            if fecha_limite and fecha_resolucion:
                sla_evaluados += 1
                sla_cumplidos += fecha_resolucion <= fecha_limite
        else:
            activos += 1

        urgencia = _urgencia_ticket(ticket)
        if urgencia:
            urgencias[urgencia] += 1

    return {
        "total": len(tickets),
        "activos": activos,
        "resueltos": resueltos,
        "urgencias": urgencias,
        "sin_urgencia": len(tickets) - sum(urgencias.values()),
        "sla": {
            "cumplimiento_pct": round(sla_cumplidos * 100 / sla_evaluados, 1) if sla_evaluados else None,
            "evaluados": sla_evaluados,
        },
    }


# Interfaz del dashboard (HTML, CSS y JS en un solo archivo, sin dependencias externas).
RUTA_HTML = Path(__file__).resolve().parent / "static" / "index.html"


class DashboardHandler(BaseHTTPRequestHandler):
    agente: AgenteTriaje = None
    cliente_glpi: ClienteGLPI = None
    catalogo: Optional[glpi_sync.CatalogoGLPI] = None
    url_glpi_web: str = "http://localhost:8080"
    candado = threading.Lock()

    def log_message(self, format, *args):
        # Silencioso: el panel no escribe una línea por cada petición en la consola.
        return

    # --- Datos ----------------------------------------------------------------
    def obtener_tickets_dashboard(self):
        if not self.cliente_glpi:
            return []
        tickets = self.cliente_glpi.obtener_todos_los_tickets(limite=1000)
        if self.agente:
            # La carga real de la cola (tickets no resueltos ni cerrados) alimenta el estimador de SLA.
            self.agente.carga_cola = sum(1 for t in tickets if _estado_ticket(t) not in (5, 6))
            if self.catalogo:
                try:
                    self.agente.carga_tecnicos = glpi_sync.carga_tecnicos(self.cliente_glpi, self.catalogo, tickets)
                except GLPIError:
                    pass
        return tickets

    def resumen_decisiones(self, tickets):
        """Lo que decidió el agente para los tickets de la cola que pasaron por él."""
        historial = self.agente.memoria.historial_decisiones if self.agente else {}
        resumen = {}
        for ticket in tickets:
            registro = historial.get(str(ticket.get("id")))
            if not registro:
                continue
            d = registro.get("decision", {})
            resumen[str(ticket.get("id"))] = {campo: d.get(campo) for campo in CAMPOS_DECISION}
            resumen[str(ticket.get("id"))]["glpi_acciones"] = registro.get("glpi", [])
            resumen[str(ticket.get("id"))]["ticket"] = {
                k: registro.get("ticket", {}).get(k) for k in ("formulario_elegido", "apoyo", "descripcion")
            }
        return resumen

    def asignados_por_ticket(self):
        if not self.catalogo or not hasattr(self.cliente_glpi, "asignaciones"):
            return {}
        nombres = {t["id"]: t["nombre"] for t in self.agente.ontologia.tecnicos} if self.agente else {}
        por_usuario = self.catalogo.tecnico_por_usuario
        try:
            asignaciones = self.cliente_glpi.asignaciones()
        except GLPIError:
            return {}
        return {
            str(tid): [nombres.get(por_usuario.get(u), f"Usuario #{u}") for u in usuarios]
            for tid, usuarios in asignaciones.items()
        }

    def especialistas(self):
        if not self.agente:
            return {"tecnicos": [], "grupos": {}, "sla": {}}
        carga = dict(self.agente.carga_tecnicos)
        if self.catalogo and self.cliente_glpi:
            try:
                carga = glpi_sync.carga_tecnicos(self.cliente_glpi, self.catalogo)
                self.agente.carga_tecnicos = carga
            except GLPIError:
                pass
        historial = self.agente.memoria.historial_decisiones
        asignados_agente = {}
        for registro in historial.values():
            tec = registro.get("decision", {}).get("tecnico_id")
            if tec:
                asignados_agente[tec] = asignados_agente.get(tec, 0) + 1
        ontologia = self.agente.ontologia
        tecnicos = []
        for t in ontologia.tecnicos:
            uid = self.catalogo.tecnicos.get(t["id"]) if self.catalogo else None
            tecnicos.append({
                **t,
                "grupo_nombre": ontologia.grupos.get(t["grupo"], {}).get("nombre", t["grupo"]),
                "especialidades_nombres": [
                    ontologia.servicios.get(e, {}).get("nombre") or ESPECIALIDADES_SIN_PLATAFORMA.get(e, e.replace("_", " "))
                    for e in t.get("especialidades", [])
                ],
                "glpi_id": uid,
                "glpi_url": f"{self.url_glpi_web}/front/user.form.php?id={uid}" if uid else None,
                "carga_abiertos": carga.get(t["id"], 0),
                "asignados_por_agente": asignados_agente.get(t["id"], 0),
            })
        return {
            "tecnicos": tecnicos,
            "grupos": {g: {**info, "glpi_id": (self.catalogo.grupos.get(g) if self.catalogo else None)}
                       for g, info in ontologia.grupos.items()},
            "sla": ontologia.sla,
            "glpi_conectado": bool(self.catalogo),
        }

    def reportes(self):
        datos = {}
        for nombre in REPORTES:
            ruta = RAIZ / "reports" / f"{nombre}.json"
            if ruta.exists():
                datos[nombre] = json.loads(ruta.read_text(encoding="utf-8"))
        return datos

    def listar_correcciones(self):
        """Historial de correcciones (más recientes primero), marcando vigentes y anuladas."""
        correcciones = self.agente.memoria.leer_correcciones() if self.agente else []
        vigentes = self.agente.memoria.correcciones_vigentes() if self.agente else {}
        anuladas = {c.get("corrección_anulada") for c in correcciones if c.get("anulada")}
        historial = [
            {
                "timestamp": c.get("timestamp"),
                "id_ticket": c.get("id_ticket"),
                "asunto": c.get("asunto", ""),
                "urgencia_anterior": c.get("urgencia_anterior"),
                "urgencia_corregida": c.get("urgencia_corregida"),
                "anulada": c.get("timestamp") in anuladas,
                "vigente": vigentes.get(str(c.get("id_ticket")), {}).get("timestamp") == c.get("timestamp"),
            }
            for c in correcciones if not c.get("anulada")
        ]
        self.enviar_json({"correcciones": list(reversed(historial))[:100]})

    # --- GET ------------------------------------------------------------------
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)

        if url.path in ("/", "/index.html"):
            contenido = RUTA_HTML.read_text(encoding="utf-8").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(contenido)))
            self.end_headers()
            self.wfile.write(contenido)
            return

        if url.path == "/api/dashboard":
            try:
                tickets = self.obtener_tickets_dashboard()
            except GLPIError as error:
                self.enviar_json({"error": str(error), "glpi_mock": False}, status=502)
                return
            self.enviar_json({
                "tickets": tickets,
                "metricas": resumir_tickets(tickets),
                "decisiones": self.resumen_decisiones(tickets),
                "asignados": self.asignados_por_ticket(),
                "glpi_mock": not self.cliente_glpi or self.cliente_glpi.modo_mock,
                "glpi_url": self.url_glpi_web,
                "catalogo_glpi": bool(self.catalogo),
            })
            return

        if url.path == "/api/correcciones":
            self.listar_correcciones()
            return

        if url.path == "/api/tickets":
            try:
                self.enviar_json(self.obtener_tickets_dashboard())
            except GLPIError as error:
                self.enviar_json({"error": str(error)}, status=502)
            return

        if url.path in ("/api/ontologia", "/api/especialistas"):
            self.enviar_json(self.especialistas())
            return

        if url.path == "/api/evaluacion":
            self.enviar_json(self.reportes())
            return

        self.send_error(404, "Not Found")

    # --- POST -----------------------------------------------------------------
    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        content_len = int(self.headers.get("Content-Length", 0))
        post_body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
        try:
            datos = json.loads(post_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_error(400, "Invalid JSON")
            return
        if not isinstance(datos, dict):
            self.send_error(400, "JSON object required")
            return

        rutas = {
            "/api/triajar": self.triajar,
            "/api/feedback": self.feedback,
            "/api/feedback/deshacer": self.deshacer_correccion,
            "/api/demo": self.sembrar_demo,
        }
        manejador = rutas.get(url.path)
        if manejador is None:
            self.send_error(404, "Not Found")
            return
        with self.candado:
            manejador(datos)

    def triajar(self, datos):
        asunto = datos.get("asunto", "")
        descripcion = datos.get("descripcion", "")
        if not isinstance(asunto, str) or not asunto.strip() or not isinstance(descripcion, str) or not descripcion.strip():
            self.send_error(400, "Asunto y descripción son obligatorios")
            return
        form = datos.get("formulario_elegido", "Fallas Técnicas TIC")
        apoyo = datos.get("apoyo", "Otra")
        if not isinstance(form, str) or not isinstance(apoyo, str):
            self.send_error(400, "Formulario y apoyo deben ser texto")
            return

        if not self.cliente_glpi:
            self.enviar_json({"ok": False, "mensaje": SIN_CLIENTE_GLPI}, status=503)
            return
        try:
            if self.catalogo and self.catalogo.solicitante:
                id_glpi = self.cliente_glpi.crear_ticket(asunto, descripcion, solicitante_id=self.catalogo.solicitante)
            else:
                id_glpi = self.cliente_glpi.crear_ticket(asunto, descripcion)
        except GLPIError as error:
            self.enviar_json({"ok": False, "mensaje": str(error)}, status=502)
            return

        ticket_sim = {
            "id": str(id_glpi),
            "formulario_elegido": form,
            "apoyo": apoyo,
            "asunto": asunto,
            "descripcion": descripcion,
            "fecha_apertura": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        if self.catalogo:
            try:
                self.agente.carga_tecnicos = glpi_sync.carga_tecnicos(self.cliente_glpi, self.catalogo)
            except GLPIError:
                pass
        decision = self.agente.procesar_ticket(ticket_sim)

        try:
            if self.catalogo:
                acciones = glpi_sync.escribir_decision(self.cliente_glpi, self.catalogo, decision, id_glpi)
            else:
                self.cliente_glpi.actualizar_ticket(
                    id_ticket=id_glpi,
                    urgencia_nombre=decision.urgencia_final,
                    tecnico_nombre=decision.tecnico_asignado,
                    formulario_nombre=decision.formulario_final,
                )
                self.cliente_glpi.registrar_respuesta_preliminar(id_glpi, decision.respuesta_preliminar)
                acciones = [{"accion": "urgencia", "texto": f"Urgencia {decision.urgencia_final}"},
                            {"accion": "respuesta", "texto": "Respuesta pública al estudiante"}]
        except GLPIError as error:
            res = asdict(decision)
            res["id_ticket"] = id_glpi
            res["glpi_sincronizado"] = False
            res["glpi_error"] = f"GLPI creó el ticket #{id_glpi}, pero falló su actualización: {error}"
            self.enviar_json(res, status=502)
            return

        self.agente.memoria.anotar(str(id_glpi), "glpi", acciones)
        res = asdict(decision)
        res["id_ticket"] = id_glpi
        res["glpi_sincronizado"] = True
        res["glpi_acciones"] = acciones
        res["glpi_url_ticket"] = f"{self.url_glpi_web}/front/ticket.form.php?id={id_glpi}"
        self.enviar_json(res)

    def feedback(self, datos):
        id_t = str(datos.get("id_ticket", ""))
        urg_corregida = datos.get("urgencia_corregida")
        if not id_t or urg_corregida not in ("Crítica", "Alta", "Media", "Baja"):
            self.send_error(400, "Ticket y urgencia válidos son obligatorios")
            return
        try:
            id_glpi = int(id_t)
            if id_glpi <= 0:
                raise ValueError
        except ValueError:
            self.send_error(400, "El identificador del ticket debe ser un entero positivo")
            return

        if not self.cliente_glpi:
            self.enviar_json({"ok": False, "mensaje": SIN_CLIENTE_GLPI}, status=503)
            return

        # El panel solo corrige la urgencia: el formulario se conserva tal como lo dejó
        # el agente, o queda sin especificar si el ticket no pasó por él.
        formulario = datos.get("formulario_corregido")
        if not isinstance(formulario, str) or not formulario.strip():
            formulario = None

        try:
            # Se guarda la urgencia que tenía en GLPI para poder deshacer la corrección.
            glpi_tk = self.cliente_glpi.obtener_ticket(id_glpi)
            urgencia_anterior = _urgencia_ticket(glpi_tk)
            if id_t in self.agente.memoria.historial_decisiones:
                registro = self.agente.memoria.historial_decisiones[id_t]
                tk = registro["ticket"]
                asunto = tk.get("asunto", "")
                desc = tk.get("descripcion", "")
                formulario = formulario or registro.get("decision", {}).get("formulario_final")
            else:
                asunto = glpi_tk.get("name", "")
                desc = glpi_tk.get("content", "")
            self.cliente_glpi.actualizar_urgencia(id_glpi, urg_corregida)
        except GLPIError as error:
            self.enviar_json(
                {"ok": False, "mensaje": f"No se pudo actualizar la urgencia en GLPI: {error}"},
                status=502,
            )
            return

        try:
            self.agente.memoria.registrar_feedback_humano(
                id_ticket=id_t,
                urgencia_humana=urg_corregida,
                formulario_humano=formulario,
                comentarios="Ajuste manual del tecnico desde Dashboard",
                asunto=asunto,
                descripcion=desc,
                urgencia_anterior=urgencia_anterior,
            )
        except OSError as error:
            self.enviar_json(
                {
                    "ok": False,
                    "mensaje": (
                        "La urgencia se actualizó en GLPI, pero no se pudo guardar "
                        f"el aprendizaje local: {error}"
                    ),
                    "glpi_actualizado": True,
                },
                status=500,
            )
            return
        if hasattr(self.cliente_glpi, "registrar_nota_privada"):
            try:
                self.cliente_glpi.registrar_nota_privada(
                    id_glpi,
                    f"<p><strong>Corrección del técnico</strong>: urgencia {urgencia_anterior or '?'} → "
                    f"{urg_corregida}. Triagent usará esta corrección en tickets parecidos.</p>",
                )
            except GLPIError:
                pass
        self.enviar_json({
            "ok": True,
            "mensaje": "Urgencia actualizada en GLPI y corrección guardada para el aprendizaje.",
            "glpi_actualizado": True,
        })

    def deshacer_correccion(self, datos):
        """Anula la corrección vigente de un ticket y devuelve su urgencia anterior en GLPI."""
        id_t = str(datos.get("id_ticket", ""))
        if not id_t.isdigit() or int(id_t) <= 0:
            self.send_error(400, "El identificador del ticket debe ser un entero positivo")
            return
        if not self.cliente_glpi or not self.agente:
            self.enviar_json({"ok": False, "mensaje": SIN_CLIENTE_GLPI}, status=503)
            return

        vigente = self.agente.memoria.correcciones_vigentes().get(id_t)
        if vigente is None:
            self.enviar_json({"ok": False, "mensaje": "El ticket no tiene una corrección vigente."}, status=404)
            return

        anterior = vigente.get("urgencia_anterior")
        if anterior in URGENCIAS_GLPI.values():
            try:
                self.cliente_glpi.actualizar_urgencia(int(id_t), anterior)
            except GLPIError as error:
                self.enviar_json(
                    {"ok": False, "mensaje": f"No se pudo restaurar la urgencia en GLPI: {error}"},
                    status=502,
                )
                return

        self.agente.memoria.anular_correccion(id_t)
        mensaje = (
            f"Corrección anulada y urgencia restaurada a {anterior} en GLPI."
            if anterior in URGENCIAS_GLPI.values()
            else "Corrección anulada. No se conocía la urgencia anterior: revisa el ticket en GLPI."
        )
        self.enviar_json({"ok": True, "mensaje": mensaje, "urgencia_restaurada": anterior})

    def sembrar_demo(self, _datos):
        if not self.cliente_glpi or not self.catalogo or not self.agente:
            self.enviar_json({"ok": False, "mensaje": "GLPI no está conectado con el catálogo del agente."}, status=503)
            return
        try:
            resultados = glpi_sync.sembrar_demo(
                self.agente, self.cliente_glpi, self.catalogo,
                memoria_glpi=lambda tid, acciones: self.agente.memoria.anotar(tid, "glpi", acciones),
            )
        except GLPIError as error:
            self.enviar_json({"ok": False, "mensaje": str(error)}, status=502)
            return
        self.enviar_json({"ok": True, "tickets": resultados})

    def enviar_json(self, obj, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def conectar_glpi():
    """Cliente conectado y catálogo del agente asegurado en GLPI."""
    cliente_glpi = ClienteGLPI(modo_mock=False)
    try:
        cliente_glpi.conectar()
    except GLPIError as error:
        raise SystemExit(
            "No se pudo conectar con GLPI. Revisa que Docker esté activo, "
            f"la API legacy esté habilitada y el cliente/API tenga permiso para esta IP.\nDetalle: {error}"
        ) from error
    return cliente_glpi


def iniciar_servidor(puerto: int = 5000, host: Optional[str] = None):
    # Por defecto solo se aceptan conexiones locales: el panel no tiene autenticación
    # y puede modificar tickets en GLPI. TRIAGENT_HOST=0.0.0.0 lo expone a la red.
    host = host or os.getenv("TRIAGENT_HOST", "127.0.0.1")
    agente = AgenteTriaje(usar_deep_learning=True)
    # Las decisiones se guardan en disco para que la cola las muestre tras reiniciar el panel.
    agente.memoria = MemoriaAgente(ruta_decisiones=RAIZ / "data" / "decisiones.jsonl")
    cliente_glpi = conectar_glpi()
    try:
        catalogo = glpi_sync.asegurar_catalogo(cliente_glpi, agente.ontologia)
    except GLPIError as error:
        print(f"Advertencia: no se pudo preparar el catálogo de técnicos en GLPI: {error}")
        catalogo = None

    DashboardHandler.agente = agente
    DashboardHandler.cliente_glpi = cliente_glpi
    DashboardHandler.catalogo = catalogo
    DashboardHandler.url_glpi_web = cliente_glpi.url_base.rsplit("/apirest.php", 1)[0]

    servidor = ThreadingHTTPServer((host, puerto), DashboardHandler)
    print("\n" + "=" * 80)
    print(" PANEL WEB DEL AGENTE DE TRIAJE ".center(80))
    print("=" * 80)
    print(f"  URL del panel:        http://localhost:{puerto}")
    print("  Conexión GLPI:        Conectado (API legacy)")
    if catalogo:
        print(f"  Catálogo en GLPI:     {len(catalogo.grupos)} grupos · {len(catalogo.tecnicos)} técnicos · "
              f"{len(catalogo.categorias)} categorías"
              + (f" ({len(catalogo.creados)} creados ahora)" if catalogo.creados else ""))
    print(f"  Escuchando en:        {host}:{puerto}"
          + ("  (solo este equipo)" if host in ("127.0.0.1", "localhost") else "  (visible en la red)"))
    print("  Presiona Ctrl+C para detener el servidor.")
    print("=" * 80 + "\n")

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor web detenido.")
        cliente_glpi.desconectar()
        servidor.server_close()


if __name__ == "__main__":
    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    iniciar_servidor(puerto)
