"""Cliente de integración con la API REST legacy de GLPI.

Además de crear y actualizar tickets, el cliente administra el catálogo que el agente
necesita en GLPI (grupos de soporte, técnicos, categorías por plataforma) y escribe la
decisión completa: urgencia, impacto, categoría, técnico y grupo asignados, fecha límite de
SLA, seguimiento público para el estudiante, nota privada con la justificación, vínculo
de duplicados y problema para los incidentes masivos.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request


MAPA_URGENCIAS_GLPI = {
    "Baja": 2,
    "Media": 3,
    "Alta": 4,
    "Crítica": 5,
}

MAPA_GLPI_A_URGENCIA = {
    1: "Baja",
    2: "Baja",
    3: "Media",
    4: "Alta",
    5: "Crítica",
}


# Impacto en GLPI según el alcance percibido (1 muy bajo ... 5 muy alto).
MAPA_ALCANCE_IMPACTO = {"individual": 2, "grupo": 4, "institucional": 5}
# Tipo de ticket en GLPI: 1 = incidente (falla), 2 = solicitud (duda).
MAPA_TIPO_TICKET = {"falla": 1, "duda": 2}
# Ticket_User / Group_Ticket: 1 = solicitante, 2 = asignado, 3 = observador.
ACTOR_ASIGNADO = 2
# Ticket_Ticket: 1 = relacionado, 2 = duplicado.
VINCULO_DUPLICADO = 2
ESTADOS_ABIERTOS = (1, 2, 3, 4)
PERFIL_TECNICO = 6
PERFIL_AUTOSERVICIO = 1


class GLPIError(RuntimeError):
    """Error de conexión o de operación devuelto por GLPI."""


class ClienteGLPI:
    """Cliente para la API legacy de GLPI y el modo simulado explícito de pruebas."""

    def __init__(
        self,
        url_base: Optional[str] = None,
        usuario: Optional[str] = None,
        password: Optional[str] = None,
        app_token: Optional[str] = None,
        user_token: Optional[str] = None,
        modo_mock: bool = False,
    ):
        self.url_base = (url_base or os.getenv(
            "GLPI_API_URL", "http://localhost:8080/apirest.php"
        )).rstrip("/")
        self.usuario = usuario if usuario is not None else os.getenv("GLPI_USER", "glpi")
        self.password = password if password is not None else os.getenv("GLPI_PASSWORD", "glpi")
        self.app_token = app_token if app_token is not None else os.getenv("GLPI_APP_TOKEN", "")
        self.user_token = user_token if user_token is not None else os.getenv("GLPI_USER_TOKEN", "")
        self.modo_mock = modo_mock
        self.session_token: Optional[str] = None
        self.tickets_mock: Dict[int, Dict[str, Any]] = {}
        self.seguimientos_mock: Dict[int, List[str]] = {}
        self.notas_privadas_mock: Dict[int, List[str]] = {}
        # Otros objetos simulados: {"Group": {id: {...}}, "User": ..., "Ticket_User": ...}
        self.items_mock: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _solicitar(
        self,
        endpoint: str,
        metodo: str = "GET",
        payload: Optional[Dict[str, Any]] = None,
        incluir_autenticacion: bool = False,
        timeout: int = 5,
    ) -> Any:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.session_token:
            headers["Session-Token"] = self.session_token
        if self.app_token:
            headers["App-Token"] = self.app_token
        if incluir_autenticacion:
            if self.user_token:
                headers["Authorization"] = f"user_token {self.user_token}"
            else:
                auth = base64.b64encode(f"{self.usuario}:{self.password}".encode()).decode()
                headers["Authorization"] = f"Basic {auth}"

        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            f"{self.url_base}/{endpoint.lstrip('/')}",
            data=data,
            headers=headers,
            method=metodo,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode()
        except urllib.error.HTTPError as error:
            detalle = error.read().decode(errors="replace").strip()
            raise GLPIError(
                f"GLPI respondió HTTP {error.code} en {endpoint}: "
                f"{detalle or error.reason}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            motivo = getattr(error, "reason", error)
            raise GLPIError(f"No se pudo conectar con GLPI en {self.url_base}: {motivo}") from error

        if not body:
            return None
        try:
            respuesta = json.loads(body)
        except json.JSONDecodeError as error:
            raise GLPIError(f"GLPI devolvió una respuesta JSON inválida en {endpoint}.") from error
        if (
            isinstance(respuesta, list)
            and respuesta
            and isinstance(respuesta[0], str)
            and respuesta[0].startswith("ERROR")
        ):
            raise GLPIError(f"GLPI devolvió un error en {endpoint}: {respuesta}")
        return respuesta

    def _asegurar_sesion(self):
        if not self.modo_mock and not self.session_token:
            raise GLPIError("No hay una sesión activa con GLPI. Reinicia el dashboard para reconectar.")

    def conectar(self) -> bool:
        if self.modo_mock:
            self.session_token = "mock_session_token_12345"
            return True

        respuesta = self._solicitar(
            "initSession",
            incluir_autenticacion=True,
            timeout=8,
        )
        if (
            not isinstance(respuesta, dict)
            or not isinstance(respuesta.get("session_token"), str)
            or not respuesta["session_token"]
        ):
            raise GLPIError("GLPI no devolvió un session_token al iniciar sesión.")
        self.session_token = respuesta["session_token"]
        return True

    def obtener_ticket(self, id_ticket: int) -> Dict[str, Any]:
        if self.modo_mock:
            return self.tickets_mock.get(id_ticket, {})
        self._asegurar_sesion()
        respuesta = self._solicitar(f"Ticket/{id_ticket}")
        if not isinstance(respuesta, dict):
            raise GLPIError(f"GLPI devolvió datos inválidos para el ticket {id_ticket}.")
        return respuesta

    def obtener_tickets_nuevos(self) -> List[Dict[str, Any]]:
        """Obtiene tickets con estado Nuevo (status=1 en GLPI)."""
        if self.modo_mock:
            return [ticket for ticket in self.tickets_mock.values() if ticket.get("status") == 1]
        self._asegurar_sesion()
        respuesta = self._solicitar("Ticket?is_deleted=0&range=0-999")
        if not isinstance(respuesta, list):
            raise GLPIError("GLPI devolvió un listado de tickets con formato inesperado.")
        return [ticket for ticket in respuesta if ticket.get("status") == 1]

    def obtener_todos_los_tickets(self, limite: int = 100) -> List[Dict[str, Any]]:
        """Obtiene los tickets más recientes de GLPI."""
        if limite <= 0:
            return []
        if self.modo_mock:
            return sorted(
                self.tickets_mock.values(),
                key=lambda ticket: ticket.get("id", 0),
                reverse=True,
            )[:limite]
        self._asegurar_sesion()
        respuesta = self._solicitar(
            f"Ticket?is_deleted=0&range=0-{limite - 1}&order=DESC"
        )
        if not isinstance(respuesta, list):
            raise GLPIError("GLPI devolvió un listado de tickets con formato inesperado.")
        return sorted(respuesta, key=lambda ticket: int(ticket.get("id", 0)), reverse=True)

    def crear_ticket(
        self,
        nombre: str,
        contenido: str,
        urgencia_inicial: int = 3,
        solicitante_id: Optional[int] = None,
    ) -> int:
        """Crea un ticket y devuelve su identificador real de GLPI."""
        if self.modo_mock:
            nuevo_id = max(self.tickets_mock.keys(), default=0) + 1
            self.tickets_mock[nuevo_id] = {
                "id": nuevo_id,
                "name": nombre,
                "content": contenido,
                "status": 1,
                "urgency": urgencia_inicial,
            }
            return nuevo_id
        self._asegurar_sesion()
        datos = {"name": nombre, "content": contenido, "urgency": urgencia_inicial, "status": 1}
        if solicitante_id:
            datos["_users_id_requester"] = solicitante_id
        respuesta = self._solicitar("Ticket", metodo="POST", payload={"input": datos})
        if not isinstance(respuesta, dict) or not respuesta.get("id"):
            raise GLPIError(f"GLPI no confirmó la creación del ticket: {respuesta!r}")
        return int(respuesta["id"])

    def actualizar_ticket(
        self,
        id_ticket: int,
        urgencia_nombre: str,
        tecnico_nombre: str = "",
        formulario_nombre: str = "",
    ) -> bool:
        """Actualiza la urgencia y pone el ticket en curso en GLPI."""
        urgencia = MAPA_URGENCIAS_GLPI.get(urgencia_nombre, 3)
        if self.modo_mock:
            if id_ticket not in self.tickets_mock:
                self.tickets_mock[id_ticket] = {"id": id_ticket, "status": 1}
            self.tickets_mock[id_ticket].update({"urgency": urgencia, "status": 2})
            return True
        self._asegurar_sesion()
        self._solicitar(
            f"Ticket/{id_ticket}",
            metodo="PUT",
            payload={"input": {"id": id_ticket, "urgency": urgencia, "status": 2}},
        )
        return True

    def actualizar_urgencia(self, id_ticket: int, urgencia_nombre: str) -> bool:
        """Cambia únicamente la urgencia de un ticket existente en GLPI."""
        urgencia = MAPA_URGENCIAS_GLPI.get(urgencia_nombre)
        if urgencia is None:
            raise GLPIError(f"Urgencia no válida para GLPI: {urgencia_nombre}")
        if self.modo_mock:
            if id_ticket not in self.tickets_mock:
                self.tickets_mock[id_ticket] = {"id": id_ticket, "status": 1}
            self.tickets_mock[id_ticket]["urgency"] = urgencia
            return True
        self._asegurar_sesion()
        self._solicitar(
            f"Ticket/{id_ticket}",
            metodo="PUT",
            payload={"input": {"id": id_ticket, "urgency": urgencia}},
        )
        return True

    def registrar_respuesta_preliminar(self, id_ticket: int, respuesta_texto: str) -> bool:
        """Añade un seguimiento público al ticket."""
        return self._seguimiento(id_ticket, respuesta_texto, privado=False)

    def registrar_nota_privada(self, id_ticket: int, contenido: str) -> bool:
        """Añade un seguimiento privado (solo lo ven los técnicos)."""
        return self._seguimiento(id_ticket, contenido, privado=True)

    def _seguimiento(self, id_ticket: int, contenido: str, privado: bool) -> bool:
        if self.modo_mock:
            destino = self.notas_privadas_mock if privado else self.seguimientos_mock
            destino.setdefault(id_ticket, []).append(contenido)
            return True
        self._asegurar_sesion()
        self._solicitar(
            f"Ticket/{id_ticket}/ITILFollowup",
            metodo="POST",
            payload={
                "input": {
                    "items_id": id_ticket,
                    "itemtype": "Ticket",
                    "content": contenido,
                    "is_private": int(privado),
                }
            },
        )
        return True

    # --- Objetos genéricos (grupos, usuarios, categorías, vínculos, problemas) ----
    def crear_item(self, tipo: str, datos: Dict[str, Any]) -> int:
        if self.modo_mock:
            items = self.items_mock.setdefault(tipo, {})
            nuevo_id = max(items.keys(), default=0) + 1
            items[nuevo_id] = {"id": nuevo_id, **datos}
            return nuevo_id
        self._asegurar_sesion()
        respuesta = self._solicitar(tipo, metodo="POST", payload={"input": datos})
        if not isinstance(respuesta, dict) or not respuesta.get("id"):
            raise GLPIError(f"GLPI no confirmó la creación de {tipo}: {respuesta!r}")
        return int(respuesta["id"])

    def listar_items(self, tipo: str, limite: int = 1000) -> List[Dict[str, Any]]:
        if self.modo_mock:
            return list(self.items_mock.get(tipo, {}).values())
        self._asegurar_sesion()
        respuesta = self._solicitar(f"{tipo}?range=0-{max(0, limite - 1)}")
        if respuesta is None:
            return []
        if not isinstance(respuesta, list):
            raise GLPIError(f"GLPI devolvió un listado de {tipo} con formato inesperado.")
        return respuesta

    def buscar_por_nombre(self, tipo: str, nombre: str) -> Optional[Dict[str, Any]]:
        return next((i for i in self.listar_items(tipo) if str(i.get("name", "")) == nombre), None)

    def asegurar_item(self, tipo: str, nombre: str, datos: Dict[str, Any]) -> int:
        """Devuelve el id del objeto con ese nombre; si no existe, lo crea."""
        existente = self.buscar_por_nombre(tipo, nombre)
        if existente:
            return int(existente["id"])
        return self.crear_item(tipo, {"name": nombre, **datos})

    def asegurar_usuario(self, login: str, nombre: str, apellido: str, correo: str,
                         perfil: int = PERFIL_TECNICO, password: str = "Triagent2026!") -> int:
        existente = self.buscar_por_nombre("User", login)
        if existente:
            return int(existente["id"])
        return self.crear_item("User", {
            "name": login, "firstname": nombre, "realname": apellido,
            "password": password, "password2": password, "_useremails": [correo],
            "_profiles_id": perfil, "_entities_id": 0, "_is_recursive": 1,
        })

    def asegurar_en_grupo(self, usuario_id: int, grupo_id: int) -> None:
        enlaces = self.listar_items("Group_User", limite=5000)
        if not any(int(e.get("users_id", 0)) == usuario_id and int(e.get("groups_id", 0)) == grupo_id
                   for e in enlaces):
            self.crear_item("Group_User", {"groups_id": grupo_id, "users_id": usuario_id})

    # --- Decisión completa del agente sobre un ticket -----------------------------
    def aplicar_decision(
        self,
        id_ticket: int,
        urgencia_nombre: str,
        impacto: Optional[int] = None,
        tipo_ticket: Optional[int] = None,
        categoria_id: Optional[int] = None,
        tecnico_id: Optional[int] = None,
        grupo_id: Optional[int] = None,
        fecha_limite: Optional[str] = None,
    ) -> bool:
        """Escribe urgencia, impacto, tipo, categoría, asignación y fecha límite; pasa a "En curso"."""
        datos: Dict[str, Any] = {"urgency": MAPA_URGENCIAS_GLPI.get(urgencia_nombre, 3), "status": 2}
        opcionales = {
            "impact": impacto, "type": tipo_ticket, "itilcategories_id": categoria_id,
            "time_to_resolve": fecha_limite, "_users_id_assign": tecnico_id, "_groups_id_assign": grupo_id,
        }
        datos.update({k: v for k, v in opcionales.items() if v})
        if self.modo_mock:
            ticket = self.tickets_mock.setdefault(id_ticket, {"id": id_ticket, "status": 1})
            ticket.update({k: v for k, v in datos.items() if not k.startswith("_")})
            if tecnico_id:
                self.crear_item("Ticket_User", {"tickets_id": id_ticket, "users_id": tecnico_id, "type": ACTOR_ASIGNADO})
            if grupo_id:
                self.crear_item("Group_Ticket", {"tickets_id": id_ticket, "groups_id": grupo_id, "type": ACTOR_ASIGNADO})
            return True
        self._asegurar_sesion()
        self._solicitar(f"Ticket/{id_ticket}", metodo="PUT", payload={"input": {"id": id_ticket, **datos}})
        return True

    def vincular_duplicado(self, id_ticket: int, id_original: int) -> int:
        return self.crear_item("Ticket_Ticket", {
            "tickets_id_1": id_ticket, "tickets_id_2": id_original, "link": VINCULO_DUPLICADO,
        })

    def asegurar_problema(self, nombre: str, contenido: str, urgencia_nombre: str = "Crítica") -> int:
        """Problema que agrupa un incidente masivo (uno por incidente)."""
        valor = MAPA_URGENCIAS_GLPI.get(urgencia_nombre, 5)
        return self.asegurar_item("Problem", nombre, {"content": contenido, "urgency": valor, "impact": 5})

    def vincular_problema(self, id_problema: int, id_ticket: int) -> int:
        return self.crear_item("Problem_Ticket", {"problems_id": id_problema, "tickets_id": id_ticket})

    def carga_por_tecnico(self, tickets: Optional[List[Dict[str, Any]]] = None) -> Dict[int, int]:
        """Tickets abiertos asignados a cada usuario de GLPI: {users_id: cantidad}."""
        tickets = tickets if tickets is not None else self.obtener_todos_los_tickets(limite=1000)
        abiertos = {int(t["id"]) for t in tickets if int(t.get("status", 0) or 0) in ESTADOS_ABIERTOS}
        carga: Dict[int, int] = {}
        for enlace in self.listar_items("Ticket_User", limite=5000):
            if int(enlace.get("type", 0)) == ACTOR_ASIGNADO and int(enlace.get("tickets_id", 0)) in abiertos:
                usuario = int(enlace["users_id"])
                carga[usuario] = carga.get(usuario, 0) + 1
        return carga

    def asignaciones(self) -> Dict[int, List[int]]:
        """Técnicos asignados a cada ticket: {tickets_id: [users_id, ...]}."""
        resultado: Dict[int, List[int]] = {}
        for enlace in self.listar_items("Ticket_User", limite=5000):
            if int(enlace.get("type", 0)) == ACTOR_ASIGNADO:
                resultado.setdefault(int(enlace["tickets_id"]), []).append(int(enlace["users_id"]))
        return resultado

    def desconectar(self):
        if not self.modo_mock and self.session_token:
            try:
                self._solicitar("killSession", timeout=2)
            except GLPIError as error:
                print(f"Advertencia: no se pudo cerrar la sesión de GLPI: {error}")
        self.session_token = None
