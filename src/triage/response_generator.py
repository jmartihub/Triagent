"""Respuesta preliminar para el estudiante (acción del agente).

Se redacta en secciones (avisos, asignación, sugerencia mientras tanto, cierre) y se entrega
en dos formatos: texto plano (consola, pruebas) y HTML (seguimiento público en GLPI, que
muestra el contenido como texto enriquecido).
"""

from dataclasses import dataclass, field
from html import escape
from typing import List, Optional, Tuple


GUIAS_AUTOSERVICIO = {
    "accesos_cuentas": (
        "Si olvidaste tu contraseña o tu usuario está bloqueado, prueba el autoservicio de "
        "restablecimiento en https://micuenta.universidad.edu.co/recuperar con tu documento de identidad."
    ),
    "red_wifi": (
        "Conéctate a la red 'WIFI-ESTUDIANTES' con tu usuario institucional sin el dominio "
        "@universidad.edu.co y revisa que tu equipo no tenga una IP fija configurada."
    ),
    "teams": (
        "Si la aplicación de Teams no inicia, entra desde el navegador en modo incógnito en "
        "https://teams.microsoft.com con tu correo institucional."
    ),
    "banner": (
        "Si Banner no carga, borra la caché y las cookies del navegador o intenta con Chrome o Firefox."
    ),
    "correo": (
        "Mientras tanto puedes entrar al correo desde https://outlook.office.com; si el buzón está lleno, "
        "vacía la carpeta de elementos eliminados."
    ),
    "pagos_linea": (
        "Si el dinero se debitó por PSE pero el recibo sigue pendiente, el banco puede tardar entre 2 y 24 horas "
        "en conciliar el pago. Ten a mano el comprobante con el código CUS."
    ),
    "liquidacion_matricula": (
        "Ten a mano tu número de liquidación y, si aplica, el soporte de la beca o descuento."
    ),
    "computadores_fisicos": (
        "Si estás en una sala presencial, avisa también al monitor de sala para que te reubique en un equipo operativo."
    ),
    "software_salas": (
        "Si necesitas software especializado (AutoCAD, SPSS, MATLAB) fuera de la sala, puedes usar la "
        "Sala Virtual (VDI) para conectarte a un equipo con licencia."
    ),
    "sala_virtual": (
        "Si la Sala Virtual no conecta, cierra la sesión, espera un minuto y vuelve a entrar desde el navegador."
    ),
}


@dataclass
class Respuesta:
    saludo: str
    avisos: List[Tuple[str, str]] = field(default_factory=list)   # (título, texto)
    asignacion: List[Tuple[str, str]] = field(default_factory=list)  # (campo, valor)
    sugerencia: Optional[str] = None
    cierre: str = ""

    @property
    def texto(self) -> str:
        lineas = [self.saludo]
        for titulo, texto in self.avisos:
            lineas.append(f"\n{titulo}: {texto}")
        lineas.append("\nDetalles de la asignación:")
        lineas += [f"- {campo}: {valor}" for campo, valor in self.asignacion]
        if self.sugerencia:
            lineas.append(f"\nMientras te atendemos: {self.sugerencia}")
        lineas.append(f"\n{self.cierre}")
        return "\n".join(lineas)

    @property
    def html(self) -> str:
        partes = [f"<p>{escape(self.saludo)}</p>"]
        for titulo, texto in self.avisos:
            partes.append(f"<p><strong>{escape(titulo)}.</strong> {escape(texto)}</p>")
        filas = "".join(f"<li><strong>{escape(c)}:</strong> {escape(v)}</li>" for c, v in self.asignacion)
        partes.append(f"<p><strong>Detalles de la asignación</strong></p><ul>{filas}</ul>")
        if self.sugerencia:
            partes.append(f"<p><strong>Mientras te atendemos:</strong> {escape(self.sugerencia)}</p>")
        partes.append(f"<p>{escape(self.cierre)}</p>")
        return "".join(partes)


class GeneradorRespuestaPreliminar:
    """Construye la comunicación inicial dirigida al estudiante."""

    def generar(
        self,
        id_ticket: str,
        formulario_elegido: str,
        formulario_correcto: str,
        hubo_reenrutamiento: bool,
        urgencia: str,
        grupo_nombre: str,
        tecnico_nombre: str,
        plataforma_id: str,
        horas_sla: float,
        horas_estimadas: Optional[float] = None,
        es_duplicado: bool = False,
        id_ticket_original: Optional[str] = None,
        es_incidente_masivo: bool = False,
        riesgo_seguridad_personal: bool = False,
        incidente_navegador_en_evaluacion: bool = False,
    ) -> Respuesta:
        r = Respuesta(saludo=f"Hola, recibimos tu solicitud #{id_ticket} y ya está asignada.")

        if riesgo_seguridad_personal:
            r.avisos.append((
                "Atención inmediata",
                "Describes un posible peligro físico. No esperes una respuesta por este medio: avisa ahora al "
                "monitor de sala y a una persona cercana para que te ayuden presencialmente. Si te sientes en "
                "riesgo, pide que llamen al servicio local de emergencias. No fuerces ni manipules el equipo.",
            ))
        if incidente_navegador_en_evaluacion:
            r.avisos.append((
                "Evaluación en curso",
                "Avisa ahora al docente o supervisor para que deje constancia de la interrupción y te indique cómo "
                "continuar. No ingreses credenciales ni descargues archivos desde esa página.",
            ))
        if es_incidente_masivo:
            r.avisos.append((
                "Falla general",
                "Detectamos varios reportes de la misma falla en este momento. Tu caso quedó vinculado al "
                "incidente general, que se atiende con prioridad.",
            ))
        if es_duplicado and id_ticket_original:
            r.avisos.append((
                "Solicitud relacionada",
                f"Encontramos una solicitud abierta parecida (#{id_ticket_original}); ambas quedaron vinculadas.",
            ))
        if hubo_reenrutamiento and formulario_elegido != formulario_correcto:
            r.avisos.append((
                "Ajuste de categoría",
                f"Elegiste el formulario «{formulario_elegido}», pero por el contenido corresponde a "
                f"«{formulario_correcto}». Lo corregimos y enviamos el caso al equipo responsable.",
            ))

        r.asignacion = [
            ("Urgencia", urgencia),
            ("Área", grupo_nombre),
            ("Especialista", tecnico_nombre),
            ("Tiempo máximo de solución", f"{horas_sla:g} horas"),
        ]
        if horas_estimadas:
            r.asignacion.append(("Tiempo estimado con la cola actual", f"~{horas_estimadas:g} horas"))

        if not riesgo_seguridad_personal and not incidente_navegador_en_evaluacion:
            r.sugerencia = GUIAS_AUTOSERVICIO.get(plataforma_id)

        if riesgo_seguridad_personal:
            r.cierre = "Esta respuesta no sustituye la ayuda presencial inmediata. Mesa de Ayuda TI."
        elif incidente_navegador_en_evaluacion:
            r.cierre = ("El equipo de TI también revisará el caso; no esperes esa respuesta para avisar al docente. "
                        "Mesa de Ayuda TI.")
        else:
            r.cierre = "El especialista revisará tu caso y te responderá por este medio. Mesa de Ayuda TI."
        return r
