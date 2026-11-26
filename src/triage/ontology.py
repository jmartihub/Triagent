"""Módulo de Ontología de Soporte TI.

Representación del conocimiento de la mesa de ayuda (config/ontology.yaml):
- Plataformas (servicios) y el grupo resolutor responsable de cada una.
- Grupos de soporte y técnicos, con especialidades y nivel.
- Políticas de SLA por urgencia.

Razonamiento de enrutamiento:
1. Plataforma: se combina la opción de "apoyo" que marcó el estudiante con un clasificador
   que lee el texto. Si el texto indica otra plataforma con confianza alta (o el apoyo es
   "Otra"), manda el texto: así un ticket de Teams marcado como "Pagos en línea" no termina
   en Tesorería.
2. Grupo: el responsable de la plataforma. Las consultas (dudas) van a la Mesa de Ayuda
   Nivel 1, que orienta y escala si hace falta.
3. Técnico: entre los del grupo, primero los especialistas en la plataforma; para Alta y
   Crítica, los de nivel 2; y entre los que quedan, el que tenga menos tickets abiertos
   asignados en GLPI (balanceo de carga).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import joblib
import yaml

RAIZ = Path(__file__).resolve().parents[2]
RUTA_MODELO_PLATAFORMA = RAIZ / "models" / "plataforma.joblib"
UMBRAL_PLATAFORMA_TEXTO = 0.6


@dataclass
class AsignacionTecnica:
    grupo_id: str
    grupo_nombre: str
    tecnico_id: str
    tecnico_nombre: str
    tecnico_correo: str
    plataforma_id: str
    plataforma_nombre: str
    tiempo_max_resolucion_horas: float
    tiempo_primera_respuesta_minutos: int
    explicacion_ontologica: str
    tecnico_login: str = ""
    tecnico_rol: str = ""
    tecnico_nivel: int = 1
    carga_tecnico: Optional[int] = None
    fuente_plataforma: str = "apoyo"           # "apoyo" | "texto"
    confianza_plataforma: Optional[float] = None
    motivos_tecnico: List[str] = field(default_factory=list)
    candidatos: List[Dict[str, Any]] = field(default_factory=list)


class OntologiaTI:
    def __init__(self, ruta_config: Optional[Path] = None, ruta_modelo_plataforma: Optional[Path] = None):
        self.ruta = ruta_config or (RAIZ / "config" / "ontology.yaml")
        self.datos: Dict[str, Any] = yaml.safe_load(self.ruta.read_text(encoding="utf-8"))
        self.servicios = self.datos.get("servicios_plataformas", {})
        self.grupos = self.datos.get("grupos_soporte", {})
        self.tecnicos = self.datos.get("tecnicos", [])
        self.sla = self.datos.get("politicas_sla", {})
        self.mapeo_apoyo = self.datos.get("mapeo_apoyo_plataforma", {})
        ruta_modelo = ruta_modelo_plataforma or RUTA_MODELO_PLATAFORMA
        self.modelo_plataforma = joblib.load(ruta_modelo) if ruta_modelo.exists() else None

    # --- 1. Plataforma -------------------------------------------------------------
    def plataforma_por_palabras(self, texto: str) -> str:
        """Respaldo sin modelo: palabras clave del texto."""
        texto = texto.lower()
        reglas = [
            ("teams", ["teams"]),
            ("red_wifi", ["wifi", "wi-fi", "red", "internet", "conexion", "switch"]),
            ("banner", ["banner", "materia", "horario", "moodle", "aula virtual", "campus virtual", "nota"]),
            ("correo", ["correo", "buzon", "office", "outlook", "onedrive"]),
            ("pagos_linea", ["pago", "pse", "recibo", "tarjeta", "banco", "factura", "liquidacion"]),
            ("sala_virtual", ["vdi", "sala virtual", "escritorio remoto"]),
            ("software_salas", ["navegador", "autocad", "spss", "matlab", "licencia", "software"]),
            ("computadores_fisicos", ["sala", "computador", "laboratorio", "pantalla", "teclado", "mouse"]),
        ]
        for plataforma, palabras in reglas:
            if any(p in texto for p in palabras):
                return plataforma
        return "accesos_cuentas"

    def identificar_plataforma(self, apoyo: str, asunto: str = "", descripcion: str = "") -> Dict[str, Any]:
        """Plataforma del ticket: combina el apoyo elegido con lo que dice el texto."""
        por_apoyo = self.mapeo_apoyo.get(apoyo)
        texto = f"{asunto} . {descripcion}"
        if self.modelo_plataforma is not None:
            probs = self.modelo_plataforma.predict_proba([texto])[0]
            idx = int(probs.argmax())
            por_texto, confianza = str(self.modelo_plataforma.classes_[idx]), float(probs[idx])
        else:
            por_texto, confianza = self.plataforma_por_palabras(texto), None

        if por_apoyo is None:
            return {"id": por_texto, "fuente": "texto", "confianza": confianza, "segun_apoyo": None}
        if por_texto != por_apoyo and confianza is not None and confianza >= UMBRAL_PLATAFORMA_TEXTO:
            return {"id": por_texto, "fuente": "texto", "confianza": confianza, "segun_apoyo": por_apoyo}
        return {"id": por_apoyo, "fuente": "apoyo", "confianza": confianza, "segun_apoyo": por_apoyo}

    # --- 2. Grupo ------------------------------------------------------------------
    def resolver_grupo(self, plataforma_id: str, tipo_solicitud: str = "falla") -> Dict[str, Any]:
        """Grupo resolutor: el responsable de la plataforma; las consultas van a Nivel 1."""
        if tipo_solicitud == "duda" and "mesa_ayuda_nivel_1" in self.grupos:
            return {"id": "mesa_ayuda_nivel_1", **self.grupos["mesa_ayuda_nivel_1"]}
        info_plat = self.servicios.get(plataforma_id)
        if info_plat and "grupo_responsable" in info_plat:
            grupo_id = info_plat["grupo_responsable"]
            return {"id": grupo_id, **self.grupos.get(grupo_id, {})}
        return {"id": "mesa_ayuda_nivel_1", **self.grupos.get("mesa_ayuda_nivel_1", {})}

    # --- 3. Técnico ----------------------------------------------------------------
    def seleccionar_tecnico(
        self,
        grupo_id: str,
        plataforma_id: str,
        urgencia: str,
        carga: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, Any]:
        """Elige técnico por especialidad, nivel y carga; devuelve también los motivos."""
        carga = carga or {}
        motivos = []
        candidatos = [t for t in self.tecnicos if t["grupo"] == grupo_id]
        if not candidatos:
            candidatos = [t for t in self.tecnicos if t["grupo"] == "mesa_ayuda_nivel_1"] or list(self.tecnicos)
            motivos.append("El grupo no tiene técnicos registrados: se usa la Mesa de Ayuda Nivel 1.")

        especialistas = [t for t in candidatos if plataforma_id in t.get("especialidades", [])]
        if especialistas:
            candidatos = especialistas
            motivos.append(f"Especialistas en la plataforma: {', '.join(t['nombre'] for t in especialistas)}.")

        if urgencia in ("Crítica", "Alta"):
            experimentados = [t for t in candidatos if t.get("nivel", 1) >= 2]
            if experimentados:
                candidatos = experimentados
                motivos.append(f"Urgencia {urgencia}: se priorizan técnicos de nivel 2.")

        def clave(t):
            return (carga.get(t["id"], 0), -t.get("nivel", 1), t["id"])

        elegido = min(candidatos, key=clave)
        if carga:
            motivos.append(
                "Menor carga actual: " + ", ".join(
                    f"{t['nombre']} {carga.get(t['id'], 0)} abiertos" for t in sorted(candidatos, key=clave)
                ) + "."
            )
        return {
            **elegido,
            "motivos": motivos,
            "candidatos": [
                {"id": t["id"], "nombre": t["nombre"], "carga": carga.get(t["id"], 0), "nivel": t.get("nivel", 1)}
                for t in sorted(candidatos, key=clave)
            ],
        }

    def obtener_politica_sla(self, urgencia: str) -> Dict[str, Any]:
        """Retorna los parámetros de SLA según el nivel de urgencia."""
        return self.sla.get(urgencia, self.sla.get("Media", {}))

    def enrutar_ticket(
        self,
        formulario: str,
        apoyo: str,
        urgencia: str,
        asunto: str = "",
        descripcion: str = "",
        tipo: str = "falla",
        carga: Optional[Mapping[str, int]] = None,
    ) -> AsignacionTecnica:
        """Ciclo completo de enrutamiento basado en conocimiento ontológico."""
        plataforma = self.identificar_plataforma(apoyo, asunto, descripcion)
        plataforma_id = plataforma["id"]
        plataforma_nombre = self.servicios.get(plataforma_id, {}).get("nombre", plataforma_id)

        grupo_info = self.resolver_grupo(plataforma_id, tipo)
        grupo_id = grupo_info["id"]
        grupo_nombre = grupo_info.get("nombre", grupo_id)

        tecnico = self.seleccionar_tecnico(grupo_id, plataforma_id, urgencia, carga)
        politica = self.obtener_politica_sla(urgencia)

        origen = (
            f"el texto del ticket (confianza {plataforma['confianza']:.0%}), aunque el apoyo elegido apuntaba a "
            f"'{self.servicios.get(plataforma['segun_apoyo'], {}).get('nombre', plataforma['segun_apoyo'])}'"
            if plataforma["fuente"] == "texto" and plataforma.get("segun_apoyo")
            else "el texto del ticket" if plataforma["fuente"] == "texto" else "la opción de apoyo elegida"
        )
        explicacion = (
            f"Plataforma '{plataforma_nombre}', identificada por {origen}. "
            f"{'Es una consulta, así que la atiende' if tipo == 'duda' else 'La gestiona'} el grupo "
            f"'{grupo_nombre}'. Con urgencia '{urgencia}', la política de SLA da máximo "
            f"{politica.get('tiempo_max_resolucion_horas', 24):g} h de resolución. Se asigna a "
            f"{tecnico['nombre']} ({tecnico['rol']})."
        )

        return AsignacionTecnica(
            grupo_id=grupo_id,
            grupo_nombre=grupo_nombre,
            tecnico_id=tecnico["id"],
            tecnico_nombre=tecnico["nombre"],
            tecnico_correo=tecnico["correo"],
            plataforma_id=plataforma_id,
            plataforma_nombre=plataforma_nombre,
            tiempo_max_resolucion_horas=politica.get("tiempo_max_resolucion_horas", 24.0),
            tiempo_primera_respuesta_minutos=politica.get("tiempo_primera_respuesta_minutos", 60),
            explicacion_ontologica=explicacion,
            tecnico_login=tecnico.get("login", ""),
            tecnico_rol=tecnico.get("rol", ""),
            tecnico_nivel=tecnico.get("nivel", 1),
            carga_tecnico=(carga or {}).get(tecnico["id"]) if carga else None,
            fuente_plataforma=plataforma["fuente"],
            confianza_plataforma=plataforma["confianza"],
            motivos_tecnico=tecnico["motivos"],
            candidatos=tecnico["candidatos"],
        )
