"""Orquestador del agente inteligente de triaje (Tooli / GLPI).

Ciclo de agente de Russell & Norvig:
1. PERCEPCIÓN
   - Clasificadores de urgencia (MLP) y de formulario correcto, con su distribución.
   - Un clasificador por factor de la rúbrica (tipo, alcance, bloquea, plazo, alternativa)
     que devuelve una distribución de probabilidad por factor.
   - Frases explícitas de config/senales.yaml como evidencia adicional.
   - Señales especiales: incidente ya resuelto, riesgo físico, navegador bloqueado en examen.
2. RAZONAMIENTO
   - Inferencia probabilística sobre los 72 mundos posibles de factores (inferencia.py) y
     decisión de costo mínimo (subestimar una urgencia cuesta más que sobreestimarla).
   - Motor de lógica de primer orden: deduce la urgencia del mundo más probable y deja la
     prueba formal (traza explicable).
   - Razonamiento basado en casos: correcciones humanas de tickets parecidos.
   - Ontología: plataforma (apoyo + texto), grupo, técnico (especialidad, nivel y carga) y SLA.
   - DBSCAN: duplicados e incidentes masivos.
   - Regresión: horas estimadas y riesgo de incumplir el SLA.
3. ACCIÓN
   - Urgencia, formulario, técnico, respuesta preliminar; el dashboard lo escribe en GLPI.
4. MEMORIA
   - De trabajo (tickets recientes) y de largo plazo (correcciones de técnicos).

Cada paso deja un registro legible en `DecisionAgente.pasos`, que el panel muestra al
técnico, y la traza formal en `justificacion_fol`.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional
import unicodedata

import joblib
import yaml

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from triage.clustering import DetectorIncidentesNoSupervisado, ResultadoClustering  # noqa: E402
from triage.factor_model import RUTA_MODELOS as RUTA_MODELOS_FACTORES, VALORES, PercepcionFactores  # noqa: E402
from triage.fol_rules import DeduccionFOL, MotorInferenciaFOL  # noqa: E402
from triage.inferencia import UMBRAL_REVISION, inferir  # noqa: E402
from triage.ontology import AsignacionTecnica, OntologiaTI  # noqa: E402
from triage.response_generator import GeneradorRespuestaPreliminar  # noqa: E402
from triage.sla_regression import EstimadorSLA  # noqa: E402

NIVELES_URGENCIA = ("Baja", "Media", "Alta", "Crítica")
CARGA_COLA_POR_DEFECTO = 12
UMBRAL_FORMULARIO = 0.60
UMBRAL_CASO_SIMILAR = 0.55


def limpiar_texto(texto: str) -> str:
    """Normaliza tildes y minúsculas para matching semántico robusto."""
    norm = unicodedata.normalize("NFD", texto)
    return "".join(c for c in norm if unicodedata.category(c) != "Mn").lower()


def cargar_senales(ruta: Optional[Path] = None) -> Dict[str, tuple]:
    """Carga las frases de config/senales.yaml normalizadas igual que el texto del ticket."""
    ruta = ruta or (RAIZ / "config" / "senales.yaml")
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    return {
        clave: tuple(limpiar_texto(str(frase)) for frase in (frases or []))
        for clave, frases in datos.items()
    }


SENALES = cargar_senales()


def _patron(frase: str):
    return re.compile(r"(?<!\w)" + re.escape(frase) + r"(?!\w)")


# Las frases se buscan como palabras completas: "como" no debe coincidir dentro de "incomodo".
PATRONES = {clave: tuple((frase, _patron(frase)) for frase in frases) for clave, frases in SENALES.items()}


def buscar_frase(texto_b: str, clave: str) -> Optional[str]:
    """Primera frase del grupo `clave` que aparece como palabra(s) completa(s) en el texto."""
    return next((frase for frase, patron in PATRONES[clave] if patron.search(texto_b)), None)


FACTORES_RUBRICA = ("tipo", "alcance", "bloquea", "plazo", "alternativa")
ORDEN_ALCANCE = ("individual", "grupo", "institucional")
ORDEN_PLAZO = ("ninguno", "cercano", "inmediato")
NOMBRES_FACTOR = {
    "tipo": "Tipo", "alcance": "Alcance", "bloquea": "Bloquea", "plazo": "Plazo", "alternativa": "Alternativa",
}

NEGACIONES = ("no tengo ", "no tenemos ", "no hay ", "sin ", "tampoco ", "ni ")


def aparece_sin_negar(texto_b: str, frase: str) -> bool:
    """True si la frase aparece al menos una vez (como palabras completas) sin una negación justo antes."""
    for coincidencia in _patron(frase).finditer(texto_b):
        inicio = coincidencia.start()
        if not texto_b[max(0, inicio - 12):inicio].endswith(NEGACIONES):
            return True
    return False


def factores_por_frases(texto_b: str, tiene_pregunta: bool = False) -> Dict[str, Any]:
    """Factores según las frases explícitas de config/senales.yaml.

    Además de los factores devuelve "evidencia" (qué grupos de frases aparecieron, para
    distinguir "la frase dice que no" de "no hay ninguna frase") y "coincidencias" (la
    primera frase encontrada de cada grupo, para mostrarla al técnico).
    """
    coincidencias = {clave: buscar_frase(texto_b, clave) for clave in SENALES}
    # "no tengo otro computador" contiene "otro computador": una alternativa negada no cuenta.
    coincidencias["con_alternativa"] = next(
        (frase for frase in SENALES["con_alternativa"] if aparece_sin_negar(texto_b, frase)), None
    )
    evidencia = {clave: frase is not None for clave, frase in coincidencias.items()}
    ya_resuelto = evidencia["incidente_resuelto"]

    if ya_resuelto or ((evidencia["consulta"] or tiene_pregunta) and not evidencia["falla"]):
        tipo = "duda"
    else:
        tipo = "falla"

    if evidencia["alcance_institucional"]:
        alcance = "institucional"
    elif evidencia["alcance_grupo"]:
        alcance = "grupo"
    else:
        alcance = "individual"

    # Las frases que niegan el bloqueo prevalecen sobre las que lo afirman.
    bloquea = not ya_resuelto and not evidencia["no_bloquea"] and evidencia["bloqueo"]

    if ya_resuelto:
        plazo = "ninguno"
    elif evidencia["plazo_inmediato"]:
        plazo = "inmediato"
    elif evidencia["plazo_cercano"]:
        plazo = "cercano"
    else:
        plazo = "ninguno"

    alternativa = evidencia["con_alternativa"] and not evidencia["sin_alternativa"]
    return {"tipo": tipo, "alcance": alcance, "bloquea": bloquea, "plazo": plazo,
            "alternativa": alternativa, "evidencia": evidencia, "coincidencias": coincidencias}


def evidencia_explicita(frases: Dict[str, Any], tiene_pregunta: bool = False) -> Dict[str, Dict[str, Any]]:
    """Valor que indica una frase explícita para cada factor (solo los factores con frase)."""
    ev, co = frases["evidencia"], frases["coincidencias"]
    resultado: Dict[str, Dict[str, Any]] = {}
    if ev["falla"]:
        resultado["tipo"] = {"valor": "falla", "frase": co["falla"]}
    elif ev["consulta"]:
        resultado["tipo"] = {"valor": "duda", "frase": co["consulta"]}
    elif tiene_pregunta:
        resultado["tipo"] = {"valor": "duda", "frase": "?"}
    if ev["alcance_institucional"]:
        resultado["alcance"] = {"valor": "institucional", "frase": co["alcance_institucional"]}
    elif ev["alcance_grupo"]:
        resultado["alcance"] = {"valor": "grupo", "frase": co["alcance_grupo"]}
    if ev["no_bloquea"]:
        resultado["bloquea"] = {"valor": False, "frase": co["no_bloquea"]}
    elif ev["bloqueo"]:
        resultado["bloquea"] = {"valor": True, "frase": co["bloqueo"]}
    if ev["plazo_inmediato"]:
        resultado["plazo"] = {"valor": "inmediato", "frase": co["plazo_inmediato"]}
    elif ev["plazo_cercano"]:
        resultado["plazo"] = {"valor": "cercano", "frase": co["plazo_cercano"]}
    if ev["sin_alternativa"]:
        resultado["alternativa"] = {"valor": False, "frase": co["sin_alternativa"]}
    elif ev["con_alternativa"]:
        resultado["alternativa"] = {"valor": True, "frase": co["con_alternativa"]}
    return resultado


def combinar_factores(frases: Dict[str, Any], modelo: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Combinación determinista de frases y modelos (versión 2 del agente, se conserva para comparar).

    Regla: si hay una frase explícita sobre un factor, esa evidencia manda (para alcance y
    plazo se toma el valor más grave entre frase y modelo); si no hay frase, decide el modelo.
    """
    base = {f: frases[f] for f in FACTORES_RUBRICA}
    if not modelo:
        return base
    ev = frases["evidencia"]
    if ev["incidente_resuelto"]:
        return base

    def mas_grave(orden, a, b):
        return orden[max(orden.index(a), orden.index(b))]

    return {
        "tipo": modelo["tipo"],
        "alcance": (
            mas_grave(ORDEN_ALCANCE, frases["alcance"], modelo["alcance"])
            if ev["alcance_institucional"] or ev["alcance_grupo"] else modelo["alcance"]
        ),
        "bloquea": (
            frases["bloquea"] if ev["no_bloquea"] or ev["bloqueo"] else modelo["bloquea"]
        ),
        "plazo": (
            mas_grave(ORDEN_PLAZO, frases["plazo"], modelo["plazo"])
            if ev["plazo_inmediato"] or ev["plazo_cercano"] else modelo["plazo"]
        ),
        "alternativa": (
            frases["alternativa"] if ev["con_alternativa"] or ev["sin_alternativa"] else modelo["alternativa"]
        ),
    }


def distribucion_desde_frases(frases: Dict[str, Any]) -> Dict[str, Dict[Any, float]]:
    """Sin modelos por factor: distribución casi segura en el valor que dan las frases."""
    dist = {}
    for factor in FACTORES_RUBRICA:
        valores = VALORES[factor]
        dist[factor] = {v: (0.9 if v == frases[factor] else 0.1 / (len(valores) - 1)) for v in valores}
    return dist


def detectar_riesgo_seguridad_personal(texto: str) -> bool:
    """Detecta expresiones explícitas de peligro físico que requieren atención inmediata."""
    return buscar_frase(texto, "riesgo_seguridad_personal") is not None


def _paso(etapa: str, titulo: str, detalle: str, nivel: str = "info", formal: str = "") -> Dict[str, str]:
    return {"etapa": etapa, "titulo": titulo, "detalle": detalle, "nivel": nivel, "formal": formal}


def _valor_legible(factor: str, valor: Any) -> str:
    if isinstance(valor, bool):
        return "sí" if valor else "no"
    return str(valor)


@dataclass
class DecisionAgente:
    id_ticket: str
    urgencia_final: str
    formulario_final: str
    hubo_cambio_formulario: bool
    grupo_asignado: str
    tecnico_asignado: str
    tecnico_correo: str
    tiempo_sla_horas: float
    horas_estimadas_resolucion: float
    nivel_riesgo_sla: str
    es_duplicado: bool
    ticket_original_id: Optional[str]
    es_incidente_masivo: bool
    id_incidente_masivo: Optional[str]
    requiere_revision_humana: bool
    respuesta_preliminar: str
    justificacion_fol: List[str]
    explicacion_ontologica: str
    seguridad_ml_activada: bool
    confianza_ml_urgencia: float
    confianza_ml_formulario: float
    aprendizaje_humano_aplicado: bool = False
    factores: Dict[str, Any] = field(default_factory=dict)
    # --- Detalle para el panel y para GLPI ---
    probabilidad_urgencia: float = 0.0
    distribucion_urgencia: Dict[str, float] = field(default_factory=dict)
    urgencia_modelo_directo: str = ""
    factores_detalle: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    pasos: List[Dict[str, str]] = field(default_factory=list)
    reglas_disparadas: List[str] = field(default_factory=list)
    plataforma_id: str = ""
    plataforma_nombre: str = ""
    fuente_plataforma: str = "apoyo"
    grupo_id: str = ""
    tecnico_id: str = ""
    tecnico_login: str = ""
    tecnico_rol: str = ""
    tecnico_nivel: int = 1
    motivos_tecnico: List[str] = field(default_factory=list)
    candidatos_tecnico: List[Dict[str, Any]] = field(default_factory=list)
    tiempo_primera_respuesta_minutos: int = 60
    fecha_limite_sla: str = ""
    escalamiento_inmediato: bool = False
    motivo_revision: str = ""
    respuesta_html: str = ""
    palabras_clave_incidente: List[str] = field(default_factory=list)
    miembros_incidente: List[str] = field(default_factory=list)
    urgencia_inferida: str = ""   # la del cálculo probabilístico, antes de memoria, seguridad y DBSCAN


def _leer_jsonl(ruta: Path) -> List[Dict[str, Any]]:
    return [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines() if linea.strip()]


class MemoriaAgente:
    """Gestiona la memoria episódica y el aprendizaje activo basado en casos (CBR).

    - ruta_log: correcciones humanas (append-only). Una línea con "anulada": true deja sin
      efecto la corrección vigente de ese ticket.
    - ruta_decisiones: si se indica, las decisiones del agente se guardan en disco para que el
      dashboard las muestre después de reiniciar. Sin ella solo viven en memoria.
    """

    def __init__(self, ruta_log: Optional[Path] = None, ruta_decisiones: Optional[Path] = None):
        self.ruta_log = ruta_log or (RAIZ / "data" / "feedback_log.jsonl")
        self.ruta_log.parent.mkdir(parents=True, exist_ok=True)
        self.ruta_decisiones = ruta_decisiones
        self.historial_decisiones: Dict[str, Dict[str, Any]] = {}
        if ruta_decisiones and ruta_decisiones.exists():
            for registro in _leer_jsonl(ruta_decisiones):
                id_ticket = str(registro.get("decision", {}).get("id_ticket", ""))
                if id_ticket:
                    self.historial_decisiones[id_ticket] = registro

    def guardar_decision(self, decision: DecisionAgente, ticket_original: Dict[str, Any]):
        registro = {
            "timestamp": datetime.now().isoformat(),
            "ticket": ticket_original,
            "decision": asdict(decision),
        }
        self.historial_decisiones[str(decision.id_ticket)] = registro
        if self.ruta_decisiones:
            self.ruta_decisiones.parent.mkdir(parents=True, exist_ok=True)
            with self.ruta_decisiones.open("a", encoding="utf-8") as f:
                f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")

    def anotar(self, id_ticket: str, clave: str, valor: Any):
        """Agrega un dato al registro de una decisión (p. ej. las acciones hechas en GLPI)."""
        registro = self.historial_decisiones.get(str(id_ticket))
        if registro is None:
            return
        registro[clave] = valor
        if self.ruta_decisiones:
            with self.ruta_decisiones.open("a", encoding="utf-8") as f:
                f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")

    def reasignar_id(self, id_anterior: str, id_nuevo: str):
        """Cambia el identificador provisional de una decisión por el definitivo de GLPI."""
        registro = self.historial_decisiones.pop(str(id_anterior), None)
        if registro is None:
            return
        registro["decision"]["id_ticket"] = str(id_nuevo)
        registro["ticket"]["id"] = str(id_nuevo)
        self.historial_decisiones[str(id_nuevo)] = registro

    def registrar_feedback_humano(
        self,
        id_ticket: str,
        urgencia_humana: str,
        formulario_humano: Optional[str],
        tecnico_humano: Optional[str] = None,
        comentarios: str = "",
        asunto: str = "",
        descripcion: str = "",
        urgencia_anterior: Optional[str] = None,
    ):
        """Registra la corrección efectuada por un técnico humano para aprendizaje en caliente."""
        if not asunto and str(id_ticket) in self.historial_decisiones:
            t = self.historial_decisiones[str(id_ticket)]["ticket"]
            asunto = t.get("asunto", "")
            descripcion = t.get("descripcion", "")

        registro = {
            "timestamp": datetime.now().isoformat(),
            "id_ticket": str(id_ticket),
            "asunto": asunto,
            "descripcion": descripcion,
            "texto_completo": f"{asunto} {descripcion}".strip(),
            "urgencia_anterior": urgencia_anterior,
            "urgencia_corregida": urgencia_humana,
            "formulario_corregido": formulario_humano,
            "tecnico_corregido": tecnico_humano,
            "comentarios": comentarios,
        }
        self._agregar_al_log(registro)

    def _agregar_al_log(self, registro: Dict[str, Any]):
        with self.ruta_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    def leer_correcciones(self) -> List[Dict[str, Any]]:
        """Todas las líneas del log, en orden cronológico."""
        if not self.ruta_log.exists():
            return []
        return _leer_jsonl(self.ruta_log)

    def correcciones_vigentes(self) -> Dict[str, Dict[str, Any]]:
        """Última corrección de cada ticket, sin las anuladas."""
        vigentes: Dict[str, Dict[str, Any]] = {}
        for c in self.leer_correcciones():
            id_ticket = str(c.get("id_ticket", ""))
            if c.get("anulada"):
                vigentes.pop(id_ticket, None)
            elif c.get("texto_completo"):
                # Se reinserta para que el orden refleje la corrección más reciente.
                vigentes.pop(id_ticket, None)
                vigentes[id_ticket] = c
        return vigentes

    def anular_correccion(self, id_ticket: str) -> Optional[Dict[str, Any]]:
        """Deja sin efecto la corrección vigente de un ticket y la devuelve (None si no hay)."""
        vigente = self.correcciones_vigentes().get(str(id_ticket))
        if vigente is None:
            return None
        self._agregar_al_log({
            "timestamp": datetime.now().isoformat(),
            "id_ticket": str(id_ticket),
            "anulada": True,
            "corrección_anulada": vigente.get("timestamp"),
        })
        return vigente

    def buscar_caso_similar(self, texto_ticket: str, umbral: float = UMBRAL_CASO_SIMILAR) -> Optional[Dict[str, Any]]:
        """Busca en la memoria si un técnico ya corrigió un caso semánticamente similar."""
        try:
            # Un ticket puede corregirse varias veces: solo cuenta su corrección más reciente.
            casos_con_texto = list(self.correcciones_vigentes().values())
        except (OSError, ValueError):
            return None
        if not casos_con_texto:
            return None

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        textos_historicos = [c["texto_completo"] for c in casos_con_texto]
        vec = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2))
        try:
            mat = vec.fit_transform(textos_historicos + [texto_ticket])
            sims = cosine_similarity(mat[-1], mat[:-1])[0]
            # Ante empate de similitud, preferir la corrección más reciente.
            max_idx = len(sims) - 1 - int(np.argmax(sims[::-1]))
            if sims[max_idx] >= umbral:
                caso = dict(casos_con_texto[max_idx])
                caso["similitud"] = float(sims[max_idx])
                return caso
        except ValueError:
            pass
        return None


class AgenteTriaje:
    def __init__(self, usar_deep_learning: bool = False):
        self.usar_deep_learning = usar_deep_learning
        self.ontologia = OntologiaTI()
        self.motor_fol = MotorInferenciaFOL(umbral_confianza_minima=UMBRAL_REVISION)
        self.clustering = DetectorIncidentesNoSupervisado()
        self.generador_respuesta = GeneradorRespuestaPreliminar()
        self.memoria = MemoriaAgente()
        # Tickets abiertos en la cola; alimenta la estimación de SLA. El dashboard la
        # actualiza con los datos de GLPI; sin esa información se usa un valor típico.
        self.carga_cola = CARGA_COLA_POR_DEFECTO
        # Tickets abiertos asignados a cada técnico (id de la ontología -> cantidad).
        # El dashboard la lee de GLPI; vacía, el técnico se elige solo por especialidad y nivel.
        self.carga_tecnicos: Dict[str, int] = {}

        ruta_sla = RAIZ / "models" / "sla_regression.joblib"
        self.estimador_sla = EstimadorSLA.cargar(ruta_sla) if ruta_sla.exists() else None
        self._cargar_modelos()

    def _cargar_modelos(self):
        sufijo = "_deep" if self.usar_deep_learning else ""
        ruta_urg = RAIZ / "models" / f"urgencia{sufijo}.joblib"
        ruta_form = RAIZ / "models" / f"formulario{sufijo}.joblib"

        if not ruta_urg.exists():
            ruta_urg = RAIZ / "models" / "urgencia.joblib"
        if not ruta_form.exists():
            ruta_form = RAIZ / "models" / "formulario.joblib"

        self.modelo_urgencia = joblib.load(ruta_urg) if ruta_urg.exists() else None
        self.modelo_formulario = joblib.load(ruta_form) if ruta_form.exists() else None
        # Sin models/factores.joblib la percepción usa solo las frases de config/senales.yaml.
        self.percepcion_factores = (
            PercepcionFactores.cargar(RUTA_MODELOS_FACTORES) if RUTA_MODELOS_FACTORES.exists() else None
        )

    # --- 1. PERCEPCIÓN ------------------------------------------------------------
    def percibir(self, ticket: Dict[str, Any]) -> Dict[str, Any]:
        asunto = ticket.get("asunto", "")
        descripcion = ticket.get("descripcion", "")
        form_elegido = ticket.get("formulario_elegido", "Fallas Técnicas TIC")
        apoyo = ticket.get("apoyo", "Otra")

        texto_urg = f"{form_elegido} | {apoyo} | {asunto} | {descripcion}"
        texto_form = f"{asunto} . {descripcion}"

        dist_ml = {"Media": 1.0}
        if self.modelo_urgencia and hasattr(self.modelo_urgencia, "predict_proba"):
            probs = self.modelo_urgencia.predict_proba([texto_urg])[0]
            dist_ml = {str(c): float(p) for c, p in zip(self.modelo_urgencia.classes_, probs)}
        pred_urg = max(dist_ml, key=dist_ml.get)

        pred_form, conf_form = form_elegido, 0.50
        if self.modelo_formulario and hasattr(self.modelo_formulario, "predict_proba"):
            probs_f = self.modelo_formulario.predict_proba([texto_form])[0]
            pred_form = str(self.modelo_formulario.classes_[probs_f.argmax()])
            conf_form = float(probs_f.max())

        texto_b = limpiar_texto(f"{asunto} {descripcion}")
        tiene_pregunta = "?" in f"{asunto} {descripcion}"
        riesgo_seguridad_personal = detectar_riesgo_seguridad_personal(texto_b)
        frases = factores_por_frases(texto_b, tiene_pregunta=tiene_pregunta)
        evidencia = evidencia_explicita(frases, tiene_pregunta)

        if self.percepcion_factores:
            dist_factores = self.percepcion_factores.distribuciones(texto_urg)
            modelo = {f: max(d, key=d.get) for f, d in dist_factores.items()}
        else:
            dist_factores = distribucion_desde_frases(frases)
            modelo = None

        return {
            "pred_urg": pred_urg,
            "conf_urg": dist_ml[pred_urg],
            "dist_ml": dist_ml,
            "pred_form": pred_form,
            "conf_form": conf_form,
            "dist_factores": dist_factores,
            "factores_frases": {f: frases[f] for f in FACTORES_RUBRICA},
            "factores_modelo": modelo,
            "factores_v2": combinar_factores(frases, modelo),
            "evidencia_frases": evidencia,
            "coincidencias": frases["coincidencias"],
            "ya_resuelto": frases["evidencia"]["incidente_resuelto"],
            "riesgo_seguridad_personal": riesgo_seguridad_personal,
            "senal_navegador": frases["evidencia"]["navegador"],
            "senal_evaluacion": frases["evidencia"]["evaluacion"],
        }

    # --- 2. RAZONAMIENTO ---------------------------------------------------------
    def _inferencia(self, percepciones: Dict[str, Any]):
        if percepciones["ya_resuelto"]:
            return None
        return inferir(
            percepciones["dist_factores"],
            {f: e["valor"] for f, e in percepciones["evidencia_frases"].items()},
            percepciones["dist_ml"],
        )

    def _detalle_factores(self, factores: Dict[str, Any], percepciones: Dict[str, Any], inferencia) -> Dict[str, Dict[str, Any]]:
        detalle = {}
        for f in FACTORES_RUBRICA:
            valor = factores[f]
            ev = percepciones["evidencia_frases"].get(f)
            prob = inferencia.factores_ajustados[f].get(valor) if inferencia else 1.0
            if inferencia and f == "alcance" and factores["tipo"] == "duda":
                fuente, frase = "regla", "una consulta se trata como individual"
            elif ev is not None and ev["valor"] == valor:
                fuente, frase = "frase", ev["frase"]
            else:
                fuente, frase = "modelo", None
            detalle[f] = {"valor": valor, "probabilidad": round(float(prob or 0.0), 4), "fuente": fuente, "frase": frase}
        return detalle

    def razonar(self, ticket: Dict[str, Any], percepciones: Dict[str, Any]) -> Dict[str, Any]:
        id_t = ticket.get("id", "sim_000000")
        form_elegido = ticket.get("formulario_elegido", "Fallas Técnicas TIC")
        apoyo = ticket.get("apoyo", "Otra")
        asunto = ticket.get("asunto", "")
        descripcion = ticket.get("descripcion", "")
        texto_busqueda = f"{asunto} {descripcion}".strip()
        pasos: List[Dict[str, str]] = []

        # A. Inferencia probabilística sobre los mundos posibles de factores.
        inferencia = self._inferencia(percepciones)
        if inferencia:
            factores = dict(inferencia.mundo_explicativo.factores)
            probabilidad = inferencia.probabilidad
            distribucion = inferencia.distribucion
            dist_txt = " · ".join(f"{u} {distribucion[u]:.0%}" for u in reversed(NIVELES_URGENCIA))
            pasos.append(_paso(
                "Inferencia probabilística",
                f"Urgencia más conveniente: {inferencia.urgencia} ({probabilidad:.0%})",
                f"Combinando los cinco factores (72 escenarios posibles) con el modelo neuronal: {dist_txt}. "
                "Se elige la urgencia de menor costo esperado (dejar un caso Crítico como Baja o Media es el error más caro).",
            ))
        else:
            factores = {"tipo": "falla", "alcance": "individual", "bloquea": False, "plazo": "ninguno", "alternativa": False}
            probabilidad = 0.95
            distribucion = {"Baja": 0.95, "Media": 0.05, "Alta": 0.0, "Crítica": 0.0}
            pasos.append(_paso("Percepción", "El estudiante avisa que ya se resolvió",
                               f"Frase detectada: «{percepciones['coincidencias'].get('incidente_resuelto')}».", "ok"))

        # B. Motor FOL: deduce la urgencia del mundo explicativo y deja la prueba formal.
        deduccion_fol = self.motor_fol.razonar(
            id_ticket=id_t,
            tipo=factores["tipo"],
            alcance=factores["alcance"],
            bloquea=factores["bloquea"],
            plazo=factores["plazo"],
            alternativa=factores["alternativa"],
            urgencia_predicha_ml=percepciones["pred_urg"],
            confianza_ml=probabilidad,
            ya_resuelto=percepciones.get("ya_resuelto", False),
        )
        urgencia_final = deduccion_fol.urgencia_deducida
        reglas = [r for r in deduccion_fol.reglas_disparadas if r != "FOL-ESC01"]
        pasos.append(_paso(
            "Lógica de primer orden",
            f"Regla {', '.join(reglas) or '—'} ⇒ {urgencia_final}",
            "Con " + ", ".join(f"{NOMBRES_FACTOR[f].lower()} = {_valor_legible(f, factores[f])}" for f in FACTORES_RUBRICA)
            + f", la rúbrica deduce urgencia {urgencia_final}.",
            "ok",
            formal=next((t for t in deduccion_fol.trazabilidad_deductiva if t.startswith(f"[{reglas[0]}]")), "") if reglas else "",
        ))
        motivo_revision = ""
        if probabilidad < UMBRAL_REVISION:
            motivo_revision = f"La probabilidad de la urgencia elegida es {probabilidad:.0%} (< {UMBRAL_REVISION:.0%})."
            pasos.append(_paso("Red de seguridad", "Requiere revisión humana", motivo_revision, "alerta"))
        if deduccion_fol.seguridad_ml_activada and percepciones["pred_urg"] != urgencia_final and \
                NIVELES_URGENCIA.index(percepciones["pred_urg"]) < NIVELES_URGENCIA.index(urgencia_final):
            pasos.append(_paso(
                "Red de seguridad",
                f"El modelo directo subestimaba el caso ({percepciones['pred_urg']})",
                f"Las reglas, con los factores percibidos, demuestran {urgencia_final}; prevalece la regla.",
                "alerta",
            ))

        aprendizaje_humano_aplicado = False
        # C. Razonamiento basado en casos: ¿un técnico corrigió un caso similar?
        caso_feedback = self.memoria.buscar_caso_similar(texto_busqueda)
        urg_corregida = caso_feedback.get("urgencia_corregida") if caso_feedback else None
        if urg_corregida in NIVELES_URGENCIA:
            ref = (
                f"Caso similar al ticket #{caso_feedback.get('id_ticket', '?')} corregido previamente "
                f"por el técnico a '{urg_corregida}' (Similitud: {caso_feedback.get('similitud', 0):.2f})."
            )
            if urgencia_final == "Crítica" and urg_corregida != "Crítica":
                deduccion_fol.requiere_revision_humana = True
                motivo_revision = motivo_revision or "Una corrección parecida sugiere rebajar una urgencia Crítica."
                deduccion_fol.trazabilidad_deductiva.append(
                    f"[APRENDIZAJE HUMANO] {ref} No se rebaja una urgencia Crítica por similitud; "
                    "se mantiene y se solicita revisión humana."
                )
                pasos.append(_paso("Memoria de casos", "Corrección parecida, pero no se rebaja una Crítica",
                                   f"{ref} Se mantiene Crítica y se pide revisión.", "alerta"))
            else:
                urgencia_final = urg_corregida
                aprendizaje_humano_aplicado = True
                deduccion_fol.trazabilidad_deductiva.append(
                    f"[APRENDIZAJE HUMANO] {ref} El agente adopta el aprendizaje humano."
                )
                pasos.append(_paso("Memoria de casos", f"Adopta la corrección de un técnico: {urg_corregida}", ref, "ok"))

        # D. Señales de seguridad: prevalecen sobre ML, memoria y deduplicación.
        incidente_navegador = (
            factores["bloquea"] and factores["plazo"] == "inmediato"
            and percepciones.get("senal_navegador") and percepciones.get("senal_evaluacion")
        )
        if percepciones.get("riesgo_seguridad_personal", False):
            urgencia_final = "Crítica"
            deduccion_fol.urgencia_deducida = "Crítica"
            deduccion_fol.escalamiento_inmediato = True
            deduccion_fol.requiere_revision_humana = True
            deduccion_fol.seguridad_ml_activada = True
            deduccion_fol.motivo_seguridad = (
                "Señales explícitas de posible peligro físico; requiere ayuda presencial inmediata."
            )
            motivo_revision = deduccion_fol.motivo_seguridad
            deduccion_fol.trazabilidad_deductiva.append(
                f"[SEGURIDAD PERSONAL] Riesgo físico inmediato en el ticket {id_t}: "
                "se fuerza urgencia Crítica, escalamiento inmediato y revisión humana."
            )
            pasos.append(_paso("Seguridad personal", "Posible riesgo físico: Crítica y ayuda presencial",
                               "Se fuerza urgencia Crítica, escalamiento inmediato y revisión humana.", "peligro"))
        elif incidente_navegador:
            urgencia_final = "Crítica"
            deduccion_fol.urgencia_deducida = "Crítica"
            deduccion_fol.escalamiento_inmediato = True
            deduccion_fol.requiere_revision_humana = True
            deduccion_fol.seguridad_ml_activada = True
            deduccion_fol.motivo_seguridad = (
                "El navegador impide continuar una evaluación en curso; requiere atención prioritaria."
            )
            motivo_revision = deduccion_fol.motivo_seguridad
            deduccion_fol.trazabilidad_deductiva.append(
                f"[EVALUACIÓN EN CURSO] Bloqueo del navegador en el ticket {id_t}: "
                "se fuerza urgencia Crítica, escalamiento inmediato y revisión humana."
            )
            pasos.append(_paso("Evaluación en curso", "Navegador bloqueado durante un examen",
                               "Se fuerza urgencia Crítica, escalamiento inmediato y revisión humana.", "peligro"))

        # E. Formulario erróneo.
        cambio_formulario = False
        formulario_final = form_elegido
        if percepciones["pred_form"] != form_elegido and percepciones["conf_form"] >= UMBRAL_FORMULARIO:
            formulario_final = percepciones["pred_form"]
            cambio_formulario = True
            pasos.append(_paso("Formulario", f"Se corrige a «{formulario_final}»",
                               f"El estudiante eligió «{form_elegido}»; el clasificador indica «{formulario_final}» "
                               f"con {percepciones['conf_form']:.0%} de confianza.", "alerta"))

        # F. Aprendizaje no supervisado: duplicados e incidentes masivos.
        clustering_res = self.clustering.analizar_ticket(ticket, tipo=factores["tipo"])
        if clustering_res.es_incidente_masivo and factores["tipo"] == "falla" and not clustering_res.es_duplicado:
            if factores["bloquea"]:
                urgencia_final = "Crítica"
                deduccion_fol.trazabilidad_deductiva.append(
                    f"[DBSCAN NO SUPERVISADO] Brote de falla masiva ({clustering_res.tamano_cluster_masivo} reportes concurrentes). "
                    f"Asociado al Incidente Maestro {clustering_res.id_incidente_masivo} y escalado a Crítica."
                )
                pasos.append(_paso("Incidente masivo (DBSCAN)",
                                   f"{clustering_res.tamano_cluster_masivo} reportes parecidos en 3 h: Crítica",
                                   "Términos del brote: " + ", ".join(clustering_res.palabras_clave_cluster) + ".", "peligro"))
            else:
                deduccion_fol.trazabilidad_deductiva.append(
                    f"[DBSCAN NO SUPERVISADO] Se detectó un brote de reportes ({clustering_res.tamano_cluster_masivo}), "
                    "pero el impacto fue clasificado como no bloqueante; se conserva la urgencia evaluada."
                )
                pasos.append(_paso("Incidente masivo (DBSCAN)", "Brote de reportes no bloqueante",
                                   "Se agrupan, pero se conserva la urgencia evaluada.", "alerta"))
        elif clustering_res.es_duplicado:
            deduccion_fol.trazabilidad_deductiva.append(
                f"[DUPLICADO DETECTADO] Solicitud recurrente (similitud: {clustering_res.similitud_duplicado:.2f}). "
                f"Asociado al ticket abierto previo #{clustering_res.ticket_original_id}. Se mantiene urgencia evaluada: {urgencia_final}."
            )
            pasos.append(_paso("Duplicado", f"Igual al ticket #{clustering_res.ticket_original_id}",
                               f"Similitud de texto {clustering_res.similitud_duplicado:.0%}; se vinculan en GLPI.", "alerta"))

        # G. Ontología: plataforma, grupo, técnico (con carga) y SLA, con la urgencia final.
        asignacion_ont = self.ontologia.enrutar_ticket(
            formulario=formulario_final,
            apoyo=apoyo,
            urgencia=urgencia_final,
            asunto=asunto,
            descripcion=descripcion,
            tipo=factores["tipo"],
            carga=self.carga_tecnicos,
        )
        pasos.append(_paso("Ontología", f"{asignacion_ont.tecnico_nombre} · {asignacion_ont.grupo_nombre}",
                           asignacion_ont.explicacion_ontologica + " " + " ".join(asignacion_ont.motivos_tecnico)))

        # H. Regresión: tiempo y riesgo de SLA.
        pred_sla = {"horas_estimadas": asignacion_ont.tiempo_max_resolucion_horas * 0.6, "nivel_riesgo_sla": "Bajo"}
        if self.estimador_sla:
            pred_sla = self.estimador_sla.predecir(
                urgencia=urgencia_final,
                es_falla=(factores["tipo"] == "falla"),
                plataforma_id=asignacion_ont.plataforma_id,
                carga_cola=self.carga_cola,
                limite_sla_horas=asignacion_ont.tiempo_max_resolucion_horas,
            )
        pasos.append(_paso(
            "Regresión",
            f"Unas {pred_sla['horas_estimadas']:g} h estimadas, riesgo {pred_sla['nivel_riesgo_sla'].split(' (')[0].lower()}",
            f"Con {self.carga_cola} tickets abiertos en la cola y un SLA de "
            f"{asignacion_ont.tiempo_max_resolucion_horas:g} h.",
            "alerta" if pred_sla["nivel_riesgo_sla"].split(" (")[0] in ("Alto", "Crítico") else "info",
        ))

        return {
            "urgencia_final": urgencia_final,
            "formulario_final": formulario_final,
            "cambio_formulario": cambio_formulario,
            "asignacion_ont": asignacion_ont,
            "deduccion_fol": deduccion_fol,
            "clustering_res": clustering_res,
            "pred_sla": pred_sla,
            "aprendizaje_humano_aplicado": aprendizaje_humano_aplicado,
            "factores": factores,
            "factores_detalle": self._detalle_factores(factores, percepciones, inferencia),
            "probabilidad": probabilidad,
            "distribucion": distribucion,
            "pasos": pasos,
            "motivo_revision": motivo_revision,
            "incidente_navegador": bool(incidente_navegador),
            "urgencia_inferida": inferencia.urgencia if inferencia else "Baja",
        }

    # --- 3. ACCIÓN ---------------------------------------------------------------
    def actuar(
        self,
        ticket: Dict[str, Any],
        percepciones: Dict[str, Any],
        razonamiento: Dict[str, Any],
    ) -> DecisionAgente:
        id_t = ticket.get("id", "sim_000000")
        asig: AsignacionTecnica = razonamiento["asignacion_ont"]
        fol: DeduccionFOL = razonamiento["deduccion_fol"]
        clust: ResultadoClustering = razonamiento["clustering_res"]
        sla = razonamiento["pred_sla"]
        urgencia = razonamiento["urgencia_final"]

        respuesta = self.generador_respuesta.generar(
            id_ticket=id_t,
            formulario_elegido=ticket.get("formulario_elegido", ""),
            formulario_correcto=razonamiento["formulario_final"],
            hubo_reenrutamiento=razonamiento["cambio_formulario"],
            urgencia=urgencia,
            grupo_nombre=asig.grupo_nombre,
            tecnico_nombre=asig.tecnico_nombre,
            plataforma_id=asig.plataforma_id,
            horas_sla=asig.tiempo_max_resolucion_horas,
            horas_estimadas=sla["horas_estimadas"],
            es_duplicado=clust.es_duplicado,
            id_ticket_original=clust.ticket_original_id,
            es_incidente_masivo=clust.es_incidente_masivo,
            riesgo_seguridad_personal=percepciones.get("riesgo_seguridad_personal", False),
            incidente_navegador_en_evaluacion=razonamiento["incidente_navegador"],
        )

        fecha = ticket.get("fecha_apertura")
        try:
            inicio = datetime.strptime(fecha, "%Y-%m-%d %H:%M") if isinstance(fecha, str) and fecha else datetime.now()
        except ValueError:
            inicio = datetime.now()
        limite = inicio + timedelta(hours=float(asig.tiempo_max_resolucion_horas))

        decision = DecisionAgente(
            id_ticket=id_t,
            urgencia_final=urgencia,
            formulario_final=razonamiento["formulario_final"],
            hubo_cambio_formulario=razonamiento["cambio_formulario"],
            grupo_asignado=asig.grupo_nombre,
            tecnico_asignado=asig.tecnico_nombre,
            tecnico_correo=asig.tecnico_correo,
            tiempo_sla_horas=asig.tiempo_max_resolucion_horas,
            horas_estimadas_resolucion=sla["horas_estimadas"],
            nivel_riesgo_sla=sla["nivel_riesgo_sla"],
            es_duplicado=clust.es_duplicado,
            ticket_original_id=clust.ticket_original_id,
            es_incidente_masivo=clust.es_incidente_masivo,
            id_incidente_masivo=clust.id_incidente_masivo,
            requiere_revision_humana=fol.requiere_revision_humana,
            respuesta_preliminar=respuesta.texto,
            justificacion_fol=fol.trazabilidad_deductiva,
            explicacion_ontologica=asig.explicacion_ontologica,
            seguridad_ml_activada=fol.seguridad_ml_activada,
            confianza_ml_urgencia=percepciones["conf_urg"],
            confianza_ml_formulario=percepciones["conf_form"],
            aprendizaje_humano_aplicado=razonamiento["aprendizaje_humano_aplicado"],
            factores=dict(razonamiento["factores"]),
            probabilidad_urgencia=round(float(razonamiento["probabilidad"]), 4),
            distribucion_urgencia={u: round(float(p), 4) for u, p in razonamiento["distribucion"].items()},
            urgencia_modelo_directo=percepciones["pred_urg"],
            factores_detalle=razonamiento["factores_detalle"],
            pasos=razonamiento["pasos"],
            reglas_disparadas=list(fol.reglas_disparadas),
            plataforma_id=asig.plataforma_id,
            plataforma_nombre=asig.plataforma_nombre,
            fuente_plataforma=asig.fuente_plataforma,
            grupo_id=asig.grupo_id,
            tecnico_id=asig.tecnico_id,
            tecnico_login=asig.tecnico_login,
            tecnico_rol=asig.tecnico_rol,
            tecnico_nivel=asig.tecnico_nivel,
            motivos_tecnico=asig.motivos_tecnico,
            candidatos_tecnico=asig.candidatos,
            tiempo_primera_respuesta_minutos=asig.tiempo_primera_respuesta_minutos,
            fecha_limite_sla=limite.strftime("%Y-%m-%d %H:%M:%S"),
            escalamiento_inmediato=bool(fol.escalamiento_inmediato or urgencia == "Crítica"),
            motivo_revision=razonamiento["motivo_revision"],
            respuesta_html=respuesta.html,
            palabras_clave_incidente=list(clust.palabras_clave_cluster),
            miembros_incidente=list(clust.miembros_incidente),
            urgencia_inferida=razonamiento["urgencia_inferida"],
        )

        # 4. MEMORIA
        self.memoria.guardar_decision(decision, ticket)
        return decision

    def procesar_ticket(self, ticket: Dict[str, Any]) -> DecisionAgente:
        """Ciclo completo Percibir -> Razonar -> Actuar."""
        percepciones = self.percibir(ticket)
        razonamiento = self.razonar(ticket, percepciones)
        return self.actuar(ticket, percepciones, razonamiento)
