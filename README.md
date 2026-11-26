# Triagent: agente inteligente de triaje y priorización de tickets (Tooli / GLPI)

**Proyecto final del curso de Inteligencia Artificial** · Autores: Juan Martínez y Santiago Payares

Triagent es un agente **híbrido neuro-simbólico** que recibe las solicitudes que los estudiantes envían a la mesa de ayuda universitaria (formularios de Tooli, tickets de GLPI) y, para cada una:

1. **Lee cinco factores del texto** (tipo, alcance, bloqueo, plazo y alternativa) con un clasificador por factor que devuelve probabilidades.
2. **Decide la urgencia** (Baja, Media, Alta o Crítica) con inferencia probabilística sobre los 72 escenarios posibles de factores y una decisión de costo mínimo, y **la demuestra** con reglas de lógica de primer orden.
3. **Corrige el formulario** cuando el estudiante eligió una categoría equivocada y **enruta por el contenido**, no solo por la opción que marcó.
4. **Asigna un especialista real en GLPI** según la plataforma, el nivel (Alta y Crítica van a nivel 2) y la carga de tickets abiertos de cada técnico.
5. **Detecta duplicados e incidentes masivos** con clustering no supervisado, los vincula y crea un *problema* en GLPI.
6. **Estima el tiempo de resolución** y el riesgo de incumplir el SLA.
7. **Escribe todo en GLPI**: urgencia, impacto, tipo, categoría, técnico y grupo, fecha límite, respuesta pública al estudiante y una nota privada con la justificación para el técnico.
8. **Aprende de las correcciones** que hacen los técnicos desde el panel (human-in-the-loop).

> **Aviso:** los modelos se entrenan con datos sintéticos y se evalúan con 224 tickets escritos a mano. Triagent es un prototipo académico: sus decisiones deben revisarse por una persona y no sustituyen a los servicios de emergencia.

---

## Contenido

- [Inicio rápido](#inicio-rápido)
- [Comandos](#comandos)
- [Cómo decide el agente](#cómo-decide-el-agente)
- [Técnicas de IA](#técnicas-de-ia)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Datos](#datos)
- [Evaluación experimental](#evaluación-experimental)
- [Panel web y API](#panel-web-y-api)
- [Integración con GLPI](#integración-con-glpi)
- [Pruebas](#pruebas)
- [Limitaciones conocidas](#limitaciones-conocidas)

---

## Inicio rápido

Requisitos: **Python 3.10+** (probado con 3.14) y, para el panel, **Docker Desktop/Engine**.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (PowerShell / cmd)
# source .venv/bin/activate        # Linux / macOS
pip install -r requirements.txt

python main.py demo                # demostración por consola (no necesita Docker ni GLPI)
python main.py web                 # panel en http://localhost:5000 conectado a GLPI
```

Los modelos ya entrenados están en `models/`. La primera vez que se usa GLPI hay que instalarlo y activar su API (ver [Integración con GLPI](#integración-con-glpi)).

---

## Comandos

Todos se ejecutan desde la raíz con `python main.py <comando>`.

| Comando | Qué hace | Necesita GLPI |
| :--- | :--- | :---: |
| `demo` *(por defecto)* | Demostración guiada con tickets de ejemplo. | No |
| `interactivo` | Escribe tickets por teclado y ve la decisión del agente. | No |
| `web [puerto]` | Levanta GLPI con Docker Compose, prepara el catálogo de técnicos y abre el panel en `http://localhost:5000`. | Sí |
| `glpi-setup` | Crea en GLPI los grupos, técnicos y categorías de la ontología (idempotente). | Sí |
| `glpi-demo` | `glpi-setup` + 12 casos de demostración procesados por el agente y escritos en GLPI. | Sí |
| `generate` | Genera `data/tickets_sinteticos.csv` (10.000 tickets). | No |
| `train` | Entrena el modelo clásico de urgencia, el de formulario y el de plataforma. | No |
| `deep` | Entrena la red neuronal MLP (unos 6 minutos). | No |
| `factores` | Entrena un clasificador por factor de la rúbrica (`models/factores.joblib`). | No |
| `sla` | Genera el histórico de SLA y compara modelos de regresión. | No |
| `ajustar` | Ajusta los parámetros de la inferencia con los conjuntos de **desarrollo** (`reports/ajuste.json`). | No |
| `evaluar` | Compara estrategias en todos los conjuntos (`reports/evaluacion.json`). | No |
| `all` | `generate` → `train` → `deep` → `factores` → `sla` → `evaluar`. | No |

---

## Cómo decide el agente

El orquestador ([`src/triage/agent.py`](src/triage/agent.py)) sigue el ciclo de agente de Russell & Norvig: **percibir → razonar → actuar → recordar**.

```
 Ticket (formulario elegido, apoyo, asunto, descripción, fecha)
   │
   ▼
 1. PERCEPCIÓN
   • Un clasificador por factor → distribución de probabilidad de cada factor
       tipo (falla/duda) · alcance (individual/grupo/institucional)
       bloquea (sí/no) · plazo (inmediato/cercano/ninguno) · alternativa (sí/no)
     El texto se representa con TF-IDF de palabras con la negación marcada
     ("no tengo otro pc" ≠ "uso otro pc") y n-gramas de letras.
   • Frases explícitas de config/senales.yaml (buscadas como palabras completas).
   • MLP de urgencia directa y clasificadores de formulario y de plataforma.
   • Señales especiales: ticket ya resuelto, riesgo físico, navegador bloqueado en examen.
   │
   ▼
 2. RAZONAMIENTO
   a. Inferencia probabilística: P(urgencia) sumando sobre los 72 mundos posibles de
      factores (las frases explícitas actúan como evidencia), mezclada con la MLP.
      Se elige la urgencia de MENOR COSTO ESPERADO (subestimar cuesta más; dejar una
      Crítica en Baja o Media es el error más caro). P < 0,50 → revisión humana.
   b. Motor FOL: deduce la urgencia del mundo más probable y deja la prueba formal.
   c. Memoria de casos (CBR): adopta la corrección de un técnico en un ticket parecido
      (nunca rebaja una Crítica sin revisión).
   d. Seguridad: riesgo físico o navegador bloqueado en examen → Crítica.
   e. Formulario: se corrige si el modelo propone otro con confianza ≥ 0,60.
   f. DBSCAN: duplicados (se vinculan) e incidentes masivos (≥ 3 fallas en 3 h → Crítica).
   g. Ontología: plataforma (apoyo + texto) → grupo (las consultas van a Nivel 1) →
      técnico (especialidad, nivel 2 para Alta/Crítica, menor carga abierta en GLPI).
   h. Regresión: horas estimadas y riesgo de incumplir el SLA.
   │
   ▼
 3. ACCIÓN (en GLPI)
   • Urgencia, impacto, tipo, categoría, técnico y grupo asignados, fecha límite.
   • Seguimiento público con la respuesta al estudiante.
   • Nota privada con la justificación (factores, reglas, probabilidades).
   • Duplicado vinculado; problema que agrupa los reportes de una caída masiva.
   │
   ▼
 4. MEMORIA
   • Trabajo: tickets recientes para el clustering.
   • Largo plazo: data/feedback_log.jsonl con las correcciones de los técnicos.
```

El resultado es un `DecisionAgente` con la urgencia, su distribución de probabilidad, los factores con su evidencia, los pasos del razonamiento en lenguaje claro, la traza formal, el enrutamiento y la respuesta.

### Rúbrica de urgencia

La urgencia "correcta" se define en [`src/triage/rubric.py`](src/triage/rubric.py) a partir de los cinco factores. Es la misma función que etiqueta los datos y que formalizan las reglas FOL:

| Situación | Urgencia |
| :--- | :--- |
| Afecta a un grupo o a toda la institución, bloquea y no hay alternativa | Crítica |
| Afecta a un grupo o a toda la institución (resto de casos) | Alta |
| Falla individual bloqueante, plazo inmediato, sin alternativa | Crítica |
| Falla individual bloqueante, plazo inmediato con alternativa, o sin plazo y sin alternativa | Alta |
| Falla individual bloqueante con plazo cercano | Alta (sin alternativa) / Media (con alternativa) |
| Falla individual bloqueante sin plazo, con alternativa | Media |
| Duda o falla no bloqueante con algún plazo | Media |
| Duda o falla no bloqueante sin plazo | Baja |

Una consulta siempre se trata como individual: una pregunta no es un incidente que afecte a un grupo.

---

## Técnicas de IA

| Técnica | Módulo | Función en el agente |
| :--- | :--- | :--- |
| **Aprendizaje supervisado** | [`factor_model.py`](src/triage/factor_model.py), [`train.py`](src/triage/train.py) | Un clasificador por factor (TF-IDF con negación + Regresión Logística), formulario y plataforma. |
| **Deep Learning** | [`deep_model.py`](src/triage/deep_model.py) | MLP (128 → 64, ReLU, Adam, L2, parada temprana) para la urgencia directa y el formulario. |
| **Razonamiento probabilístico** | [`inferencia.py`](src/triage/inferencia.py) | Distribución de la urgencia sobre los mundos posibles y decisión de costo mínimo. |
| **Lógica de primer orden** | [`fol_rules.py`](src/triage/fol_rules.py) | Cláusulas de Horn con encadenamiento hacia adelante; prueba explicable. |
| **Ontología** | [`ontology.py`](src/triage/ontology.py), [`config/ontology.yaml`](config/ontology.yaml) | Plataformas, grupos, 12 técnicos con especialidad y nivel, políticas de SLA. |
| **Aprendizaje no supervisado** | [`clustering.py`](src/triage/clustering.py) | DBSCAN y similitud coseno en ventana de 3 h para duplicados e incidentes masivos. |
| **Regresión** | [`sla_regression.py`](src/triage/sla_regression.py) | Lineal, polinomial y Ridge para horas de resolución y riesgo de SLA. |
| **Razonamiento basado en casos** | [`agent.py`](src/triage/agent.py) (`MemoriaAgente`) | Reutiliza correcciones humanas de tickets similares. |

---

## Estructura del repositorio

```
Triagent/
├── main.py                  # Punto de entrada (CLI)
├── demo.py                  # Demo guiada y modo interactivo
├── CLAUDE.md                # Contexto del proyecto para asistentes de código
├── config/
│   ├── ontology.yaml        # Plataformas, grupos, técnicos (con usuario de GLPI) y SLA
│   ├── senales.yaml         # Frases explícitas por factor
│   └── taxonomy.yaml        # Formularios y opciones de "apoyo" de Tooli
├── src/triage/
│   ├── agent.py             # Orquestador: percibir → razonar → actuar → memoria
│   ├── inferencia.py        # Inferencia probabilística y decisión de costo mínimo
│   ├── ajuste.py            # Ajuste de parámetros con los conjuntos de desarrollo
│   ├── texto.py             # Vectorizador común con negación marcada
│   ├── rubric.py            # Definición de la urgencia a partir de factores
│   ├── fol_rules.py         # Motor de inferencia FOL
│   ├── ontology.py          # Enrutamiento: plataforma, grupo, técnico, SLA
│   ├── clustering.py        # Duplicados e incidentes masivos (DBSCAN)
│   ├── sla_regression.py    # Estimación de tiempos y riesgo de SLA
│   ├── factor_model.py      # Un clasificador por factor de la rúbrica
│   ├── train.py / deep_model.py
│   ├── evaluate.py          # Comparación de estrategias
│   ├── generate.py / banks.py   # Generador sintético (v3)
│   ├── response_generator.py    # Respuesta al estudiante (texto y HTML)
│   ├── glpi_client.py       # Cliente de la API REST legacy de GLPI (+ simulado)
│   ├── glpi_sync.py         # Catálogo en GLPI y escritura de la decisión completa
│   ├── web_dashboard.py     # Servidor HTTP y API del panel
│   └── static/index.html    # Interfaz del panel (HTML/CSS/JS, sin framework)
├── data/
│   ├── tickets_sinteticos.csv   # 10.000 tickets generados
│   ├── gold_manual.csv          # 24 tickets a mano (desarrollo)
│   ├── gold_holdout.csv         # 80 tickets a mano (desarrollo desde la v3)
│   ├── gold_prueba.csv          # 120 tickets a mano (prueba final, congelada)
│   └── historico_sla.csv
├── models/  reports/  docker/  tests/
```

---

## Datos

- **Tickets sintéticos** (`generate.py` + `banks.py`, versión 3): 10.000 tickets con la forma de los formularios de Tooli. Los síntomas están separados en *bloqueantes* y *parciales*, así que el texto y la etiqueta `bloquea` son coherentes. Las frases de los factores se arman con piezas combinables, que incluyen negaciones ("no cuento con datos del celular"), plazos en lenguaje libre ("hoy a las 6 cierra…") y alcances ("somos como 20 con el mismo error"). Las consultas siempre son individuales. Hay ruido realista: pistas omitidas, errores de tipeo, 12 % de formularios equivocados, apoyos mal elegidos y 5 % de ruido en la etiqueta de urgencia.
- **Desarrollo:** `gold_manual.csv` (24) y `gold_holdout.csv` (80), con los factores etiquetados. En la versión 3 se analizaron sus errores y se ajustaron parámetros con ellos, así que ya no miden de forma independiente.
- **Prueba final:** `gold_prueba.csv`. Son 120 tickets (30 por urgencia), con factores, formulario y plataforma etiquetados, que se escribieron y **congelaron antes de las mejoras** de la versión 3. Nunca se usaron para ajustar; la línea base está en `reports/linea_base_gold_prueba.json`.
- **Control de fugas:** [`tests/test_fuga_datos.py`](tests/test_fuga_datos.py) comprueba que ninguna frase del banco comparte 5 palabras seguidas con un ticket de validación o de prueba.
- **Histórico de SLA** (`historico_sla.csv`): generado con una función conocida de urgencia, complejidad y carga.

---

## Evaluación experimental

`python main.py evaluar` compara seis estrategias sobre los mismos tickets: Regresión Logística, MLP, reglas solas (frases), modelos por factor (valor más probable + rúbrica), la combinación anterior (v2) y el **agente** completo.

### Prueba final (120 tickets nunca usados para ajustar)

| Estrategia | Antes (v2) | Ahora (v3) | Críticos subestimados antes → ahora |
| :--- | :---: | :---: | :---: |
| Regresión Logística | 0.642 | 0.733 | 26,7 % → 10,0 % |
| Red MLP | 0.633 | 0.725 | 23,3 % → 6,7 % |
| Solo frases + reglas | 0.442 | 0.442 | 50,0 % → 46,7 % |
| Modelos por factor | 0.608 | 0.742 | 23,3 % → 3,3 % |
| Combinación v2 con modelos nuevos | — | 0.750 | — → 0,0 % |
| **Agente completo** | **0.675** | **0.767** | **13,3 % → 0,0 %** |

| Otras medidas en la prueba final | Antes | Ahora |
| :--- | :---: | :---: |
| Plataforma correcta (enrutamiento) | 0.908 (solo el apoyo elegido) | **0.967** |
| Formulario correcto | 0.967 | 0.917 |
| Tickets que piden revisión humana | — | 14 % |
| Acierto en los que **no** piden revisión | — | 0.825 |

Exactitud por factor en la prueba final (agente, antes → ahora): tipo 0,92 → 0,99 · alcance 0,86 → 0,87 · bloquea 0,83 → 0,94 · plazo 0,90 → 0,88 · alternativa 0,76 → 0,90.

### Todos los conjuntos (agente completo)

| Conjunto | Exactitud | Macro-F1 | Críticos subestimados |
| :--- | :---: | :---: | :---: |
| Sintético (prueba, n=2.000) | 0.859 | 0.847 | 0,5 % |
| Desarrollo: gold_manual (n=24) | 0.917 | 0.916 | 0 % |
| Desarrollo: gold_holdout (n=80) | 0.813 | 0.819 | 0 % |
| **Prueba final: gold_prueba (n=120)** | **0.767** | **0.775** | **0 %** |

Evolución en `gold_holdout`: 0,438 (v1, solo frases) → 0,637 (v2) → 0,813 (v3, ya como desarrollo).

### Qué produjo la mejora

1. **Coherencia del generador.** Antes, `bloquea` se sorteaba sin relación con el síntoma ("no puedo entrar a Banner" podía quedar como no bloqueante). Al separar síntomas bloqueantes y parciales, la exactitud de `bloquea` en desarrollo pasó de 0,66 a 0,96.
2. **Negación.** "No hay otra sala libre" ya no se lee como alternativa: `alternativa` subió de 0,69 a 0,90 en desarrollo.
3. **Inferencia probabilística en vez de valores fijos.** Ya no se descarta la incertidumbre de cada factor. La decisión de costo mínimo eliminó los Críticos subestimados.
4. **Errores de dominio corregidos:** frases buscadas como palabras completas ("como" coincidía dentro de "incómodo"), "próximo semestre" ya no cuenta como plazo y una consulta no se considera grupal.

### Honestidad sobre las cifras

- Los parámetros de la inferencia (`reports/ajuste.json`) se eligieron **solo** con sintético, gold_manual y gold_holdout.
- La prueba final se midió dos veces: tras la v3.0 dio 0,783 y tras unas correcciones motivadas por los casos de demostración dio 0,767. Se reporta la última, no la mejor.
- Los tickets de prueba y los bancos del generador los escribió el mismo equipo. Hay un control automático de copias literales, pero comparten estilo; con tickets reales el rendimiento puede ser menor.
- El formulario bajó de 0,967 a 0,917 con los datos nuevos; sigue siendo una limitación.

### Regresión de SLA

El modelo polinomial alcanza R² ≈ 0.98, pero el histórico se generó con una función cuadrática conocida: el valor mide la capacidad de recuperar esa función, no el rendimiento con tiempos reales.

---

## Panel web y API

`python main.py web` sirve el panel en `http://localhost:5000`. Tiene cinco vistas, modo claro u oscuro, y se adapta a pantallas pequeñas:

- **Hoy:** franja de tickets abiertos por urgencia, los que necesitan atención (Críticos o para revisar) y la carga de cada especialista leída de GLPI.
- **Nueva solicitud:** un formulario como el de Tooli. La decisión se muestra como un *expediente*: la "pulsera de triaje" con la probabilidad de cada urgencia, las cinco preguntas con su respuesta y la evidencia citada del texto, los pasos del razonamiento (con la prueba formal plegable), el especialista asignado con los candidatos y su carga, lo que quedó escrito en GLPI y la respuesta al estudiante.
- **Cola de GLPI:** filtros por urgencia y revisión, técnico asignado, seguridad del agente, detalle en un panel lateral y corrección de la urgencia. Más abajo está el historial de correcciones, con opción de deshacer.
- **Especialistas:** los técnicos por grupo, con usuario real en GLPI, especialidades, nivel y tickets abiertos, y los tiempos de atención por urgencia.
- **Qué tan bien acierta:** métricas de la prueba final, antes y después, por estrategia y por factor.

Enlaces directos: `#ticket/ID` abre el detalle y `#nuevo/ID` muestra la decisión en la vista de solicitud.

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/api/dashboard` | Tickets de GLPI, métricas, decisiones del agente y técnicos asignados. |
| `GET` | `/api/especialistas` | Técnicos con su usuario en GLPI, carga abierta y grupos; políticas de SLA. |
| `GET` | `/api/evaluacion` | Reportes de evaluación, línea base y ajuste. |
| `GET` | `/api/correcciones` | Historial de correcciones. |
| `POST` | `/api/triajar` | Crea el ticket en GLPI, lo procesa y escribe la decisión completa. Cuerpo: `asunto`, `descripcion`, `formulario_elegido`, `apoyo`. |
| `POST` | `/api/feedback` | Corrige la urgencia en GLPI (con nota privada) y la guarda en la memoria. |
| `POST` | `/api/feedback/deshacer` | Anula la corrección vigente y restaura la urgencia anterior. |
| `POST` | `/api/demo` | Carga los casos de demostración. |

> El panel no tiene autenticación: por defecto solo acepta conexiones desde el mismo equipo. `TRIAGENT_HOST=0.0.0.0` lo abre a la red; úsalo solo en una red de confianza.

---

## Integración con GLPI

`python main.py web` ejecuta `docker compose up -d`, espera a GLPI en el puerto 8080, crea el catálogo si falta y abre el panel. **No uses `docker compose down -v`**: borra la instalación.

### Configuración inicial (una sola vez)

1. Instala GLPI. Puedes usar el asistente web en `http://localhost:8080` (servidor `mariadb`, base `glpi_db`, usuario `glpi_user`, contraseña `glpi_secure_password`) o la consola:
   ```bash
   docker exec -u www-data glpi_app php bin/console db:install --db-host=mariadb --db-name=glpi_db --db-user=glpi_user --db-password=glpi_secure_password --default-language=es_ES --no-interaction
   ```
2. Activa la API legacy (**Configuración → General → API**), o con la consola: `php bin/console config:set enable_api 1` y `config:set enable_api_login_credentials 1`.
3. Permite al cliente API la IP de origen. Con Docker en Windows, las peticiones llegan desde la IP del puente de Docker, no desde 127.0.0.1.
4. Crea `.env` a partir de `.env.example`: con `GLPI_USER`/`GLPI_PASSWORD` (por defecto `glpi`/`glpi`) o con `GLPI_USER_TOKEN` y `GLPI_APP_TOKEN`.
5. `python main.py glpi-demo` crea los 5 grupos, los 12 técnicos (clave inicial: `TRIAGENT_CLAVE_TECNICOS` del `.env` o una aleatoria que se muestra al crearlos), las 10 categorías y el solicitante `estudiante.tooli`, y procesa 12 casos de ejemplo.

### Qué escribe el agente en GLPI

| Campo u objeto de GLPI | Valor |
| :--- | :--- |
| Urgencia | Baja 2 · Media 3 · Alta 4 · Crítica 5 |
| Impacto | Según el alcance: individual 2 · grupo 4 · institucional 5. GLPI calcula la prioridad. |
| Tipo | Incidente (falla) o Solicitud (consulta) |
| Categoría | La plataforma identificada (una categoría ITIL por plataforma) |
| Técnico y grupo asignados | El especialista elegido y su grupo |
| Tiempo de solución | Fecha límite según la política de SLA |
| Estado | En curso (asignado) |
| Seguimiento público | Respuesta al estudiante |
| Seguimiento privado | Justificación: factores, probabilidades, reglas, motivos de la asignación |
| Ticket_Ticket | Vínculo de duplicado |
| Problem + Problem_Ticket | Problema que agrupa todos los reportes de un incidente masivo |

Si la conexión falla, el servidor **no** pasa a modo simulado: muestra el error de GLPI. El cliente simulado solo se usa en las pruebas.

---

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest                       # 50 pruebas, no necesitan GLPI
```

GitHub Actions las ejecuta en cada push y pull request. Las nuevas de la v3 son `test_inferencia.py` (mundos posibles, costo, palabras completas, enrutamiento por texto, balanceo de carga), `test_glpi_sync.py` (catálogo idempotente y decisión completa en GLPI) y `test_fuga_datos.py` (sin copias de los conjuntos de evaluación).

---

## Limitaciones conocidas

- **Datos:** el entrenamiento es sintético y la evaluación usa tickets escritos por el equipo. Antes de un uso real se necesita un conjunto etiquetado de tickets reales.
- **Rendimiento en tickets nuevos:** 76,7 % de urgencias acertadas en la prueba final; uno de cada cuatro tickets recibe otra urgencia, casi siempre a un nivel de distancia. Por eso el técnico confirma (el agente pide revisión en el 14 % de los casos).
- **Alcance y plazo** son ahora los factores más difíciles (0,87 y 0,88 en la prueba).
- **Formulario:** 91,7 % en la prueba final, menos que en la versión anterior.
- **Probabilidades:** suponen factores independientes y no están calibradas con datos reales.
- **SLA:** el histórico es sintético.
- **Seguridad:** el panel no tiene autenticación y las contraseñas de la base de datos están en `docker-compose.yml`. Solo para un entorno local.
- **Modelos serializados:** dependen de scikit-learn 1.9.1. Si cambias de versión, reentrena con `python main.py all`.
