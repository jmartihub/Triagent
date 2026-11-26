"""Bancos de frases para generar tickets sintéticos en español.

Cada clave es (formulario, apoyo) con tres listas de síntomas:
- "bloqueante": el síntoma por sí mismo impide continuar (no entra, no abre, rechaza).
- "parcial": algo falla pero se puede seguir (lento, a ratos, detalle visual).
- "duda": consulta sin falla.
Separar los síntomas por gravedad hace que el texto y la etiqueta "bloquea" sean coherentes:
en la versión anterior un síntoma como "no puedo entrar a Banner" podía salir etiquetado como
no bloqueante, y el modelo no aprendía que ese síntoma, por sí solo, ya es un bloqueo.

La opción "Otra" no tiene banco: un ticket con apoyo elegido "Otra" usa el síntoma de su
apoyo real (el estudiante no encontró su caso en la lista).

Las frases de los factores se arman con una gramática pequeña (ver generate.py): piezas
que se combinan al azar, para que el modelo aprenda el factor y no unas pocas frases.
"""

FT, SC, PP, SM = (
    "Fallas Técnicas TIC",
    "Salas de Cómputo",
    "Procesos de Pago",
    "Soporte Durante Matrícula Académica",
)

SINTOMAS = {
    (FT, "Teams"): {
        "bloqueante": [
            "no me deja unirme a las reuniones de Teams, se queda cargando",
            "Teams se cierra solo cada vez que abro la cámara",
            "no puedo subir mi tarea en Teams, el archivo da error",
            "en Teams no me aparecen mis clases ni mis equipos",
            "Teams me saca de la llamada a cada rato",
            "Teams muestra que mi usuario no tiene licencia asignada",
            "Teams se queda en el logo morado cargando",
            "al entrar a la reunión de Teams me sale error de conexión",
        ],
        "parcial": [
            "durante una reunión de Teams la imagen se congela por momentos",
            "en Teams el audio se escucha entrecortado",
            "Teams tarda bastante en cargar los archivos del equipo",
            "las notificaciones de Teams me llegan tarde",
            "la webcam en Teams sale borrosa",
        ],
        "duda": [
            "quisiera saber cómo instalar Teams con mi cuenta institucional",
            "no sé cómo activar la cámara durante una clase virtual",
            "cómo se graba una reunión en Teams",
            "se puede usar Teams en el celular con el usuario institucional",
        ],
    },
    (FT, "Red / Wi-Fi"): {
        "bloqueante": [
            "el portátil no se une a la red del campus, sale sin acceso a internet",
            "el internet de la sala aparece conectado pero no carga ninguna página",
            "mi usuario no autentica en la red estudiantil",
            "el wifi me rechaza la contraseña",
            "la red de la universidad no aparece en mi portátil",
            "me conecto al wifi y a los segundos se desconecta y no vuelve",
            "el portal de la red muestra una página que no reconozco y no deja navegar",
        ],
        "parcial": [
            "la red de la universidad está muy lenta",
            "al conectarme al wifi algunas páginas cargan incompletas",
            "el wifi se cae un momento y luego vuelve",
            "la señal del wifi es débil en el segundo piso",
        ],
        "duda": [
            "quisiera saber a qué red me conecto siendo estudiante y cómo",
            "me gustaría saber si hay wifi en todos los bloques",
            "cómo registro mi portátil en la red de la universidad",
            "la red de la universidad funciona con eduroam",
        ],
    },
    (FT, "Banner"): {
        "bloqueante": [
            "Banner rechaza mi usuario como incorrecto",
            "Banner me sale en blanco después de iniciar sesión",
            "el portal de Banner da error cuando intento consultar mi horario",
            "no me carga la opción de inscripción de materias en Banner",
            "Banner falla al generar el certificado en PDF",
            "al dar clic en guardar Banner muestra error y no guarda nada",
            "Banner me bota de la sesión apenas entro",
        ],
        "parcial": [
            "la página de Banner tarda en cargar por momentos",
            "Banner tiene mal escrito mi segundo apellido",
            "Banner sigue mostrando una foto vieja mía",
            "el menú de Banner se ve desordenado en el celular",
        ],
        "duda": [
            "no encuentro dónde ver mi horario en Banner",
            "quisiera saber cómo consultar mis notas en Banner",
            "cómo actualizo mis datos personales en Banner",
            "dónde descargo el certificado de estudio en Banner",
        ],
    },
    (FT, "Correo institucional"): {
        "bloqueante": [
            "no puedo iniciar sesión en mi correo institucional",
            "mi correo institucional no recibe los mensajes de los profesores",
            "el correo avisa que el buzón superó su cuota y no envía nada",
            "no puedo enviar archivos adjuntos desde mi correo institucional",
            "aparecieron mensajes enviados desde mi correo que yo no escribí y no puedo cambiar la clave",
            "Outlook bloqueó la cuenta por actividad sospechosa",
        ],
        "parcial": [
            "los mensajes del correo institucional tardan horas en aparecer",
            "los mensajes institucionales terminan en correo no deseado",
            "la firma del correo se ve mal en el celular",
            "Outlook tarda en sincronizar las carpetas",
        ],
        "duda": [
            "quisiera saber cómo configurar mi correo institucional en el celular",
            "cómo pongo una imagen en mi perfil de Outlook",
            "cuánto espacio tiene el correo institucional",
            "cómo reenvío los correos institucionales a mi correo personal",
        ],
    },
    (FT, "Pagos en línea"): {
        "bloqueante": [
            "me sale un error al intentar pagar en línea y no se completa la transacción",
            "la página de pagos no carga cuando elijo PSE",
            "el botón de pagar no responde",
            "la pasarela rechaza la transacción aunque tengo fondos",
            "PSE me devuelve a la página inicial sin terminar el pago",
        ],
        "parcial": [
            "me descontaron el dinero y el pago todavía no aparece registrado",
            "la página de pagos se demora mucho en confirmar",
            "el comprobante de PSE sale con la fecha equivocada",
        ],
        "duda": [
            "quisiera saber si el pago en línea con PSE se refleja de inmediato",
            "qué bancos aparecen en la opción de pago en línea",
            "se puede pagar en línea con tarjeta de otra persona",
        ],
    },
    (FT, "Accesos y contraseñas"): {
        "bloqueante": [
            "olvidé mi contraseña y el restablecimiento no me llega al correo",
            "mi usuario figura bloqueado en todas las plataformas",
            "no me carga el aula virtual con mi usuario",
            "me pide verificación y el código nunca me llega",
            "la plataforma dice que mi contraseña es incorrecta aunque la acabo de cambiar",
            "mi cuenta de la universidad quedó inhabilitada en todos los servicios",
            "no abre ninguna plataforma institucional con mi usuario",
            "perdí el teléfono donde tenía el autenticador y ya no puedo validar el ingreso",
            "algunas páginas se abren solas cuando intento ingresar al portal de clases y no puedo salir",
        ],
        "parcial": [
            "la verificación en dos pasos se activa en cada inicio de sesión",
            "el inicio de sesión tarda bastante",
            "el sistema obliga a renovar la clave muy seguido",
            "después de abrir un enlace desconocido el navegador muestra avisos que no reconozco",
        ],
        "duda": [
            "quisiera saber cómo cambiar mi contraseña institucional",
            "cuánto tarda en activarse mi usuario después de matricularme",
            "con qué frecuencia vence la clave institucional",
            "cómo configuro el autenticador en un celular nuevo",
        ],
    },
    (SC, "Acceso a software"): {
        "bloqueante": [
            "el programa que necesito para mi clase no abre en los computadores de la sala",
            "me pide una licencia para usar el software de diseño y no me deja continuar",
            "no tengo permisos para instalar el programa que pidió el profesor",
            "el software de simulación se cierra solo al abrir mi proyecto",
            "el navegador del computador abre páginas que no solicité y no deja cerrarlas",
            "una ventana inesperada aparece a pantalla completa al iniciar el navegador",
            "MATLAB dice que la licencia expiró",
        ],
        "parcial": [
            "el programa de la sala tarda mucho en abrir",
            "el software está en inglés y no encuentro cómo cambiar el idioma",
            "después de instalar una extensión el navegador muestra avisos inesperados",
            "el programa funciona pero le faltan algunas librerías",
        ],
        "duda": [
            "quisiera saber qué programas tienen instalados los laboratorios",
            "cómo uso los programas del laboratorio desde fuera del campus",
            "los estudiantes tenemos licencia de Office",
            "cuál laboratorio tiene el software de estadística",
        ],
    },
    (SC, "Funciones del computador"): {
        "bloqueante": [
            "el computador de la sala no enciende",
            "el computador que usé se congela y se reinicia solo",
            "ni el teclado ni el ratón responden en el puesto",
            "la pantalla del computador se quedó negra",
            "el navegador del equipo se quedó congelado al abrir un enlace externo",
            "el equipo se apagó de repente y quedó muerto",
        ],
        "parcial": [
            "la pantalla del computador se ve con rayas",
            "el teclado tiene una tecla hundida",
            "el ratón se traba de vez en cuando",
            "aparecen avisos inesperados en el navegador del equipo",
            "el computador hace mucho ruido",
        ],
        "duda": [
            "se puede imprimir desde los computadores de la sala",
            "quisiera saber cómo guardar mis archivos en los computadores de la sala",
            "en qué horario abren las salas de cómputo",
            "se puede usar la sala de cómputo los sábados",
        ],
    },
    (SC, "Sala virtual"): {
        "bloqueante": [
            "no puedo entrar a la sala virtual, el enlace da error",
            "el escritorio remoto de la sala virtual rechaza la conexión",
            "al iniciar sesión en la sala virtual me dice que no hay equipos disponibles",
            "la sala virtual se desconecta y pierdo mi trabajo",
            "la sala virtual rechaza mis credenciales",
        ],
        "parcial": [
            "la pantalla del escritorio remoto se congela por momentos",
            "el escritorio remoto se ve pixelado",
            "en la sala virtual no se escucha el audio",
            "la sala virtual tarda en abrir los programas",
        ],
        "duda": [
            "quisiera saber cómo funciona la sala virtual y en qué horarios está disponible",
            "cómo reservo un equipo en la sala virtual",
            "el escritorio remoto es compatible con macOS",
        ],
    },
    (PP, "Liquidación de comprobantes"): {
        "bloqueante": [
            "no me aparece la liquidación para generar mi recibo de pago",
            "la liquidación me sale con un valor que no corresponde y así no puedo pagar",
            "no me deja generar el comprobante de pago, la página da error",
            "el portal de liquidaciones se queda en blanco después de iniciar sesión",
            "la liquidación aparece en cero y no permite pagar",
        ],
        "parcial": [
            "mi liquidación no muestra el detalle de los conceptos",
            "un enlace de pago que recibí no coincide con el portal institucional",
            "la liquidación tarda en generarse",
        ],
        "duda": [
            "quisiera saber cómo se calcula mi liquidación de matrícula",
            "cuándo se generan las liquidaciones del próximo semestre",
            "qué conceptos incluye la liquidación",
        ],
    },
    (PP, "Recibos"): {
        "bloqueante": [
            "ya pagué pero el recibo sigue apareciendo como pendiente y no me deja continuar",
            "no puedo descargar el recibo de pago, el archivo sale dañado",
            "el recibo generado trae un monto errado y así no se puede cancelar",
            "el banco dice que el recibo no existe",
        ],
        "parcial": [
            "el recibo que generé tiene mis datos con errores de escritura",
            "pagué dos veces el mismo recibo por error",
            "el archivo del comprobante sale con baja calidad",
        ],
        "duda": [
            "quisiera saber cuánto demora en reflejarse un pago hecho en el banco",
            "dónde descargo el recibo de pago del semestre pasado",
            "se puede pagar el recibo en cuotas",
        ],
    },
    (PP, "Medios de pago"): {
        "bloqueante": [
            "el banco me rechaza el pago con el código del recibo",
            "desapareció el botón de pago con tarjeta",
            "el corresponsal bancario no reconoce el código de barras del recibo",
            "la pasarela declina mi tarjeta débito",
            "la página de pago me redirige a un formulario distinto y no termina el pago",
        ],
        "parcial": [
            "el pago con tarjeta tarda mucho en confirmarse",
            "el comprobante del banco no muestra el concepto del pago",
        ],
        "duda": [
            "quisiera saber si puedo pagar la matrícula con tarjeta de crédito en cuotas",
            "qué bancos reciben el pago de la matrícula",
            "se puede pagar con billeteras digitales",
        ],
    },
    (SM, "Matrícula académica"): {
        "bloqueante": [
            "no me deja inscribir una materia obligatoria, dice que no cumplo prerrequisitos pero sí los cumplo",
            "no me aparece abierta la inscripción de materias en mi programa",
            "el sistema no me deja retirar una materia",
            "tengo una restricción académica que no corresponde y frena la inscripción",
            "el portal cerró mi sesión durante la inscripción y no guardó las materias",
        ],
        "parcial": [
            "me aparece un cruce de horarios que no es real, aunque me dejó inscribir",
            "el horario muestra una asignatura con otro código",
            "apareció un aviso inesperado al confirmar mis materias",
        ],
        "duda": [
            "quisiera saber el máximo de créditos permitido este periodo",
            "cuándo abre la inscripción de materias para mi programa",
            "cómo se hace la adición de materias",
        ],
    },
    (SM, "Matrícula financiera"): {
        "bloqueante": [
            "me aparece un bloqueo financiero por una deuda que ya pagué y no puedo matricular",
            "mi beca no aparece aplicada y el valor completo no lo alcanzo a pagar",
            "mi pago no se refleja y por eso no me deja matricular materias",
            "el paso de legalización de matrícula falla al confirmar",
        ],
        "parcial": [
            "me cobran un valor adicional que no entiendo en mi estado de cuenta",
            "el portal financiero muestra información distinta al comprobante que descargué",
        ],
        "duda": [
            "quisiera saber cómo ver mi estado de cuenta",
            "cómo se aplican los descuentos en la matrícula",
            "en qué se diferencia la parte académica de la financiera en la matrícula",
        ],
    },
}

# --- Piezas para armar las frases de cada factor ---------------------------------------
# generate.py combina estas piezas al azar. Marcadores:
#   {n} minutos, {h} hora del día, {d} número de días, {dia} día de la semana,
#   {evento}/{Evento} actividad con hora fija, {tramite}/{Tramite} trámite con fecha límite,
#   {recurso} un medio alternativo (otro computador, el celular...), {grupo} un grupo de personas.

EVENTOS = [
    "el parcial", "el quiz", "la sustentación", "el examen final", "la evaluación",
    "la exposición", "el laboratorio", "la clase", "la prueba", "el examen de idiomas",
    "la entrega final", "el previo", "el examen oral", "la presentación",
    "el taller evaluativo", "la defensa del proyecto", "la reunión con el jurado",
]
TRAMITES = [
    "el pago de la matrícula", "la inscripción de materias", "la legalización de la matrícula",
    "el pago de grado", "la entrega de documentos", "el retiro de materias",
    "la convocatoria de la beca", "el pago del curso", "el trámite de grado",
    "la adición de materias", "el reintegro", "la entrega del informe",
]
HORAS = ["las 2", "las 3 pm", "las 5", "las 6 de la tarde", "mediodía", "las 11:59", "medianoche",
         "las 10", "las 4", "las 8 de la noche", "las 12"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado"]
RECURSOS = [
    "otro computador", "el celular", "otro navegador", "otra sala", "otro equipo",
    "los datos del celular", "la app", "un computador prestado", "la versión web",
    "otro dispositivo", "la sala de la biblioteca",
]
GRUPOS = [
    "mis compañeros", "todo el salón", "varios del curso", "todo el grupo", "los de mi cohorte",
    "la mitad de la clase", "los que estamos en el laboratorio", "todos los de la sala",
    "varios de mi carrera", "los compañeros del bloque",
]
GRUPOS_INSTITUCIONALES = [
    "toda la universidad", "todo el campus", "todas las sedes", "el estudiantado",
    "estudiantes y profesores", "todas las facultades",
]

ALCANCE = {
    # Pistas de que solo le pasa a quien escribe: evitan que palabras como "universidad" o
    # "ninguna" se lean como alcance grupal.
    "individual": [
        "A mis compañeros sí les funciona.",
        "Solo me pasa a mí.",
        "Al resto del curso sí le abre.",
        "Parece que es solo con mi cuenta.",
        "A {grupo} les funciona normal.",
        "Es solo en mi usuario.",
    ],
    "grupo": [
        "A {grupo} les pasa lo mismo.",
        "No soy solo yo, {grupo} están igual.",
        "Somos como {n} con el mismo error.",
        "Ninguno de {grupo} ha podido.",
        "{Grupo} tienen el mismo problema.",
        "Ya pregunté y a {grupo} también les sale.",
        "Según el profesor, a {grupo} les pasa igual.",
        "Estamos {grupo} sin poder trabajar.",
        "a {grupo} nos sale el mismo error",
        "Nadie del curso ha podido.",
        "En la sala ningún equipo funciona.",
        "Todo el piso está igual.",
    ],
    "institucional": [
        "Parece que se cayó para {institucion}.",
        "Le pasa a {institucion}.",
        "Al parecer es general, no le funciona a nadie.",
        "Es en toda la U, no solo a mí.",
        "En los grupos de WhatsApp todo el mundo dice lo mismo.",
        "Ninguna facultad tiene servicio.",
        "Se cayó el servicio completo.",
        "nadie de la universidad puede entrar",
        "Es una caída general del sistema.",
        "{Institucion} estamos sin servicio.",
    ],
}

BLOQUEO = {
    True: [
        "No puedo continuar con lo que estaba haciendo.",
        "No me deja hacer absolutamente nada.",
        "Estoy completamente bloqueado.",
        "Así no puedo avanzar.",
        "No he podido entrar de ninguna forma.",
        "Llevo un buen rato intentando y nada.",
        "No hay forma de que funcione.",
        "No pasa de ahí.",
        "No puedo hacer el trámite.",
        "Intento y vuelve a fallar.",
        "me tiene parado",
        "Me quedé por fuera.",
        "Sin eso no puedo hacer nada.",
        "Así no puedo {accion}.",
        "No puedo {accion}.",
    ],
    False: [
        "No es grave, igual puedo seguir trabajando.",
        "Es más una molestia que otra cosa.",
        "No me impide trabajar pero quería reportarlo.",
        "Igual funciona, solo que lento.",
        "Molesta, pero se puede usar.",
        "Al final sí me dejó, solo que se demora.",
        "No me afecta mucho.",
        "Solo lo comento para que lo revisen.",
        "Puedo seguir usándolo normal.",
        "Es un detalle, no algo urgente.",
        "Igual pude {accion}.",
        "Por ahora sí me deja {accion}.",
    ],
}
ACCIONES = [
    "entregar", "presentar", "pagar", "inscribir", "entrar a clase", "trabajar", "enviar el archivo",
    "conectarme", "terminar", "estudiar",
]

PLAZO = {
    "inmediato": [
        "Tengo {evento} en {n} minutos.",
        "{Evento} empieza en {n} minutos.",
        "{Evento} es ahorita.",
        "Justo ahora estoy en {evento}.",
        "Me quedan {n} minutos de {evento}.",
        "Ando presentando {evento} ahora mismo.",
        "{Evento} ya arrancó.",
        "Hoy a {h} cierra {tramite}.",
        "{Tramite} vence hoy a {h}.",
        "{Tramite} se acaba hoy.",
        "Hoy se vence el plazo para {tramite_inf}.",
        "Tengo que {tramite_inf} hoy antes de {h}.",
        "Es para ya, {evento} está corriendo.",
        "En {n} min tengo {evento}.",
        "Lo necesito ya mismo.",
        "El profe está esperando.",
        "El plazo se cumple hoy.",
        "en una hora tengo {evento}",
    ],
    "cercano": [
        "Mañana cierra el plazo.",
        "{Tramite} cierra el {dia}.",
        "Tengo {evento} el {dia}.",
        "{Evento} es mañana.",
        "{Evento} es pasado mañana.",
        "En {d} días vence {tramite}.",
        "El plazo se vence esta semana.",
        "Tengo hasta el {dia}.",
        "Lo necesito antes del {dia}.",
        "{Tramite} cierra la semana entrante.",
        "Me queda poco tiempo, {tramite} cierra en {d} días.",
        "La próxima semana tengo {evento}.",
        "Tengo que resolverlo en los próximos días.",
    ],
    "ninguno": [
        "No tengo afán.",
        "No es para ya.",
        "Cuando puedan lo revisan.",
        "No hay prisa.",
        "Lo pueden mirar con calma.",
    ],
}
TRAMITES_INF = [
    "pagar la matrícula", "inscribir materias", "legalizar la matrícula", "cancelar el grado",
    "entregar los documentos", "retirar la materia", "enviar la solicitud", "subir el trabajo",
]

ALTERNATIVA = {
    True: [
        "Mientras tanto lo estoy haciendo desde {recurso}.",
        "Por ahora puedo usar {recurso}.",
        "Por ahora me funciona desde {recurso}.",
        "Usando {recurso} sí abre.",
        "Me tocó usar {recurso} por el momento.",
        "Un compañero me presta su computador mientras tanto.",
        "Puedo hacerlo presencial si toca.",
        "Lo voy a mandar por correo mientras tanto.",
        "Desde la casa sí me deja.",
        "Hay otros equipos libres.",
        "puedo pagar en el banco mientras tanto",
        "El profe me deja enviarlo por otro medio.",
        "Si sigue igual voy a ventanilla.",
    ],
    False: [
        "No existe otra vía para hacerlo.",
        "Es la única forma que tengo.",
        "No hay {recurso} disponible por ahora.",
        "No cuento con {recurso}.",
        "Con {recurso} tampoco funciona.",
        "Probé usando {recurso} y tampoco.",
        "Tampoco me deja desde {recurso}.",
        "Solo se puede hacer por ahí.",
        "Me queda imposible ir hasta la universidad.",
        "Solo lo reciben por ese canal.",
        "No hay otra opción.",
        "No hay como hacerlo de otra manera.",
        "Todos los equipos están ocupados.",
    ],
}

INTROS_FALLA = [
    "", "", "", "Desde ayer ", "Desde hace unos días ", "Desde esta mañana ",
    "Hola, ", "Buenas tardes, ", "Buenos días, ", "Cordial saludo. ", "Hace un rato ",
]
INTROS_DUDA = ["", "", "Hola, ", "Buenas tardes, ", "Buenos días, ", "Cordial saludo. ",
               "Una pregunta: ", "Disculpen, "]
CIERRES = ["", "", "", "Gracias.", "Quedo atento.", "Muchas gracias por su ayuda.",
           "Gracias de antemano.", "porfa ayuda", "Quedo pendiente."]

# Frases de incidente ya resuelto (el estudiante avisa que se arregló solo).
RESUELTO = [
    "Ya funciona, solo aviso.", "ya se arregló, el caso se puede cerrar.", "Al final ya pude entrar.",
    "Ya volvió a funcionar.", "Falsa alarma, ya quedó.",
]

# Los estudiantes abusan de "urgente": aparece con probabilidad apenas creciente.
P_URGENTE = {"Baja": 0.08, "Media": 0.15, "Alta": 0.25, "Crítica": 0.35}
