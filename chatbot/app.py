"""Chatbot de NovaTech Soluciones: responde con los documentos de la Knowledge Base
de Amazon Bedrock y cita el documento fuente.

Local:   streamlit run app.py   (con .streamlit/secrets.toml lleno)
Nube:    Streamlit Community Cloud, pegando los mismos valores en Settings -> Secrets
"""
import logging

import boto3
import streamlit as st

MAX_PREGUNTAS_POR_SESION = 20
MAX_CARACTERES = 500
MAX_TOKENS_RESPUESTA = 400

EJEMPLOS = [
    "¿Con cuántos días de anticipación debo pedir vacaciones?",
    "¿Cuánto tiempo hay para responder un ticket de prioridad crítica?",
    "¿Qué hago si recibo un correo sospechoso?",
    "Si pierdo mi laptop de trabajo, ¿qué debo hacer?",
]

NOMBRES_AREA = {
    "recursos_humanos": "Recursos Humanos",
    "seguridad_informacion": "Seguridad de la Información",
    "soporte_clientes": "Soporte a Clientes",
    "gestion_proyectos": "Gestión de Proyectos",
    "desarrollo_software": "Desarrollo de Software",
}

log = logging.getLogger("chatbot")
st.set_page_config(page_title="NovaTech · Asistente de conocimiento", page_icon="💬")


# ---------------------------------------------------------------------------
# Configuración y acceso
# ---------------------------------------------------------------------------
def secreto(nombre: str, default: str = "") -> str:
    try:
        return str(st.secrets[nombre])
    except Exception:
        return default


def pedir_contrasena() -> None:
    """Si APP_PASSWORD está definido, nadie usa el bot (ni gasta créditos) sin ella."""
    esperada = secreto("APP_PASSWORD")
    if not esperada or st.session_state.get("autenticado"):
        return
    st.title("💬 Asistente de conocimiento · NovaTech")
    ingresada = st.text_input("Contraseña de acceso", type="password")
    if ingresada:
        if ingresada == esperada:
            st.session_state["autenticado"] = True
            st.rerun()
        st.error("Contraseña incorrecta.")
    st.stop()


@st.cache_resource
def cliente_bedrock():
    sesion = boto3.Session(
        aws_access_key_id=secreto("AWS_ACCESS_KEY_ID") or None,
        aws_secret_access_key=secreto("AWS_SECRET_ACCESS_KEY") or None,
        region_name=secreto("AWS_DEFAULT_REGION", "us-east-2"),
    )
    return sesion.client("bedrock-agent-runtime")


@st.cache_resource
def arn_del_modelo() -> str:
    """Acepta un ARN completo o un ID de modelo / perfil de inferencia (p. ej. us.amazon.nova-lite-v1:0)."""
    valor = secreto("BEDROCK_MODEL_ID")
    if valor.startswith("arn:"):
        return valor
    region = secreto("AWS_DEFAULT_REGION", "us-east-2")
    if valor[:3] in ("us.", "eu.", "ap.") or valor.startswith("global."):
        sesion = boto3.Session(
            aws_access_key_id=secreto("AWS_ACCESS_KEY_ID") or None,
            aws_secret_access_key=secreto("AWS_SECRET_ACCESS_KEY") or None,
            region_name=region,
        )
        cuenta = sesion.client("sts").get_caller_identity()["Account"]
        return f"arn:aws:bedrock:{region}:{cuenta}:inference-profile/{valor}"
    return f"arn:aws:bedrock:{region}::foundation-model/{valor}"


# ---------------------------------------------------------------------------
# Consulta a la Knowledge Base
# ---------------------------------------------------------------------------
def consultar(pregunta: str, session_id: str | None) -> dict:
    peticion = {
        "input": {"text": pregunta},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": secreto("KNOWLEDGE_BASE_ID"),
                "modelArn": arn_del_modelo(),
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {"numberOfResults": 3}
                },
                "generationConfiguration": {
                    "inferenceConfig": {
                        "textInferenceConfig": {
                            "maxTokens": MAX_TOKENS_RESPUESTA,
                            "temperature": 0.2,
                        }
                    }
                },
            },
        },
    }
    if session_id:
        peticion["sessionId"] = session_id
    return cliente_bedrock().retrieve_and_generate(**peticion)


def extraer_fuentes(respuesta: dict) -> list[dict]:
    """Documentos citados, sin repetir: título, área y archivo."""
    vistos, fuentes = set(), []
    for cita in respuesta.get("citations", []):
        for ref in cita.get("retrievedReferences", []):
            uri = ref.get("location", {}).get("s3Location", {}).get("uri", "")
            if not uri or uri in vistos:
                continue
            vistos.add(uri)
            partes = uri.split("/")
            archivo = partes[-1]
            area = NOMBRES_AREA.get(partes[-2], partes[-2]) if len(partes) > 1 else ""
            texto = ref.get("content", {}).get("text", "").strip()
            titulo = texto.splitlines()[0] if texto else archivo
            fuentes.append({"titulo": titulo, "area": area, "archivo": archivo})
    return fuentes


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
pedir_contrasena()

st.title("💬 Asistente de conocimiento · NovaTech")
st.caption("Responde únicamente con los documentos internos de la empresa y cita la fuente.")

faltan = [k for k in ("KNOWLEDGE_BASE_ID", "BEDROCK_MODEL_ID") if not secreto(k)]
if faltan:
    st.error(f"Falta configurar en Secrets: {', '.join(faltan)}.")
    st.stop()

st.session_state.setdefault("mensajes", [])
st.session_state.setdefault("session_id", None)
st.session_state.setdefault("n_preguntas", 0)

with st.sidebar:
    st.subheader("Preguntas de ejemplo")
    for ejemplo in EJEMPLOS:
        if st.button(ejemplo):
            st.session_state["pendiente"] = ejemplo
    st.divider()
    restantes = MAX_PREGUNTAS_POR_SESION - st.session_state["n_preguntas"]
    st.caption(f"Preguntas restantes en esta sesión: {max(restantes, 0)}")
    if st.button("Nueva conversación"):
        st.session_state["mensajes"] = []
        st.session_state["session_id"] = None
        st.rerun()

for m in st.session_state["mensajes"]:
    with st.chat_message(m["rol"]):
        st.markdown(m["texto"])
        if m.get("fuentes"):
            with st.expander("Fuentes"):
                for f in m["fuentes"]:
                    st.markdown(f"**{f['titulo']}**  \n{f['area']} · `{f['archivo']}`")

entrada = st.chat_input("Escribe tu pregunta sobre los documentos de NovaTech")
pregunta = st.session_state.pop("pendiente", None) or entrada

if pregunta:
    pregunta = pregunta.strip()[:MAX_CARACTERES]
    with st.chat_message("user"):
        st.markdown(pregunta)
    st.session_state["mensajes"].append({"rol": "user", "texto": pregunta})

    if st.session_state["n_preguntas"] >= MAX_PREGUNTAS_POR_SESION:
        aviso = "Alcanzaste el límite de preguntas de esta sesión."
        with st.chat_message("assistant"):
            st.warning(aviso)
        st.session_state["mensajes"].append({"rol": "assistant", "texto": aviso})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Buscando en los documentos..."):
                try:
                    resp = consultar(pregunta, st.session_state["session_id"])
                    texto = resp["output"]["text"]
                    fuentes = extraer_fuentes(resp)
                    st.session_state["session_id"] = resp.get("sessionId")
                    st.session_state["n_preguntas"] += 1
                except Exception:
                    log.exception("Error al consultar Bedrock")
                    texto = "No pude consultar la base de conocimiento en este momento. Intenta de nuevo en unos minutos."
                    fuentes = []
            st.markdown(texto)
            if fuentes:
                with st.expander("Fuentes"):
                    for f in fuentes:
                        st.markdown(f"**{f['titulo']}**  \n{f['area']} · `{f['archivo']}`")
        st.session_state["mensajes"].append({"rol": "assistant", "texto": texto, "fuentes": fuentes})
