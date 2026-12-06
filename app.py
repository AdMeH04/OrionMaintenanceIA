import streamlit as st
import pandas as pd
import joblib
from groq import Groq

# Configuracion de la pagina
st.set_page_config(
    page_title="OrionMaintenanceIA",
    page_icon="⚙️",
    layout="wide"
)

# Cargar el modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

modelo = cargar_modelo()

# Encabezado
st.title("⚙️ OrionMaintenanceIA")
st.subheader("Sistema Predictivo de Mantenimiento Industrial")

st.markdown(
    "Monitoreo inteligente de maquinaria mediante "
    "Machine Learning e Inteligencia Artificial."
)

st.divider()

# Panel lateral
st.sidebar.header("Configuración de sensores")

temperatura = st.sidebar.slider(
    "Temperatura (°C)", 20.0, 150.0, 60.0, 0.5
)

vibracion = st.sidebar.slider(
    "Vibración (mm/s)", 0.0, 15.0, 1.5, 0.1
)

horas = st.sidebar.slider(
    "Horas de operación", 0, 10000, 300, 10
)

presion = st.sidebar.slider(
    "Presión (PSI)", 50.0, 200.0, 92.0, 0.5
)

# Tarjetas de sensores
st.header("Lecturas actuales")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

st.divider()

# Preparar datos para el modelo
entrada = pd.DataFrame({
    "temperatura_c": [temperatura],
    "vibracion_mms": [vibracion],
    "horas_operacion": [horas],
    "presion_psi": [presion]
})

# Realizar prediccion
estado = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
confianza = max(probabilidades) * 100

# Mostrar diagnostico
st.header("Diagnóstico de maquinaria")

if estado == 0:
    diagnostico = "Operación normal"
    st.success("🟢 OPERACIÓN NORMAL")

elif estado == 1:
    diagnostico = "Mantenimiento preventivo"
    st.warning("🟡 MANTENIMIENTO PREVENTIVO")

else:
    diagnostico = "Fallo crítico"
    st.error("🔴 FALLO CRÍTICO")

st.metric("Confianza del modelo", f"{confianza:.2f}%")

# Probabilidades de cada estado
st.subheader("Probabilidades de clasificación")

nombres = {
    0: "Operación normal",
    1: "Mantenimiento preventivo",
    2: "Fallo crítico"
}

for clase, probabilidad in zip(
    modelo.classes_, probabilidades
):
    st.write(
        f"{nombres[int(clase)]}: "
        f"{probabilidad * 100:.2f}%"
    )
    st.progress(float(probabilidad))

st.divider()

st.caption(
    "OrionMaintenanceIA | Sistema inteligente "
    "de mantenimiento industrial"

)
# Generacion de ordenes de trabajo con IA
st.header("Asistente de mantenimiento con IA")

st.info(
    "Genera un diagnóstico técnico basado en "
    "las lecturas actuales de la maquinaria."
)

if st.button(
    "Generar diagnóstico y orden de trabajo",
    type="primary",
    use_container_width=True
):
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        client = Groq(api_key=api_key)

        # Detectar modelos activos
        modelos_activos = [
            m.id for m in client.models.list().data
            if not any(
                x in m.id.lower()
                for x in [
                    "whisper", "guard", "tts",
                    "playai", "embed", "orpheus"
                ]
            )
        ]

        if not modelos_activos:
            raise ValueError(
                "No hay modelos disponibles."
            )

        modelo_groq = next(
            (
                m for m in modelos_activos
                if "llama" in m.lower()
            ),
            modelos_activos[0]
        )

        # Instrucciones para la inteligencia artificial
        system_prompt = """
        Eres un Jefe de Mantenimiento Industrial.
        Analiza las lecturas de los sensores y el
        estado detectado por Machine Learning.

        Si el estado es 0:
        Genera un dictamen breve de monitoreo
        preventivo y recomendaciones de rutina.

        Si el estado es 1:
        Genera una orden de trabajo preventiva.

        Si el estado es 2:
        Genera una orden de trabajo urgente,
        recomendando un paro seguro conforme
        a los protocolos de la planta.

        Para los estados 1 y 2, utiliza Markdown
        con la siguiente estructura:

        ## Orden de Trabajo
        - Folio
        - Nivel de prioridad
        - Diagnóstico técnico
        - Tres acciones técnicas recomendadas
        - Equipo de protección personal (EPP)

        Las recomendaciones deben ser revisadas
        por personal técnico autorizado.
        Responde en español.
        """

        prompt = f"""
        Lecturas de la maquinaria:

        Temperatura: {temperatura} °C
        Vibración: {vibracion} mm/s
        Horas de operación: {horas}
        Presión: {presion} PSI

        Estado detectado: {estado}
        Diagnóstico: {diagnostico}
        Confianza del modelo: {confianza:.2f}%

        Genera el informe correspondiente.
        """

        with st.spinner("Generando informe técnico..."):

            respuesta = client.chat.completions.create(
                model=modelo_groq,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1500
            )

            informe = respuesta.choices[0].message.content

        st.success("Informe generado correctamente.")
        st.markdown(informe)

        st.download_button(
            label="Descargar informe técnico",
            data=informe,
            file_name="orden_mantenimiento.md",
            mime="text/markdown"
        )

        st.caption(f"Modelo de IA: {modelo_groq}")

    except Exception:
        st.warning(
            "No fue posible conectar con Groq. "
            "Verifica la API Key o el límite de "
            "peticiones."
        )

        st.info(
            f"El diagnóstico de Machine Learning "
            f"continúa disponible: {diagnostico}."
        )