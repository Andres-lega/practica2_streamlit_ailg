import streamlit as st
import pandas as pd
from src.bayes_logic import Trollbrain

#--- CONFIGURACION DE PAGINA---
st.set_page_config(page_title="Troll-O-Meter", page_icon="s")

#--INSTANCIAR EL CEREBRO---

#Usamos session_istate para que el objeto persista mientras usamos la aplicacion
if 'cerebro' not in st.session_state:
    st.session_state['cerebro'] = Trollbrain()

brain = st.session_state['cerebro']    

#--- INTERFAZ GRAFICA---
st.title("Troll-O-Meter 3000")
st.markdown("Detector de toxicidad usando **Naive Bayes Simplificando**.")

#---BARRA LATERAL: ENTRENAMIENTO ---

with st.sidebar:
    st.header("Zona de Aprendizaje")
    st.info("La IA nace sin saber. ¡Enseñale!")

    nuevo_txt = st.text_input("Frase de Ejemplo")
    tipo = st.radio("Etiqueta:", ["toxico", "pro"])

    if st.button("Entrenar IA"):
        if nuevo_txt:
            brain.aprender(nuevo_txt,tipo)
            st.success(f"Aprendido: '{nuevo_txt}' es {tipo}")
        else:
            st.warning("Escribe algo primero.")    
    st.divider()
    st.caption("Estado de la memoria")        
    st.text(f"palabras toxicas: {len(brain.vocab_toxico)}")
    st.text(f"palabras amigables: {len(brain.vocab_pro)}")
#--- AREA PRINCIPA: PREDICCION---
st.subheader("Analizar chat")
mensaje = st.text_input("Escribe un mensaje para moderar:", placeholder="")

if st.button("Analizar mensaje"):
    if not mensaje:
        st.warning("Escribe un mensaje")
    else:
        #Llamamos a la logica del src
        s_tox,s_pro, explicacion = brain.predecir(mensaje)
        total = s_tox + s_pro

        if total == 0:
            st.info("No conozco estas palabras. Enseñame primero.")    
        else:
            #Visualizacion de resultados
            col1, col2, = st.columns(2)

            #Calculamos porcentajes simples para mostrar
            prob_tox = s_tox / total
            prob_pro = s_pro / total

            with col1:
                st.metric("Nivel Toxico", f"{prob_tox:.1%}")
            with col2:
               st.metric("Nivel Amigable", f"{prob_pro:.1%}")      
               

            #Grafico de barras
            df = pd.DataFrame({
                'Categoria': ['toxico', 'Amigable'],
                'Puntos': [s_tox, s_pro]
            })   
            st.bar_chart(df, x='Categoria', y='Puntos', color='Categoria')

            #explicabilidad (White box AI)
            with st.expander("Por que dice esto la IA?"):
                st.write("Palabras claves detectadas:")
                st.write(explicacion)

                st.divider()
                if prob_tox > 0.5:
                    st.error("VEREDICTO FINAL: EL MENSAJE ES TOXICO")
                else:
                    st.success("VEREDICTO FINAL: EL MENSAJE ES AMIGABLE")    


                

