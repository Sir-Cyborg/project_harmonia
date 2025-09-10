import streamlit as st
import pandas as pd
from preprocess import apply_preprocess_df
from similarity import load_model, compute_similar_pairs
from utils import read_two_sheets, df_to_excel_bytes
import matplotlib as mpl

st.set_page_config(page_title="SBERT Similarity Dashboard", layout="wide")

# Password
def check_password():
    def password_entered():
        if st.session_state["password"] == st.secrets["password"]:
            st.session_state["password_correct"] = True
            del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        st.text_input("Password", type="password", on_change=password_entered, key="password")
        return False
    elif not st.session_state["password_correct"]:
        st.text_input("Password", type="password", on_change=password_entered, key="password")
        st.error("Password errata")
        return False
    else:
        return True

if check_password():
    st.title("Security Sentence BERT Similarity Dashboard")
    st.write("Carica un file `.xlsx` con **2 fogli** (ID + testo). Opzionalmente esegui pre-processing prima del calcolo.")

    # Sidebar config
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/d/d0/Logo_BIP_Consulting.jpg", width=70)
        st.header("Configurazione")
        use_preprocess = st.checkbox("Usa pre-processing (Spacy + NLTK)", value=False)
        threshold = st.slider("Soglia distanza coseno", 0.0, 1.0, 0.90, 0.01)
        show_numeric = st.checkbox("Mostra colonna distanza numerica", value=True)
        model_name = st.text_input("Nome modello SBERT", value="all-mpnet-base-v2")
        st.write("---")
        st.markdown("**Istruzioni**: carica un `.xlsx` con esattamente 2 fogli. Ogni foglio deve avere almeno due colonne: ID (prima colonna) e testo (seconda colonna).")

    uploaded = st.file_uploader("Carica file .xlsx", type=["xlsx"])

    if uploaded is not None:
        try:
            # Leggi file
            bytes_data = uploaded.read()
            df1, df2, sheet_names = read_two_sheets(bytes_data)

            # Prime due colonne
            cols1 = df1.columns[:2]
            cols2 = df2.columns[:2]
            df1 = df1[list(cols1)].copy()
            df2 = df2[list(cols2)].copy()
            id_col1, text_col1 = cols1[0], cols1[1]
            id_col2, text_col2 = cols2[0], cols2[1]

            st.success(f"File caricato. Fogli: {sheet_names[0]} , {sheet_names[1]}")
            st.write("Anteprima primo foglio:")
            st.dataframe(df1.head())
            st.write("Anteprima secondo foglio:")
            st.dataframe(df2.head())

            if use_preprocess:
                st.info("Pre-processing abilitato.")
                df1 = apply_preprocess_df(df1, text_col1, new_col="PREPROCESSED")
                df2 = apply_preprocess_df(df2, text_col2, new_col="PREPROCESSED")
                effective_text_col1 = "PREPROCESSED"
                effective_text_col2 = "PREPROCESSED"
            else:
                effective_text_col1 = text_col1
                effective_text_col2 = text_col2

            if st.button("Calcola similarità"):
                with st.spinner("Caricamento modello..."):
                    model = load_model(model_name)

                with st.spinner("Calcolo coppie simili..."):
                    df_result = compute_similar_pairs(
                        df1=df1,
                        df2=df2,
                        model=model,
                        text_col1=effective_text_col1,
                        text_col2=effective_text_col2,
                        id_col1=id_col1,
                        id_col2=id_col2,
                        threshold=threshold
                    )

                if df_result.empty:
                    st.warning("Nessuna coppia trovata.")
                else:
                    # Colonne da mostrare
                    if not show_numeric:
                        df_display = df_result.drop(columns=["Cosine_Distance"])
                    else:
                        df_display = df_result.copy()

                    # Applica gradiente sulla distanza coseno
                    if show_numeric:
                        cmap = mpl.colormaps.get_cmap("RdYlGn_r")
                        styled_df = df_display.style.background_gradient(subset=["Cosine_Distance"], cmap=cmap, vmin=0, vmax=1)
                    else:
                        styled_df = df_display

                    st.subheader("Risultati")
                    st.dataframe(styled_df, use_container_width=True)


                    # Download Excel
                    st.markdown("### Esporta risultati")
                    default_name = "results.xlsx"
                    excel_bytes = df_to_excel_bytes(df_result)
                    st.download_button(
                        label="Scarica .xlsx",
                        data=excel_bytes,
                        file_name=default_name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

        except Exception as e:
            st.error(f"Errore: {e}")
