from sentence_transformers import SentenceTransformer, util
import pandas as pd
import numpy as np
import math
import streamlit as st

@st.cache_resource
def load_model(model_name: str = "all-mpnet-base-v2"):
    """Carica e mette in cache il modello SBERT."""
    model = SentenceTransformer(model_name)
    return model

def compute_embeddings(model, texts):
    """
    texts: list[str]
    ritorna embeddings come numpy array (float32)
    """
    # return torch tensor, ma per efficienza convertiamo a numpy
    embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=True)
    return embeddings

def compute_similar_pairs(df1, df2, model, text_col1, text_col2, id_col1, id_col2, threshold=0.90):
    """
    Ritorna DataFrame con:
    - ID e testo della prima tabella
    - ID e testo della seconda tabella
    - distanza coseno
    Filtra solo le coppie con distanza_coseno < threshold.
    """
    # Prendi i testi
    texts1 = df1[text_col1].astype(str).tolist()
    texts2 = df2[text_col2].astype(str).tolist()

    # embeddings
    embeddings_1 = compute_embeddings(model, texts1)
    embeddings_2 = compute_embeddings(model, texts2)

    # matrice di similarità (cosine)
    cosine_matrix = util.cos_sim(embeddings_1, embeddings_2).cpu().numpy()

    # distanza coseno (0 = simili, 1 = opposte)
    distance_matrix = 1.0 - cosine_matrix

    results = []
    len1, len2 = distance_matrix.shape

    for i in range(len1):
        for j in range(len2):
            dist = float(distance_matrix[i, j])
            if dist < threshold:
                results.append({
                    "ID_1": df1.iloc[i][id_col1],
                    "Testo_1": df1.iloc[i][text_col1],
                    "ID_2": df2.iloc[j][id_col2],
                    "Testo_2": df2.iloc[j][text_col2],
                    "Cosine_Distance": dist
                })

    if results:
        df_result = pd.DataFrame(results)
        # Ordiniamo per distanza crescente (più simili in alto)
        df_result = df_result.sort_values("Cosine_Distance", ascending=True).reset_index(drop=True)
    else:
        df_result = pd.DataFrame(columns=["ID_1", "Testo_1", "ID_2", "Testo_2", "Cosine_Distance"])

    return df_result
