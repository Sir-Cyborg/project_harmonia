import re
import string
import nltk
import spacy
from nltk.corpus import stopwords

# download stopwords solo se necessario (esegui una tantum)
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

# carica spacy - dopo aver installato 'en_core_web_sm'
try:
    nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
except OSError:
    raise OSError("Spacy model 'en_core_web_sm' non trovato. Esegui: python -m spacy download en_core_web_sm")

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    # 1. Lowercase
    text = text.lower()

    # 2. Rimozione punteggiatura
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 3. Rimozione caratteri speciali (tutto tranne lettere, numeri, spazi)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # 4. Rimozione stopwords + Lemmatizzazione
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.text not in stop_words and not token.is_space]

    # 5. Normalizzazione spazi
    processed_text = ' '.join(tokens)
    processed_text = re.sub(r'\s+', ' ', processed_text).strip()

    return processed_text

def apply_preprocess_df(df, text_col: str, new_col: str = "PREPROCESSED"):
    df = df.copy()
    df[new_col] = df[text_col].astype(str).apply(preprocess_text)
    return df
