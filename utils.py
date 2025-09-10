import pandas as pd
import io

def read_two_sheets(xlsx_bytes):
    """
    xlsx_bytes: bytes-like (uploaded file .read()) o path.
    Ritorna (df1, df2, sheet_names)
    """
    if isinstance(xlsx_bytes, (bytes, bytearray)):
        bio = io.BytesIO(xlsx_bytes)
        xls = pd.ExcelFile(bio)
        bio.seek(0)
        df1 = pd.read_excel(bio, sheet_name=xls.sheet_names[0], dtype=str)
        bio.seek(0)
        df2 = pd.read_excel(bio, sheet_name=xls.sheet_names[1], dtype=str)
    else:
        xls = pd.ExcelFile(xlsx_bytes)
        df1 = pd.read_excel(xlsx_bytes, sheet_name=xls.sheet_names[0], dtype=str)
        df2 = pd.read_excel(xlsx_bytes, sheet_name=xls.sheet_names[1], dtype=str)

    sheets = xls.sheet_names
    if len(sheets) != 2:
        raise ValueError("Il file Excel deve contenere esattamente 2 fogli.")

    return df1, df2, sheets

def df_to_excel_bytes(df, sheet_name="results"):
    """
    Converte un DataFrame in bytes di un file excel in memoria.
    """
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    return output.getvalue()
