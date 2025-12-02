from fastapi import FastAPI
from pydantic import BaseModel
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from dotenv import load_dotenv

#load env
load_dotenv()

# Load API key
API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=API_KEY)
EMBED_MODEL = "text-embedding-004"

app = FastAPI()

# --- Data Loading ---
DATA_DIR = os.environ.get("DATA_DIR", "./data")
chemicals = pd.read_csv(f"{DATA_DIR}/chemicals_with_embeddings.csv")
products  = pd.read_csv(f"{DATA_DIR}/products_with_embeddings.csv")
relations = pd.read_csv(f"{DATA_DIR}/relations_with_embeddings.csv")

# Convert embedding string → array
for df in [chemicals, products, relations]:
    df["embedding"] = df["embedding"].apply(lambda x: np.array(eval(x)))

# --- Models ---
class TextInput(BaseModel):
    text: str
    top_k: int | None = 5

class InnovationInput(BaseModel):
    compound_id1: str
    compound_id2: str

# --- Embedding function ---
def get_embedding(text: str):
    res = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return np.array(res.embeddings[0].values)

# --- Semantic Search ---
def semantic_search(df, query, top_k=5):
    q_emb = get_embedding(query)
    emb_mat = np.vstack(df["embedding"].values)
    sims = cosine_similarity([q_emb], emb_mat)[0]
    top_idx = sims.argsort()[::-1][:top_k]
    return df.iloc[top_idx]

# --- Endpoints ---
@app.post("/embed")
def route_embed(input: TextInput):
    return {"embedding": get_embedding(input.text).tolist()}

@app.post("/search/products")
def route_search_products(input: TextInput):
    res = semantic_search(products, input.text, input.top_k)
    return res.to_dict(orient="records")

@app.post("/search/chemicals")
def route_search_chemicals(input: TextInput):
    res = semantic_search(chemicals, input.text, input.top_k)
    return res.to_dict(orient="records")

@app.post("/innovation")
def route_innovation(inp: InnovationInput):
    c1 = chemicals[chemicals["id"] == inp.compound_id1]
    c2 = chemicals[chemicals["id"] == inp.compound_id2]
    if c1.empty or c2.empty:
        return {"error": "Compound tidak ditemukan"}
    sim = cosine_similarity([c1.iloc[0]["embedding"]], [c2.iloc[0]["embedding"]])[0][0]
    return {"compound_1": inp.compound_id1, "compound_2": inp.compound_id2, "similarity": float(sim)}
