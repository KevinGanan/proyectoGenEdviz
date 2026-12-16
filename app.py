import streamlit as st
import pandas as pd
# Version 2.0 - Fix OpenAI proxies error
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime
from metrics import wcag_like_contrast_ratio, edge_density, fleiss_kappa_from_long, avg_cohen_kappa_pairwise
import random
import os, unicodedata
from uuid import uuid4
from datetime import date
from pathlib import Path
import json, random, time
from zipfile import ZipFile, is_zipfile
import shutil
import math  
from services.image_generator import generar_imagen
from services.image_generator import obtener_estadisticas

# OpenAI imports (with error handling)
try:
    from services.openai_eval import evaluar_imagen_prompt
    OPENAI_EVAL_AVAILABLE = True
except ImportError:
    OPENAI_EVAL_AVAILABLE = False
    evaluar_imagen_prompt = None

try:
    from config.llm import LLM_ENABLED, is_llm_ready
except ImportError:
    LLM_ENABLED = False
    is_llm_ready = lambda: False
import csv
import base64
ASSETS = Path("assets")
ASSETS.mkdir(parents=True, exist_ok=True)  # place your image in assets/hero_gen-edviz.png
HERO_IMG = ASSETS / "hero_gen-edviz.png"
IA_CSV = Path("data/ia_evaluations/ia_eval.csv")
IA_CSV.parent.mkdir(parents=True, exist_ok=True)
BASE_DIR = Path(__file__).resolve().parent
CATALOGO_CSV = BASE_DIR / "data" / "catalogo.csv"



import re
from difflib import SequenceMatcher
try:
    from rapidfuzz import fuzz as rf_fuzz   # opcional
except Exception:
    rf_fuzz = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="GEN-EDViz Monitor", layout="wide", initial_sidebar_state="collapsed")

# Load LLM configuration from ENV and, only if available, from secrets.toml
from pathlib import Path

def _safe_load_secrets_to_env():
    KEYS = ("LLM_ENABLE","LLM_PROVIDER","OPENAI_API_KEY","LLM_MODEL","OLLAMA_URL","OLLAMA_MODEL")

    # 1) If they are already in environment variables, do nothing else
    if all(os.getenv(k) for k in KEYS):
        return

    # 2) Only try to read st.secrets if a secrets.toml file is present
    user_secrets = Path.home() / ".streamlit" / "secrets.toml"
    proj_secrets = Path(__file__).parent / ".streamlit" / "secrets.toml"
    if user_secrets.exists() or proj_secrets.exists():
        try:
            for k in KEYS:
                if k in st.secrets and not os.getenv(k):
                    os.environ[k] = str(st.secrets[k])
        except Exception:
            # If anything fails, continue without interrupting the app
            pass

_safe_load_secrets_to_env()

def evaluar_imagen_prompt_simulada(tema, concepto, prompt):
    """
    Simulates the AI assessment of an image and its prompt.
    This function is later replaced by GPT-4o.
    """

    errores_posibles = [
        "No conceptual errors were detected.",
        "The structure does not correctly represent the traversal order.",
        "The image may cause confusion about visited nodes.",
        "The concept is presented statically even though it is dynamic."
    ]

    recomendaciones_posibles = [
        "Highlight the current node at each step of the algorithm.",
        "Use clearer directional arrows.",
        "Add step numbers to the algorithm.",
        "Reduce distracting visual elements."
    ]

    resultado = {
        "coherencia": random.randint(3, 5),
        "fidelidad": random.randint(3, 5),
        "claridad": random.randint(2, 5),
        "errores": random.choice(errores_posibles),
        "recomendaciones": random.choice(recomendaciones_posibles),
        "fecha": datetime.now().isoformat()
    }

    return resultado


def extraer_puntaje(valor):
    if pd.isna(valor):
        return None
    
    # Look for a pattern such as "3/5"
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*5", str(valor))
    if match:
        return float(match.group(1))
    
    # If the value is already a clean number
    try:
        return float(valor)
    except:
        return None

def guardar_eval_ia(row, resultado):
    existe = IA_CSV.exists()

    with open(IA_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not existe:
            writer.writerow([
                "image_id", "tema", "concepto", "prompt",
                "coherencia", "fidelidad", "claridad",
                "errores", "recomendaciones", "fecha"
            ])

        writer.writerow([
            row["image_id"],
            row["tema"],
            row["concepto"],
            row["prompt"],
            resultado["coherencia"],
            resultado["fidelidad"],
            resultado["claridad"],
            resultado["errores"],
            resultado["recomendaciones"],
            resultado["fecha"]
        ])

def rerun():
    # Compatible with newer and older versions
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()

def _safe_path(v) -> str:
        """
        Returns an empty string if v is None / NaN / 'nan'.
        If a valid value is provided, returns str(v). Does not check whether the file exists on disk.
        """
        if v is None:
            return ""
        if isinstance(v, float) and math.isnan(v):
            return ""
        s = str(v).strip()
        return "" if s.lower() == "nan" else s

# ==== HELPERS FOR AUTOMATIC QUESTION / DISTRACTOR GENERATION ====
def _norm_txt(s: str) -> str:
    s = (s or "")
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def _ensure_unique_options(opts: list[str]) -> list[str]:
    out, seen = [], set()
    for o in opts:
        o2 = _norm_txt(o)
        if not o2:
            continue
        k = o2.lower()
        if k in seen:
            continue
        out.append(o2)
        seen.add(k)
    return out

def _tfidf_distractors(correct: str,
                       corpus_prompts: list[str],
                       corpus_ids: list[str] | None = None,
                       k: int = 3) -> list[str]:
    """
    Returns up to k corpus prompts similar to 'correct' (without repeating the correct one).
    """
    correct_n = _norm_txt(correct)
    if not correct_n:
        return []
    # Build the corpus with the correct option as the query
    base = [correct_n] + [ _norm_txt(x) for x in corpus_prompts ]
    try:
        X = TfidfVectorizer(min_df=1).fit_transform(base)
        sims = cosine_similarity(X[0:1], X[1:]).ravel()
        order = sims.argsort()[::-1]
    except Exception:
        # Fallback in case of a TF-IDF issue
        order = list(range(len(corpus_prompts)))

    out, seen = [], set()
    for idx in order:
        cand = _norm_txt(corpus_prompts[idx])
        if not cand:
            continue
        if cand.lower() == correct_n.lower():
            continue
        if cand.lower() in seen:
            continue
        out.append(cand)
        seen.add(cand.lower())
        if len(out) >= k:
            break
    return out

def cargar_catalogo():
    if CATALOGO_CSV.exists():
        return pd.read_csv(CATALOGO_CSV, encoding="utf-8")
    else:
        return pd.DataFrame()

def _mutate_prompt(p: str) -> str:
    """
    Small, plausible mutations (as a fallback).
    Changes common Data Structures terms or adjectives without altering the overall meaning.
    """
    p = _norm_txt(p)
    if not p:
        return ""
    # Common Data Structures substitutions
    swaps = [
        (r"\bBFS\b", "DFS"), (r"\bDFS\b", "BFS"),
        (r"\bmin-heap\b", "max-heap"), (r"\bmax-heap\b", "min-heap"),
        (r"\bárbol\b", "grafo"), (r"\bgrafo\b", "árbol"),
        (r"\bcola(s)?\b", "pila"), (r"\bpila(s)?\b", "cola"),
        (r"\bdirigido\b", "undirected"), (r"\bno dirigido\b", "directed"),
    ]
    for pat, rep in swaps:
        if re.search(pat, p, flags=re.I):
            return re.sub(pat, rep, p, count=1, flags=re.I)

    # Tone adjustments
    alt = {
        "clear": "detailed",
        "simple": "complex",
        "detailed": "simple",
        "schematic": "realistic",
        "realistic": "schematic",
    }
    for k, v in alt.items():
        if re.search(rf"\b{k}\b", p, flags=re.I):
            return re.sub(rf"\b{k}\b", v, p, count=1, flags=re.I)

    # Fallback: slightly reorder a final phrase (very simple)
    return p + " con variaciones menores"

def _pick_concept_distractors(correct: str, k: int = 3) -> list[str]:
    """
    Selects similar concepts from the catalog (same domain) that are not the correct answer.
    Si hay rapidfuzz, prioriza por similitud; si no, usa SequenceMatcher.
    """
    pool = df_meta.get("concepto", pd.Series([], dtype=str)).fillna("").astype(str).tolist()
    pool = [_norm_txt(x) for x in pool if _norm_txt(x)]
    corr = _norm_txt(correct).lower()
    pool = [x for x in pool if x.lower() != corr]
    if not pool:
        return []

    def _score(x: str) -> float:
        a, b = x.lower(), corr
        if rf_fuzz:
            return float(rf_fuzz.ratio(a, b))
        else:
            return SequenceMatcher(None, a, b).ratio() * 100.0

    scored = sorted(pool, key=_score, reverse=True)
    out, seen = [], set()
    for s in scored:
        if s.lower() in seen: 
            continue
        out.append(s)
        seen.add(s.lower())
        if len(out) >= k:
            break
    return out

# ➜ Place this block alongside your query parameter helpers
def _qp_get():
    try:    return dict(st.query_params)
    except: return st.experimental_get_query_params()

def _qp_set(d: dict):
    try:
        st.query_params.clear()
        for k,v in d.items(): st.query_params[k] = v
    except:
        st.experimental_set_query_params(**d)

def _qp_del(k: str):
    try:
        if k in st.query_params: del st.query_params[k]
    except:
        pass

# ➜ adapta tus 3 helpers:
def _get_sid_from_url():
    q = _qp_get(); sid = q.get("sid")
    return sid if sid else None

def _set_sid_url(sid: str):
    q = _qp_get(); q["sid"] = sid; _qp_set(q)

def _clear_sid_url():
    q = _qp_get(); q.pop("sid", None); _qp_set(q)

# ==== FIN HELPERS ====


# ========= LLM CONFIG & HELPERS (optional) ====================================
LLM_ENABLE   = os.getenv("LLM_ENABLE", "0") == "1"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")      # "openai" | "ollama"
LLM_MODEL    = os.getenv("LLM_MODEL", "gpt-4o-mini")    # para openai
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

def llm_generate_distractors(correct: str,
                             mode: str = "prompt",   # "prompt" | "concepto"
                             k: int = 3,
                             concept_hint: str = "",
                             topic: str = "") -> list[str]:
    """Returns up to k distractors in English using an LLM. Returns [] if the LLM is disabled or fails."""
    if not LLM_ENABLE:
        return []

    sys_msg = (
        "You are an assistant for a Data Structures instructor. "
        "Return INCORRECT but plausible options in English. "
        "Return ONLY a list of items, one per line, without numbering or quotation marks."
    )
    if mode == "prompt":
        user_msg = (
            f"Topic: {topic or 'NA'}\n"
            f"Central concept: {concept_hint or 'NA'}\n"
            f"Given this CORRECT prompt used to generate the image, produce {k} alternative prompts "
            f"that are plausible but incorrect (same style/length):\n\n"
            f"CORRECT:\n{correct}\n"
            "Do not repeat the meaning of the correct option."
        )
    else:
        user_msg = (
            f"Topic: {topic or 'Data Structures'}\n"
            f"Given this CORRECT concept represented by the image, return {k} concept names "
            f"from the same domain that are commonly confused with it but are incorrect:\n\n"
            f"CORRECT:\n{correct}\n"
            "One option per line. Do not repeat the correct option."
        )

    try:
        if LLM_PROVIDER.lower() == "openai":
            try:
                from openai import OpenAI
            except Exception:
                return []
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            res = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg}
                ],
                temperature=0.7,
                max_tokens=400,
            )
            text = (res.choices[0].message.content or "")
        elif LLM_PROVIDER.lower() == "ollama":
            import requests, json as _json
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": f"{sys_msg}\n\n{user_msg}",
                "stream": False,
            }
            r = requests.post(f"{OLLAMA_URL.rstrip('/')}/api/generate", json=payload, timeout=120)
            text = r.json().get("response", "")
        else:
            return []
    except Exception:
        return []

    # Parseo y limpieza
    out = []
    for line in text.splitlines():
        s = re.sub(r"^[\-\*\d\)\.]+\s*", "", line).strip()
        if s:
            out.append(s)

    correct_norm = _norm_txt(correct).lower()
    uniq, seen = [], set()
    for s in out:
        ss = _norm_txt(s)
        if not ss:
            continue
        if ss.lower() == correct_norm:
            continue
        if ss.lower() in seen:
            continue
        uniq.append(ss)
        seen.add(ss.lower())
        if len(uniq) >= k:
            break
    return uniq
# ========= FIN LLM CONFIG & HELPERS ===========================================

def llm_generate_mcq_items(prompt_docente: str,
                           tema: str,
                           n_items: int = 5,
                           usar_catalogo: bool = True,
                           catalog_rows: list[dict] | None = None) -> list[dict]:
    """
    Devuelve una lista de items con esquema:
      {"stem": str, "options": [4], "correct_idx": int, "image_id": str|""}
    Valida y limpia antes de retornar.
    """
    if not LLM_ENABLE:
        return []

    # 1) Prepare optional context from curated images
    image_pool = []
    if usar_catalogo and catalog_rows:
        # Only approved images from the topic
        for r in catalog_rows:
            image_pool.append({"image_id": str(r["image_id"]), "concepto": str(r["concepto"])})

    sys_msg = (
        "You are a multiple-choice question generator for Data Structures. "
        "Return ONLY a JSON object with an 'items' list. Each item has: "
        "stem (string), options (a list of 4 unique strings), correct_idx (0..3), image_id (string or empty). "
        "No incluyas explicaciones ni formato adicional."
    )

    if image_pool:
        pool_text = "\n".join([f"- {p['image_id']}: {p['concepto']}" for p in image_pool])
        user_msg = (
            f"Topic: {tema}\n"
            f"Generate {n_items} medium-difficulty multiple-choice questions in English, "
            f"aligned with the topic competencies. If possible, assign an image from this list "
            f"that matches the question stem (use the exact image_id):\n{pool_text}\n\n"
            f"Instructor instructions: {prompt_docente}\n"
            "Respond only with valid JSON: {\"items\": [...]}"
        )
    else:
        user_msg = (
            f"Topic: {tema}\n"
            f"Generate {n_items} medium-difficulty multiple-choice questions in English. "
            f"Instructor instructions: {prompt_docente}\n"
            "Respond only with valid JSON: {\"items\": [...]}"
        )

    # 2) Llamada al proveedor
    try:
        if LLM_PROVIDER.lower() == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            res = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role":"system","content":sys_msg},
                          {"role":"user","content":user_msg}],
                temperature=0.4,
                max_tokens=1200
            )
            text = (res.choices[0].message.content or "")
        else:
            import requests
            payload = {"model": OLLAMA_MODEL, "prompt": f"{sys_msg}\n\n{user_msg}", "stream": False}
            r = requests.post(f"{OLLAMA_URL.rstrip('/')}/api/generate", json=payload, timeout=120)
            text = r.json().get("response","")
    except Exception:
        return []

    # 3) Parseo robusto
    import re, json
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        items = data.get("items", [])
    except Exception:
        return []

    # 4) Validation and cleanup
    out = []
    for it in items:
        stem = _norm_txt(it.get("stem",""))
        opts = _ensure_unique_options(it.get("options", [])[:4])
        if len(opts) != 4 or not stem:
            continue
        try:
            cidx = int(it.get("correct_idx", 0))
        except Exception:
            cidx = 0
        cidx = max(0, min(3, cidx))
        img_id = _norm_txt(it.get("image_id",""))
        if image_pool and img_id and img_id not in [p["image_id"] for p in image_pool]:
            img_id = ""  # si la IA inventa uno, lo vaciamos
        out.append({"stem": stem, "options": opts, "correct_idx": cidx, "image_id": img_id})
    return out


# ==== AUTOMATIC QUESTION GENERATOR FROM CATALOG (Block B) ====
def auto_generate_questions_from_catalog(
    df_meta: pd.DataFrame,
    mode: str = "concepto",         # "concepto" | "prompt"
    topic_filter: str | None = None,
    state_filter: str = "aceptar",   # "aceptar" | "pendiente" | "ajustar" | "descartar" | "(all)"
    n_questions: int = 5,
    k_distractors: int = 3,
    strategy: str = "mix",           # "tfidf" | "mutacion" | "llm" | "mix"
    seed: int | None = None
) -> list[dict]:
    """
    Devuelve una lista de items tipo:
        {"stem": str, "options": [str,str,str,str], "correct_idx": int,
         "image_path": str, "image_id": str}
    mode="concepto": options are concepts; stem: 'Which concept does the image represent?'
    mode="prompt"  : opciones son prompts;  stem: 'Select the correct prompt...'
    """
    rng = random.Random(seed or 0)

    # --- 1) Filter the base dataset ---
    view = df_meta.copy()
    # Image file exists on disk
    view["ruta"] = view["ruta"].astype(str).fillna("")
    view = view[view["ruta"].apply(lambda p: bool(_safe_path(p)))]

    if topic_filter and topic_filter not in ("", "(all)"):
        view = view[view["tema"] == topic_filter]

    if state_filter and state_filter not in ("", "(all)"):
        view = view[view["estado"] == state_filter]

    if mode == "prompt":
        # Only rows with a non-empty prompt
        view = view[view["prompt"].fillna("").astype(str).str.strip() != ""]

    if view.empty:
        return []

    # --- 2) Prepare the corpus for distractors ---
    # Prompt corpus (for TF-IDF or LLM in prompt mode)
    corpus_prompts = view["prompt"].fillna("").astype(str).tolist()
    # Concept pool (for concept mode)
    pool_conceptos = view["concepto"].fillna("").astype(str).tolist()

    # --- 3) Image sampling ---
    # Randomly select up to n_questions rows without replacement
    idxs = list(view.index)
    rng.shuffle(idxs)
    idxs = idxs[:min(n_questions, len(idxs))]

    out_items = []

    for idx in idxs:
        row = view.loc[idx]
        img_path = _safe_path(row.get("ruta", ""))
        img_id   = _safe_path(row.get("image_id", ""))
        tema     = _norm_txt(row.get("tema", ""))
        concepto = _norm_txt(row.get("concepto", ""))
        prompt   = _norm_txt(row.get("prompt", ""))

        if mode == "concepto":
            correct = concepto if concepto else "concepto"
            # Distractors based on text similarity in the pool + optional LLM
            dists = _pick_concept_distractors(correct, k=k_distractors)
            if LLM_ENABLE and strategy in ("llm", "mix"):
                d_llm = llm_generate_distractors(correct, mode="concepto", k=k_distractors, concept_hint=concepto, topic=tema)
                dists += d_llm
            # Fallback if needed: use random concepts from the pool
            if len(dists) < k_distractors:
                fallback = [c for c in pool_conceptos if _norm_txt(c).lower() != _norm_txt(correct).lower()]
                rng.shuffle(fallback)
                dists += fallback[: (k_distractors - len(dists))]

            opts = _ensure_unique_options([correct] + dists)[: (1 + k_distractors)]
            # Shuffle options and calculate the correct index
            rng.shuffle(opts)
            correct_idx = opts.index(correct) if correct in opts else 0

            stem = f"Which concept does the displayed image represent? (Topic: {tema})"

        else:  # mode == "prompt"
            # If there is no prompt, skip this row
            if not prompt:
                continue

            # piscina de distractores
            cand = []

            if strategy in ("tfidf", "mix"):
                # Similar prompts using TF-IDF
                cand += _tfidf_distractors(prompt, [p for p in corpus_prompts if _norm_txt(p)], k=k_distractors*2)

            if strategy in ("mutacion", "mix"):
                # varias mutaciones del prompt correcto
                mset = set()
                for _ in range(k_distractors*2):
                    m = _mutate_prompt(prompt)
                    m = _norm_txt(m)
                    if m and m.lower() != _norm_txt(prompt).lower():
                        mset.add(m)
                    if len(mset) >= k_distractors*2:
                        break
                cand += list(mset)

            if LLM_ENABLE and strategy in ("llm", "mix"):
                cand += llm_generate_distractors(prompt, mode="prompt", k=k_distractors, concept_hint=concepto, topic=tema)

            # limpieza + recorte
            cand = [c for c in _ensure_unique_options(cand) if _norm_txt(c).lower() != _norm_txt(prompt).lower()]
            if len(cand) < k_distractors:
                # Fallback: minor variations
                while len(cand) < k_distractors:
                    cand.append(_mutate_prompt(prompt))
                cand = _ensure_unique_options(cand)

            opts = _ensure_unique_options([prompt] + cand)[: (1 + k_distractors)]
            rng.shuffle(opts)
            correct_idx = opts.index(prompt) if prompt in opts else 0

            stem = f"Select the correct prompt used to generate this image (Topic: {tema}, Concept: {concepto})."

        item = {
            "stem": stem,
            "options": opts,
            "correct_idx": int(correct_idx),
            "image_path": img_path,
            "image_id": img_id
        }
        out_items.append(item)

    return out_items
# ==== FIN Bloque B ====


# Ensure folders exist
BASE = Path("data")
IMG_DIR = BASE / "imagenes"
BASE.mkdir(exist_ok=True, parents=True)
IMG_DIR.mkdir(exist_ok=True, parents=True)

# ===== Basic configuration (instructor PIN and class code) =====
CONFIG_PATH = BASE / "config.json"

DEFAULT_CONFIG = {
    "DOCENTE_PIN": "12345",        
    "CLASS_CODE": "UTA-2026"   
}

def slugify(s: str, maxlen: int = 24) -> str:
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    s = re.sub(r'[^A-Za-z0-9-_]+', '-', s)
    s = re.sub(r'-{2,}', '-', s).strip('-')
    return s[:maxlen] if len(s) > maxlen else s


def _img_b64(path: Path):
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode()
    return None

    # ========== HELPER: SAVE TO CATALOG ==========
    # ⚠️ MUST appear BEFORE the elif seccion == "AI Image Generator" block
    # Paste this immediately before the corresponding elif in your app.py

def _guardar_imagen_catalogo(image_bytes, img_data, modelo_key, modelo_display, revised_prompt=""):
    """Saves an image to the CSV catalog along with calculated metrics."""
    import pandas as pd
    from uuid import uuid4
    from datetime import datetime
    from pathlib import Path
    from PIL import Image
    from io import BytesIO

    image_id = f"img_{uuid4().hex[:8]}"
    carpeta = Path("data/catalogo_imagenes")
    carpeta.mkdir(parents=True, exist_ok=True)

    ruta_imagen = carpeta / f"{image_id}.png"
    with open(ruta_imagen, "wb") as f:
        f.write(image_bytes)

    try:
        from services.utils import wcag_like_contrast_ratio, edge_density
        pil_img = Image.open(BytesIO(image_bytes))
        wcag_val = wcag_like_contrast_ratio(pil_img)
        edge_val = edge_density(pil_img)
    except Exception as e:
        st.warning(f"⚠️ Metrics could not be calculated: {e}")
        wcag_val = 0
        edge_val = 0

    catalogo_path = Path("data/catalogo.csv")
    nueva_fila = {
        "image_id": image_id,
        "tema": img_data.get("tema", ""),
        "concepto": img_data.get("concepto", ""),
        "prompt": img_data.get("prompt_original", ""),
        "ruta": str(ruta_imagen),
        "herramienta": modelo_key,
        "wcag_ratio": round(wcag_val, 2),
        "edge_density": round(edge_val, 3),
        "estado": "pendiente",
        "version": "v1",
        "autor": user_name,
        "alt_text": revised_prompt[:200],
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M")
    }

    if catalogo_path.exists():
        df_catalogo = pd.read_csv(catalogo_path, encoding="utf-8")
        df_catalogo = pd.concat([df_catalogo, pd.DataFrame([nueva_fila])], ignore_index=True)
    else:
        df_catalogo = pd.DataFrame([nueva_fila])

    df_catalogo.to_csv(catalogo_path, index=False, encoding="utf-8")
    st.success(f"✅ Saved ({modelo_display}) | WCAG: {wcag_val:.2f} | Bordes: {edge_val:.3f}")
    st.session_state.imagen_generada = None
    rerun()

def load_config():
    if not CONFIG_PATH.exists():
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, ensure_ascii=False, indent=2)
        return DEFAULT_CONFIG
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
CFG = load_config()

# --- Session Manager (login persistence) ---
SESSIONS_PATH = BASE / "sessions.json"
def _sess_load():
    return (json.load(open(SESSIONS_PATH, "r", encoding="utf-8"))
            if SESSIONS_PATH.exists() else {})

def _sess_save(d):
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SESSIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)

# --- Query parameter helpers (NEW API ONLY) ---
def _get_sid_from_url():
    # Returns None if ?sid= is not present
    sid = st.query_params.get("sid")
    return sid if sid else None

def _set_sid_url(sid: str):
    st.query_params["sid"] = sid

def _clear_sid_url():
    if "sid" in st.query_params:
        del st.query_params["sid"]
    else:
        st.query_params.clear()


def restore_auth_from_sid():
    """Restores authentication if ?sid= is present in the URL and the user is not logged in."""
    sid = _get_sid_from_url()
    if sid and not st.session_state.get("auth_ok", False):
        sessions = _sess_load()
        info = sessions.get(sid)
        if info and info.get("auth_ok"):
            st.session_state.update({
                "auth_ok": True,
                "auth_role": info.get("auth_role"),
                "auth_name": info.get("auth_name"),
                "class_code": info.get("class_code", ""),
                "sid": sid
            })
            return True
    return False

def persist_current_auth():
    """Saves the current session to disk and keeps ?sid= in the URL."""
    sid = st.session_state.get("sid") or uuid4().hex
    st.session_state["sid"] = sid
    sessions = _sess_load()
    sessions[sid] = {
        "auth_ok": True,
        "auth_role": st.session_state.get("auth_role"),
        "auth_name": st.session_state.get("auth_name"),
        "class_code": st.session_state.get("class_code", ""),
        "updated_at": datetime.now().isoformat(timespec="seconds")
    }
    _sess_save(sessions)
    _set_sid_url(sid)

def clear_persisted_auth():
    """Signs out: removes the session from disk and clears the URL."""
    sid = st.session_state.get("sid")
    sessions = _sess_load()
    if sid in sessions:
        del sessions[sid]
        _sess_save(sessions)
    for k in ["auth_ok", "auth_role", "auth_name", "class_code", "sid"]:
        st.session_state.pop(k, None)
    _clear_sid_url()

# ===== Authentication status =====
# Base status values
for k, v in {"auth_ok": False, "auth_role": None, "auth_name": "", "class_code": "", "last_login_err": ""}.items():
    if k not in st.session_state: st.session_state[k] = v

# Restore the session if ?sid= is present and the user is not logged in yet
restore_auth_from_sid()

# -------------------------------------------------------
# LOGIN MEJORADO V3 - GEN-EDViz Monitor
# More engaging design with improved colors and animations
# REPLACE everything from "if not st.session_state.auth_ok:" through "st.stop()"
# -------------------------------------------------------

if not st.session_state.auth_ok:
    # ========== COMPLETE CSS ==========
    st.markdown("""
    <style>
    /* ===== IMPORTS DE FUENTES ===== */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&display=swap');
    
    /* ===== RESET Y OCULTAR ELEMENTOS STREAMLIT ===== */
    [data-testid='stSidebar'],
    [data-testid='stHeader'],
    header, footer, #MainMenu,
    .stDeployButton,
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"] {
        display: none !important;
    }
    
    section.main > div.block-container {
        padding: 1rem 2rem !important;
        max-width: 100% !important;
    }
    
    .stApp {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* ===== ANIMATED GRADIENT BACKGROUND ===== */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 25%, #16213e 50%, #0f0f23 75%, #0a0a1a 100%) !important;
        background-size: 400% 400% !important;
        animation: gradientFlow 20s ease infinite !important;
        min-height: 100vh !important;
    }
    
    @keyframes gradientFlow {
        0%, 100% { background-position: 0% 50%; }
        25% { background-position: 50% 100%; }
        50% { background-position: 100% 50%; }
        75% { background-position: 50% 0%; }
    }
    
    /* ===== STARS / PARTICLES EFFECT ===== */
    .stars-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }
    
    .star {
        position: absolute;
        background: white;
        border-radius: 50%;
        animation: twinkle 3s ease-in-out infinite;
    }
    
    .star:nth-child(1) { width: 2px; height: 2px; top: 10%; left: 20%; animation-delay: 0s; }
    .star:nth-child(2) { width: 3px; height: 3px; top: 20%; left: 80%; animation-delay: 0.5s; }
    .star:nth-child(3) { width: 2px; height: 2px; top: 40%; left: 10%; animation-delay: 1s; }
    .star:nth-child(4) { width: 4px; height: 4px; top: 15%; left: 50%; animation-delay: 1.5s; }
    .star:nth-child(5) { width: 2px; height: 2px; top: 70%; left: 85%; animation-delay: 2s; }
    .star:nth-child(6) { width: 3px; height: 3px; top: 80%; left: 30%; animation-delay: 0.3s; }
    .star:nth-child(7) { width: 2px; height: 2px; top: 50%; left: 70%; animation-delay: 0.8s; }
    .star:nth-child(8) { width: 3px; height: 3px; top: 30%; left: 40%; animation-delay: 1.2s; }
    .star:nth-child(9) { width: 2px; height: 2px; top: 60%; left: 5%; animation-delay: 1.8s; }
    .star:nth-child(10) { width: 4px; height: 4px; top: 85%; left: 60%; animation-delay: 2.2s; }
    
    @keyframes twinkle {
        0%, 100% { opacity: 0.3; transform: scale(1); }
        50% { opacity: 1; transform: scale(1.2); }
    }
    
    /* ===== ORBE DECORATIVO ===== */
    .orb {
        position: fixed;
        border-radius: 50%;
        filter: blur(80px);
        pointer-events: none;
        z-index: 0;
    }
    
    .orb-1 {
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(139, 92, 246, 0.3) 0%, transparent 70%);
        top: -100px;
        left: -100px;
        animation: float1 15s ease-in-out infinite;
    }
    
    .orb-2 {
        width: 350px;
        height: 350px;
        background: radial-gradient(circle, rgba(236, 72, 153, 0.25) 0%, transparent 70%);
        bottom: -50px;
        right: -50px;
        animation: float2 18s ease-in-out infinite;
    }
    
    .orb-3 {
        width: 250px;
        height: 250px;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.2) 0%, transparent 70%);
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        animation: float3 12s ease-in-out infinite;
    }
    
    @keyframes float1 {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(30px, 30px); }
    }
    
    @keyframes float2 {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(-20px, -20px); }
    }
    
    @keyframes float3 {
        0%, 100% { transform: translate(-50%, -50%) scale(1); }
        50% { transform: translate(-50%, -50%) scale(1.1); }
    }
    
    /* ===== LOGO CONTAINER ===== */
    .logo-container {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 12px;
    }
    
    .logo-icon {
        font-size: 4rem;
        animation: bounce 2s ease-in-out infinite;
        filter: drop-shadow(0 0 20px rgba(139, 92, 246, 0.5));
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    
    /* ===== MAIN TITLE ===== */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-size: 4rem;
        font-weight: 900;
        background: linear-gradient(135deg, #a78bfa 0%, #ec4899 30%, #f472b6 50%, #818cf8 70%, #a78bfa 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: shimmer 3s linear infinite;
        margin: 0;
        letter-spacing: -2px;
        line-height: 1;
    }
    
    @keyframes shimmer {
        0% { background-position: 0% center; }
        100% { background-position: 200% center; }
    }
    
    .subtitle {
        font-family: 'Outfit', sans-serif;
        font-size: 0.9rem;
        font-weight: 500;
        color: #94a3b8;
        letter-spacing: 4px;
        text-transform: uppercase;
        margin-top: 8px;
    }
    
    /* ===== DESCRIPTION ===== */
    .description-card {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.1) 0%, rgba(236, 72, 153, 0.05) 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 16px;
        padding: 20px 24px;
        margin: 24px 0;
        backdrop-filter: blur(10px);
    }
    
    .description-text {
        color: #cbd5e1;
        font-size: 1rem;
        line-height: 1.7;
        margin: 0;
    }
    
    .highlight {
        color: #c4b5fd;
        font-weight: 600;
    }
    
    /* ===== FEATURE CARDS ===== */
    .features-grid {
        display: flex;
        gap: 16px;
        margin-top: 20px;
    }
    
    .feature-card {
        flex: 1;
        background: linear-gradient(145deg, rgba(30, 30, 50, 0.8) 0%, rgba(20, 20, 35, 0.9) 100%);
        border: 1px solid rgba(139, 92, 246, 0.15);
        border-radius: 16px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #8b5cf6, #ec4899, #8b5cf6);
        background-size: 200% auto;
        animation: shimmer 2s linear infinite;
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-8px);
        border-color: rgba(139, 92, 246, 0.4);
        box-shadow: 0 20px 40px rgba(139, 92, 246, 0.2);
    }
    
    .feature-card:hover::before {
        opacity: 1;
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 12px;
        display: block;
    }
    
    .feature-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 8px;
    }
    
    .feature-desc {
        font-size: 0.8rem;
        color: #64748b;
        line-height: 1.4;
    }
    
    /* ===== LOGIN CARD ===== */
    .login-card {
        background: linear-gradient(165deg, rgba(25, 25, 40, 0.95) 0%, rgba(15, 15, 25, 0.98) 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 24px;
        padding: 32px;
        backdrop-filter: blur(20px);
        box-shadow: 
            0 25px 60px rgba(0, 0, 0, 0.5),
            0 0 100px rgba(139, 92, 246, 0.1),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    
    .login-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #8b5cf6, #ec4899, #3b82f6, #8b5cf6);
        background-size: 300% auto;
        animation: shimmer 4s linear infinite;
    }
    
    .login-header {
        text-align: center;
        margin-bottom: 24px;
    }
    
    .login-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
    }
    
    /* ===== TABS MEJORADOS ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(0, 0, 0, 0.3);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 12px 24px;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        font-size: 0.95rem;
        color: #64748b;
        background: transparent;
        border: none;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #a78bfa;
        background: rgba(139, 92, 246, 0.1);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%) !important;
        color: white !important;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.4);
    }
    
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    
    .stTabs [data-baseweb="tab-border"] {
        display: none;
    }
    
    /* ===== ROLE INFO BOX ===== */
    .role-info {
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .role-info.docente {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(124, 58, 237, 0.1) 100%);
        border-left: 4px solid #8b5cf6;
    }
    
    .role-info.estudiante {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.1) 100%);
        border-left: 4px solid #10b981;
    }
    
    .role-icon {
        font-size: 1.8rem;
    }
    
    .role-text strong {
        display: block;
        font-size: 1rem;
        margin-bottom: 2px;
    }
    
    .role-text span {
        font-size: 0.8rem;
        opacity: 0.8;
    }
    
    /* ===== INPUTS MEJORADOS ===== */
    .stTextInput > label { display: none !important; }
    
    .stTextInput > div > div > input {
        font-family: 'Outfit', sans-serif !important;
        background: rgba(0, 0, 0, 0.4) !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
        padding: 14px 18px !important;
        color: #f1f5f9 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #8b5cf6 !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.2) !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: #4a5568 !important;
    }
    
    /* ===== PRIMARY BUTTON ===== */
    .stButton > button {
        font-family: 'Outfit', sans-serif !important;
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 50%, #6d28d9 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 16px 32px !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(139, 92, 246, 0.5) !important;
        background: linear-gradient(135deg, #a78bfa 0%, #8b5cf6 50%, #7c3aed 100%) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    /* ===== FOOTER ===== */
    .footer {
        text-align: center;
        margin-top: 40px;
        padding: 20px;
    }
    
    .footer p {
        color: #475569;
        font-size: 0.85rem;
        margin: 0;
    }
    
    .footer strong {
        background: linear-gradient(135deg, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* ===== RESPONSIVE ===== */
    @media (max-width: 768px) {
        .main-title { font-size: 2.5rem; }
        .features-grid { flex-direction: column; }
        .login-card { padding: 24px; }
    }
    </style>
    """, unsafe_allow_html=True)
    
    # ===== DECORATIVE ELEMENTS =====
    st.markdown("""
    <div class="stars-container">
        <div class="star"></div><div class="star"></div><div class="star"></div>
        <div class="star"></div><div class="star"></div><div class="star"></div>
        <div class="star"></div><div class="star"></div><div class="star"></div>
        <div class="star"></div>
    </div>
    <div class="orb orb-1"></div>
    <div class="orb orb-2"></div>
    <div class="orb orb-3"></div>
    """, unsafe_allow_html=True)
    
    # ===== MAIN LAYOUT =====
    col_info, col_login = st.columns([1.15, 0.85], gap="large")
    
    # ===== LEFT COLUMN - INFORMATION =====
    with col_info:
        # Logo and title
        st.markdown("""
        <div class="logo-container">
            <span class="logo-icon">🧠</span>
        </div>
        <h1 class="main-title">GEN-EDViz</h1>
        <p class="subtitle">AI-Powered Educational Image Monitor</p>
        """, unsafe_allow_html=True)
        
        # Description
        st.markdown("""
        <div class="description-card">
            <p class="description-text">
                Transform Data Structures education with the power of Artificial Intelligence. 
Generate, evaluate, and optimize visual resources that enhance student learning.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Features
        st.markdown("""
        <div class="features-grid">
            <div class="feature-card">
                <span class="feature-icon">🎨</span>
                <div class="feature-title">AI Generation</div>
                <div class="feature-desc">GPT-Image models and GPT-4o for creating educational content</div>
            </div>
            <div class="feature-card">
                <span class="feature-icon">📊</span>
                <div class="feature-title">Quality Assessment</div>
                <div class="feature-desc">AI-generated image and prompt assessment</div>
            </div>
            <div class="feature-card">
                <span class="feature-icon">🧪</span>
                <div class="feature-title">4×4 Rubric</div>
                <div class="feature-desc">Measures the impact on student learning</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # ===== RIGHT COLUMN - LOGIN =====
    # ===== RIGHT COLUMN - LOGIN =====
    with col_login:
        # Project logo        
        # Logo inside the login card
        logo_path = Path("assets/logo_genedviz.png")
        if logo_path.exists():
            logo_b64 = base64.b64encode(logo_path.read_bytes()).decode()
            st.markdown(f"""
            <div class="login-card">
                <div class="login-header">
                    <img src="data:image/png;base64,{logo_b64}" 
                        style="width: 250px; height: 200px; border-radius: 16px; 
                                margin-bottom: 16px; display: block; margin-left: auto; margin-right: auto;">
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="login-card">
                <div class="login-header">
                    <h2 class="login-title">✨ Sign In</h2>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Tabs
        tab_doc, tab_est = st.tabs(["🎓 Instructor", "📚 Student"])
        
        # ===== INSTRUCTOR TAB =====
        with tab_doc:
            st.markdown("""
            <div class="role-info docente">
                <span class="role-icon">🎓</span>
                <div class="role-text">
                    <strong style="color: #c4b5fd;">Instructor Access</strong>
                    <span style="color: #a78bfa;">Full system management</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            name_d = st.text_input("Name", placeholder="👤 Your full name", key="v3_doc_name")
            code_d = st.text_input("Code", placeholder="🏫 Class code (e.g., UTA-2026)", 
                                   key="v3_doc_code", value=st.session_state.get("class_code", ""))
            pin_d = st.text_input("PIN", placeholder="🔑 Instructor PIN", type="password", key="v3_doc_pin")
            
            st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
            
            if st.button("🚀 Sign In", key="v3_btn_doc"):
                if not name_d.strip():
                    st.error("⚠️ Enter your name")
                elif pin_d.strip() != CFG.get("DOCENTE_PIN", ""):
                    st.error("❌ Incorrect PIN")
                else:
                    st.session_state.auth_ok = True
                    st.session_state.auth_role = "Docente"
                    st.session_state.auth_name = name_d.strip()
                    st.session_state.class_code = code_d.strip()
                    persist_current_auth()
                    st.success("✅ Welcome!")
                    time.sleep(0.5)
                    st.rerun()
        
        # ===== STUDENT TAB =====
        with tab_est:
            st.markdown("""
            <div class="role-info estudiante">
                <span class="role-icon">📚</span>
                <div class="role-text">
                    <strong style="color: #6ee7b7;">Student Access</strong>
                    <span style="color: #34d399;">Gallery Visualization and 4×4 Rubric Participation</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            name_e = st.text_input("Name", placeholder="👤 Your full name", key="v3_est_name")
            code_e = st.text_input("Code", placeholder="🏫 Class code (e.g., UTA-2026)", 
                                   key="v3_est_code", value=st.session_state.get("class_code", ""))
            
            st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
            
            if st.button("🎯 Join Class", key="v3_btn_est"):
                if not name_e.strip():
                    st.error("⚠️ Enter your name")
                elif code_e.strip() != CFG.get("CLASS_CODE", ""):
                    st.error("❌ Invalid class code")
                else:
                    st.session_state.auth_ok = True
                    st.session_state.auth_role = "Estudiante"
                    st.session_state.auth_name = name_e.strip()
                    st.session_state.class_code = code_e.strip()
                    persist_current_auth()
                    st.success("✅ Welcome!")
                    time.sleep(0.5)
                    st.rerun()
    
    # ===== DESACTIVAR AUTOCOMPLETADO =====
    st.markdown("""
    <script>
        setTimeout(function() {
            const inputs = document.querySelectorAll('input[type="text"], input[type="password"]');
            inputs.forEach(function(input) {
                input.setAttribute('autocomplete', 'off');
                input.setAttribute('autocorrect', 'off');
                input.setAttribute('autocapitalize', 'off');
                input.setAttribute('spellcheck', 'false');
            });
        }, 500);
    </script>
    
    <style>
        input:-webkit-autofill {
            -webkit-box-shadow: 0 0 0 30px rgba(0, 0, 0, 0.4) inset !important;
            -webkit-text-fill-color: #f1f5f9 !important;
        }
        
        input::-webkit-contacts-auto-fill-button,
        input::-webkit-credentials-auto-fill-button {
            display: none !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # ===== FOOTER =====
    st.markdown("""
    <div class="footer">
        <p><strong>Technical University of Ambato</strong> · 2026</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.stop()       
    
    # ===== FOOTER =====
    st.markdown("""
    <div class="footer">
        <p><strong>Technical University of Ambato</strong> · 2026</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.stop()

# ========== GLOBAL STYLES FOR THE ENTIRE APP ==========
st.markdown("""
<style>
/* ===== IMPORTAR FUENTE ===== */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* ===== GENERAL BACKGROUND ===== */
.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #0f0f23 100%) !important;
    font-family: 'Outfit', sans-serif !important;
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12121f 0%, #1a1a2e 100%) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.2) !important;
}

[data-testid="stSidebar"] .stMarkdown {
    color: #e2e8f0 !important;
}

/* ===== HEADINGS ===== */
h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #f8fafc !important;
}

h1 {
    background: linear-gradient(135deg, #a78bfa 0%, #ec4899 50%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800 !important;
}

/* ===== GENERAL TEXT ===== */
p, span, label, .stMarkdown {
    color: #cbd5e1 !important;
}

/* ===== INPUTS ===== */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div > div {
    background: rgba(15, 15, 30, 0.8) !important;
    border: 1px solid rgba(139, 92, 246, 0.3) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    font-family: 'Outfit', sans-serif !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.2) !important;
}

/* ===== SELECTBOX ===== */
.stSelectbox > div > div {
    background: rgba(15, 15, 30, 0.8) !important;
    border: 1px solid rgba(139, 92, 246, 0.3) !important;
    border-radius: 12px !important;
}

/* ===== BUTTONS ===== */
.stButton > button {
    background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3) !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(139, 92, 246, 0.4) !important;
}

.stButton > button[kind="secondary"] {
    background: rgba(139, 92, 246, 0.1) !important;
    border: 1px solid rgba(139, 92, 246, 0.3) !important;
    color: #a78bfa !important;
}

/* ===== TABS ===== */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15, 15, 30, 0.6) !important;
    border-radius: 12px !important;
    padding: 6px !important;
    gap: 6px !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 500 !important;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%) !important;
    color: white !important;
}

/* ===== EXPANDER ===== */
.streamlit-expanderHeader {
    background: rgba(139, 92, 246, 0.1) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Outfit', sans-serif !important;
}

/* ===== DATAFRAMES ===== */
.stDataFrame {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* ===== METRICS ===== */
[data-testid="stMetricValue"] {
    color: #a78bfa !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

/* ===== FILE UPLOADER ===== */
[data-testid="stFileUploader"] {
    background: rgba(139, 92, 246, 0.05) !important;
    border: 2px dashed rgba(139, 92, 246, 0.3) !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(139, 92, 246, 0.5) !important;
    background: rgba(139, 92, 246, 0.1) !important;
}

/* ===== SLIDER ===== */
.stSlider > div > div > div > div {
    background: #8b5cf6 !important;
}

/* ===== RADIO BUTTONS ===== */
.stRadio > div {
    background: rgba(15, 15, 30, 0.4) !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

/* ===== CHECKBOX ===== */
.stCheckbox > label > span {
    color: #e2e8f0 !important;
}

/* ===== SUCCESS/ERROR/WARNING/INFO ===== */
.stSuccess {
    background: rgba(34, 197, 94, 0.1) !important;
    border: 1px solid rgba(34, 197, 94, 0.3) !important;
    border-radius: 12px !important;
}

.stError {
    background: rgba(239, 68, 68, 0.1) !important;
    border: 1px solid rgba(239, 68, 68, 0.3) !important;
    border-radius: 12px !important;
}

.stWarning {
    background: rgba(251, 191, 36, 0.1) !important;
    border: 1px solid rgba(251, 191, 36, 0.3) !important;
    border-radius: 12px !important;
}

.stInfo {
    background: rgba(59, 130, 246, 0.1) !important;
    border: 1px solid rgba(59, 130, 246, 0.3) !important;
    border-radius: 12px !important;
}

/* ===== DIVIDER ===== */
hr {
    border-color: rgba(139, 92, 246, 0.2) !important;
}

/* ===== SCROLLBAR ===== */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #0f0f1a;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(135deg, #a78bfa, #8b5cf6);
}

/* ===== SIDEBAR RADIO (MENU) ===== */
[data-testid="stSidebar"] .stRadio > div {
    background: transparent !important;
    padding: 0 !important;
}

[data-testid="stSidebar"] .stRadio > div > label {
    padding: 10px 16px !important;
    border-radius: 10px !important;
    margin: 2px 0 !important;
    transition: all 0.2s ease !important;
}

[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: rgba(139, 92, 246, 0.15) !important;
}

[data-testid="stSidebar"] .stRadio > div > label[data-checked="true"] {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.3) 0%, rgba(124, 58, 237, 0.2) 100%) !important;
    border-left: 3px solid #8b5cf6 !important;
}

/* ===== SECTION HEADERS ===== */
.section-header {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.1) 0%, rgba(236, 72, 153, 0.05) 100%);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 24px;
}

/* ===== CARDS ===== */
.custom-card {
    background: linear-gradient(145deg, rgba(25, 25, 40, 0.9) 0%, rgba(15, 15, 25, 0.95) 100%);
    border: 1px solid rgba(139, 92, 246, 0.15);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
}

.custom-card:hover {
    border-color: rgba(139, 92, 246, 0.3);
    box-shadow: 0 10px 30px rgba(139, 92, 246, 0.1);
}
</style>
""", unsafe_allow_html=True)

is_docente = (st.session_state.auth_role == "Docente")
user_name = st.session_state.auth_name

DOCENTE_SECTIONS = [
    # PHASE 1: Setup and Generation
    "AI Image Generator",
    # PHASE 2: Assessment
    "AI Image Assessment (Image + Prompt)",
    "Assess (4×4 Rubric)",
    # PHASE 3: Visualization
    "Gallery",
    "Summary and Reports"
]

ESTUDIANTE_SECTIONS = [
    "Gallery", "Assess (4×4 Rubric)",
    "Settings"
]


st.sidebar.title("GEN-EDViz Monitor")
role_display = "Instructor" if st.session_state.auth_role == "Docente" else "Student"
st.sidebar.caption(f"{user_name} · {role_display}")
secciones = DOCENTE_SECTIONS if is_docente else ESTUDIANTE_SECTIONS

# ========== SECTION PERSISTENCE IN URL ==========
def _get_seccion_from_url():
    """Gets the section saved in the URL."""
    try:
        q = dict(st.query_params)
        sec = q.get("seccion", "")
        # Decodificar espacios y caracteres especiales
        if sec:
            from urllib.parse import unquote
            sec = unquote(sec)
        return sec if sec in secciones else None
    except:
        return None

def _set_seccion_url(seccion_name: str):
    """Saves the section in the URL."""
    try:
        from urllib.parse import quote
        # Preserve other parameters (such as sid)
        current = dict(st.query_params)
        current["seccion"] = quote(seccion_name)
        st.query_params.clear()
        for k, v in current.items():
            st.query_params[k] = v
    except:
        pass

# Get the section from the URL or use the first one by default
seccion_guardada = _get_seccion_from_url()

# Determine the initial index
if seccion_guardada and seccion_guardada in secciones:
    indice_inicial = secciones.index(seccion_guardada)
else:
    indice_inicial = 0

# Radio button with the correct index
seccion = st.sidebar.radio(
    "Sections", 
    secciones, 
    index=indice_inicial,
    key="nav_seccion"
)

# Save the current section in the URL (only if it has changed)
if "ultima_seccion" not in st.session_state:
    st.session_state.ultima_seccion = seccion

if seccion != st.session_state.ultima_seccion:
    st.session_state.ultima_seccion = seccion
    _set_seccion_url(seccion)

# Also save the section in the URL on first load
if not seccion_guardada:
    _set_seccion_url(seccion)

# Sign Out (opcional)
if st.sidebar.button("Sign Out"):
    clear_persisted_auth()
    (st.rerun if hasattr(st,"rerun") else st.experimental_rerun)()


# UNIFIED paths using Path (do not redefine IMG_DIR as a string)
DATA_DIR = BASE                      # Path("data")
IMG_DIR  = IMG_DIR                   # ya es BASE / "imagenes"
CSV_PATH = DATA_DIR / "evaluaciones.csv"
META_PATH = DATA_DIR / "catalogo.csv"
PERCEP_PATH = DATA_DIR / "percepcion.csv"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True, parents=True)
IMG_DIR.mkdir(exist_ok=True, parents=True)

# --- EVENT LOG (events.csv) ---
EVENTS = DATA_DIR / "events.csv"
if not EVENTS.exists():
    EVENTS.write_text("ts,user,role,action,ref_id,extra_json\n", encoding="utf-8")

def log_event(action, ref_id: str = "", extra: dict | None = None):
    # Convert extra to safe JSON (for Path objects or NumPy types)
    def _jsonable(v):
        import numpy as np
        from pathlib import Path
        if isinstance(v, Path): return v.as_posix()
        if isinstance(v, (np.integer, np.floating)): return v.item()
        try:
            json.dumps(v, ensure_ascii=False); return v
        except Exception:
            return str(v)
    extra = {k: _jsonable(v) for k, v in (extra or {}).items()}
    row = ",".join([
        datetime.now().isoformat(timespec="seconds"),
        st.session_state.get("auth_name",""),
        st.session_state.get("auth_role",""),
        action,
        ref_id,
        json.dumps(extra, ensure_ascii=False)
    ]) + "\n"
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(row)


# Directory for collaborative feedback
FEED_DIR = Path("data") / "feedback"
FEED_DIR.mkdir(parents=True, exist_ok=True)

# Directory for quizzes (future use)
QUIZ_DIR = Path("data") / "quizzes"
QUIZ_DIR.mkdir(parents=True, exist_ok=True)

def jload(p: Path, default=None):
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return default

def jsave(p: Path, obj):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# === QUIZ: per-user state (self-directed) ===
def _user_state_path(qdir: Path) -> Path:
    return qdir / "user_state.json"

def _load_user_state(qdir: Path) -> dict:
    stobj = jload(_user_state_path(qdir), default=None)
    if not stobj:
        stobj = {"users": {}}  # user -> {idx, finished, started_at, finished_at}
    return stobj

def _save_user_state(qdir: Path, stobj: dict):
    jsave(_user_state_path(qdir), stobj)

def _get_or_init_user_state(qdir: Path, user: str) -> dict:
    stobj = _load_user_state(qdir)
    if user not in stobj["users"]:
        stobj["users"][user] = {
            "idx": 0,
            "finished": False,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None
        }
        _save_user_state(qdir, stobj)
    return stobj["users"][user]

def _update_user_state(qdir: Path, user: str, **patch):
    stobj = _load_user_state(qdir)
    if user not in stobj["users"]:
        stobj["users"][user] = {
            "idx": 0,
            "finished": False,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None
        }
    stobj["users"][user].update(patch)
    _save_user_state(qdir, stobj)

def _upsert_answer(ans_path: Path, quiz_id: str, user: str, q_idx: int, choice_idx: int, correct: int):
    cols = ["quiz_id","user","q_idx","choice_idx","correct","timestamp"]
    df = pd.read_csv(ans_path) if ans_path.exists() and ans_path.stat().st_size > 0 else pd.DataFrame(columns=cols)
    mask = (df["quiz_id"] == quiz_id) & (df["user"] == user) & (df["q_idx"] == q_idx)
    if mask.any():
        df.loc[mask, ["choice_idx","correct","timestamp"]] = [choice_idx, correct, datetime.now().isoformat(timespec="seconds")]
    else:
        df = pd.concat([df, pd.DataFrame([{
            "quiz_id": quiz_id, "user": user, "q_idx": q_idx,
            "choice_idx": choice_idx, "correct": correct,
            "timestamp": datetime.now().isoformat(timespec="seconds")
        }])], ignore_index=True)
    df.to_csv(ans_path, index=False)
    return df

def _recompute_user_score(qdir: Path, quiz_id: str, user: str) -> int:
    ans_path = qdir / "answers.csv"
    score = 0
    if ans_path.exists() and ans_path.stat().st_size > 0:
        tmp = pd.read_csv(ans_path)
        score = int(tmp[(tmp["quiz_id"] == quiz_id) & (tmp["user"] == user)]["correct"].fillna(0).astype(int).sum())
    roster_path = qdir / "roster.csv"
    roster_df = pd.read_csv(roster_path) if roster_path.exists() and roster_path.stat().st_size > 0 else pd.DataFrame(columns=["user","joined_at","score"])
    if user in roster_df["user"].tolist():
        roster_df.loc[roster_df["user"] == user, "score"] = score
    else:
        roster_df = pd.concat([roster_df, pd.DataFrame([{
            "user": user, "joined_at": datetime.now().isoformat(timespec="seconds"), "score": score
        }])], ignore_index=True)
    roster_df.to_csv(roster_path, index=False)
    return score

# ==== QUIZ HELPERS (for pre/post analysis) ====

def list_quizzes():
    """
    Devuelve una lista de quizzes encontrados en QUIZ_DIR, cada uno como:
    {"quiz_id", "title", "quiz_role", "path"}
    """
    quizzes = []
    if QUIZ_DIR.exists():
        for sub in QUIZ_DIR.iterdir():
            if sub.is_dir():
                q = jload(sub / "quiz.json", default=None)
                if q:
                    quizzes.append({
                        "quiz_id": q.get("quiz_id", sub.name),
                        "title": q.get("title", q.get("quiz_id", sub.name)),
                        "quiz_role": q.get("quiz_role", "other"),
                        "path": sub
                    })
    return quizzes

def load_roster_for_quiz(qinfo: dict) -> pd.DataFrame:
    """
    Carga el roster (usuario + score) para un quiz.
    """
    qdir = qinfo["path"]
    roster_path = qdir / "roster.csv"
    if roster_path.exists() and roster_path.stat().st_size > 0:
        df = pd.read_csv(roster_path)
        if "user" not in df.columns:
            df["user"] = ""
        if "score" not in df.columns:
            df["score"] = 0
        df["user"] = df["user"].astype(str)
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
        return df[["user","score"]]
    else:
        # If there is no roster, return an empty result
        return pd.DataFrame(columns=["user","score"])


# -------------------------------------------------------
# Utilities
# -------------------------------------------------------
CRITERIA = [
    ("fidelidad", "Does it accurately represent the concept (structures, relationships, steps)?"),
    ("claridad", "Is the image easy to read and understand (legibility, labeling, visual focus)?"),
    ("pertinencia", "Is it aligned with the learning objective or competency for the course topic?"),
    ("equidad", "Does it meet accessibility and cultural/aesthetic neutrality criteria?")
]

# Level 1–4 descriptors for each criterion (displayed to the evaluator)
LEVEL_DESC = {
    "fidelidad": {
        1: "Major conceptual errors (incorrectly represented structure or step).",
        2: "Moderate errors or alterations; requires substantial instructor clarification.",
        3: "Accurate overall, with some details that could be improved.",
        4: "Accurate representation that is consistent with the concept."
    },
    "claridad": {
        1: "Very confusing or cluttered; difficult to read.",
        2: "Readable elements, but with clutter or visual noise.",
        3: "Generally clear, with some elements that could be improved.",
        4: "Very clear, with an evident visual hierarchy and a well-defined focus."
    },
    "pertinencia": {
        1: "Does not align with the topic objective or may cause misunderstandings.",
        2: "Partially aligned; includes irrelevant information.",
        3: "Relevant to the objective, with non-critical additional details.",
        4: "Directly aligned with the objective and learning outcome."
    },
    "equidad": {
        1: "Contains obvious bias or serious accessibility issues.",
        2: "Shows potential bias or poor accessibility (contrast, text, etc.).",
        3: "Generally neutral and reasonably accessible, with room for improvement.",
        4: "Respectful, inclusive, and visually accessible."
    }
}

# Options for the overall usage decision
DECISION_USO = {
    "usar_sin_cambios": "Yes, I would use it in class as is.",
    "usar_con_ajustes": "I would use it with revisions or additional explanations.",
    "no_usar_en_clase": "I would not use it in a real teaching context."
}

SEVERIDAD_GLOBAL = {
    "ninguno": "No significant issues.",
    "menores": "Minor, barely noticeable issues.",
    "moderados": "Moderate, visible but manageable issues.",
    "graves": "Severe issues that affect its pedagogical use."
}

def cronbach_alpha(items_df: pd.DataFrame) -> float:
    """
    Calculates Cronbach’s alpha from a DataFrame of Likert items
    (rows = people, columns = numeric items).
    """
    if items_df is None or items_df.empty:
        return np.nan

    # Remove completely empty rows
    items = items_df.dropna(how="all")
    if items.empty or items.shape[1] < 2:
        return np.nan

    k = items.shape[1]  # number of items
    var_items = items.var(axis=0, ddof=1)
    var_total = items.sum(axis=1).var(ddof=1)

    if var_total <= 0:
        return np.nan

    return (k / (k - 1.0)) * (1.0 - var_items.sum() / var_total)


def load_csv(path, cols=None):
    path = str(path)  # por si viene como Path
    if os.path.exists(path):
        df = pd.read_csv(path)
        if cols:
            for c in cols:
                if c not in df.columns:
                    df[c] = np.nan
        return df
    return pd.DataFrame(columns=cols or [])

def save_csv(df, path):
    df.to_csv(str(path), index=False)


# -------------------------------------------------------
# Data
# -------------------------------------------------------
evaluaciones_cols = [
    "image_id","tema","concepto","rater","criterio","puntaje","comentario",
    "decision_uso","severidad","comentario_global","timestamp"
]
df_eval = load_csv(CSV_PATH, evaluaciones_cols)


catalogo_cols = [
    "image_id","tema","concepto","herramienta","prompt","version","fecha",
    "autor","alt_text","ruta","wcag_ratio","edge_density","estado"
]
df_meta = load_csv(META_PATH, catalogo_cols)

percepcion_cols = [
    "user","role","tema",
    "claridad","utilidad","aprendizaje","motivacion","sesgos",
    "comentario","timestamp"
]
df_percep = load_csv(PERCEP_PATH, percepcion_cols)


# -------------------------------------------------------
# Upload and Catalog
# -------------------------------------------------------
if seccion == "Upload and Catalog":
    if not is_docente:
        st.warning("Only instructors can upload and catalog images.")
        st.stop()
    st.header("Upload and Catalog Images")
    tema = st.text_input("Topic (e.g., trees, graphs, stacks)", "")
    concepto = st.text_input("Concept (e.g., inorder, BFS, push/pop)", "")
    herramienta = st.selectbox("Tool", ["Gemini", "DALL·E", "Stable Diffusion", "Midjourney"])
    prompt = st.text_area("Prompt Used")
    alt_text = st.text_area("Alternative Text (Accessibility)")

    archivo = st.file_uploader("Upload Image (.png/.jpg)", type=["png","jpg","jpeg"])
    autor = st.text_input("Author/Team", "")
    version = st.text_input("Version", "v1")

    # --- Save to Catalog (everything is handled inside the button) ---
    if st.button(
        "Save to Catalog",
        type="primary",
        disabled=(archivo is None or tema.strip()=="" or concepto.strip()=="")
    ):
        # 1) Bytes e ID
        img_bytes = archivo.read()
        image_id = f"IMG-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        # 2) Name corto y seguro
        tema_s = slugify(tema)
        herr_s = slugify(herramienta)
        hoy_s  = date.today().isoformat()
        uid8   = str(uuid4())[:8]
        filename = f"IMG-{hoy_s}-{tema_s}-{herr_s}-{uid8}.png"
        ruta = IMG_DIR / filename  # Path

        # 3) Save binario
        with open(ruta, "wb") as f:
            f.write(img_bytes)

        # 4) Objective metrics
        img = Image.open(io.BytesIO(img_bytes))
        ratio = wcag_like_contrast_ratio(img)
        edens = edge_density(img)

        # 5) Metadata
        row = {
            "image_id": image_id,
            "tema": tema,
            "concepto": concepto,
            "herramienta": herramienta,
            "prompt": prompt,
            "version": version,
            "fecha": str(datetime.now().date()),
            "autor": user_name,
            "alt_text": alt_text,
            "ruta": str(ruta.as_posix()),
            "wcag_ratio": round(ratio, 2),
            "edge_density": round(edens, 3),
            "estado": "pendiente"
        }

        # 6) Persistir
        df_meta = pd.concat([df_meta, pd.DataFrame([row])], ignore_index=True)
        save_csv(df_meta, META_PATH)

        st.success(
            f"Saved {image_id} ({filename}). "
            f"Contrast ≈{row['wcag_ratio']} | Edge density={row['edge_density']}."
        )
        log_event("catalog.save", ref_id=image_id, extra=row)

    st.divider()




# -------------------------------------------------------
# 🎨 AI IMAGE GENERATOR (GPT-IMAGE 2.6 + GPT-IMAGE 2.5)
# -------------------------------------------------------
elif seccion == "AI Image Generator":
    st.header("🎨 AI Image Generator")
    st.caption("Generate educational images of data structures")

    if not is_docente:
        st.warning("Only instructors can generate images.")
        st.stop()

    # Verificar API Key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("⚠️ OPENAI_API_KEY was not found")
        st.markdown("""
        **To use the generator, configure your API key:**
        
        1. Edit `.streamlit/secrets.toml`:
```toml
        OPENAI_API_KEY = "sk-proj-TU-API-KEY"
```
        
        2. Restart the application.
        """)
        st.stop()

    # Import the image generation service
    try:
        from services.image_generator import (
            generar_imagen,
            generar_imagen_comparativa,
            obtener_modelos_para_selector,
            obtener_sizes_para_modelo,
            mejorar_prompt_educativo,
            obtener_plantilla,
            listar_temas_disponibles,
            listar_conceptos_por_tema,
            sugerir_prompt_educativo,
            PLANTILLAS_PROMPTS
        )
        generator_available = True
    except ImportError as e:
        st.error(f"Error importing the image generator: {e}")
        st.info("Make sure the `services/image_generator.py` file exists.")
        generator_available = False
        st.stop()

    # ========== SELECTOR DE MODELO ==========
    st.markdown("---")
    st.subheader("🤖 Model Configuration")

    modelos_info = obtener_modelos_para_selector()
    opciones_modelos = [m["nombre_display"] for m in modelos_info]

    col_modelo, col_modo = st.columns([1.5, 1])

    with col_modelo:
        modelo_seleccionado_display = st.radio(
            "Select the image generation model:",
            options=opciones_modelos,
            index=0,
            horizontal=True,
            key="selector_modelo_gpt_image_26"
        )
        model_key = next(m["key"] for m in modelos_info if m["nombre_display"] == modelo_seleccionado_display)

    with col_modo:
        modo_comparativo = st.checkbox(
            "⚖️ Comparison Mode\n(generate with both models)",
            value=False,
            key="modo_comparativo",
            help="Useful for Section 4.5 of the paper: Comparative Evaluation between GPT-Image 2.6 and 2.5"
        )

    if modo_comparativo:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            color: white; padding: 8px 16px; border-radius: 12px;
            display: inline-block; margin-bottom: 8px; font-weight: bold;
        ">⚖️ Comparison Mode — GPT-Image 2.6 Sunburst vs GPT-Image 2.5 Sunburst</div>
        """, unsafe_allow_html=True)
        st.caption("**Two images** will be generated using the same prompt to compare experimental metrics.")
    elif model_key == "gpt-image-2.6-sunburst":
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white; padding: 8px 16px; border-radius: 12px;
            display: inline-block; margin-bottom: 8px; font-weight: bold;
        ">🟢 GPT-Image 2.6 Sunburst — Primary system model</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
            color: white; padding: 8px 16px; border-radius: 12px;
            display: inline-block; margin-bottom: 8px; font-weight: bold;
        ">🟡 GPT-Image 2.5 Sunburst — Alternative comparison model</div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ========== MAIN LAYOUT ==========
    col_config, col_preview = st.columns([1.2, 1])

    with col_config:
        st.subheader("📝 Generation Settings")

        tab_manual, tab_plantilla, tab_mejorar = st.tabs([
            "✍️ Manual Prompt",
            "📋 Use a Template",
            "✨ Enhance with AI"
        ])

        with tab_manual:
            st.markdown("Write your own prompt to generate the image.")
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                tema_manual = st.text_input("🏷️ Topic", placeholder="e.g., graphs, trees, stacks...", key="gen_tema_manual")
            with col_t2:
                concepto_manual = st.text_input("📌 Concept", placeholder="e.g., BFS, inorder, push...", key="gen_concepto_manual")
            prompt_manual = st.text_area("💬 Prompt", placeholder="Describe the educational image you want to generate...", height=150, key="gen_prompt_manual")
            st.caption("💡 Tip: Prompts written in English often produce better results.")

        with tab_plantilla:
            st.markdown("Select a predefined template for data structures.")
            temas_disponibles = listar_temas_disponibles()
            tema_plantilla = st.selectbox("🏷️ Select a topic", options=["(Select)"] + temas_disponibles, key="gen_tema_plantilla")

            if tema_plantilla and tema_plantilla != "(Select)":
                conceptos_disponibles = listar_conceptos_por_tema(tema_plantilla)
                concepto_plantilla = st.selectbox(
                    "📌 Select a concept",
                    options=["(Select)"] + conceptos_disponibles,
                    format_func=lambda x: x.replace("_", " ").title() if x != "(Select)" else x,
                    key="gen_concepto_plantilla"
                )
                if concepto_plantilla and concepto_plantilla != "(Select)":
                    plantilla = obtener_plantilla(tema_plantilla, concepto_plantilla)
                    st.markdown("**Template Prompt:**")
                    prompt_plantilla_edit = st.text_area("You can edit this if needed", value=plantilla, height=120, key="gen_prompt_plantilla_edit")
                else:
                    prompt_plantilla_edit = ""
            else:
                concepto_plantilla = ""
                prompt_plantilla_edit = ""

        with tab_mejorar:
            st.markdown("Write a basic prompt and GPT-4o will improve it for you.")
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                tema_mejorar = st.text_input("🏷️ Topic", placeholder="e.g., graphs", key="gen_tema_mejorar")
            with col_m2:
                concepto_mejorar = st.text_input("📌 Concept", placeholder="e.g., BFS", key="gen_concepto_mejorar")
            prompt_basico = st.text_area("💬 Your basic prompt (in Spanish or English)", placeholder="e.g., Create an image showing how the BFS algorithm works on a graph, step by step", height=100, key="gen_prompt_basico")

            if "prompt_mejorado" not in st.session_state:
                st.session_state.prompt_mejorado = ""

            if st.button("✨ Enhance Prompt with AI", key="btn_mejorar"):
                if prompt_basico.strip():
                    with st.spinner("🤖 GPT-4o is improving your prompt..."):
                        st.session_state.prompt_mejorado = mejorar_prompt_educativo(prompt_basico, tema_mejorar, concepto_mejorar)
                else:
                    st.warning("Enter a basic prompt first.")

            if st.session_state.prompt_mejorado:
                st.markdown("**✅ Enhanced Prompt:**")
                prompt_mejorado_edit = st.text_area("You can edit it before generating", value=st.session_state.prompt_mejorado, height=120, key="gen_prompt_mejorado_edit")

        # ========== DETERMINE THE FINAL PROMPT ==========
        prompt_final = ""
        tema_final = ""
        concepto_final = ""

        if prompt_manual and prompt_manual.strip():
            prompt_final = prompt_manual.strip()
            tema_final = tema_manual
            concepto_final = concepto_manual
        elif st.session_state.get("gen_prompt_plantilla_edit", "").strip():
            prompt_final = st.session_state.get("gen_prompt_plantilla_edit", "").strip()
            tema_final = tema_plantilla if tema_plantilla != "(Select)" else ""
            concepto_final = concepto_plantilla if concepto_plantilla != "(Select)" else ""
        elif st.session_state.get("gen_prompt_mejorado_edit", "").strip():
            prompt_final = st.session_state.get("gen_prompt_mejorado_edit", "").strip()
            tema_final = tema_mejorar
            concepto_final = concepto_mejorar
        elif st.session_state.prompt_mejorado:
            prompt_final = st.session_state.prompt_mejorado
            tema_final = tema_mejorar
            concepto_final = concepto_mejorar

        # ========== SUGGESTIONS ==========
        if prompt_final and tema_final and concepto_final:
            with st.expander("💡 Tips for Better Results", expanded=False):
                st.caption("Prompts optimized for educational text-to-image models:")
                sugerencias = sugerir_prompt_educativo(tema_final, concepto_final)
                if sugerencias:
                    tabs_sug = st.tabs([f"Suggestion {i+1}" for i in range(min(3, len(sugerencias)))])
                    for i, tab in enumerate(tabs_sug):
                        with tab:
                            st.code(sugerencias[i], language="text")
                            if st.button("Use this suggestion", key=f"use_suggestion_{i}"):
                                st.session_state["suggested_prompt"] = sugerencias[i]
                                st.success("Suggestion selected.")
                                st.rerun()
                else:
                    st.info("There are no specific suggestions for this topic and concept.")

        # ========== GENERATE BUTTON ==========
        st.markdown("---")

        if modo_comparativo:
            btn_label = "⚖️ Generate with Both Models"
            spinner_msg = "⚖️ Generating with GPT-Image 2.6 and GPT-Image 2.5... (may take 30–60 seconds)"
        else:
            btn_label = f"🚀 Generate with {modelo_seleccionado_display}"
            spinner_msg = f"🎨 {modelo_seleccionado_display} is generating your image... (10–30 seconds)"

        if st.button(btn_label, type="primary", key="btn_generar"):
            if not prompt_final:
                st.error("⚠️ Enter or select a prompt before generating.")
                st.stop()

            with st.spinner(spinner_msg):
                if modo_comparativo:
                    resultado_comp = generar_imagen_comparativa(prompt=prompt_final, size="1024x1024")
                    gpt_ok   = resultado_comp["gpt_image_26"]["success"]
                    dalle_ok = resultado_comp["gpt_image_25"]["success"]

                    if gpt_ok or dalle_ok:
                        st.session_state.imagen_generada = {
                            "modo": "comparativo",
                            "gpt_image_26": resultado_comp["gpt_image_26"],
                            "gpt_image_25": resultado_comp["gpt_image_25"],
                            "prompt_original": prompt_final,
                            "tema": tema_final,
                            "concepto": concepto_final,
                            "timestamp": datetime.now().isoformat()
                        }
                        if gpt_ok and dalle_ok:
                            st.success("✅ Images generated with both models!")
                        elif gpt_ok:
                            st.warning("⚠️ GPT-Image 2.6 succeeded — GPT-Image 2.5 failed.")
                        else:
                            st.warning("⚠️ GPT-Image 2.5 succeeded — GPT-Image 2.6 failed.")
                        log_event("image.generate", extra={"tema": tema_final, "concepto": concepto_final, "modelo": "comparativo"})
                        rerun()
                    else:
                        st.error(f"❌ GPT-Image 2.6: {resultado_comp['gpt_image_26'].get('error')}")
                        st.error(f"❌ GPT-Image 2.5: {resultado_comp['gpt_image_25'].get('error')}")
                else:
                    resultado = generar_imagen(prompt=prompt_final, size="1024x1024", model=model_key)
                    if resultado["success"]:
                        st.session_state.imagen_generada = {
                            "modo": "individual",
                            "image_base64": resultado["image_base64"],
                            "revised_prompt": resultado.get("revised_prompt", prompt_final),
                            "prompt_original": prompt_final,
                            "tema": tema_final,
                            "concepto": concepto_final,
                            "modelo": model_key,
                            "modelo_display": resultado.get("model_display", modelo_seleccionado_display),
                            "timestamp": datetime.now().isoformat(),

                            # 🔥 STATISTICS (KEY SECTION)
                            "tiempo_generacion": resultado.get("tiempo_generacion", 0),
                            "costo": resultado.get("costo", 0),
                            "total_imagenes": resultado.get("total_imagenes", 0),
                            "costo_acumulado": resultado.get("costo_acumulado", 0)
                        }
                        st.success(f"✅ Image successfully generated with {modelo_seleccionado_display}!")
                        log_event("image.generate", extra={"tema": tema_final, "concepto": concepto_final, "modelo": model_key})
                        rerun()
                    else:
                        st.error(f"❌ Error: {resultado.get('error', 'Unknown error')}")

    # ========== PREVIEW COLUMN ==========
    with col_preview:
        st.subheader("👁️ Preview")

        if "imagen_generada" in st.session_state and st.session_state.imagen_generada:
            img_data = st.session_state.imagen_generada
            import base64

            # ---- COMPARISON MODE ----
            if img_data.get("modo") == "comparativo" and "gpt_image_26" not in img_data:
                st.info("This comparison belongs to a previous version of the generator. Discard it to start a new comparison with GPT-Image 2.6 and 2.5.")
                if st.button("🗑️ Discard Previous Comparison", key="btn_descartar_comp_antigua"):
                    st.session_state.imagen_generada = None
                    rerun()
            elif img_data.get("modo") == "comparativo":
                tab_gpt, tab_dalle = st.tabs(["🟢 GPT-Image 2.6", "🟡 GPT-Image 2.5"])

                def _mostrar_imagen_modelo(tab_obj, resultado_modelo, nombre_modelo, key_suffix, guardar_fn):
                    with tab_obj:
                        if resultado_modelo["success"]:
                            img_b64 = resultado_modelo.get("image_base64")
                            if not img_b64:
                                st.error(f"❌ {nombre_modelo}: empty base64 data.")
                                return
                            img_bytes = base64.b64decode(img_b64)
                            st.image(img_bytes, caption=f"Generated by {nombre_modelo}")
                            revised = resultado_modelo.get("revised_prompt", "")
                            if revised and revised != img_data["prompt_original"]:
                                with st.expander("📋 Model-Revised Prompt"):
                                    st.text(revised[:300])
                            if st.button(f"💾 Save {nombre_modelo}", key=f"guardar_{key_suffix}"):
                                guardar_fn(
                                    image_bytes=img_bytes,
                                    img_data=img_data,
                                    modelo_key=resultado_modelo["model"],
                                    modelo_display=nombre_modelo,
                                    revised_prompt=revised
                                )
                        else:
                            st.error(f"❌ {nombre_modelo} failed: {resultado_modelo.get('error')}")

                _mostrar_imagen_modelo(tab_gpt,   img_data["gpt_image_26"], "GPT-Image 2.6 Sunburst", "gpt26",   _guardar_imagen_catalogo)
                _mostrar_imagen_modelo(tab_dalle, img_data["gpt_image_25"],    "GPT-Image 2.5 Sunburst", "gpt25", _guardar_imagen_catalogo)

                st.markdown("---")
                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    if st.button("🔄 Regenerate Both", key="btn_regen_comp"):
                        with st.spinner("Regenerating..."):
                            r = generar_imagen_comparativa(img_data["prompt_original"])
                            st.session_state.imagen_generada = {
                                **img_data,
                                "gpt_image_26": r["gpt_image_26"],
                                "gpt_image_25": r["gpt_image_25"],
                                "timestamp": datetime.now().isoformat()
                            }
                            rerun()
                with col_r2:
                    if st.button("🗑️ Discard", key="btn_descartar_comp"):
                        st.session_state.imagen_generada = None
                        rerun()

            # ---- MODO INDIVIDUAL ----
            else:
                modelo_display   = img_data.get("modelo_display", "GPT-Image 2.6 Sunburst")
                modelo_key_saved = img_data.get("modelo", "gpt-image-2.6-sunburst")
                color = "#10b981" if modelo_key_saved == "gpt-image-2.6-sunburst" else "#f59e0b"

                st.markdown(f"""
                <div style="background:{color}; color:white; padding:8px 16px;
                    border-radius:12px; display:inline-block; margin-bottom:16px; font-weight:bold;">
                    🟢 {modelo_display}
                </div>""", unsafe_allow_html=True)

                image_bytes = base64.b64decode(img_data["image_base64"])
                st.image(image_bytes, caption=f"Image generated by {modelo_display}")

                with st.expander("📋 Generation Details", expanded=True):
                    col_info1, col_info2 = st.columns(2)
                    with col_info1:
                        st.markdown(f"**Topic:** {img_data.get('tema', 'N/A')}")
                        st.markdown(f"**Concept:** {img_data.get('concepto', 'N/A')}")
                        st.markdown(f"**Model:** {modelo_display}")
                    with col_info2:
                        st.markdown(f"**Generated:** {img_data.get('timestamp', 'N/A')[:19]}")
                    st.markdown("---")
                    st.markdown("**Original Prompt:**")
                    st.text(img_data.get("prompt_original", "")[:300])
                    revised = img_data.get("revised_prompt", "")
                    if revised and revised != img_data.get("prompt_original"):
                        st.markdown("**Revised Prompt (by the model):**")
                        st.text(revised[:300])

                st.markdown("---")

                st.markdown("### 📊 Generation Statistics")

                col_m1, col_m2, col_m3 = st.columns(3)

                with col_m1:
                    st.metric("🖼️ Total Images", img_data.get("total_imagenes", 0))

                with col_m2:
                    st.metric("💰 API Cost", "Based on usage")

                with col_m3:
                    st.metric("⚡ Time (s)", img_data.get("tiempo_generacion", 0))

                st.caption("The exact cost is calculated based on token usage and can be checked in the OpenAI usage dashboard.")

                st.markdown("### 💾 Actions")
                col_act1, col_act2 = st.columns(2)

                with col_act1:
                    if st.button("📥 Save to Catalog", type="primary", key="btn_guardar_catalogo"):
                        with st.spinner("Saving and calculating metrics..."):
                            _guardar_imagen_catalogo(
                                image_bytes=image_bytes,
                                img_data=img_data,
                                modelo_key=modelo_key_saved,
                                modelo_display=modelo_display,
                                revised_prompt=img_data.get("revised_prompt", "")
                            )
                with col_act2:
                    if st.button("🗑️ Discard", key="btn_descartar"):
                        st.session_state.imagen_generada = None
                        rerun()

                st.markdown("---")
                if st.button("🔄 Regenerate", key="btn_regenerar"):
                    with st.spinner(f"🎨 Regenerating with {modelo_display}..."):
                        resultado = generar_imagen(prompt=img_data["prompt_original"], size="1024x1024", model=modelo_key_saved)
                        if resultado["success"]:
                            st.session_state.imagen_generada = {
                                **img_data,
                                "image_base64": resultado["image_base64"],
                                "revised_prompt": resultado.get("revised_prompt", img_data["prompt_original"]),
                                "timestamp": datetime.now().isoformat()
                            }
                            st.success("✅ New image generated!")
                            rerun()
                        else:
                            st.error(f"❌ Error: {resultado.get('error', 'Unknown error')}")

        # ---- NO IMAGE ----
        else:
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
                border-radius: 16px; padding: 60px 30px;
                text-align: center; color: #94a3b8;
                border: 2px dashed #475569;
            ">
                <div style="font-size: 4rem; margin-bottom: 20px;">🖼️</div>
                <h3 style="color: #e2e8f0; margin: 0;">No image generated</h3>
                <p style="margin-top: 10px;">
                    Set up a prompt and click<br>
                    <strong>"🚀 Generate Image"</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("### 💡 Tips for Better Results")
            st.markdown("""
            - **Be specific:** Describe exactly what you want
            - **Use English:** Get better technical results from both models
            - **Mention the style:** "educational diagram", "professional"
            - **Comparison mode:** Use ⚖️ for the paper (Section 4.5)
            """)
                        

# -------------------------------------------------------
# AI ASSESSMENT WITH INTERACTIVE CHAT (UPDATED)
# -------------------------------------------------------

elif seccion == "AI Image Assessment (Image + Prompt)":
    st.header("🤖 AI Assessment with Interactive Chat")
    
    # Check the OpenAI configuration
    try:
        llm_ready = is_llm_ready() if callable(is_llm_ready) else False
    except:
        llm_ready = False
    
    # Display the configuration status
    if not llm_ready:
        st.warning("⚠️ OpenAI is not configured correctly.")
        st.markdown("""
        **To enable AI assessment:**
        
        1. Edit `.streamlit/secrets.toml`:
        ```toml
        LLM_ENABLE = "1"
        LLM_PROVIDER = "openai"
        OPENAI_API_KEY = "sk-proj-TU-API-KEY"
        LLM_MODEL = "gpt-4o"
        ```
        
        2. Restart the application.
        """)
        st.stop()
    
    st.success("✅ OpenAI connected successfully")
    
    # Load the catalog
    if not Path("data/catalogo.csv").exists():
        st.warning("There are no images in the catalog. Generate some images first.")
        st.stop()
    catalogo = pd.read_csv(Path("data/catalogo.csv"), encoding="utf-8")
    
    if len(catalogo) == 0:
        st.warning("There are no images in the catalog. Generate some images first.")
        st.stop()
    
    # ========== LEFT COLUMN: Image selector ==========
    col_img, col_chat = st.columns([1, 1.5])

    with col_img:
        st.subheader("📷 Select Image")
        
        # ===== TOPIC SEARCH =====
        temas_disponibles = ["(All)"] + sorted(catalogo["tema"].dropna().unique().tolist())
        
        col_filtro1, col_filtro2 = st.columns(2)
        with col_filtro1:
            tema_filtro = st.selectbox(
                "🏷️ Filter by topic",
                temas_disponibles,
                key="ia_filtro_tema"
            )
        
        with col_filtro2:
            buscar_texto = st.text_input(
                "🔍 Search",
                placeholder="concept, ID...",
                key="ia_buscar_texto"
            )
        
        # Apply filters
        catalogo_filtrado = catalogo.copy()
        
        if tema_filtro != "(All)":
            catalogo_filtrado = catalogo_filtrado[catalogo_filtrado["tema"] == tema_filtro]
        
        if buscar_texto.strip():
            mask = (
                catalogo_filtrado["image_id"].str.contains(buscar_texto, case=False, na=False) |
                catalogo_filtrado["concepto"].str.contains(buscar_texto, case=False, na=False) |
                catalogo_filtrado["prompt"].fillna("").str.contains(buscar_texto, case=False, na=False)
            )
            catalogo_filtrado = catalogo_filtrado[mask]
        
        # Show contador de resultados
        st.caption(f"📊 {len(catalogo_filtrado)} images found")
        
        if catalogo_filtrado.empty:
            st.warning("No images match the selected filters.")
            st.stop()
        
        # Image selector
        image_ids = catalogo_filtrado["image_id"].tolist()
        
        # Detect image changes to reset the chat
        if "ia_current_image" not in st.session_state:
            st.session_state.ia_current_image = image_ids[0] if image_ids else None
        
        # If the current image is no longer in the filter, reset the selection
        if st.session_state.ia_current_image not in image_ids:
            st.session_state.ia_current_image = image_ids[0] if image_ids else None
            st.session_state.ia_chat_history = []
            st.session_state.ia_analysis_done = False
        
        # Create options with more context
        opciones_imagen = {
            img_id: f"{img_id} | {catalogo_filtrado[catalogo_filtrado['image_id']==img_id]['concepto'].values[0]}"
            for img_id in image_ids
        }
        
        selected_id = st.selectbox(
            "Catalog Image",
            image_ids,
            index=image_ids.index(st.session_state.ia_current_image) if st.session_state.ia_current_image in image_ids else 0,
            format_func=lambda x: opciones_imagen.get(x, x),
            key="ia_image_selector"
        )
        
        # If the image changes, reset the chat
        if selected_id != st.session_state.ia_current_image:
            st.session_state.ia_current_image = selected_id
            st.session_state.ia_chat_history = []
            st.session_state.ia_analysis_done = False
            rerun()
        
        # Get data for the selected image
        catalogo_fresh = pd.read_csv(Path("data/catalogo.csv"), encoding="utf-8")
        row = catalogo_fresh[catalogo_fresh["image_id"] == selected_id].iloc[0]
        
        # Display image
        ruta = _safe_path(row.get("ruta", ""))
        if ruta and Path(ruta).exists():
            st.image(ruta, caption=f"{row['tema']} / {row['concepto']}")
        else:
            st.error("❌ Image file not found on disk")
            st.stop()
        
        # Image information
        st.markdown("---")
        st.markdown("**📋 Information:**")
        st.write(f"**Topic:** {row['tema']}")
        st.write(f"**Concept:** {row['concepto']}")
        
        # 🆕 DISPLAY TOOL WITH GPT-IMAGE BADGE
        herramienta = row.get('herramienta', 'N/A')
        if 'gpt-image' in str(herramienta).lower():
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                color: white;
                padding: 4px 12px;
                border-radius: 8px;
                display: inline-block;
                font-size: 0.85rem;
                font-weight: bold;
                margin-top: 8px;
            ">
                🟢 Generated with GPT-Image
            </div>
            """, unsafe_allow_html=True)
        else:
            st.write(f"**Tool:** {herramienta}")
        
        # Show prompt en un expander
        with st.expander("📝 View Used Prompt", expanded=True):
            prompt_actual = row.get('prompt', 'Sin prompt')
            if pd.isna(prompt_actual) or str(prompt_actual).strip() == '':
                prompt_actual = 'Sin prompt disponible'
            st.text_area(
                "Prompt",
                value=str(prompt_actual),
                height=120,
                disabled=True,
                key=f"ia_prompt_display_{selected_id}",
                label_visibility="collapsed"
            )
        
        # Technical metrics
        with st.expander("📊 Technical Metrics"):
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Contrast", f"{row.get('wcag_ratio', 'N/A')}")
            with col_m2:
                st.metric("Edge Density", f"{row.get('edge_density', 'N/A')}")
    
    # ========== RIGHT COLUMN: Interactive chat ==========
    with col_chat:
        st.subheader("💬 AI Chat")
        
        # Initialize chat history if it does not exist
        if "ia_chat_history" not in st.session_state:
            st.session_state.ia_chat_history = []
        
        if "ia_analysis_done" not in st.session_state:
            st.session_state.ia_analysis_done = False
        
        # Button to start the analysis
        if not st.session_state.ia_analysis_done:
            st.info("👆 Click the button to let AI analyze this image.")
            
            if st.button("🔍 Start AI Analysis", type="primary"):
                with st.spinner("🤖 Analyzing image and prompt..."):
                    try:
                        from services.openai_eval import generar_analisis_inicial
                        
                        # Generate the initial analysis
                        analisis = generar_analisis_inicial(
                            tema=row['tema'],
                            concepto=row['concepto'],
                            prompt_imagen=row.get('prompt', ''),
                            imagen_path=ruta
                        )
                        
                        # Save en historial
                        st.session_state.ia_chat_history.append({
                            "role": "assistant",
                            "content": analisis
                        })
                        st.session_state.ia_analysis_done = True
                        
                        log_event("ia_chat.start", ref_id=selected_id, extra={
                            "tema": row['tema'],
                            "concepto": row['concepto']
                        })
                        
                        rerun()
                        
                    except Exception as e:
                        error_str = str(e)
                        
                        # Display only a friendly message
                        if "insufficient_quota" in error_str or "exceeded your current quota" in error_str:
                            st.error("⚠️ OpenAI credits have been exhausted.")
                            st.info("💡 Add credits to your account at: https://platform.openai.com/billing")
                        elif "rate_limit" in error_str or "429" in error_str:
                            st.warning("⏳ Too many requests. Wait 1–2 minutes and try again.")
                        elif "invalid_api_key" in error_str or "401" in error_str:
                            st.error("🔑 Invalid API key. Check your configuration.")
                        else:
                            st.error(f"❌ Error: {error_str[:150]}")
        
        else:
            # Show historial de chat
            chat_container = st.container()
            
            with chat_container:
                for i, msg in enumerate(st.session_state.ia_chat_history):
                    if msg["role"] == "assistant":
                        with st.chat_message("assistant", avatar="🤖"):
                            st.markdown(msg["content"])
                    else:
                        with st.chat_message("user", avatar="👤"):
                            st.markdown(msg["content"])
            
            st.markdown("---")
            
            # Input for a new question
            pregunta = st.chat_input(
                "Type your question about the image...",
                key="ia_chat_input"
            )
            
            if pregunta:
                st.session_state.ia_chat_history.append({
                    "role": "user",
                    "content": pregunta
                })
                
                with st.spinner("🤖 Thinking..."):
                    try:
                        from services.openai_eval import chat_evaluacion_ia
                        
                        respuesta = chat_evaluacion_ia(
                            mensaje_usuario=pregunta,
                            historial=st.session_state.ia_chat_history[:-1],
                            tema=row['tema'],
                            concepto=row['concepto'],
                            prompt_imagen=row.get('prompt', ''),
                            imagen_path=ruta
                        )
                        
                        st.session_state.ia_chat_history.append({
                            "role": "assistant",
                            "content": respuesta
                        })
                        
                        log_event("ia_chat.message", ref_id=selected_id, extra={
                            "pregunta": pregunta[:100]
                        })
                        
                        rerun()
                        
                    except Exception as e:
                        error_str = str(e)
                        
                        if "insufficient_quota" in error_str or "exceeded your current quota" in error_str:
                            st.error("⚠️ OpenAI credits have been exhausted.")
                            st.info("💡 Add credits at: https://platform.openai.com/billing")
                        elif "rate_limit" in error_str or "429" in error_str:
                            st.warning("⏳ Wait 1–2 minutes and try again.")
                        else:
                            st.error(f"❌ Error: {error_str[:150]}")
            
            # Suggested questions
            st.markdown("---")
            st.markdown("**💡 Suggested Questions:**")
            
            col_s1, col_s2 = st.columns(2)
            
            with col_s1:
                if st.button("Are there any conceptual errors?", key="sug1"):
                    st.session_state.ia_pregunta_sugerida = "Can you identify any conceptual error in the image that could confuse students?"
                    rerun()
                
                if st.button("How can the prompt be improved?", key="sug2"):
                    st.session_state.ia_pregunta_sugerida = "How would you improve the prompt to generate a clearer and more educational image?"
                    rerun()
            
            with col_s2:
                if st.button("Is it useful for teaching?", key="sug3"):
                    st.session_state.ia_pregunta_sugerida = "Is this image useful for teaching the concept to university students? Why?"
                    rerun()
                
                if st.button("Give me a score", key="sug4"):
                    st.session_state.ia_pregunta_sugerida = "Give me a score from 1 to 5 for coherence, fidelity, and clarity, explaining each one."
                    rerun()
            
            # Process the suggested question
            if "ia_pregunta_sugerida" in st.session_state and st.session_state.ia_pregunta_sugerida:
                pregunta_sug = st.session_state.ia_pregunta_sugerida
                st.session_state.ia_pregunta_sugerida = ""
                
                st.session_state.ia_chat_history.append({
                    "role": "user",
                    "content": pregunta_sug
                })
                
                with st.spinner("🤖 Thinking..."):
                    try:
                        from services.openai_eval import chat_evaluacion_ia
                        
                        respuesta = chat_evaluacion_ia(
                            mensaje_usuario=pregunta_sug,
                            historial=st.session_state.ia_chat_history[:-1],
                            tema=row['tema'],
                            concepto=row['concepto'],
                            prompt_imagen=row.get('prompt', ''),
                            imagen_path=ruta
                        )
                        
                        st.session_state.ia_chat_history.append({
                            "role": "assistant",
                            "content": respuesta
                        })
                        
                        rerun()
                        
                    except Exception as e:
                        error_str = str(e)
                        
                        if "insufficient_quota" in error_str or "exceeded your current quota" in error_str:
                            st.error("⚠️ OpenAI credits have been exhausted.")
                            st.info("💡 Add credits at: https://platform.openai.com/billing")
                        elif "rate_limit" in error_str or "429" in error_str:
                            st.warning("⏳ Wait 1–2 minutes and try again.")
                        else:
                            st.error(f"❌ Error: {error_str[:150]}")
            
            # Action buttons
            st.markdown("---")
            col_btn1, col_btn2, col_btn3 = st.columns(3)
            
            with col_btn1:
                if st.button("🗑️ Clear Chat"):
                    st.session_state.ia_chat_history = []
                    st.session_state.ia_analysis_done = False
                    rerun()
            
            with col_btn2:
                if st.button("💾 Save Assessment"):
                    try:
                        # Create the full conversation
                        conversacion_completa = ""
                        for msg in st.session_state.ia_chat_history:
                            if msg["role"] == "assistant":
                                conversacion_completa += f"🤖 IA: {msg['content']}\n\n---\n\n"
                            else:
                                conversacion_completa += f"👤 Usuario: {msg['content']}\n\n---\n\n"
                        
                        # Extraer puntuaciones
                        coherencia = 0
                        fidelidad = 0
                        claridad = 0
                        
                        for msg in st.session_state.ia_chat_history:
                            contenido = msg['content'].lower()
                            if 'coherencia' in contenido and any(c.isdigit() for c in contenido):
                                import re
                                nums = re.findall(r'coherencia[:\s]*(\d+(?:\.\d+)?)', contenido)
                                if nums:
                                    coherencia = float(nums[0])
                            if 'fidelidad' in contenido and any(c.isdigit() for c in contenido):
                                nums = re.findall(r'fidelidad[:\s]*(\d+(?:\.\d+)?)', contenido)
                                if nums:
                                    fidelidad = float(nums[0])
                            if 'claridad' in contenido and any(c.isdigit() for c in contenido):
                                nums = re.findall(r'claridad[:\s]*(\d+(?:\.\d+)?)', contenido)
                                if nums:
                                    claridad = float(nums[0])
                        
                        # Save en CSV
                        ia_eval_dir = Path("data/ia_evaluations")
                        ia_eval_dir.mkdir(parents=True, exist_ok=True)
                        ia_eval_path = ia_eval_dir / "ia_eval.csv"
                        
                        nueva_eval = {
                            "image_id": selected_id,
                            "tema": row['tema'],
                            "concepto": row['concepto'],
                            "prompt": row.get('prompt', ''),
                            "herramienta": row.get('herramienta', 'N/A'),  # 🆕 Include the tool
                            "coherencia": coherencia,
                            "fidelidad": fidelidad,
                            "claridad": claridad,
                            "errores": "View full conversation",
                            "recomendaciones": conversacion_completa,
                            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M")
                        }
                        
                        if ia_eval_path.exists():
                            df_eval = pd.read_csv(ia_eval_path, encoding="utf-8")
                            df_eval = df_eval[df_eval["image_id"] != selected_id]
                            df_eval = pd.concat([df_eval, pd.DataFrame([nueva_eval])], ignore_index=True)
                        else:
                            df_eval = pd.DataFrame([nueva_eval])
                        
                        df_eval.to_csv(ia_eval_path, index=False, encoding="utf-8")
                        
                        log_event("ia_chat.save", ref_id=selected_id, extra={
                            "mensajes": len(st.session_state.ia_chat_history),
                            "coherencia": coherencia,
                            "fidelidad": fidelidad,
                            "claridad": claridad
                        })
                        
                        st.success("✅ Assessment saved")
                        
                    except Exception as e:
                        st.error(f"❌ Error saving: {str(e)}")
            
            with col_btn3:
                if st.button("📥 Export Chat"):
                    try:
                        export_text = f"""# AI Assessment - {selected_id}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Topic: {row['tema']}
Concept: {row['concepto']}
Tool: {row.get('herramienta', 'N/A')}
Prompt: {row.get('prompt', 'N/A')}

## Conversation:
"""
                        for msg in st.session_state.ia_chat_history:
                            role = "🤖 IA" if msg["role"] == "assistant" else "👤 Usuario"
                            export_text += f"\n### {role}:\n{msg['content']}\n"
                        
                        export_path = DATA_DIR / f"ia_chat_{selected_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                        with open(export_path, "w", encoding="utf-8") as f:
                            f.write(export_text)
                        
                        st.success(f"✅ Chat exported to: {export_path.name}")
                        
                    except Exception as e:
                        st.error(f"❌ Error exporting: {str(e)}")

# -------------------------------------------------------
# ENHANCED Gallery with modal detail view
# Replace the section "elif seccion == 'Gallery':" in your app.py
# -------------------------------------------------------

elif seccion == "Gallery":
    # ========== CSS FOR ENHANCED GALLERY ==========
    st.markdown("""
    <style>
    /* ===== GALLERY GRID ===== */
    .gallery-container {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
        gap: 20px;
        padding: 10px 0;
    }
    
    /* ===== IMAGE CARD ===== */
    .image-card {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .image-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 60px rgba(59, 130, 246, 0.3);
        border-color: rgba(59, 130, 246, 0.5);
    }
                
    /* 🆕 ADD STYLES FOR THE GPT-IMAGE BADGE */
    .badge-gpt-image {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }
    
    .herramienta-highlight {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(5, 150, 105, 0.2) 100%);
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .image-card img {
        width: 100%;
        height: auto;
        min-height: 180px;
        max-height: 220px;
        object-fit: contain;
        background: #000;
        transition: transform 0.3s ease;
        display: block;
    }
    
    .image-card:hover img {
        transform: scale(1.05);
    }
    
    .card-content {
        padding: 16px;
    }
    
    .card-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    .card-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 12px;
    }
    
    .meta-tag {
        background: rgba(59, 130, 246, 0.2);
        color: #93c5fd;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
    }
    
    .meta-tag.herramienta {
        background: rgba(168, 85, 247, 0.2);
        color: #c4b5fd;
    }
    
    .meta-tag.version {
        background: rgba(34, 197, 94, 0.2);
        color: #86efac;
    }
    
    /* Image status */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .status-pendiente {
        background: rgba(251, 191, 36, 0.2);
        color: #fcd34d;
    }
    
    .status-aceptar {
        background: rgba(34, 197, 94, 0.2);
        color: #86efac;
    }
    
    .status-ajustar {
        background: rgba(59, 130, 246, 0.2);
        color: #93c5fd;
    }
    
    .status-descartar {
        background: rgba(239, 68, 68, 0.2);
        color: #fca5a5;
    }
    
    /* ===== VISTA DETALLE (MODAL) ===== */
    .detail-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border-radius: 24px;
        padding: 0;
        overflow: hidden;
        box-shadow: 0 25px 80px rgba(0,0,0,0.5);
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .detail-image-container {
        position: relative;
        background: #000;
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 400px;
        max-height: 500px;
        overflow: hidden;
    }
    
    .detail-image-container img {
        max-width: 100%;
        max-height: 500px;
        object-fit: contain;
    }
    
    .detail-content {
        padding: 32px;
    }
    
    .detail-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 24px;
        padding-bottom: 20px;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    
    .detail-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 8px 0;
        line-height: 1.2;
    }
    
    .detail-subtitle {
        color: #94a3b8;
        font-size: 1rem;
    }
    
    .detail-id {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #64748b;
        background: rgba(100,116,139,0.2);
        padding: 6px 12px;
        border-radius: 8px;
    }
    
    /* Info Grid */
    .info-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }
    
    .info-item {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 16px;
        border: 1px solid rgba(255,255,255,0.05);
    }
    
    .info-label {
        font-size: 0.75rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    
    .info-value {
        font-size: 1.1rem;
        color: #e2e8f0;
        font-weight: 500;
    }
    
    .info-value.highlight {
        color: #60a5fa;
    }
    
    /* Prompt Section */
    .prompt-section {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 24px;
        border: 1px solid rgba(59, 130, 246, 0.2);
    }
    
    .prompt-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    
    .prompt-icon {
        font-size: 1.5rem;
    }
    
    .prompt-title {
        font-size: 1rem;
        font-weight: 600;
        color: #93c5fd;
    }
    
    .prompt-text {
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.6;
        background: rgba(0,0,0,0.3);
        padding: 16px;
        border-radius: 10px;
        white-space: pre-wrap;
        word-break: break-word;
    }
    
    /* Metrics */
    .metrics-row {
        display: flex;
        gap: 16px;
        margin-bottom: 24px;
    }
    
    .metric-card {
        flex: 1;
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.05);
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #fbbf24;
    }
    
    .metric-label {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 4px;
    }
    
    /* Alt Text */
    .alt-text-box {
        background: rgba(34, 197, 94, 0.1);
        border-radius: 12px;
        padding: 16px;
        border-left: 4px solid #22c55e;
    }
    
    .alt-text-label {
        font-size: 0.8rem;
        color: #86efac;
        font-weight: 600;
        margin-bottom: 8px;
    }
    
    .alt-text-content {
        color: #d1fae5;
        font-style: italic;
        line-height: 1.5;
    }
    
    /* Back button */
    .back-btn {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(255,255,255,0.1);
        color: #f1f5f9;
        padding: 10px 20px;
        border-radius: 10px;
        text-decoration: none;
        font-weight: 500;
        transition: all 0.2s ease;
        border: 1px solid rgba(255,255,255,0.1);
        cursor: pointer;
    }
    
    .back-btn:hover {
        background: rgba(255,255,255,0.15);
        transform: translateX(-4px);
    }
    
    /* Animations */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .animate-in {
        animation: fadeInUp 0.5s ease-out forwards;
    }
    
    /* Improved pagination */
    .pagination-container {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 12px;
        margin: 20px 0;
        padding: 16px;
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
    }
    
    .page-info {
        color: #94a3b8;
        font-size: 0.9rem;
    }
    
    .page-info strong {
        color: #f1f5f9;
    }
    
    /* Filters */
    .filters-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.8) 100%);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 24px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .filter-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Empty state */
    .empty-gallery {
        text-align: center;
        padding: 80px 20px;
        color: #64748b;
    }
    
    .empty-icon {
        font-size: 4rem;
        margin-bottom: 16px;
        opacity: 0.5;
    }
    
    .empty-text {
        font-size: 1.1rem;
        color: #94a3b8;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.header("🖼️ Image Gallery")
    
    if df_meta.empty:
        st.markdown("""
        <div class="empty-gallery">
            <div class="empty-icon">🖼️</div>
            <div class="empty-text">There are no images in the catalog yet.<br>
            Generate some images to get started!</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ========== DETAIL VIEW STATE ==========
        if "gallery_view_image" not in st.session_state:
            st.session_state.gallery_view_image = None
        
        # ========== IMAGE DETAIL VIEW ==========
        if st.session_state.gallery_view_image is not None:
            img_id = st.session_state.gallery_view_image
            img_data = df_meta[df_meta["image_id"] == img_id]
            
            if img_data.empty:
                st.error("Image not found")
                st.session_state.gallery_view_image = None
                rerun()
            else:
                row = img_data.iloc[0]
                
                # Back button
                if st.button("← Back to Gallery", key="btn_back_gallery"):
                    st.session_state.gallery_view_image = None
                    rerun()
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Layout principal: Image + Info
                col_img, col_info = st.columns([1.2, 1])
                
                with col_img:
                    # Image container
                    ruta = _safe_path(row.get("ruta", ""))
                    if ruta and Path(ruta).exists():
                        st.image(ruta)
                    else:
                        st.error("❌ Image file not found")
                    
                    # 🆕 GPT-IMAGE BADGE below the image
                    herramienta = row.get('herramienta', '')
                    if 'gpt-image' in str(herramienta).lower():
                        st.markdown("""
                        <div style="text-align: center; margin-top: 12px;">
                            <span class="badge-gpt-image">
                                🟢 Generated with GPT-Image
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Metrics below the image
                    st.markdown("### 📊 Technical Metrics")
                    metric_cols = st.columns(3)
                    
                    with metric_cols[0]:
                        wcag = row.get('wcag_ratio', None)
                        # 🔒 Robust protection against NaN
                        if wcag is not None and not pd.isna(wcag):
                            try:
                                wcag_val = float(wcag)
                                color = "🟢" if wcag_val >= 4.5 else ("🟡" if wcag_val >= 3 else "🔴")
                                st.metric(f"{color} Contrast WCAG", f"{wcag_val:.2f}")
                            except (ValueError, TypeError):
                                st.metric("Contrast WCAG", "Not calculated")
                        else:
                            st.metric("Contrast WCAG", "Not calculated")
                    
                    with metric_cols[1]:
                        edge = row.get('edge_density', None)
                        # 🔒 Robust protection against NaN
                        if edge is not None and not pd.isna(edge):
                            try:
                                edge_val = float(edge)
                                st.metric("📐 Edge Density", f"{edge_val:.3f}")
                            except (ValueError, TypeError):
                                st.metric("Edge Density", "Not calculated")
                        else:
                            st.metric("Edge Density", "Not calculated")
                    
                    with metric_cols[2]:
                        estado = row.get('estado', 'pendiente')
                        if pd.isna(estado) or not isinstance(estado, str):
                            estado = "pendiente"
                        estado = estado.strip().lower()
                        
                        emoji_estado = {
                            'pendiente': '⏳',
                            'aceptar': '✅',
                            'ajustar': '🔧',
                            'descartar': '❌'
                        }.get(estado, '❓')
                        
                        status_display = {"pendiente": "Pending", "aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(estado, {"pendiente": "Pending", "aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(estado, estado.capitalize()))
                        st.metric(f"{emoji_estado} Status", status_display)
                
                with col_info:
                    # Header with ID and status
                    estado = row.get('estado', 'pendiente')
                    estado_colors = {
                        'pendiente': '#fbbf24',
                        'aceptar': '#22c55e',
                        'ajustar': '#3b82f6',
                        'descartar': '#ef4444'
                    }
                    
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); 
                                border-radius: 16px; padding: 24px; margin-bottom: 20px;
                                border: 1px solid rgba(255,255,255,0.1);">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                            <span style="font-family: monospace; font-size: 0.85rem; color: #64748b; 
                                        background: rgba(100,116,139,0.2); padding: 6px 12px; border-radius: 8px;">
                                {row.get('image_id', 'N/A')}
                            </span>
                            <span style="background: {estado_colors.get(estado, '#64748b')}22; 
                                        color: {estado_colors.get(estado, '#64748b')}; 
                                        padding: 6px 14px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
                                        text-transform: uppercase;">
                                {"pendiente": "Pending", "aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(estado, estado)
                            </span>
                        </div>
                        <h2 style="color: #f8fafc; margin: 0 0 8px 0; font-size: 1.6rem;">
                            {row.get('tema', 'No topic').capitalize()}
                        </h2>
                        <p style="color: #94a3b8; margin: 0; font-size: 1.1rem;">
                            📌 {row.get('concepto', 'No concept')}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # 🆕 Information grid WITH GPT-IMAGE HIGHLIGHTING
                    st.markdown("### 📋 Information")
                    
                    info_col1, info_col2 = st.columns(2)
                    
                    herramienta_val = row.get('herramienta', 'N/A')
                    is_gpt_image = 'gpt-image' in str(herramienta_val).lower()
                    herramienta_class = "herramienta-highlight" if is_gpt_image else ""
                    
                    with info_col1:
                        st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.03); border-radius: 12px; padding: 14px; margin-bottom: 12px;"
                             class="{herramienta_class}">
                            <div style="font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px;">🛠️ Tool</div>
                            <div style="font-size: 1rem; color: {'#10b981' if is_gpt_image else '#e2e8f0'}; font-weight: 500; margin-top: 4px;">
                                {herramienta_val}
                                {'<span style="margin-left: 6px;">🟢</span>' if is_gpt_image else ''}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.03); border-radius: 12px; padding: 14px; margin-bottom: 12px;">
                            <div style="font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px;">📅 Date</div>
                            <div style="font-size: 1rem; color: #e2e8f0; font-weight: 500; margin-top: 4px;">{row.get('fecha', 'N/A')}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with info_col2:
                        st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.03); border-radius: 12px; padding: 14px; margin-bottom: 12px;">
                            <div style="font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px;">🏷️ Version</div>
                            <div style="font-size: 1rem; color: #e2e8f0; font-weight: 500; margin-top: 4px;">{row.get('version', 'N/A')}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.03); border-radius: 12px; padding: 14px; margin-bottom: 12px;">
                            <div style="font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px;">👤 Author</div>
                            <div style="font-size: 1rem; color: #e2e8f0; font-weight: 500; margin-top: 4px;">{row.get('autor', 'N/A')}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Prompt
                    prompt = row.get('prompt', '')
                    if prompt and str(prompt).strip() and str(prompt).lower() != 'nan':
                        st.markdown("### 💬 Used Prompt")
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
                                    border-radius: 12px; padding: 16px; border: 1px solid rgba(59, 130, 246, 0.2);">
                            <div style="font-family: 'Fira Code', monospace; font-size: 0.85rem; color: #cbd5e1; 
                                        line-height: 1.6; white-space: pre-wrap; word-break: break-word;">
{prompt}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Texto alternativo
                    alt_text = row.get('alt_text', '')
                    if alt_text and str(alt_text).strip() and str(alt_text).lower() != 'nan':
                        st.markdown("### ♿ Alternative Text")
                        st.markdown(f"""
                        <div style="background: rgba(34, 197, 94, 0.1); border-radius: 12px; padding: 16px;
                                    border-left: 4px solid #22c55e;">
                            <div style="color: #d1fae5; font-style: italic; line-height: 1.5;">
                                "{alt_text}"
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                
                # ========== AI ASSESSMENT (existing code) ==========
                st.markdown("---")
                st.markdown("### 🤖 AI Assessment")
                
                ia_eval_path = Path("data/ia_evaluations/ia_eval.csv")
                
                if ia_eval_path.exists():
                    try:
                        df_ia_eval = pd.read_csv(ia_eval_path, encoding="utf-8")
                        eval_imagen = df_ia_eval[df_ia_eval["image_id"] == img_id]
                        
                        if not eval_imagen.empty:
                            eval_row = eval_imagen.iloc[-1]
                            
                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
                                        border-radius: 16px; padding: 20px; margin-bottom: 16px;
                                        border: 1px solid rgba(139, 92, 246, 0.2);">
                                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px;">
                                    <span style="font-size: 1.5rem;">✅</span>
                                    <span style="color: #a78bfa; font-weight: 600; font-size: 1.1rem;">Image Assessed by AI</span>
                                </div>
                                <div style="color: #64748b; font-size: 0.85rem;">
                                    📅 Assessed on: {eval_row.get('fecha', 'N/A')}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # AI scores
                            # --- AI SCORES ---
                            coherencia = eval_row.get('coherencia', 0)
                            fidelidad = eval_row.get('fidelidad', 0)
                            claridad = eval_row.get('claridad', 0)

                            # Display metrics in HTML (without nested columns)
                            st.markdown(f"""
                            <div style="display: flex; gap: 20px; margin: 16px 0;">
                                <div style="background: rgba(139, 92, 246, 0.1); border-radius: 12px; padding: 16px; flex: 1; text-align: center;">
                                    <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 4px;">Coherence</div>
                                    <div style="color: #a78bfa; font-size: 1.8rem; font-weight: bold;">{coherencia}/5</div>
                                </div>
                                <div style="background: rgba(139, 92, 246, 0.1); border-radius: 12px; padding: 16px; flex: 1; text-align: center;">
                                    <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 4px;">Fidelity</div>
                                    <div style="color: #a78bfa; font-size: 1.8rem; font-weight: bold;">{fidelidad}/5</div>
                                </div>
                                <div style="background: rgba(139, 92, 246, 0.1); border-radius: 12px; padding: 16px; flex: 1; text-align: center;">
                                    <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 4px;">Clarity</div>
                                    <div style="color: #a78bfa; font-size: 1.8rem; font-weight: bold;">{claridad}/5</div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Detected errors
                            errores = eval_row.get('errores', '')
                            if errores and str(errores).strip() and str(errores).lower() not in ['nan', 'view full conversation']:
                                with st.expander("⚠️ Detected Errors", expanded=False):
                                    st.markdown(f"""
                                    <div style="background: rgba(239, 68, 68, 0.1); border-radius: 10px; padding: 14px;
                                                border-left: 3px solid #ef4444;">
                                        <div style="color: #fca5a5; line-height: 1.6;">{errores}</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            # Recommendations
                            recomendaciones = eval_row.get('recomendaciones', '')
                            if recomendaciones and str(recomendaciones).strip() and str(recomendaciones).lower() != 'nan':
                                with st.expander("💡 View Full AI Conversation", expanded=False):
                                    st.markdown(f"""
                                    <div style="background: rgba(34, 197, 94, 0.1); border-radius: 10px; padding: 14px;
                                                border-left: 3px solid #22c55e; max-height: 300px; overflow-y: auto;">
                                        <div style="color: #86efac; line-height: 1.6; white-space: pre-wrap; font-size: 0.9rem;">{recomendaciones[:2000]}</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        else:
                            st.markdown("""
                            <div style="background: rgba(251, 191, 36, 0.1); border-radius: 12px; padding: 20px;
                                        border: 1px dashed rgba(251, 191, 36, 0.3); text-align: center;">
                                <div style="font-size: 2rem; margin-bottom: 10px;">🔍</div>
                                <div style="color: #fcd34d; font-weight: 500;">No AI assessment</div>
                                <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 6px;">
                                    Go to "AI Assessment" to analyze this image
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.error(f"Error loading assessments: {e}")
                
                else:
                    st.markdown("""
                    <div style="background: rgba(100, 116, 139, 0.1); border-radius: 12px; padding: 20px;
                                border: 1px dashed rgba(100, 116, 139, 0.3); text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 10px;">📋</div>
                        <div style="color: #94a3b8; font-weight: 500;">There are no assessments recorded</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Actions (instructors only) - ORIGINAL CODE
                if is_docente:
                    st.markdown("---")
                    st.markdown("### ⚙️ Actions")
                    
                    action_cols = st.columns([1, 1, 1, 2])
                    
                    with action_cols[0]:
                        if st.button("✅ Approve", key="detail_aceptar"):
                            df_meta.loc[df_meta["image_id"] == img_id, "estado"] = "aceptar"
                            save_csv(df_meta, META_PATH)
                            st.success("Status updated to 'Approved'")
                            log_event("catalog.update_state", ref_id=img_id, extra={"estado": "aceptar"})
                            rerun()
                    
                    with action_cols[1]:
                        if st.button("🔧 Request Changes", key="detail_ajustar"):
                            df_meta.loc[df_meta["image_id"] == img_id, "estado"] = "ajustar"
                            save_csv(df_meta, META_PATH)
                            st.success("Status updated to 'Needs Revision'")
                            log_event("catalog.update_state", ref_id=img_id, extra={"estado": "ajustar"})
                            rerun()
                    
                    with action_cols[2]:
                        if st.button("❌ Reject", key="detail_descartar"):
                            df_meta.loc[df_meta["image_id"] == img_id, "estado"] = "descartar"
                            save_csv(df_meta, META_PATH)
                            st.warning("Status updated to 'Rejected'")
                            log_event("catalog.update_state", ref_id=img_id, extra={"estado": "descartar"})
                            rerun()
                    
                    with action_cols[3]:
                        if st.button("🗑️ Delete Permanently", key="detail_eliminar", type="secondary"):
                            st.session_state.confirm_delete_image = img_id
                    
                    # Deletion confirmation
                    if st.session_state.get("confirm_delete_image") == img_id:
                        st.warning("⚠️ Are you sure you want to permanently delete this image?")
                        del_cols = st.columns([1, 1, 3])
                        with del_cols[0]:
                            if st.button("Yes, delete", key="confirm_del_yes", type="primary"):
                                try:
                                    p = Path(row.get("ruta"))
                                    if p and p.exists():
                                        p.unlink()
                                    df_meta = df_meta[df_meta["image_id"] != img_id].reset_index(drop=True)
                                    save_csv(df_meta, META_PATH)
                                    log_event("catalog.delete", ref_id=img_id)
                                    st.success("Image deleted")
                                    st.session_state.gallery_view_image = None
                                    st.session_state.confirm_delete_image = None
                                    rerun()
                                except Exception as e:
                                    st.error(f"Error: {e}")
                        with del_cols[1]:
                            if st.button("Cancel", key="confirm_del_no"):
                                st.session_state.confirm_delete_image = None
                                rerun()
        
        # ========== GALLERY VIEW (GRID) - ORIGINAL CODE ==========
        else:
            # Filters
            st.markdown("""
            <div style="background: linear-gradient(135deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.6) 100%);
                        border-radius: 16px; padding: 20px; margin-bottom: 24px;
                        border: 1px solid rgba(255,255,255,0.08);">
                <h4 style="color: #94a3b8; margin: 0 0 16px 0; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px;">
                    🔍 Filtros
                </h4>
            </div>
            """, unsafe_allow_html=True)
            
            filter_cols = st.columns([1, 1, 1, 2])
            
            with filter_cols[0]:
                f_tema = st.selectbox(
                    "🏷️ Topic",
                    ["(all)"] + sorted(df_meta["tema"].dropna().astype(str).unique().tolist()),
                    format_func=lambda value: "(all)" if value == "(all)" else value,
                    key="gal_f_tema"
                )
            
            with filter_cols[1]:
                f_herr = st.selectbox(
                    "🛠️ Tool",
                    ["(all)"] + sorted(df_meta["herramienta"].dropna().astype(str).unique().tolist()),
                    format_func=lambda value: "(all)" if value == "(all)" else value,
                    key="gal_f_herr"
                )
            
            with filter_cols[2]:
                f_estado = st.selectbox(
                    "📊 Status",
                    ["(all)", "pendiente", "aceptar", "ajustar", "descartar"],
                    format_func=lambda value: {"(all)": "(all)", "pendiente": "Pending", "aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(value, value),
                    key="gal_f_estado"
                )
            
            with filter_cols[3]:
                search_text = st.text_input(
                    "🔎 Search by topic or concept",
                    placeholder="Type to search...",
                    key="gal_search"
                )
            
            # Apply filters
            view = df_meta.copy()
            
            if f_tema != "(all)":
                view = view[view["tema"] == f_tema]
            if f_herr != "(all)":
                view = view[view["herramienta"] == f_herr]
            if f_estado != "(all)":
                view = view[view["estado"] == f_estado]
            if search_text.strip():
                mask = (
                    view["tema"].fillna("").astype(str).str.contains(search_text, case=False, na=False) |
                    view["concepto"].fillna("").astype(str).str.contains(search_text, case=False, na=False)
                )
                view = view[mask]
            
            if view.empty:
                st.markdown("""
                <div class="empty-gallery">
                    <div class="empty-icon">🔍</div>
                    <div class="empty-text">No images match the selected filters.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Sort and reset the index
                view = view.sort_values(["fecha", "tema", "concepto"], ascending=[False, True, True])
                view = view.reset_index(drop=True)
                
                # Pagination
                PAGE_SIZE = 9
                total_items = len(view)
                total_pages = max(1, math.ceil(total_items / PAGE_SIZE))
                
                if "gal_page" not in st.session_state:
                    st.session_state.gal_page = 1
                
                page = max(1, min(st.session_state.gal_page, total_pages))
                st.session_state.gal_page = page
                
                start = (page - 1) * PAGE_SIZE
                end = start + PAGE_SIZE
                page_df = view.iloc[start:end]
                
                # Info de resultados
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
                    <span style="color: #64748b; font-size: 0.9rem;">
                        Showing <strong style="color: #f1f5f9;">{start+1}-{min(end, total_items)}</strong> of 
                        <strong style="color: #f1f5f9;">{total_items}</strong> images
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
                # Image grid (3 columns)
                cols_per_row = 3
                rows = [page_df.iloc[i:i + cols_per_row] for i in range(0, len(page_df), cols_per_row)]
                
                for row_df in rows:
                    cols = st.columns(cols_per_row)
                    for col, (_, row) in zip(cols, row_df.iterrows()):
                        with col:
                            # 🆕 Detect whether it is GPT-Image for special styling
                            herramienta = row.get('herramienta', '')
                            is_gpt_image = 'gpt-image' in str(herramienta).lower()
                            
                            ruta = _safe_path(row.get("ruta", ""))
                            estado = row.get('estado', 'pendiente')
                            
                            estado_emoji = {
                                'pendiente': '⏳',
                                'aceptar': '✅',
                                'ajustar': '🔧',
                                'descartar': '❌'
                            }.get(estado, '❓')
                            
                            # Display image
                            if ruta and Path(ruta).exists():
                                st.image(ruta)
                            else:
                                st.markdown("""
                                <div style="height: 200px; background: #1e293b; border-radius: 8px;
                                           display: flex; align-items: center; justify-content: center; color: #64748b;">
                                    ❌ Image not found
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Information below the image
                            st.markdown(f"""
                            <div style="padding: 12px 0;">
                                <div style="font-weight: 600; color: #f1f5f9; font-size: 1rem; margin-bottom: 4px;">
                                    {row.get('tema', 'No topic').capitalize()}
                                </div>
                                <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 8px;">
                                    📌 {row.get('concepto', 'No concept')}
                                </div>
                                <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                                    <span style="background: {'rgba(16, 185, 129, 0.2)' if is_gpt_image else 'rgba(168, 85, 247, 0.2)'}; 
                                                color: {'#6ee7b7' if is_gpt_image else '#c4b5fd'}; 
                                                padding: 3px 8px; border-radius: 12px; font-size: 0.7rem; font-weight: 600;">
                                        {row.get('herramienta', 'N/A')}
                                        {'🟢' if is_gpt_image else ''}
                                    </span>
                                    <span style="background: rgba(34, 197, 94, 0.2); color: #86efac; 
                                                padding: 3px 8px; border-radius: 12px; font-size: 0.7rem;">
                                        {row.get('version', 'v1')}
                                    </span>
                                    <span style="background: rgba(251, 191, 36, 0.2); color: #fcd34d; 
                                                padding: 3px 8px; border-radius: 12px; font-size: 0.7rem;">
                                        {estado_emoji} {estado}
                                    </span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Button to view details
                            if st.button(f"👁️ View Details", key=f"view_{row.get('image_id')}", use_container_width=True):
                                st.session_state.gallery_view_image = row.get('image_id')
                                rerun()
                
                # Pagination
                st.markdown("<br>", unsafe_allow_html=True)
                
                pag_cols = st.columns([1, 2, 1])
                
                with pag_cols[0]:
                    if st.button("◀ Previous", disabled=(page <= 1), key="gal_prev"):
                        st.session_state.gal_page = page - 1
                        rerun()
                
                with pag_cols[1]:
                    st.markdown(f"""
                    <div style="text-align: center; padding: 10px; color: #94a3b8;">
                        Page <strong style="color: #f1f5f9;">{page}</strong> of <strong style="color: #f1f5f9;">{total_pages}</strong>
                    </div>
                    """, unsafe_allow_html=True)
                
                with pag_cols[2]:
                    if st.button("Next ▶", disabled=(page >= total_pages), key="gal_next"):
                        st.session_state.gal_page = page + 1
                        rerun()

# -------------------------------------------------------
# Assessment (4×4 rubric) - UPDATED
# -------------------------------------------------------
elif seccion == "Assess (4×4 Rubric)":
    st.header("📊 4×4 Rubric Assessment")
    
    if df_meta.empty:
        st.info("There are no images in the catalog.")
    else:
        # ====== TOPIC LIST WITHOUT DUPLICATES ======
        temas_unicos = sorted(
            df_meta["tema"].dropna().astype(str).unique().tolist()
        )
        if not temas_unicos:
            st.info("There are no topics registered in the catalog.")
            st.stop()

        col1, col2 = st.columns([2, 1])

        # ---------------- LEFT COLUMN: Selection and navigation ----------------
        with col1:
            # Select from unique topics only
            tema_sel = st.selectbox(
                "Select an image by topic",
                temas_unicos,
                key="eval_tema_sel"
            )

            # --- Topic navigation status ---
            if "eval_tema_prev" not in st.session_state:
                st.session_state.eval_tema_prev = tema_sel
            if "eval_img_idx" not in st.session_state:
                st.session_state.eval_img_idx = 0

            # If the user changes the topic, reset the index
            if tema_sel != st.session_state.eval_tema_prev:
                st.session_state.eval_tema_prev = tema_sel
                st.session_state.eval_img_idx = 0

            # Subset of images for the selected topic
            subset = df_meta[df_meta["tema"] == tema_sel].reset_index(drop=True)
            if subset.empty:
                st.warning("There are no images for this topic.")
                st.stop()

            n_imgs = len(subset)

            # Current index within the topic
            idx = st.session_state.eval_img_idx
            if idx < 0:
                idx = 0
            if idx > n_imgs - 1:
                idx = n_imgs - 1
            st.session_state.eval_img_idx = idx

            # Current row (selected image)
            meta = subset.iloc[idx]

            # --- Layout: left arrow · image · right arrow ---
            c_left, c_center, c_right = st.columns([1, 4, 1])

            with c_left:
                prev_btn = st.button(
                    "◀",
                    key="eval_prev_img",
                    disabled=(idx == 0)
                )

            with c_center:
                st.image(
                    meta["ruta"],
                    caption=f"{meta['tema']} / {meta['concepto']} "
                            f"[{meta['herramienta']}] (v={meta['version']})"
                )

                st.caption(f"Image {idx+1} of {n_imgs} for topic “{tema_sel}”")
                
                # 🆕 DISPLAY BADGE IF IT IS GPT-IMAGE
                herramienta = meta.get('herramienta', '')
                if 'gpt-image' in str(herramienta).lower():
                    st.markdown("""
                    <div style="
                        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                        color: white;
                        padding: 6px 14px;
                        border-radius: 10px;
                        display: inline-block;
                        font-size: 0.85rem;
                        font-weight: bold;
                        margin-top: 8px;
                    ">
                        🟢 Generated with GPT-Image
                    </div>
                    """, unsafe_allow_html=True)

                # =====================================================
                # 🤖 AI ASSESSMENT (ALSO DISPLAY IN THE 4×4 RUBRIC)
                # =====================================================
                st.markdown("---")
                st.markdown("### 🤖 AI Assessment")

                ia_eval_path = Path("data/ia_evaluations/ia_eval.csv")

                if ia_eval_path.exists():
                    try:
                        df_ia_eval = pd.read_csv(ia_eval_path, encoding="utf-8")
                        eval_imagen = df_ia_eval[df_ia_eval["image_id"] == meta["image_id"]]

                        if not eval_imagen.empty:
                            eval_row = eval_imagen.iloc[-1]

                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
                                        border-radius: 16px; padding: 20px; margin-bottom: 16px;
                                        border: 1px solid rgba(139, 92, 246, 0.2);">
                                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px;">
                                    <span style="font-size: 1.5rem;">✅</span>
                                    <span style="color: #a78bfa; font-weight: 600; font-size: 1.1rem;">Image Assessed by AI</span>
                                </div>
                                <div style="color: #64748b; font-size: 0.85rem;">
                                    📅 Assessed on: {eval_row.get('fecha', 'N/A')}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            # --- AI SCORES ---
                            coherencia = eval_row.get('coherencia', 0)
                            fidelidad = eval_row.get('fidelidad', 0)
                            claridad = eval_row.get('claridad', 0)

                            # Display metrics with HTML (avoids nested columns)
                            if coherencia > 0 or fidelidad > 0 or claridad > 0:
                                st.markdown(f"""
                                <div style="display: flex; gap: 16px; margin: 20px 0;">
                                    <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(124, 58, 237, 0.1) 100%);
                                                border-radius: 12px; padding: 20px; flex: 1; text-align: center;
                                                border: 1px solid rgba(139, 92, 246, 0.3);">
                                        <div style="color: #94a3b8; font-size: 0.85rem; font-weight: 500; margin-bottom: 8px;">
                                            📊 Coherence
                                        </div>
                                        <div style="color: #a78bfa; font-size: 2rem; font-weight: bold;">
                                            {coherencia}/5
                                        </div>
                                    </div>
                                    <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(124, 58, 237, 0.1) 100%);
                                                border-radius: 12px; padding: 20px; flex: 1; text-align: center;
                                                border: 1px solid rgba(139, 92, 246, 0.3);">
                                        <div style="color: #94a3b8; font-size: 0.85rem; font-weight: 500; margin-bottom: 8px;">
                                            🎯 Fidelity
                                        </div>
                                        <div style="color: #a78bfa; font-size: 2rem; font-weight: bold;">
                                            {fidelidad}/5
                                        </div>
                                    </div>
                                    <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(124, 58, 237, 0.1) 100%);
                                                border-radius: 12px; padding: 20px; flex: 1; text-align: center;
                                                border: 1px solid rgba(139, 92, 246, 0.3);">
                                        <div style="color: #94a3b8; font-size: 0.85rem; font-weight: 500; margin-bottom: 8px;">
                                            ✨ Clarity
                                        </div>
                                        <div style="color: #a78bfa; font-size: 2rem; font-weight: bold;">
                                            {claridad}/5
                                        </div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                            # --- RECOMENDACIONES ---
                            recomendaciones = eval_row.get('recomendaciones', '')
                            if recomendaciones and str(recomendaciones).strip().lower() not in ['nan', '']:
                                with st.expander("💡 View Full AI Conversation"):
                                    st.markdown(f"""
                                    <div style="background: rgba(34, 197, 94, 0.1); border-radius: 10px; padding: 14px;
                                                border-left: 3px solid #22c55e;">
                                        <div style="color: #86efac; line-height: 1.6; white-space: pre-wrap;">
                                            {recomendaciones[:2000]}
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)

                        else:
                            st.info("This image has not been assessed by AI yet. Go to 'AI Image Assessment (Image + Prompt)' to assess it.")

                    except Exception as e:
                        st.error(f"Error loading AI assessment: {e}")

                else:
                    st.info("The AI assessment file does not exist.")

            with c_right:
                next_btn = st.button(
                    "▶",
                    key="eval_next_img",
                    disabled=(idx >= n_imgs - 1)
                )

            # Update the index when an arrow is clicked
            if prev_btn:
                st.session_state.eval_img_idx = idx - 1
                rerun()
            if next_btn:
                st.session_state.eval_img_idx = idx + 1
                rerun()

            # Additional information below the image
            st.caption(
                f"Contrast ≈{meta['wcag_ratio']} | Edge density={meta['edge_density']} | "
                f"Alt: {str(meta['alt_text'])[:100]}..."
            )

        # ---------------- RIGHT COLUMN: Rubric form ----------------
        with col2:
            # Evaluator name
            rater = st.text_input(
                "Evaluator name (instructor/student)",
                value=user_name or "",
                key="eval_rater"
            )

            comentarios = {}
            puntajes = {}

            st.markdown("### 4×4 Rubric")

            with st.form("form_rubrica"):
                # ---------- CRITERIA ONE BY ONE ----------
                for key, q in CRITERIA:
                    label = {"fidelidad": "Fidelity", "claridad": "Clarity", "pertinencia": "Relevance", "equidad": "Equity"}.get(key, key.capitalize())
                    st.markdown(f"**{label}** — {q}")

                    # Level 1–4 descriptors
                    descs = LEVEL_DESC.get(key, {})
                    with st.expander("View Levels (1–4)", expanded=False):
                        for nivel in range(1, 5):
                            txt = descs.get(nivel, "")
                            if txt:
                                st.markdown(f"- **{nivel}**: {txt}")

                    # Slider 1–4
                    puntajes[key] = st.slider(
                        f"Score for {label}",
                        min_value=1,
                        max_value=4,
                        value=3,
                        step=1,
                        key=f"sl_{key}"
                    )

                    # Short description of the selected level
                    if descs.get(puntajes[key]):
                        st.caption(
                            f"Selected level ({puntajes[key]}): "
                            f"{descs[puntajes[key]]}"
                        )

                    comentarios[key] = st.text_area(
                        f"Specific comment about {label}",
                        height=60,
                        key=f"tx_{key}"
                    )

                    st.markdown("---")

                # ---------- OVERALL SUMMARY ----------
                st.markdown("### Overall Image Summary")

                decision_uso_key = st.radio(
                    "Would you use this image in class?",
                    options=list(DECISION_USO.keys()),
                    format_func=lambda k: DECISION_USO[k],
                    index=1,  # default: "usar_con_ajustes"
                    key="eval_decision_uso"
                )

                severidad_key = st.radio(
                    "Overall severity of detected issues",
                    options=list(SEVERIDAD_GLOBAL.keys()),
                    format_func=lambda k: SEVERIDAD_GLOBAL[k],
                    index=2,  # default: "moderados"
                    key="eval_severidad"
                )

                comentario_global = st.text_area(
                    "Overall Comment (Summary and Recommended Changes)",
                    height=80,
                    key="eval_comentario_global"
                )

                enviado = st.form_submit_button(
                    "Submit Assessment",
                    disabled=(rater.strip() == "")
                )

            # ---------- SAVE TO CSV ----------
            if enviado:
                now = datetime.now().isoformat(timespec="seconds")
                new_rows = []

                for key, _ in CRITERIA:
                    new_rows.append({
                        "image_id": meta["image_id"],
                        "tema": meta["tema"],
                        "concepto": meta["concepto"],
                        "herramienta": meta.get("herramienta", "N/A"),  # 🆕 Include the tool
                        "rater": rater.strip() or user_name,
                        "criterio": key,
                        "puntaje": puntajes[key],
                        "comentario": comentarios[key],
                        "decision_uso": decision_uso_key,
                        "severidad": severidad_key,
                        "comentario_global": comentario_global,
                        "timestamp": now
                    })

                df_eval = pd.concat(
                    [df_eval, pd.DataFrame(new_rows)],
                    ignore_index=True
                )
                save_csv(df_eval, CSV_PATH)

                log_event(
                    "rubric.submit",
                    ref_id=meta["image_id"],
                    extra={
                        "scores": puntajes,
                        "tema": meta["tema"],
                        "herramienta": meta.get("herramienta", "N/A"),  # 🆕 Log the tool
                        "decision_uso": decision_uso_key,
                        "severidad": severidad_key
                    }
                )

                st.success("✅ Assessment successfully recorded.")

        # ------- Assessment summary for THIS image -------
        df_img = df_eval[df_eval["image_id"] == meta["image_id"]]
        if df_img.empty:
            st.info("There are no assessments for this image yet.")
        else:
            st.markdown("---")
            st.subheader("📊 Assessment Summary")
            
            # Average by criterion
            piv = df_img.pivot_table(index="criterio", values="puntaje", aggfunc="mean")
            piv_display = piv.rename(index={"fidelidad": "Fidelity", "claridad": "Clarity", "pertinencia": "Relevance", "equidad": "Equity"}, columns={"puntaje": "Score"})
            st.write(piv_display)
            
            min_crit = piv["puntaje"].min()
            avg_all = piv["puntaje"].mean()
            
            sugerencia = "aceptar"
            if min_crit < 2:
                sugerencia = "descartar"
            elif min_crit < 3:
                sugerencia = "ajustar"
            
            sugerencia_display = {"aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(sugerencia, sugerencia)
            st.success(
                f"Recommendation: **{sugerencia_display}** (minimum criterion={min_crit:.2f}, "
                f"average={avg_all:.2f})"
            )

            # Kappa scores
            kappas = {}
            for key, _ in CRITERIA:
                sub = df_img[df_img["criterio"] == key]
                wide = sub.pivot_table(index="rater", columns="timestamp",
                                       values="puntaje").T
                k_pair = avg_cohen_kappa_pairwise(wide) if wide.shape[1] >= 2 else np.nan
                kappas[key] = k_pair

            fk = fleiss_kappa_from_long(
                df_img, "rater", "timestamp", "puntaje"
            )

            c1, c2 = st.columns(2)
            with c1:
                st.write(
                    "Average Cohen κ by criterion:",
                    pd.DataFrame(
                        {
                            "Criterion": [{"fidelidad": "Fidelity", "claridad": "Clarity", "pertinencia": "Relevance", "equidad": "Equity"}.get(k, k) for k, _ in CRITERIA],
                            "Kappa": [kappas[k] for k, _ in CRITERIA],
                        }
                    ),
                )
            with c2:
                st.write(
                    f"Overall Fleiss κ (all ratings): {fk:.3f}"
                    if not pd.isna(fk)
                    else "Fleiss κ: insufficient data to calculate"
                )

            # Overall decisions
            if {"decision_uso","severidad","comentario_global"}.issubset(df_img.columns):
                st.subheader("Recorded Overall Decisions")
                resumen_global = (
                    df_img[["rater","decision_uso","severidad","comentario_global"]]
                    .drop_duplicates()
                    .rename(columns={"rater": "Evaluator", "decision_uso": "Usage Decision", "severidad": "Severity", "comentario_global": "Overall Comment"})
                )
                st.dataframe(resumen_global)

            # Update status (instructors only)
            if is_docente:
                nuevo_estado = st.selectbox(
                    "Update Catalog Status",
                    ["pendiente","aceptar","ajustar","descartar"],
                    format_func=lambda value: {"pendiente": "Pending", "aceptar": "Approved", "ajustar": "Needs Revision", "descartar": "Rejected"}.get(value, value),
                    index=["pendiente","aceptar","ajustar","descartar"].index(
                        meta["estado"]
                    )
                    if meta["estado"] in ["pendiente","aceptar","ajustar","descartar"]
                    else 0
                )
                if st.button("Save Status"):
                    df_meta.loc[
                        df_meta["image_id"] == meta["image_id"], "estado"
                    ] = nuevo_estado
                    save_csv(df_meta, META_PATH)
                    st.success("✅ Catalog status updated.")
                    log_event(
                        "catalog.update_state",
                        ref_id=meta["image_id"],
                        extra={"estado": nuevo_estado},
                    )
            else:
                st.info("Only instructors can change the catalog status.")


# -------------------------------------------------------
# 📊 SUMMARY AND REPORTS - ENHANCED DASHBOARD
# -------------------------------------------------------
elif seccion == "Summary and Reports":
    # ========== CSS PERSONALIZADO ==========
    st.markdown("""
    <style>
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255,255,255,0.1);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(59, 130, 246, 0.2);
        border-color: rgba(59, 130, 246, 0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Statistics section */
    .stats-section {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.6) 100%);
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        border: 1px solid rgba(255,255,255,0.08);
    }
    
    .section-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    /* Progreso bar */
    .progress-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        height: 12px;
        overflow: hidden;
        margin: 8px 0;
    }
    
    .progress-bar {
        height: 100%;
        border-radius: 12px;
        transition: width 0.5s ease;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.header("📊 Summary and Reports Dashboard")
    
    if df_meta.empty:
        st.markdown("""
        <div style="text-align: center; padding: 80px 20px; color: #64748b;">
            <div style="font-size: 4rem; margin-bottom: 20px;">📊</div>
            <h3 style="color: #94a3b8;">No data available yet</h3>
            <p>Generate some images to view statistics</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ========== KEY METRICS ==========
        st.markdown("### 📈 General Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        # Total images
        total_imagenes = len(df_meta)
        
        # Counts by status
        pendientes = int((df_meta["estado"] == "pendiente").sum())
        aceptadas = int((df_meta["estado"] == "aceptar").sum())
        ajustar = int((df_meta["estado"] == "ajustar").sum())
        descartadas = int((df_meta["estado"] == "descartar").sum())
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 8px;">🖼️</div>
                <div class="metric-value">{total_imagenes}</div>
                <div class="metric-label">Total Images</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 8px;">⏳</div>
                <div class="metric-value">{pendientes}</div>
                <div class="metric-label">Pending</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 8px;">✅</div>
                <div class="metric-value">{aceptadas}</div>
                <div class="metric-label">Approved</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            tasa_aprobacion = (aceptadas / total_imagenes * 100) if total_imagenes > 0 else 0
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2rem; margin-bottom: 8px;">📊</div>
                <div class="metric-value">{tasa_aprobacion:.1f}%</div>
                <div class="metric-label">Approval Rate</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # ========== CHARTS AND STATISTICS ==========
        col_left, col_right = st.columns([1, 1])
        
        with col_left:
            st.markdown('<div class="stats-section">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📋 Distribution by Status</div>', unsafe_allow_html=True)
            
            # Create a bar chart with percentages
            estados_data = pd.DataFrame({
                'Status': ['Pending', 'Approved', 'Needs Revision', 'Rejected'],
                'Count': [pendientes, aceptadas, ajustar, descartadas],
                'Color': ['#fbbf24', '#22c55e', '#3b82f6', '#ef4444']
            })
            
            for _, row in estados_data.iterrows():
                porcentaje = (row['Count'] / total_imagenes * 100) if total_imagenes > 0 else 0
                
                st.markdown(f"""
                <div style="margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                        <span style="color: #e2e8f0; font-weight: 500;">{row['Status']}</span>
                        <span style="color: #94a3b8;">{row['Count']} ({porcentaje:.1f}%)</span>
                    </div>
                    <div class="progress-container">
                        <div class="progress-bar" style="width: {porcentaje}%; background: {row['Color']};"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_right:
            st.markdown('<div class="stats-section">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🛠️ Distribution by Tool</div>', unsafe_allow_html=True)
            
            # Count by tool
            herramientas = df_meta['herramienta'].value_counts()
            
            for herramienta, cantidad in herramientas.items():
                porcentaje = (cantidad / total_imagenes * 100)
                color = '#10b981' if 'gpt-image' in str(herramienta).lower() else '#8b5cf6'
                
                st.markdown(f"""
                <div style="margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                        <span style="color: #e2e8f0; font-weight: 500;">{herramienta}</span>
                        <span style="color: #94a3b8;">{cantidad} ({porcentaje:.1f}%)</span>
                    </div>
                    <div class="progress-container">
                        <div class="progress-bar" style="width: {porcentaje}%; background: {color};"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # ========== DISTRIBUTION BY TOPIC ==========
        st.markdown('<div class="stats-section">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🏷️ Distribution by Topic</div>', unsafe_allow_html=True)
        
        temas = df_meta['tema'].value_counts()
        
        # Display in a 3-column grid
        tema_cols = st.columns(min(3, len(temas)))
        
        for idx, (tema, cantidad) in enumerate(temas.items()):
            with tema_cols[idx % 3]:
                porcentaje = (cantidad / total_imagenes * 100)
                st.markdown(f"""
                <div style="background: rgba(255,255,255,0.03); border-radius: 12px; padding: 16px; margin-bottom: 12px;">
                    <div style="font-size: 1.5rem; font-weight: 700; color: #3b82f6; margin-bottom: 4px;">
                        {cantidad}
                    </div>
                    <div style="color: #e2e8f0; font-size: 0.9rem; margin-bottom: 4px;">
                        {tema.capitalize()}
                    </div>
                    <div style="color: #64748b; font-size: 0.8rem;">
                        {porcentaje:.1f}% of total
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # ========== AVERAGE TECHNICAL METRICS ==========
        st.markdown('<div class="stats-section">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📊 Average Technical Metrics</div>', unsafe_allow_html=True)
        
        # Filter valid values
        wcag_values = df_meta['wcag_ratio'].dropna()
        wcag_values = wcag_values[wcag_values > 0]
        
        edge_values = df_meta['edge_density'].dropna()
        edge_values = edge_values[edge_values > 0]
        
        col_m1, col_m2, col_m3 = st.columns(3)
        
        with col_m1:
            if len(wcag_values) > 0:
                wcag_avg = wcag_values.mean()
                wcag_color = "🟢" if wcag_avg >= 4.5 else ("🟡" if wcag_avg >= 3 else "🔴")
                
                st.markdown(f"""
                <div style="text-align: center; padding: 20px;">
                    <div style="font-size: 3rem;">{wcag_color}</div>
                    <div style="font-size: 2rem; font-weight: 700; color: #3b82f6; margin: 8px 0;">
                        {wcag_avg:.2f}
                    </div>
                    <div style="color: #94a3b8; font-size: 0.9rem;">
                        Average WCAG Contrast
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No WCAG data")
        
        with col_m2:
            if len(edge_values) > 0:
                edge_avg = edge_values.mean()
                
                st.markdown(f"""
                <div style="text-align: center; padding: 20px;">
                    <div style="font-size: 3rem;">📐</div>
                    <div style="font-size: 2rem; font-weight: 700; color: #8b5cf6; margin: 8px 0;">
                        {edge_avg:.3f}
                    </div>
                    <div style="color: #94a3b8; font-size: 0.9rem;">
                        Average Edge Density
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No Edge Density data")
        
        with col_m3:
            # Count of images with AI assessment
            ia_eval_path = Path("data/ia_evaluations/ia_eval.csv")
            
            if ia_eval_path.exists():
                df_ia_eval = pd.read_csv(ia_eval_path, encoding="utf-8")
                evaluadas_ia = len(df_ia_eval['image_id'].unique())
                porcentaje_ia = (evaluadas_ia / total_imagenes * 100) if total_imagenes > 0 else 0
            else:
                evaluadas_ia = 0
                porcentaje_ia = 0
            
            st.markdown(f"""
            <div style="text-align: center; padding: 20px;">
                <div style="font-size: 3rem;">🤖</div>
                <div style="font-size: 2rem; font-weight: 700; color: #10b981; margin: 8px 0;">
                    {evaluadas_ia}
                </div>
                <div style="color: #94a3b8; font-size: 0.9rem;">
                    AI-assessed images ({porcentaje_ia:.1f}%)
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

        st.title("📊 Image Generation Statistics")

        # 👇 YOUR CODE GOES HERE
        stats = obtener_estadisticas()

        st.write("### 🔢 Total Images")
        st.write(stats["total_imagenes"])

        st.write("### 💰 Recorded Historical Costs (Estimate)")
        st.write(f"${stats['total_costo']} USD")
        st.caption("New GPT-Image generations are billed based on token usage. This total only adds numeric amounts stored in previous records; it does not represent current OpenAI charges.")

        st.write("### 🤖 By Model")
        st.write(stats["por_modelo"])

        st.write("### 📐 By Size")
        st.write(stats["por_size"])
        
        # ========== ASSESSMENT TABLE ==========
        st.markdown("---")
        st.markdown("### 📋 Average Rubric Scores per Image")
        
        if df_eval.empty:
            st.info("There are no 4×4 rubric assessments yet.")
        else:
            piv = df_eval.pivot_table(
                index="image_id", 
                columns="criterio", 
                values="puntaje", 
                aggfunc="mean"
            ).reset_index()
            
            merged = df_meta.merge(piv, on="image_id", how="left")
            
            # Select relevant columns
            cols_mostrar = ['image_id', 'tema', 'concepto', 'herramienta', 'estado']
            
            # Add criteria if available
            for criterio in ['fidelidad', 'claridad', 'pertinencia', 'equidad']:
                if criterio in merged.columns:
                    cols_mostrar.append(criterio)
            
            merged_display = merged[cols_mostrar].rename(columns={
                "image_id": "Image ID", "tema": "Topic", "concepto": "Concept",
                "herramienta": "Tool", "estado": "Status", "fidelidad": "Fidelity",
                "claridad": "Clarity", "pertinencia": "Relevance", "equidad": "Equity"
            })
            
            st.dataframe(
            merged_display,
            use_container_width=True,  # ✅ THIS ONE EXISTS
            hide_index=True
            )
        
        # ========== EXPORTS (INSTRUCTORS ONLY) ==========
        if is_docente:
            st.markdown("---")
            st.markdown("### 📥 Exports")
            
            export_col1, export_col2 = st.columns(2)
            
            with export_col1:
                st.markdown("""
                <div class="stats-section">
                    <div class="section-title">📥 Export Data</div>
                    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px;">
                        Download the data in your preferred format
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Prepare data
                merged = df_eval.merge(
                    df_meta, 
                    on=["image_id", "tema", "concepto"], 
                    how="right"
                )
                
                # Clean data
                df_limpio = merged.copy()
                
                # Clean line breaks and text
                for col in df_limpio.select_dtypes(include=['object']).columns:
                    df_limpio[col] = df_limpio[col].fillna('').apply(
                        lambda x: ' '.join(str(x).replace('\n', ' ').replace('\r', ' ').split())
                    )
                
                # Truncate very long prompts
                if 'prompt' in df_limpio.columns:
                    df_limpio['prompt'] = df_limpio['prompt'].apply(
                        lambda x: x[:150] + '...' if len(x) > 150 else x
                    )

                df_limpio = df_limpio.rename(columns={
                    "image_id": "Image ID", "tema": "Topic", "concepto": "Concept",
                    "herramienta": "Tool", "prompt": "Prompt", "version": "Version",
                    "fecha": "Date", "autor": "Author", "alt_text": "Alternative Text",
                    "ruta": "Image Path", "wcag_ratio": "WCAG Contrast Ratio",
                    "edge_density": "Edge Density", "estado": "Status", "rater": "Evaluator",
                    "criterio": "Criterion", "puntaje": "Score", "comentario": "Comment",
                    "decision_uso": "Usage Decision", "severidad": "Severity",
                    "comentario_global": "Overall Comment", "timestamp": "Timestamp"
                })
                
                # Side-by-side buttons
                col_csv, col_excel = st.columns(2)
                
                with col_csv:
                    # CSV
                    import io
                    csv_buffer = io.StringIO()
                    df_limpio.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
                    csv_content = csv_buffer.getvalue()
                    
                    st.download_button(
                        label="📄 CSV",
                        data=csv_content,
                        file_name=f"consolidated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        
                    )
                
                with col_excel:
                    # Excel
                    excel_buffer = io.BytesIO()
                    
                    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                        df_limpio.to_excel(writer, sheet_name='Data', index=False)
                        
                        # Basic formatting
                        workbook = writer.book
                        worksheet = writer.sheets['Data']
                        
                        # Adjust column widths
                        for idx, col in enumerate(df_limpio.columns, 1):
                            worksheet.column_dimensions[chr(64 + idx if idx <= 26 else 64 + (idx // 26 - 1))].width = 15
                    
                    excel_buffer.seek(0)
                    
                    st.download_button(
                        label="📊 Excel",
                        data=excel_buffer,
                        file_name=f"consolidated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        
                    )
                
                st.caption(f"📊 {len(df_limpio)} total records")
            
            with export_col2:
                st.markdown("""
                <div class="stats-section">
                    <div class="section-title">📦 Banco Curado (ZIP)</div>
                    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px;">
                        Download approved images and metadata as a ZIP file
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Filter approved images
                aceptadas = df_meta[df_meta["estado"] == "aceptar"].copy()
                
                if aceptadas.empty:
                    st.warning("There are no approved images yet.")
                else:
                    # Create ZIP in memory
                    import io
                    import zipfile
                    
                    zip_buffer = io.BytesIO()
                    
                    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as z:
                        # Add metadata CSV
                        export_metadata = aceptadas.rename(columns={
                            "image_id": "Image ID", "tema": "Topic", "concepto": "Concept",
                            "herramienta": "Tool", "prompt": "Prompt", "version": "Version",
                            "fecha": "Date", "autor": "Author", "alt_text": "Alternative Text",
                            "ruta": "Image Path", "wcag_ratio": "WCAG Contrast Ratio",
                            "edge_density": "Edge Density", "estado": "Status"
                        })
                        csv_metadata = export_metadata.to_csv(index=False, encoding="utf-8")
                        z.writestr("curated_metadata.csv", csv_metadata)
                        
                        # Add images
                        for _, row in aceptadas.iterrows():
                            img_path = Path(row["ruta"])
                            if img_path.exists():
                                # Read image
                                with open(img_path, 'rb') as f:
                                    img_data = f.read()
                                
                                # Add to ZIP with folder structure
                                archivo_en_zip = f"images/{img_path.name}"
                                z.writestr(archivo_en_zip, img_data)
                        
                        # Add README
                        readme_content = f"""# Curated Image Dataset
                        
        Export date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        Total images: {len(aceptadas)}
        Criteria: Images with status "approved"

        ## Contents

        - curated_metadata.csv: Information for all images
        - images/: Folder containing approved images

        ## System

        GEN-EDViz Monitor v1.0
        Technical University of Ambato
        """
                        z.writestr("README.txt", readme_content)
                    
                    # Prepare for download
                    zip_buffer.seek(0)
                    
                    # Direct download button
                    st.download_button(
                        label=f"📥 Download ZIP ({len(aceptadas)} images)",
                        data=zip_buffer,
                        file_name=f"curated_image_bank_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                        mime="application/zip",
                        
                    )
                    
                    st.caption(f"📦 {len(aceptadas)} images included")
                    
                    log_event("export.zip", extra={
                        "imagenes": len(aceptadas)
                    })
        else:
            st.info("🔒 Exports are available to instructors only.")

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
else:
    st.header("Settings and Notes")
    st.write("""
- This monitor implements the collaborative 4×4 rubric and basic objective metrics.
- To support the rubric, the prototype calculates approximate contrast and edge density metrics
  which are displayed to instructors, **without replacing human judgment**.
- Also includes a Likert-type perception questionnaire and Cronbach’s alpha calculation to
  assess the scale’s internal consistency, in line with the methodological approach.
- You can extend it with text–image similarity models (CLIP) and a small quality predictor
  trained on your own assessments (regression to the rubric mean).
- Files are saved in the ./data folder
""")

