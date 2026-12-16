"""
Servicio de generación de imágenes - GEN-EDViz Monitor
Soporta: GPT-Image-2.6 Sunburst y GPT-Image-2.5 Sunburst
"""

import os
import re
from pathlib import Path
import time
import json
from datetime import datetime

# ===== CONTADORES GLOBALES =====
TOTAL_IMAGENES = 0

# GPT Image factura por uso de tokens; no se estima un precio fijo por imagen.
# El costo real debe consultarse en el panel de uso de OpenAI.

# ========== CONFIGURACIÓN DE MODELOS ==========

MODELOS_DISPONIBLES = {
    "gpt-image-2.6-sunburst": {
        "nombre_display": "GPT-Image 2.6 Sunburst",
        "descripcion": "Modelo principal para diagramas educativos detallados",
        "quality_default": "high",
        "complexity_default": "high",
        "sizes_disponibles": ["1024x1024", "1536x1024", "1024x1536"],
        "parametros_extra": {"quality": "high"},
    },
    "gpt-image-2.5-sunburst": {
        "nombre_display": "GPT-Image 2.5 Sunburst",
        "descripcion": "Modelo alternativo para comparación experimental",
        "quality_default": "high",
        "complexity_default": "high",
        "sizes_disponibles": ["1024x1024", "1536x1024", "1024x1536"],
        "parametros_extra": {"quality": "high"},
    },
}

MODELO_POR_DEFECTO = "gpt-image-2.6-sunburst"


# ========== FUNCIÓN PRINCIPAL DE GENERACIÓN ==========

def generar_imagen(
    prompt: str,
    size: str = "1024x1024",
    model: str = MODELO_POR_DEFECTO
) -> dict:
    """
    Genera una imagen usando el modelo especificado.

    Args:
        prompt: Descripción de la imagen a generar
        size:   Tamaño de la imagen
        model:  'gpt-image-2.6-sunburst' o 'gpt-image-2.5-sunburst'

    Returns:
        dict con:
            - success        : bool
            - image_base64   : imagen en base64 (si success)
            - revised_prompt : prompt revisado, si el modelo lo devuelve
            - error          : mensaje de error (si falla)
            - model          : modelo usado
            - model_display  : nombre legible del modelo
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        return {
            "success": False,
            "error": "No se encontró OPENAI_API_KEY en las variables de entorno.",
            "model": model,
            "model_display": MODELOS_DISPONIBLES.get(model, {}).get("nombre_display", model),
        }

    # Validar modelo
    if model not in MODELOS_DISPONIBLES:
        return {
            "success": False,
            "error": f"Modelo '{model}' no reconocido. Selecciona uno de los modelos GPT-Image disponibles.",
            "model": model,
            "model_display": model,
        }

    config = MODELOS_DISPONIBLES[model]

    try:
        from openai import OpenAI
        inicio = time.time()
        client = OpenAI(api_key=api_key)

        # Parámetros base
        params = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "size": size,
        }
        # Parámetros extra según modelo
        params.update(config["parametros_extra"])

        response = client.images.generate(**params)
        fin = time.time()
        tiempo_generacion = round(fin - inicio, 3)

        cantidad = params.get("n", 1)

        # El costo exacto depende de los tokens de imagen/texto facturados por OpenAI.
        # No se asigna una tarifa fija estimada para evitar mostrar importes incorrectos.
        costo_total = None

        global TOTAL_IMAGENES
        TOTAL_IMAGENES += cantidad

        log = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "size": size,
            "prompt": prompt,
            "tiempo": tiempo_generacion,
            "costo": None
        }

        with open("logs_imagenes.json", "a") as f:
            f.write(json.dumps(log) + "\n")

        # Los modelos GPT-Image devuelven la imagen codificada en base64.
        image_b64 = getattr(response.data[0], "b64_json", None)
        if not image_b64:
            return {
                "success": False,
                "error": "OpenAI no devolvió la imagen en formato base64.",
                "model": model,
                "model_display": config["nombre_display"],
            }

        revised_prompt = getattr(response.data[0], "revised_prompt", None) or prompt

        return {
            "success": True,
            "image_base64": image_b64,
            "revised_prompt": revised_prompt,
            "model": model,
            "model_display": config["nombre_display"],

            # ===== ESTADÍSTICAS =====
            "tiempo_generacion": tiempo_generacion,
            "costo": None,
            "imagenes_generadas": cantidad,
            "total_imagenes": TOTAL_IMAGENES,
            "costo_acumulado": None
        }

    except Exception as e:
        error_str = str(e)

        if "billing_hard_limit_reached" in error_str:
            msg = "⚠️ Se acabaron los créditos de OpenAI. Recarga tu cuenta."
        elif "insufficient_quota" in error_str:
            msg = "⚠️ Cuota insuficiente en OpenAI. Verifica tu saldo."
        elif "rate_limit" in error_str:
            msg = "⏳ Límite de tasa alcanzado. Espera unos segundos e intenta."
        elif "invalid_api_key" in error_str:
            msg = "🔑 API Key inválida. Verifica tu configuración."
        elif ("model_not_found" in error_str or "invalid_value" in error_str
              or "does not exist" in error_str or "not found" in error_str.lower()):
            msg = f"❌ El modelo '{model}' no fue aceptado por la API de OpenAI. Verifica el identificador y el acceso."
        else:
            msg = f"❌ Error: {error_str}"

        return {
            "success": False,
            "error": msg,
            "model": model,
            "model_display": config["nombre_display"],
        }


# ========== GENERACIÓN COMPARATIVA (GPT-IMAGE 2.6 VS 2.5) ==========

def generar_imagen_comparativa(
    prompt: str,
    size: str = "1024x1024"
) -> dict:
    """Genera el mismo prompt con GPT-Image 2.6 y GPT-Image 2.5.

    Cada resultado se devuelve con su clave explícita para evitar confundir
    esta comparación técnica nueva con resultados históricos de DALL-E-3.
    """
    resultado_26 = generar_imagen(
        prompt, size=size, model="gpt-image-2.6-sunburst"
    )
    resultado_25 = generar_imagen(
        prompt, size=size, model="gpt-image-2.5-sunburst"
    )

    return {
        "prompt": prompt,
        "gpt_image_26": resultado_26,
        "gpt_image_25": resultado_25,
    }


# ========== HELPERS PARA LA UI ==========

def obtener_modelos_para_selector() -> list[dict]:
    """
    Retorna lista lista de modelos para renderizar en st.radio / st.selectbox.

    Ejemplo de uso en Streamlit:
        modelos = obtener_modelos_para_selector()
        opciones = [m["label"] for m in modelos]
        seleccion = st.radio("Modelo de generación", opciones)
        model_key = next(m["key"] for m in modelos if m["label"] == seleccion)
    """
    return [
        {
            "key": key,
            "label": f"{cfg['nombre_display']} — {cfg['descripcion']}",
            "nombre_display": cfg["nombre_display"],
            "sizes": cfg["sizes_disponibles"],
        }
        for key, cfg in MODELOS_DISPONIBLES.items()
    ]


def obtener_sizes_para_modelo(model: str) -> list[str]:
    """Retorna los tamaños disponibles para el modelo dado."""
    return MODELOS_DISPONIBLES.get(model, {}).get(
        "sizes_disponibles", ["1024x1024"]
    )


# ========== MEJORA DE PROMPT (sin cambios) ==========

def mejorar_prompt_educativo(prompt_usuario: str, tema: str, concepto: str) -> str:
    """
    Mejora un prompt para generar imágenes educativas usando GPT-4o.
    Funciona con ambos modelos T2I.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        return prompt_usuario

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        system_msg = """Eres un experto en crear prompts para modelos T2I (GPT-Image 2.6 Sunburst y GPT-Image 2.5 Sunburst)
que generen IMÁGENES EDUCATIVAS TÉCNICAS de estructuras de datos.

REGLAS ESTRICTAS:
1. EL PROMPT FINAL DEBE ESTAR EN INGLÉS
2. Debe generar un DIAGRAMA EDUCATIVO CLARO
3. Especifica FORMAS GEOMÉTRICAS SIMPLES (círculos, rectángulos, flechas)
4. Especifica COLORES CONTRASTANTES para accesibilidad
5. Incluye TÉRMINOS CLAVE: "educational diagram", "computer science", "technical illustration"
6. Si el concepto es complejo, sugiere representación "step-by-step" o "before/after"
7. MÁXIMO 350 caracteres
8. EVITA términos abstractos: usa "nodes as circles", "edges as lines", "arrows showing direction"

Responde SOLO con el prompt mejorado, sin explicaciones."""

        user_msg = f"""CONVIERTE este prompt para generar una IMAGEN EDUCATIVA TÉCNICA:

TEMA: {tema}
CONCEPTO: {concepto}
PROMPT ORIGINAL: {prompt_usuario}

PROMPT MEJORADO (en inglés, técnico, específico):"""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.7,
            max_tokens=500,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"Error mejorando prompt: {e}")
        return prompt_usuario


# ========== PLANTILLAS (sin cambios) ==========

PLANTILLAS_PROMPTS = {
    "arboles": {
        "arbol_binario": "Binary tree educational diagram with nodes as blue circles connected by black lines, showing parent-child relationships, white background, computer science illustration",
        "arbol_busqueda": "Binary Search Tree diagram with values inside circles, left subtree smaller values, right subtree larger values, clear hierarchy, educational technical drawing",
        "avl_tree": "AVL tree diagram showing balanced binary search tree with height balance, nodes as circles with balance factors (+1, 0, -1), computer science educational illustration",
        "rotacion_avl": "Step-by-step AVL tree right rotation diagram: left side shows unbalanced tree, right side shows balanced tree after rotation, nodes connected by lines with arrows showing movement, educational computer science diagram",
        "rotacion_simple": "Binary tree rotation diagram showing single rotation operation, nodes as numbered circles, arrows showing node movement, before and after comparison, technical illustration",
        "recorrido_inorden": "Inorder traversal visualization in binary tree, numbered steps 1-7 showing left-root-right order, arrows indicating path, educational computer science diagram",
    },
    "grafos": {
        "grafo_dirigido": "Directed graph diagram with vertices as colored circles labeled A-F, edges as arrows showing direction, computer science educational illustration on white background",
        "grafo_no_dirigido": "Undirected graph with 6 vertices as circles connected by straight lines, no arrows, network visualization, educational diagram",
        "bfs": "Breadth-First Search algorithm step-by-step diagram: graph with visited nodes changing color (red→yellow→green), queue visualization as rectangle, numbered steps, educational computer science illustration",
        "dfs": "Depth-First Search visualization with stack representation, showing deep exploration path, visited nodes highlighted, step numbers, computer science educational diagram",
        "dijkstra": "Dijkstra's algorithm shortest path diagram: weighted graph with distance labels on vertices, shortest path highlighted in green, step-by-step visualization, technical educational illustration",
        "algoritmo_kruskal": "Kruskal's algorithm for Minimum Spanning Tree: graph with edges sorted by weight, step-by-step edge selection, final MST highlighted, educational computer science diagram",
    },
    "pilas": {
        "push": "Stack data structure LIFO diagram: vertical stack of 5 colored rectangles, green upward arrow showing PUSH operation adding element to top, educational computer science illustration",
        "pop": "Stack LIFO operation diagram: vertical stack of rectangles, red downward arrow showing POP operation removing top element, educational data structures visualization",
        "pila_general": "Stack (Last-In-First-Out) data structure: elements stacked vertically like plates, top and bottom indicators, simple educational diagram for computer science",
    },
    "colas": {
        "enqueue": "Queue data structure FIFO diagram: horizontal line of 5 colored squares, blue arrow at back showing ENQUEUE operation, educational computer science illustration",
        "dequeue": "Queue FIFO operation diagram: horizontal line of squares, orange arrow at front showing DEQUEUE operation removing first element, educational data structures visualization",
        "cola_circular": "Circular queue diagram: circular arrangement of slots, front and rear pointers, elements moving in circle, computer science educational illustration",
    },
    "listas": {
        "lista_simple": "Singly linked list diagram: 4 nodes as rectangles with data and next pointer, arrows connecting nodes, NULL at end, educational computer science illustration",
        "lista_doble": "Doubly linked list diagram: nodes with prev and next pointers, bidirectional arrows, educational data structure visualization with clear labels",
        "lista_circular": "Circular linked list diagram: nodes connected in circle, last node points to first, cycle visualization, educational computer science diagram",
    },
    "ordenamiento": {
        "bubble_sort": "Bubble sort algorithm step-by-step visualization: array of 6 elements, comparison and swap arrows, educational programming diagram with iteration numbers",
        "quick_sort": "Quick sort algorithm diagram: pivot selection, partitioning process, recursive division, educational computer science illustration with clear steps",
        "merge_sort": "Merge sort divide and conquer diagram: splitting array into subarrays, merging sorted subarrays, tree-like visualization, educational algorithm illustration",
        "heap_sort": "Heap sort algorithm with binary heap: max-heap tree structure, heapify process, array representation below, educational computer science diagram",
    },
    "tablas_hash": {
        "hash_table": "Hash table diagram: array of buckets with linked lists for collision chaining, hash function shown, educational data structures illustration",
        "colision_hash": "Hash collision resolution diagram: two keys hashing to same bucket, chaining shown with linked list, open addressing alternative, educational computer science visualization",
    },
}


def obtener_plantilla(tema: str, concepto: str) -> str:
    tema_lower = tema.lower().strip()
    concepto_lower = concepto.lower().strip().replace(" ", "_")
    if tema_lower in PLANTILLAS_PROMPTS:
        return PLANTILLAS_PROMPTS[tema_lower].get(concepto_lower, "")
    return ""


def listar_temas_disponibles() -> list:
    return list(PLANTILLAS_PROMPTS.keys())


def listar_conceptos_por_tema(tema: str) -> list:
    tema_lower = tema.lower().strip()
    if tema_lower in PLANTILLAS_PROMPTS:
        return list(PLANTILLAS_PROMPTS[tema_lower].keys())
    return []


def corregir_prompt_problematico(prompt: str, tema: str = "", concepto: str = "") -> str:
    reemplazos = {
        "violent": "step-by-step", "violently": "systematically",
        "aggressive": "systematic", "aggressively": "methodically",
        "attack": "operation", "clash": "reorganization",
        "fight": "process", "battle": "procedure",
        "war": "algorithm", "explosion": "removal",
        "explode": "remove", "destroy": "delete",
        "kill": "eliminate", "death": "end",
        "dead": "terminated", "blood": "",
        "magic": "algorithmic", "magical": "systematic",
        "awesome": "efficient", "cool": "optimal",
        "show": "diagram showing", "draw": "illustrate",
        "picture": "educational diagram", "image": "technical illustration",
    }
    prompt_corregido = prompt
    for palabra, reemplazo in reemplazos.items():
        if palabra in prompt_corregido.lower():
            prompt_corregido = re.sub(
                re.escape(palabra), reemplazo, prompt_corregido, flags=re.IGNORECASE
            )
    if not any(t in prompt_corregido.lower() for t in [
        "diagram", "illustration", "visualization", "educational", "technical"
    ]):
        prompt_corregido += ", educational computer science diagram"
    if not all(ord(c) < 128 for c in prompt_corregido):
        prompt_corregido += " (in English)"
    if len(prompt_corregido) > 300:
        prompt_corregido = prompt_corregido[:297] + "..."
    return prompt_corregido


def sugerir_prompt_educativo(tema: str, concepto: str) -> list:
    sugerencias = {
        "arboles": {
            "rotacion_avl": [
                "AVL tree right rotation diagram: unbalanced tree on left, balanced tree on right, nodes as circles with values, arrows showing rotation",
                "Step-by-step AVL tree rotation: 1) initial unbalanced state, 2) rotation operation, 3) final balanced state, educational computer science diagram",
                "Binary tree rotation visualization showing node repositioning to maintain balance, technical illustration with clear node connections",
            ],
            "arbol_busqueda": [
                "Binary Search Tree diagram with nodes containing numbers in sorted order, left children smaller, right children larger, hierarchical structure",
                "BST insertion visualization: new node finding correct position, comparisons shown with arrows, educational data structures diagram",
                "Search operation in binary search tree: path from root to target node highlighted, comparison at each step, computer science educational illustration",
            ],
        },
        "grafos": {
            "bfs": [
                "Breadth-First Search algorithm diagram: graph with layers, visited nodes changing color, queue data structure shown separately",
                "BFS step-by-step: starting node red, first level yellow, second level green, queue visualization with enqueue/dequeue operations",
                "Graph traversal comparison: BFS on left (layer by layer), DFS on right (depth first), side-by-side educational diagram",
            ],
            "dijkstra": [
                "Dijkstra's shortest path algorithm: weighted graph with distance labels, visited set, shortest path highlighted in contrasting color",
                "Step-by-step Dijkstra: initial distances infinity, each iteration updates nearest node, final path shown, educational algorithm visualization",
                "Shortest path finding diagram: graph with weights on edges, Dijkstra algorithm progression, distance table shown alongside",
            ],
        },
    }
    tema_lower = tema.lower().strip()
    concepto_lower = concepto.lower().strip().replace(" ", "_")
    if tema_lower in sugerencias and concepto_lower in sugerencias[tema_lower]:
        return sugerencias[tema_lower][concepto_lower]
    return [
        f"Educational diagram of {concepto} in {tema}, computer science illustration with clear labels",
        f"Step-by-step visualization of {concepto} process in {tema}, technical diagram for students",
        f"{tema} data structure showing {concepto} operation, simple and clear educational illustration",
    ]

def obtener_estadisticas():
    """
    Lee logs_imagenes.json y devuelve estadísticas reales del sistema
    """

    total_imagenes = 0
    total_costo = 0
    por_modelo = {}
    por_size = {}

    try:
        with open("logs_imagenes.json", "r") as f:
            for linea in f:
                data = json.loads(linea)

                total_imagenes += 1
                costo_registrado = data.get("costo")
                if isinstance(costo_registrado, (int, float)):
                    total_costo += costo_registrado

                modelo = data.get("model")
                size = data.get("size")

                # Conteo por modelo
                if modelo not in por_modelo:
                    por_modelo[modelo] = 0
                por_modelo[modelo] += 1

                # Conteo por tamaño
                if size not in por_size:
                    por_size[size] = 0
                por_size[size] += 1

        return {
            "total_imagenes": total_imagenes,
            "total_costo": round(total_costo, 4),
            "por_modelo": por_modelo,
            "por_size": por_size
        }

    except FileNotFoundError:
        return {
            "total_imagenes": 0,
            "total_costo": 0,
            "por_modelo": {},
            "por_size": {}
        }

