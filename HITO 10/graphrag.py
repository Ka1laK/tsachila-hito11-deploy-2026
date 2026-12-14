# -*- coding: utf-8 -*-
"""
HITO 10 - GraphRAG: grafo de conocimiento (Neo4j) + recuperacion vectorial (ChromaDB)

Idea
    El grafo (Hitos 6-8) sabe QUE relaciones existen (planta TRATA_A patologia, USA_PARTE, ...).
    Los vectores (Hito 9) traen el TEXTO original con fuente y pagina.
    GraphRAG usa el grafo para guiar la busqueda y entrega al modelo las dos evidencias.

Flujo
    pregunta
      1. detecta entidades del grafo mencionadas (plantas, patologias, partes...)
      2. expande esas entidades en Neo4j  -> hechos (sujeto, relacion, objeto, fuente)
      3. busca fragmentos en ChromaDB (Hito 9) con la pregunta y con cada planta hallada
      4. Groq (gpt-oss-120b) redacta citando [Fuente: archivo.pdf, Pág. X] (texto)
         y [Grafo: sujeto -RELACION-> objeto | archivo.pdf] (grafo)
      5. el codigo verifica ambos tipos de cita contra la evidencia entregada

Variables de entorno (nada de claves en el codigo)
    NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, GROQ_API_KEY

Uso (desde la carpeta HITO 10, con el .venv activo)
    pip install neo4j groq
    python graphrag.py "¿Qué plantas se usan para la tos?"
    python graphrag.py "¿Qué plantas se usan para la tos?" --solo-evidencia
"""

import argparse
import importlib.util
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
RUTA_HITO9 = os.path.join(DIRECTORIO_ACTUAL, "..", "HITO 9")
MODELO_GROQ = "openai/gpt-oss-120b"
TEMPERATURA = 0.1
MAX_TOKENS = 4096
TIMEOUT_GROQ = 45
K_FRAGMENTOS = 4
MAX_ENTIDADES = 6
MAX_HECHOS = 30
MAX_POR_RELACION = 2   # hechos por (planta, tipo de relacion)
MAX_POR_SUJETO = 8     # hechos por planta
MAX_PLANTAS_GUIA = 4

STOPWORDS = {
    "que", "cual", "cuales", "como", "para", "por", "con", "sin", "una", "uno", "unas", "unos",
    "los", "las", "del", "des", "sirve", "sirven", "usa", "usan", "usar", "uso", "usos", "hay",
    "planta", "plantas", "remedio", "remedios", "tratar", "trata", "puedo", "tomar", "pueblo",
    "esta", "este", "son", "ser", "cuando", "donde", "quien", "sobre", "entre",
}


# -------------------------------------------------------------
# Utilidades puras (se pueden probar sin Neo4j, Chroma ni Groq)
# -------------------------------------------------------------
def normalizar(texto: str) -> str:
    """Sin tildes, en minusculas y con espacios colapsados."""
    texto = unicodedata.normalize("NFKD", texto or "")
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    # Guiones raros (‐ ‑ ‒ – — −) y espacios duros -> "-" y " ": el modelo a veces los escribe
    # distinto al nombre real del archivo, aunque se vean iguales.
    texto = re.sub("[‐‑‒–—―−]", "-", texto).replace(" ", " ")
    return re.sub(r"\s+", " ", texto).strip().casefold()


def detectar_entidades(pregunta: str, nombres: list[dict]) -> list[dict]:
    """
    Busca en la pregunta nodos del grafo. 'nombres' = [{"etiqueta": ..., "nombre": ...}].
    Coincide si el nombre completo aparece en la pregunta, o si una palabra clave de la
    pregunta es una palabra del nombre (p. ej. 'tos' encuentra 'tos seca').
    Las coincidencias del nombre completo van primero.
    """
    q = normalizar(pregunta)
    claves = {t for t in re.findall(r"[a-z0-9ñ]+", q) if len(t) >= 3 and t not in STOPWORDS}
    exactas, parciales, vistos = [], [], set()
    for nodo in nombres:
        nombre = nodo["nombre"]
        nn = normalizar(nombre)
        if len(nn) < 3 or nodo["etiqueta"] == "Concepto" or (nodo["etiqueta"], nn) in vistos:
            continue
        if re.search(rf"(?<!\w){re.escape(nn)}(?!\w)", q):
            exactas.append(nodo)
            vistos.add((nodo["etiqueta"], nn))
        elif claves & set(nn.split()):
            parciales.append(nodo)
            vistos.add((nodo["etiqueta"], nn))
    exactas.sort(key=lambda n: -len(n["nombre"]))
    # Si el nombre completo aparece en la pregunta, solo se usan esas entidades;
    # las parciales ("fiebre" -> "Fiebre amarilla") se usan unicamente si no hay exactas.
    return (exactas or parciales)[:MAX_ENTIDADES]


def formatear_hecho(h: dict) -> str:
    return f"{h['sujeto']} -{h['relacion']}-> {h['objeto']}"


def cita_grafo(h: dict) -> str:
    pagina = f", Pág. {h['pagina']}" if h.get("pagina") else ""
    return f"[Grafo: {formatear_hecho(h)} | {h['fuente']}{pagina}]"


def verificar_citas(respuesta: str, fragmentos: list[dict], hechos: list[dict]) -> dict:
    """Cada cita de texto debe coincidir en archivo y pagina; cada cita de grafo, con un hecho entregado."""
    validas_texto = {(normalizar(f["fuente"]), int(f["pagina"])) for f in fragmentos}
    validas_grafo = {normalizar(cita_grafo(h)) for h in hechos}
    texto, grafo = [], []
    for fuente, pag in re.findall(r"\[Fuente:\s*(.+?),\s*P[aá]g\.\s*(\d+)\s*\]", respuesta):
        texto.append(((normalizar(fuente), int(pag)) in validas_texto, f"[Fuente: {fuente}, Pág. {pag}]"))
    for contenido in re.findall(r"\[Grafo:\s*(.+?)\]", respuesta):
        literal = f"[Grafo: {contenido}]"
        grafo.append((normalizar(literal) in validas_grafo, literal))
    # Un marcador de camino que no pudo relacionarse exactamente con la evidencia
    # no es una cita válida, aunque existan otras citas correctas en la respuesta.
    for marcador in re.findall(r"[\[【]\s*Camino\b[^\]】]*[\]】]", respuesta, flags=re.I):
        grafo.append((False, marcador))
    total = len(texto) + len(grafo)
    ok = sum(1 for v, _ in texto + grafo if v)
    return {"texto": texto, "grafo": grafo, "verificadas": ok, "total": total}


def normalizar_citas(respuesta: str, fragmentos: list[dict], hechos: list[dict], caminos=None) -> str:
    """Corrige variantes tipográficas solo cuando identifican una evidencia única."""
    textos = {}
    for f in fragmentos:
        clave = (normalizar(f["fuente"]), int(f["pagina"]))
        textos.setdefault(clave, set()).add(f"[Fuente: {f['fuente']}, Pág. {f['pagina']}]")
    grafos = {}
    for hecho in hechos:
        cita = cita_grafo(hecho)
        grafos.setdefault(normalizar(cita), set()).add(cita)

    def cita_texto(m):
        literal = f"[Fuente: {m.group(1).strip()}, Pág. {m.group(2)}]"
        opciones = textos.get((normalizar(m.group(1)), int(m.group(2))), set())
        return next(iter(opciones)) if len(opciones) == 1 else literal

    def cita_relacion(m):
        literal = f"[Grafo: {m.group(1).strip()}]"
        opciones = grafos.get(normalizar(literal), set())
        return next(iter(opciones)) if len(opciones) == 1 else literal

    def cita_camino(m):
        indice = int(m.group(1)) - 1
        if indice < 0 or indice >= len(caminos or []):
            return m.group(0)
        camino = caminos[indice]
        if not camino or not all(h in hechos for h in camino):
            return m.group(0)
        def comparable(texto):
            return normalizar(texto).replace("’", "'").replace("‘", "'").replace("ʼ", "'")
        esperado = " | ".join(formatear_hecho(h) for h in camino)
        if comparable(m.group(2)) != comparable(esperado):
            return m.group(0)
        return " ".join(cita_grafo(h) for h in camino)

    respuesta = re.sub(r"[\[【]Camino\s*(\d+)\s*:\s*(.+?)[\]】]", cita_camino, respuesta, flags=re.I)
    respuesta = re.sub(r"[\[【]Fuente:\s*(.+?),\s*P[aá]g\.\s*(\d+)\s*[\]】]", cita_texto, respuesta, flags=re.I)
    return re.sub(r"[\[【]Grafo:\s*(.+?)[\]】]", cita_relacion, respuesta, flags=re.I)


def respuesta_admisible(respuesta: str, auditoria: dict) -> bool:
    sin_evidencia = "Esta información no se encuentra registrada en el corpus documental consultado."
    return normalizar(respuesta) == normalizar(sin_evidencia) or (
        auditoria["total"] > 0 and auditoria["verificadas"] == auditoria["total"])


def construir_mensajes(pregunta: str, fragmentos: list[dict], hechos: list[dict]) -> list[dict]:
    reglas = (
        "Eres un redactor academico especializado en etnobotanica y en la medicina ancestral del pueblo Tsachila.\n"
        "REGLAS OBLIGATORIAS:\n"
        "1. Responde UNICAMENTE con la informacion de los HECHOS DEL GRAFO y los FRAGMENTOS dados.\n"
        "2. Cada dato de un fragmento termina con su cita tal cual aparece: [Fuente: archivo.pdf, Pág. X].\n"
        "3. Cada dato que venga de un hecho del grafo termina con su cita tal cual aparece: [Grafo: ... | archivo.pdf].\n"
        "4. Nunca inventes nombres de archivos, paginas, plantas ni preparaciones.\n"
        "5. Si no hay informacion suficiente, responde exactamente: "
        "\"Esta información no se encuentra registrada en el corpus documental consultado.\"\n"
        "6. Redacta en español, tono academico y claro, con vinetas breves.\n"
        "7. No diagnostiques ni recomiendes tratamientos, preparaciones o dosis. Distingue usos documentados de eficacia clínica y no atribuyas fuentes a un pueblo sin evidencia."
    )
    bloque_grafo = "\n".join(f"- {formatear_hecho(h)}  Cita: {cita_grafo(h)}" for h in hechos) or "(sin hechos del grafo)"
    bloque_texto = "\n\n---\n\n".join(
        f"[Fragmento {i}] Cita obligatoria: [Fuente: {f['fuente']}, Pág. {f['pagina']}]\n{f['texto']}"
        for i, f in enumerate(fragmentos, 1)
    ) or "(sin fragmentos)"
    usuario = f"HECHOS DEL GRAFO:\n{bloque_grafo}\n\nFRAGMENTOS DEL CORPUS:\n{bloque_texto}\n\nPREGUNTA: {pregunta}"
    return [{"role": "system", "content": reglas}, {"role": "user", "content": usuario}]


# -------------------------------------------------------------
# Neo4j (grafo)
# -------------------------------------------------------------
class _ConsultaHTTPS:
    """Adaptador mínimo para las consultas de lectura internas de GraphRAG en Aura."""
    def __init__(self, uri, usuario, clave, database):
        from urllib.parse import urlparse, quote
        parsed = urlparse(uri)
        if parsed.scheme not in ("neo4j+s", "https") or not parsed.hostname or parsed.port or parsed.username:
            raise ValueError("Aura requiere una URI cifrada sin puerto personalizado.")
        self.url = f"https://{parsed.hostname}/db/{quote(database, safe='')}/query/v2"
        self.auth = (usuario, clave)

    def session(self, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def close(self):
        pass

    def run(self, consulta, **parametros):
        import requests
        if not re.match(r"^\s*(MATCH|RETURN)\b", consulta, re.I) or re.search(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|CALL|LOAD)\b", consulta, re.I):
            raise ValueError("Solo se permiten consultas internas de lectura.")
        r = requests.post(self.url, auth=self.auth, json={"statement": consulta, "parameters": parametros}, timeout=15)
        r.raise_for_status()
        body = r.json()
        if body.get("errors"):
            raise RuntimeError("Neo4j rechazó la consulta de lectura.")
        data = body.get("data", {})
        return [dict(zip(data.get("fields", []), row)) for row in data.get("values", [])]


def conectar_neo4j():
    from neo4j import GraphDatabase

    uri, usuario, clave = (os.environ.get(v) for v in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"))
    if not (uri and usuario and clave):
        raise RuntimeError("Define NEO4J_URI, NEO4J_USERNAME y NEO4J_PASSWORD como variables de entorno.")
    if os.environ.get("NEO4J_TRANSPORT") == "https":
        driver = _ConsultaHTTPS(uri, usuario, clave, os.environ.get("NEO4J_DATABASE", "neo4j"))
        driver.run("RETURN 1 AS ok")
        return driver
    driver = GraphDatabase.driver(uri, auth=(usuario, clave), connection_timeout=3)
    try:
        driver.verify_connectivity()
    except Exception:
        driver.close()
        raise
    return driver


def cargar_nombres(driver) -> list[dict]:
    with driver.session() as s:
        filas = s.run("MATCH (n) WHERE n.nombre IS NOT NULL RETURN labels(n)[0] AS etiqueta, n.nombre AS nombre")
        return [{"etiqueta": f["etiqueta"], "nombre": f["nombre"]} for f in filas]


def recuperar_caminos(driver, entidades: list[dict], limite: int = 20) -> list[list[dict]]:
    """Recupera caminos reales de dos relaciones y conserva la fuente de cada una."""
    if not entidades:
        return []
    consulta = """
    MATCH camino=(inicio)-[r1]-(medio)-[r2]-(fin)
    WHERE inicio.nombre IN $nombres AND inicio <> fin
      AND r1.fuente IS NOT NULL AND r1.fuente <> ''
      AND r2.fuente IS NOT NULL AND r2.fuente <> ''
    RETURN [r IN relationships(camino) | {
      sujeto: startNode(r).nombre, relacion: type(r),
      objeto: endNode(r).nombre, fuente: r.fuente, pagina: r.pagina
    }] AS relaciones
    LIMIT $limite
    """
    with driver.session(default_access_mode="READ") as session:
        filas = session.run(consulta, nombres=[e["nombre"] for e in entidades], limite=limite)
        return [[dict(h) for h in fila["relaciones"]] for fila in filas]


def hechos_de_caminos(caminos: list[list[dict]]) -> list[dict]:
    resultado, vistos = [], set()
    for camino in caminos:
        for hecho in camino:
            base = tuple(hecho.get(k) for k in ("sujeto", "relacion", "objeto", "fuente"))
            clave = base + (hecho.get("pagina"),)
            if all(base) and clave not in vistos:
                vistos.add(clave)
                resultado.append(hecho)
    return resultado


def _titulo_fuente(nombre):
    nombre = re.sub(r"\s*\(texto plano\)\s*(?:\(\d+\))?\.pdf$", ".pdf", nombre, flags=re.I)
    return normalizar(nombre)


def _catalogo_fuentes(ruta: str):
    archivos = {p.name for p in Path(ruta).iterdir() if p.is_file() and p.suffix.lower() == ".pdf"}
    titulos = {}
    for nombre in archivos:
        titulos.setdefault(_titulo_fuente(nombre), []).append(nombre)
    return archivos, titulos


def _resolver_fuente_catalogo(fuente, archivos, titulos):
    if fuente in archivos:
        return fuente
    candidatos = titulos.get(_titulo_fuente(fuente), [])
    return candidatos[0] if len(candidatos) == 1 else None


def resolver_fuente(fuente: str, carpeta: Path) -> str | None:
    """Solo acepta nombre exacto o variante única de un PDF de texto plano."""
    if not fuente or not carpeta.is_dir():
        return None
    return _resolver_fuente_catalogo(fuente, *_catalogo_fuentes(str(carpeta)))


def verificar_procedencia(hechos: list[dict], carpeta: Path, catalogo=None) -> tuple[list[dict], int]:
    """Excluye fuentes no resueltas y conserva la referencia original si cambia."""
    validos, omitidos = [], 0
    if not carpeta.is_dir():
        return [], len(hechos)
    archivos, titulos = catalogo or _catalogo_fuentes(str(carpeta))
    for hecho in hechos:
        original = hecho.get("fuente", "")
        fuente = _resolver_fuente_catalogo(original, archivos, titulos) if original else None
        if not fuente:
            omitidos += 1
            continue
        copia = dict(hecho, fuente=fuente)
        if original != fuente:
            copia["fuente_original"] = original
        validos.append(copia)
    return validos, omitidos


def verificar_caminos(caminos: list[list[dict]], carpeta: Path) -> list[list[dict]]:
    resueltos = []
    if not carpeta.is_dir():
        return []
    catalogo = _catalogo_fuentes(str(carpeta))
    for camino in caminos:
        hechos, _ = verificar_procedencia(camino, carpeta, catalogo)
        if len(hechos) == len(camino):
            resueltos.append(hechos)
    return resueltos


def ordenar_caminos(caminos: list[list[dict]], pregunta: str) -> list[list[dict]]:
    """Prioriza tipos de relación explícitamente pedidos, sin modificar sus hechos."""
    q = normalizar(pregunta)
    categorias = {
        "familia": "PERTENECE_A_FAMILIA", "cientific": "TIENE_NOMBRE_CIENTIFICO",
        "tsafiqui": "TIENE_NOMBRE_TSAFIQUI", "parte": "USA_PARTE",
    }
    tipos = {rel for termino, rel in categorias.items() if termino in q}
    return sorted(caminos, key=lambda c: -len(tipos & {h["relacion"] for h in c}))


def expandir_entidades(driver, entidades: list[dict]) -> list[dict]:
    """Vecinos directos de cada entidad y, para las plantas halladas, sus usos (parte, preparacion, patologia)."""
    hechos, vistos = [], set()
    por_sujeto_relacion, por_sujeto = {}, {}

    def agregar(fila):
        h = {"sujeto": fila["s"], "relacion": fila["rel"], "objeto": fila["o"], "fuente": fila["fuente"] or "grafo", "pagina": fila.get("pagina")}
        clave = (h["sujeto"], h["relacion"], h["objeto"], h["fuente"], h["pagina"])
        if clave in vistos or len(hechos) >= MAX_HECHOS:
            return
        # Maximo por planta y relacion, para que una sola planta no llene todo el contexto.
        n_rel = por_sujeto_relacion.get((h["sujeto"], h["relacion"]), 0)
        n_suj = por_sujeto.get(h["sujeto"], 0)
        if n_rel >= MAX_POR_RELACION or n_suj >= MAX_POR_SUJETO:
            return
        por_sujeto_relacion[(h["sujeto"], h["relacion"])] = n_rel + 1
        por_sujeto[h["sujeto"]] = n_suj + 1
        vistos.add(clave)
        hechos.append(h)

    consulta_vecinos = (
        "MATCH (a {nombre: $n})-[r]-(b) "
        "RETURN CASE WHEN startNode(r) = a THEN a.nombre ELSE b.nombre END AS s, type(r) AS rel, "
        "CASE WHEN startNode(r) = a THEN b.nombre ELSE a.nombre END AS o, r.fuente AS fuente, r.pagina AS pagina LIMIT 25"
    )
    consulta_usos = (
        "MATCH (p:Planta)-[r]->(x) WHERE p.nombre IN $plantas "
        "AND type(r) IN ['USA_PARTE','PREPARADO_COMO','TIENE_NOMBRE_TSAFIQUI','TIENE_NOMBRE_CIENTIFICO'] "
        "RETURN p.nombre AS s, type(r) AS rel, x.nombre AS o, r.fuente AS fuente, r.pagina AS pagina LIMIT 40"
    )
    with driver.session() as s:
        for e in entidades:
            for fila in s.run(consulta_vecinos, n=e["nombre"]):
                agregar(fila)
        plantas = list(dict.fromkeys([h["sujeto"] for h in hechos if h["relacion"] == "TRATA_A"][:MAX_PLANTAS_GUIA]))
        if plantas:
            for fila in s.run(consulta_usos, plantas=plantas):
                agregar(fila)
    return hechos


# -------------------------------------------------------------
# ChromaDB (vectores) - reutiliza el recuperador del Hito 9
# -------------------------------------------------------------
def cargar_recuperador():
    ruta = os.path.join(RUTA_HITO9, "3_recuperador_semantico.py")
    if not os.path.exists(ruta):
        raise RuntimeError(f"No encuentro el recuperador del Hito 9 en: {ruta}")
    spec = importlib.util.spec_from_file_location("recuperador_h9", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def recuperar_guiado(recuperador, pregunta: str, hechos: list[dict], k: int = K_FRAGMENTOS) -> list[dict]:
    """Busqueda con la pregunta + una busqueda extra por cada planta que el grafo sugirio."""
    candidatos = list(recuperador.recuperar_evidencia(pregunta, k=k))
    plantas = list(dict.fromkeys(h["sujeto"] for h in hechos if h["relacion"] == "TRATA_A"))[:MAX_PLANTAS_GUIA]
    for planta in plantas:
        candidatos += recuperador.recuperar_evidencia(f"{planta} {pregunta}", k=2)
    unicos, vistos = [], set()
    for f in sorted(candidatos, key=lambda f: -f["score"]):
        if f["id_chunk"] not in vistos:
            vistos.add(f["id_chunk"])
            unicos.append(f)
    return unicos[: k + 2]


# -------------------------------------------------------------
# Groq (redaccion) y programa principal
# -------------------------------------------------------------
def redactar(mensajes: list[dict]) -> str:
    from groq import Groq

    clave = os.environ.get("GROQ_API_KEY")
    if not clave:
        raise RuntimeError("Define la variable de entorno GROQ_API_KEY.")
    cliente = Groq(api_key=clave, timeout=TIMEOUT_GROQ, max_retries=1)
    r = cliente.chat.completions.create(
        model=MODELO_GROQ, messages=mensajes, temperature=TEMPERATURA, max_completion_tokens=MAX_TOKENS
    )
    return (r.choices[0].message.content or "").strip()


def responder(pregunta: str, driver, nombres: list[dict], recuperador, solo_evidencia: bool = False, fuentes_autorizadas=None) -> dict:
    t0 = time.time()
    entidades = detectar_entidades(pregunta, nombres)
    carpeta = Path(DIRECTORIO_ACTUAL).parent / "Archivos" / "corpus_rag_tsachila"
    caminos = ordenar_caminos(verificar_caminos(recuperar_caminos(driver, entidades), carpeta), pregunta)
    directos, _ = verificar_procedencia(expandir_entidades(driver, entidades), carpeta) if entidades else ([], 0)
    hechos = hechos_de_caminos([directos] + caminos)[:MAX_HECHOS]
    t1 = time.time()
    fragmentos = recuperar_guiado(recuperador, pregunta, hechos)
    t2 = time.time()
    if not solo_evidencia:
        if not fuentes_autorizadas:
            raise RuntimeError("Indica las fuentes autorizadas antes de enviar evidencia a Groq.")
        permitidas = set(fuentes_autorizadas) & {p.name for p in carpeta.glob("*.pdf")}
        fragmentos = [f for f in fragmentos if f["fuente"] in permitidas]
        hechos = [h for h in hechos if h["fuente"] in permitidas]
        caminos = [c for c in caminos if all(h in hechos for h in c)]
    resultado = {"entidades": entidades, "hechos": hechos, "caminos": caminos, "fragmentos": fragmentos,
                 "tiempos": {"grafo": t1 - t0, "vectores": t2 - t1}}
    if not solo_evidencia:
        if not fragmentos and not hechos:
            resultado["respuesta"] = "No se recuperó evidencia de los documentos autorizados."
            resultado["citas"] = verificar_citas("", [], [])
            return resultado
        t3 = time.time()
        texto = redactar(construir_mensajes(pregunta, fragmentos, hechos))
        texto = normalizar_citas(texto, fragmentos, hechos, caminos)
        resultado["respuesta"] = texto
        resultado["citas"] = verificar_citas(texto, fragmentos, hechos)
        if not respuesta_admisible(texto, resultado["citas"]):
            resultado["respuesta"] = "No se pudo verificar la procedencia de las citas; consulta la evidencia recuperada."
        resultado["tiempos"]["redaccion"] = time.time() - t3
    return resultado


def _imprimir(res: dict) -> None:
    print(f"\n[1] ENTIDADES DEL GRAFO: {', '.join(e['etiqueta'] + ':' + e['nombre'] for e in res['entidades']) or '(ninguna)'}")
    print(f"\n[2] HECHOS DEL GRAFO ({len(res['hechos'])})")
    for h in res["hechos"]:
        print(f"    {formatear_hecho(h)}   ({h['fuente']})")
    print(f"\n[3] FRAGMENTOS VECTORIALES ({len(res['fragmentos'])})")
    for f in res["fragmentos"]:
        print(f"    sim={f['score']:.3f}  [Fuente: {f['fuente']}, Pág. {f['pagina']}]")
    if "respuesta" in res:
        print(f"\n[4] RESPUESTA\n{res['respuesta']}")
        c = res["citas"]
        print(f"\n[5] CITAS VERIFICADAS: {c['verificadas']}/{c['total']}  "
              f"(texto {sum(v for v, _ in c['texto'])}/{len(c['texto'])}, grafo {sum(v for v, _ in c['grafo'])}/{len(c['grafo'])})")
        for valida, literal in c["texto"] + c["grafo"]:
            print(f"    {'OK ' if valida else 'NO '} {literal}")
    print("\nTiempos: " + ", ".join(f"{k} {v:.1f} s" for k, v in res["tiempos"].items()))


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Hito 10: GraphRAG (Neo4j + ChromaDB + Groq)")
    ap.add_argument("pregunta", help="Pregunta en lenguaje natural")
    ap.add_argument("--solo-evidencia", action="store_true", help="No llama a Groq; muestra grafo y fragmentos")
    ap.add_argument("--acepto-envio-groq", action="store_true", help="Autorizo enviar la consulta y evidencia a Groq")
    ap.add_argument("--fuente-autorizada", action="append", default=[], help="Nombre exacto de un PDF autorizado; puede repetirse")
    args = ap.parse_args()
    if not args.solo_evidencia and not args.acepto_envio_groq:
        ap.error("Para generar, autoriza el envío de la consulta y evidencia con --acepto-envio-groq; o usa --solo-evidencia.")
    if not args.solo_evidencia and not args.fuente_autorizada:
        ap.error("Indica al menos una --fuente-autorizada con el nombre exacto del PDF.")
    try:
        driver = conectar_neo4j()
        nombres = cargar_nombres(driver)
        print(f"-> Grafo conectado: {len(nombres)} nodos con nombre.")
        recuperador = cargar_recuperador()
        print("-> Cargando recuperador del Hito 9 (bge-m3 + ChromaDB)...")
        _imprimir(responder(args.pregunta, driver, nombres, recuperador, args.solo_evidencia, args.fuente_autorizada))
    except Exception as error:  # mensaje claro en vez de traza larga
        print(f"\n[!] {type(error).__name__}: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
