"""Orquestación acotada: selección y ejecución de herramientas de solo lectura."""
import re
import unicodedata
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_PREGUNTA = 600


class Estado(TypedDict, total=False):
    pregunta: str
    herramientas: list[str]
    resultados: dict[str, Any]
    errores: list[str]


def seleccionar(pregunta: str) -> list[str]:
    """Las decisiones son locales; la pregunta no se envía a un planificador externo."""
    q = "".join(c for c in unicodedata.normalize("NFD", pregunta.lower())
                if unicodedata.category(c) != "Mn")
    catalogo = re.search(r"\b(planta|plantas|especie|especies|nombre|nombres|identifica|identificar|catalogo)\b", q)
    grafo = re.search(r"\b(relacion\w*|familia\w*|cientific\w*|tsafiqui|camino\w*|conecta\w*|vincul\w*|clasific\w*|asociad\w*|pertenec\w*)\b", q)
    return (["catalogo"] if catalogo else []) + ["documentos"] + (["grafo"] if grafo else [])


def ejecutar(pregunta: str, herramientas: dict[str, Callable[[], Any]]) -> Estado:
    if not pregunta.strip() or len(pregunta) > MAX_PREGUNTA:
        raise ValueError(f"La pregunta debe tener entre 1 y {MAX_PREGUNTA} caracteres.")

    def planificar(estado):
        return {"herramientas": seleccionar(estado["pregunta"]), "resultados": {}, "errores": []}

    def nodo(nombre):
        def llamar(estado):
            resultados, errores = dict(estado["resultados"]), list(estado["errores"])
            try:
                resultados[nombre] = herramientas[nombre]()
            except Exception:
                errores.append(nombre)
            return {"resultados": resultados, "errores": errores}
        return llamar

    def despues_plan(estado):
        return "catalogo" if "catalogo" in estado["herramientas"] else "documentos"

    def despues_documentos(estado):
        return "grafo" if "grafo" in estado["herramientas"] else END

    flujo = StateGraph(Estado)
    flujo.add_node("plan", planificar)
    for nombre in ("catalogo", "documentos", "grafo"):
        flujo.add_node(nombre, nodo(nombre))
    flujo.add_edge(START, "plan")
    flujo.add_conditional_edges("plan", despues_plan, ["catalogo", "documentos"])
    flujo.add_edge("catalogo", "documentos")
    flujo.add_conditional_edges("documentos", despues_documentos, ["grafo", END])
    flujo.add_edge("grafo", END)
    return flujo.compile().invoke({"pregunta": pregunta}, config={"recursion_limit": 6})
