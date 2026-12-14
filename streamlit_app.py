"""Entrada de Streamlit Community Cloud para la muestra documental autorizada."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import runpy
import tempfile
import zipfile
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
if not (ROOT / "cloud/fuentes_autorizadas.json").is_file():
    raise RuntimeError("Falta la lista de fuentes autorizadas para la aplicación pública.")
ARCHIVO = ROOT / "cloud/demo_index.zip"
HUELLA = "8e7ea6014fd4f492afc0a99e889661e301d08644799dd043eda52b8d187b1bda"
if hashlib.sha256(ARCHIVO.read_bytes()).hexdigest() != HUELLA:
    raise RuntimeError("La muestra documental no coincide con su huella verificada.")
DESTINO = Path(tempfile.gettempdir()) / f"tsachila-hito11-{HUELLA[:12]}"
with FileLock(str(DESTINO) + ".lock"):
    if not (DESTINO / ".ready").exists():
        DESTINO.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ARCHIVO) as zf:
            for item in zf.infolist():
                path = PurePosixPath(item.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                    raise ValueError("Ruta inválida en la muestra documental")
            zf.extractall(DESTINO)
        (DESTINO / ".ready").touch()
os.environ["CHROMA_DB_PATH"] = str(DESTINO)
os.environ["PUBLIC_DEPLOYMENT"] = "true"
runpy.run_path(str(ROOT / "INTERFAZ/app.py"), run_name="__main__")
