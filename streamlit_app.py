"""Entrada de Streamlit Community Cloud para la muestra documental autorizada."""
import os
from pathlib import Path, PurePosixPath
import runpy
import tempfile
import zipfile
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
DESTINO = Path(tempfile.gettempdir()) / "tsachila-hito11-demo-v1"
with FileLock(str(DESTINO) + ".lock"):
    if not (DESTINO / ".ready").exists():
        DESTINO.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ROOT / "cloud/demo_index.zip") as zf:
            for item in zf.infolist():
                path = PurePosixPath(item.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                    raise ValueError("Ruta inválida en la muestra documental")
            zf.extractall(DESTINO)
        (DESTINO / ".ready").touch()
os.environ["CHROMA_DB_PATH"] = str(DESTINO)
os.environ["PUBLIC_DEPLOYMENT"] = "true"
runpy.run_path(str(ROOT / "INTERFAZ/app.py"), run_name="__main__")
