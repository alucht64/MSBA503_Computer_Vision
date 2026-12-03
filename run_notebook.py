"""Build the teaching notebook from analysis.py and execute every code cell."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ["JUPYTER_CONFIG_DIR"] = str(ROOT / ".jupyter")
os.environ["JUPYTER_DATA_DIR"] = str(ROOT / ".jupyter" / "data")
os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".jupyter" / "runtime")
os.environ["IPYTHONDIR"] = str(ROOT / ".ipython")
os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"

if "--rerun-models" in sys.argv:
    from download_weights import main as download_weights
    download_weights()

import nbformat
from nbclient import NotebookClient

cells = []
kind = None
lines = []


def save_cell():
    if kind is None:
        return
    text = "\n".join(lines).strip()
    if kind == "markdown":
        text = "\n".join(line[2:] if line.startswith("# ") else line[1:] if line.startswith("#") else line
                         for line in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        if "--rerun-models" in sys.argv:
            text = text.replace("RUN_MODELS = False", "RUN_MODELS = True")
        cells.append(nbformat.v4.new_code_cell(text))


for line in (ROOT / "analysis.py").read_text(encoding="utf-8").splitlines():
    if line.startswith("# %%"):
        save_cell()
        lines = []
        kind = "markdown" if "[markdown]" in line else "code"
    else:
        lines.append(line)
save_cell()
notebook = nbformat.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
path = ROOT / "MSBA503_Computer_Vision.ipynb"
nbformat.write(notebook, path)
# Launch the current interpreter directly, avoiding a global kernel installation.
client = NotebookClient(notebook, timeout=900, startup_timeout=90, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
from jupyter_client import KernelManager
client.km = KernelManager(kernel_name="python3")
client.km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
print(f"Executing {path.name} with {sys.executable}", flush=True)
client.on_cell_start = lambda cell, cell_index: print(f"Starting cell {cell_index + 1}/{len(cells)}", flush=True)
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print("Notebook execution finished; all outputs saved.", flush=True)
