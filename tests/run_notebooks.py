"""Smoke test: run every notebook top to bottom in a temporary copy of its folder.
Cells tagged long, network, api, needs-model, needs-ebook, needs-data, needs-input or fragment are skipped,
so the test runs offline in a few minutes. Usage: python tests/run_notebooks.py [--all]"""
import glob, os, shutil, sys, tempfile, time
import nbformat
from nbclient import NotebookClient
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = set() if "--all" in sys.argv else {"long", "network", "api", "needs-model", "needs-ebook", "needs-data", "needs-input", "fragment"}
failed = []
for path in sorted(glob.glob(os.path.join(ROOT, "*", "*.ipynb"))):
    rel = os.path.relpath(path, ROOT)
    nb = nbformat.read(path, as_version=4)
    skipped = 0
    for c in nb.cells:
        if c.cell_type == "code" and SKIP & set(c.metadata.get("tags", [])):
            c.source = "pass  # skipped by the smoke test"; skipped += 1
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, os.path.basename(os.path.dirname(path)))
        shutil.copytree(os.path.dirname(path), work)
        for f in glob.glob(os.path.join(ROOT, "tests", "fixtures", "*")):
            shutil.copy(f, work)
        t0 = time.time()
        try:
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": work}}).execute()
            print(f"PASS  {rel}  ({time.time() - t0:.0f} s, {skipped} cells skipped)", flush=True)
        except Exception as e:
            msg = str(e).strip().splitlines()
            print(f"FAIL  {rel}: {msg[-1][:160] if msg else e}", flush=True); failed.append(rel)
sys.exit(1 if failed else 0)
