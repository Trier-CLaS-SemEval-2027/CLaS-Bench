#!/usr/bin/env python3
"""Unpack the result archives embedded in a saved notebook (cells 12/14 of run_quality.ipynb) on your own computer.

    python3 extract_bundle.py                       # reads run_quality.ipynb, writes results_local/
    python3 extract_bundle.py my.ipynb out_folder

Only works after the notebook was SAVED (Cmd+S) with the cell outputs in it.
"""
import base64, io, json, sys, tarfile

nb_path = sys.argv[1] if len(sys.argv) > 1 else "run_quality.ipynb"
out = sys.argv[2] if len(sys.argv) > 2 else "results_local"
nb = json.load(open(nb_path, encoding="utf-8"))
n = 0
for cell in nb["cells"]:
    for o in cell.get("outputs", []):
        data = o.get("data", {}).get("application/gzip")
        if not data:
            continue
        b64 = "".join(data) if isinstance(data, list) else data
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tar:
            names = tar.getnames()
            assert all(not m.startswith("/") and ".." not in m.split("/") for m in names), "unsafe path in archive"
            tar.extractall(out)
        n += 1
        print(f"✓ archive {n}: {len(names)} files -> {out}/")
if not n:
    sys.exit("No embedded archive found. Run the save cell, press Cmd+S in VS Code, then try again.")
