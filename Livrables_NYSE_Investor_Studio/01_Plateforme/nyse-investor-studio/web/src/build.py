"""Assemble web/index.html : orig.html + v2 (données, IA, exports) + v3 (accueil, espaces, design).
Usage : python web/src/build.py   (aucune dépendance externe)"""
import subprocess, sys, pathlib
here = pathlib.Path(__file__).resolve().parent
for s in ("patch_v2.py", "patch_v3.py"):
    subprocess.run([sys.executable, s], cwd=here, check=True)
(here / ".stage2.html").unlink(missing_ok=True)
subprocess.run([sys.executable, "neutral.py"], cwd=here, check=True)
print("OK ->", here.parent / "index.html", "et", here.parent / "dist/index.html")
