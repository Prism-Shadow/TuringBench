from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from turingbench.packages import export, validate

p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
p.add_argument("--preview", action="store_true")
p.add_argument("--data-url")
p.add_argument("--commit")
p.add_argument("--author", default="TuringBench contributors")
a = p.parse_args()
export(Path(__file__).resolve().parents[1] / "tasks", a.output, data_url=a.data_url,
       commit=a.commit, author=a.author, preview=a.preview)
print(json.dumps(validate(a.output), ensure_ascii=False))
