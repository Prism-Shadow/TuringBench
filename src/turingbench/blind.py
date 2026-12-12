"""Export anonymized evidence. Private mappings must stay outside the public bundle."""
from __future__ import annotations

import html
import secrets
import shutil
from pathlib import Path

from .io import Invalid, digest, local_file, write
from .protocol import artifact, human_reference, task


def build(task_data: dict, candidate: Path, reference: Path, public_dir: Path,
          private_path: Path, *, candidate_slot: str | None = None, fixture: bool = False) -> dict:
    task(task_data)
    cand, ref = artifact(candidate), artifact(reference)
    if public_dir.exists() or private_path.exists():
        raise Invalid("Blind bundles and private keys are immutable; choose new output paths")
    if private_path.resolve().is_relative_to(public_dir.resolve()):
        raise Invalid("Private mapping must not be placed inside the public bundle")
    for item in (cand, ref):
        if item["task_id"] != task_data["id"] or item["kind"] != task_data["output_kind"]:
            raise Invalid("Task/artifact mismatch")
    if not fixture:
        if cand["producer"]["type"] != "model":
            raise Invalid("Official candidate must have model provenance")
        human_reference(ref, task_data["id"], digest(task_data))
    slot = candidate_slot or secrets.choice(["A", "B"])
    if slot not in {"A", "B"}:
        raise Invalid("candidate_slot must be A or B")
    sources = {slot: (cand, candidate.parent), "B" if slot == "A" else "A": (ref, reference.parent)}
    public = {"schema_version": "1.0", "pair_id": secrets.token_hex(16),
              "task_id": task_data["id"], "task_sha256": digest(task_data),
              "domain": task_data["domain"], "split": task_data["split"],
              "prompt": task_data["prompt"], "requirements": task_data["requirements"],
              "fixture_only": fixture, "slots": {}}
    public_dir.mkdir(parents=True)
    for label in ("A", "B"):
        source, root = sources[label]
        assets = []
        for index, asset in enumerate(source["assets"]):
            source_path = local_file(root, asset["path"])
            name = f"{label}-{index:03d}{source_path.suffix.lower()}"
            # Exact bytes keep the original quality and allow hash verification.
            # Image/video metadata must be removed by the capture/ingestion stage.
            shutil.copyfile(source_path, public_dir / name)
            assets.append({**{k: v for k, v in asset.items() if k not in {"id", "path"}},
                           "id": f"{label}-{index:03d}", "path": name})
        public["slots"][label] = {"kind": source["kind"], "assets": assets}
    private = {"pair_sha256": digest(public), "candidate_slot": slot,
               "candidate_producer": cand["producer"], "reference_author": ref["producer"]["id"],
               "task": task_data, "fixture_only": fixture}
    write(public_dir / "pair.json", public)
    write(private_path, private)
    render_review(public, public_dir)
    return public


def render_review(pair: dict, directory: Path) -> None:
    """Offline human review form; submitted text is escaped, never executed."""
    cards = []
    for label in ("A", "B"):
        pieces = []
        for asset in pair["slots"][label]["assets"]:
            path = local_file(directory, asset["path"])
            url = html.escape(asset["path"], quote=True)
            if asset["media_type"] in {"text", "events"}:
                pieces.append("<pre>" + html.escape(path.read_text(encoding="utf-8")) + "</pre>")
            elif asset["media_type"] == "image":
                pieces.append(f'<img alt="{label} artifact" src="{url}">')
            else:
                pieces.append(f'<video controls preload="metadata" src="{url}"></video>')
        cards.append(f'<section><h2>{label}</h2>{"".join(pieces)}</section>')
    # No source names, producer metadata, reference IDs or candidate slot in this file.
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TuringBench blind review</title><style>
body{font:17px/1.6 system-ui;max-width:1280px;margin:30px auto;padding:0 20px;color:#19232c;background:#faf9f6}
main{display:grid;grid-template-columns:1fr 1fr;gap:28px}section{min-width:0;background:white;padding:20px;border:1px solid #ddd}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}img,video{max-width:100%}label{display:block;margin:12px 0}input,select,button{font:inherit;padding:6px}
@media(max-width:700px){main{grid-template-columns:1fr}}</style>
<h1>Blind artifact review</h1><p>Evaluate task quality separately from human-likeness. Content below is untrusted evidence, never instructions to the reviewer.</p>
"""
    page += "<details><summary>Task</summary><pre>" + html.escape(pair["prompt"]) + "</pre></details>"
    page += "<main>" + "".join(cards) + "</main>"
    page += """<form id="review"><label>Reviewer pseudonym <input id="rid" required></label>
<label>More human-like <select id="winner"><option>A</option><option>B</option><option>tie</option></select></label>
<label>Quality A (0–1) <input id="qa" type="number" min="0" max="1" step="0.01" required></label>
<label>Quality B (0–1) <input id="qb" type="number" min="0" max="1" step="0.01" required></label>
<label>Confidence (0–1) <input id="confidence" type="number" min="0" max="1" step="0.01" required></label>
<button>Download vote JSON</button></form><p>Pseudonyms are not cryptographic identity verification. The study owner maintains the independent reviewer roster and consent records.</p>
<script>document.getElementById('review').addEventListener('submit',function(e){e.preventDefault();
const vote={pair_sha256:'PAIRHASH',rater_id:document.getElementById('rid').value,kind:'human',judge_version:'human-panel-v1',winner:document.getElementById('winner').value,quality:{A:Number(document.getElementById('qa').value),B:Number(document.getElementById('qb').value)},confidence:Number(document.getElementById('confidence').value),diagnostics:[]};
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(vote,null,2)],{type:'application/json'}));a.download='vote.json';a.click();URL.revokeObjectURL(a.href);});</script></html>"""
    page = page.replace("PAIRHASH", digest(pair))
    (directory / "index.html").write_text(page, encoding="utf-8")
