"""Sequential, inspectable commands for a fresh rebuild outside the published snapshot."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .catalog import STUDIES, load_json, save_json, sha256
from .common import RELEASE, ROOT

BASES = "labse q25 q4 phi qvl student ministral clip dino"


def generate(study, m, steps):
    name = m if study == "text" else f"{m}-{study}" if study in ("zh", "social") else f"{study}-{m}"
    extra = " --all" if study in ("chart", "ui", "qa", "code") else ""
    if m == "phi":
        extra += " --split test external"
    if study == "qa":
        extra += " --split test"
    return f"generate {m} work/{name}.jsonl --input work/{study}-cases.jsonl.gz --max-batches {steps}{extra}"


def challenge_steps():
    for m in ("qwen9", "glm9", "ministral14"):
        for flag in ("", " --graphics", " --grounded", " --text-transfer"):
            yield "challenge_generate " + m + flag + (" --slots 6" if m == "ministral14" else "")


def steps():
    return {
        "fetch": [
            f"fetch --all-data --model {BASES}",
            "challenge_files",
            "challenge_files --unpack-windows-runtime",
        ],
        "verify": [
            f"fetch --all-data --model {BASES} --verify",
            "challenge_files qwen9 glm9 ministral14 windows-server windows-cudart --verify",
        ],
        "access": [
            "navigation",
            "workflows",
            "games",
            "turntaking extract",
            "turntaking predict",
            "turntaking pair",
            "saves",
        ],
        "resume": ["resume_archive", "resume_study", "resume_gate"],
        "visual": [
            "design",
            "charts prepare",
            "webdesign prepare",
            *(
                generate(domain, m, 7 if domain == "ui" else 32)
                for m in ("q4", "q25")
                for domain in ("chart", "ui")
            ),
            "charts render",
            "webdesign render",
            "editing boards",
            "editing films",
            "editing prelinger",
            "editing travel",
            "editing build",
        ],
        "media": [
            "speech",
            "speech --complete-test",
            "pictures tiny",
            "verify_tiny",
            "tiny_remainders",
            "tiny_luma",
            "pictures coco",
            "pictures paired",
            "pictures merge",
        ],
        "words": [
            "samples_text",
            "samples_zh",
            "social_zh",
            "join_text audit",
            *(
                generate(study, m, n)
                for m, n in (("q25", 36), ("q4", 20), ("phi", 16))
                for study in ("text", "zh", "social")
            ),
            "join_text make",
            "abstracts",
            "abstract_history collect",
            "qa prepare",
            generate("qa", "q4", 16),
            "qa assemble",
            "semantic text",
            "semantic abstracts",
            "semantic qa",
        ],
        "code": [
            "programs prepare",
            "programs references",
            generate("code", "q4", 16),
            generate("code", "q25", 18),
            "programs evaluate",
        ],
        "paired": [
            "stress",
            "pack " + " ".join(STUDIES),
            "audit --output build/research/origin24/results/audit.json",
            "lineage",
            "book_history collect",
            "qa_history collect",
            "qa_more collect",
            "qa_cache collect",
            "period_sources collect",
            "page_history collect",
            "page_history summary",
            "vintage collect",
            "zh_history dialogues",
            "zh_history ads",
            "template_history collect",
            "anchor_review primary",
            "compare",
            "study_scope",
            "roundtrip",
            "roundtrip_media",
            "readable export",
            "open_pairs export",
        ],
        "references": [
            "fit",
            "fragments",
            "train_routes text",
            "train_routes photo-inputs",
            "train_routes image",
            "automatic text",
            "automatic image",
        ],
        "readers": [
            "human_ratings",
            "dialogue extract",
            "dialogue summary",
            "fed_ratings extract",
            "fed_ratings summary",
            "coauthor extract",
            "coauthor prepare",
            "realism",
            "photo_review crossed",
            "photo_review ratings",
        ],
        "cross": [
            "finetune --publish",
            "predictions",
            "benchmark",
            "template_history summary",
            "automatic infer",
            "automatic summary",
            "transfer lora",
            "coauthor_eval lora",
            "photo_review infer",
            "photo_review summary",
            "influence infer",
            "influence summary",
            "collisions",
        ],
        "direct": [
            "finetune --direct --publish --rank 16 --lr .0001 --batch 6 --accumulate 10 --cap 2000 --dev-cap 96",
            "direct_eval",
            "direct_benchmark",
            "abstract_history summary",
            "book_history summary",
            "vintage summary",
            "copy_review inventory",
            "copy_review lora",
            "copy_review direct",
            "copy_review summary",
            "transfer direct",
            "transfer summary",
            "coauthor_eval direct",
            "coauthor_eval summary",
            "reliability",
            "groupcheck",
        ],
        "review": [
            "short_inputs prepare",
            "short_inputs infer",
            "short_study calibrate",
            "short_study summary",
            "peers",
            "bands",
            "refit_check",
            "portability lora",
            "portability direct",
            "portability lora --device cuda",
            "portability direct --device cuda",
            "portability summary",
        ],
        "judges": [
            *(
                f"blind {judge}{opt}"
                for judge in ("phi", "ministral", "qvl")
                for opt in ("", " --control same", " --control unrelated")
                if not (judge == "qvl" and "unrelated" in opt)
            ),
            "preferences",
        ],
        "sequences": [
            "vision_tasks design",
            "vision_tasks editing",
            "vision_generate qvl",
            "vision_generate ministral",
            "vision_study package",
            "vision_study infer",
            "vision_study summary",
            "agent_inputs static",
            "agent_inputs titles",
            "agent_policy all --model q4",
            "agent_policy all --model phi",
            "agent_study package",
            "agent_study infer",
            "agent_study summary",
        ],
        "turn-prompts": [
            "turn_prompt q25",
            "turn_prompt q4",
            "turn_prompt phi",
            "turn_prompt package",
            "turn_prompt summary",
        ],
        "choice-order": [
            "order_study q4",
            "order_study phi",
            "order_study package",
            "order_study summary",
        ],
        "conference": [
            "conference",
            "conference_design prepare",
            "conference_design qvl",
            "conference_design ministral",
            "conference_eval infer",
            "conference_eval summary",
            "page_detail prepare",
            "page_detail summary",
        ],
        "placements": [
            "earlier_pages",
            "conference_design prepare --earlier",
            "layout_fit",
            "layout_study later",
            "conference_design qvl --earlier",
            "conference_design ministral --earlier",
            "layout_study earlier",
        ],
        "photos": [
            "photo_inputs prepare",
            "photo_inputs dino",
            "photo_inputs clip",
            "photo_fit fit",
            "photo_fit export",
            "photo_guard_eval infer",
            "photo_guard_eval summary",
            "photo_ranks build",
            "photo_ranks summary",
        ],
        "challenge": [
            "grounded prepare",
            "text_transfer",
            *challenge_steps(),
            "challenge_pack merge",
            "challenge_pack code",
            "extra_tests evaluate",
            "extra_tests summary",
            "isolate_calls evaluate",
            "isolate_calls summary",
            "extra_grid evaluate",
            "extra_grid summary",
            "challenge_pack texts --threads 6",
            "challenge_pack export",
            "anchor_review held",
            "anchor_review summary",
            "challenge_eval lora",
            "challenge_eval direct",
            "challenge_eval summary",
            "consistency",
            "briefs prepare",
            "briefs summary",
            "grounded_review package",
            "grounded_review summary",
        ],
        "graphics": [
            *(
                f"graphic_inputs {s}"
                for s in ("human", "q4", "q25", "qwen9", "glm9", "ministral14", "package")
            ),
            "graphic_study infer",
            "graphic_study summary",
            *(f"link_access {s}" for s in ("human", "q4", "q25", "glm9", "qwen9", "ministral14", "package")),
            "link_study",
        ],
        "additional": [
            "transfer_cases",
            "numeric_cards",
            "transfer_review prepare",
            "transfer_review lora",
            "transfer_review direct",
            "transfer_review summary",
            "qa_history summary",
            "qa_more summary",
            "qa_cache summary",
            "screening",
            "peer_review",
            "generator_shift",
            "language_study",
            "alert_study",
            "selection_bounds",
            "score_shift review",
            "matched review",
            "group_alerts",
            "overlap prepare",
            "overlap summary",
        ],
        "service": [
            "service_inputs prepare",
            "challenge_generate qwen9 --service",
            "challenge_generate glm9 --service",
            "challenge_generate ministral14 --service --slots 6",
            "service_inputs package",
            "service_inputs infer",
            "service_study",
            "service_trace",
        ],
        "form": ["form_fit", "form_study"],
        "catalogue": [
            "catalogue_inputs prepare",
            "challenge_generate qwen9 --catalogue",
            "challenge_generate glm9 --catalogue",
            "challenge_generate ministral14 --catalogue --slots 6",
            "catalogue_inputs package",
            "catalogue_study",
        ],
        "boundary": [
            "boundary",
            "boundary_study",
            "boundary_lengths extract",
            "boundary_lengths summary",
            "boundary_story prepare",
            "boundary_story infer",
            "boundary_story summary",
            "story_location",
        ],
        "news-translation": [
            "news_translation",
            "translation_study --diagnostics",
            "translation_inputs prepare",
            "translation_inputs infer",
            "translation_study",
            "news_space prepare",
            "news_space infer",
            "news_space summary",
        ],
        "writers": [
            "writer_source",
            "challenge_generate qwen9 --writers",
            "challenge_generate glm9 --writers",
            "challenge_generate ministral14 --writers --slots 6",
            "writer_inputs package",
            "writer_inputs infer",
            "writer_study",
            "writer_echo package",
            "writer_echo summary",
        ],
        "length-budget": [
            "budget qwen9",
            "budget glm9",
            "budget ministral14",
            "budget prepare",
            "budget infer",
            "budget summary",
        ],
        "word-checks": [
            "word_inputs prepare",
            "word_inputs infer",
            "word_study",
        ],
        "cinema": ["cinema_inputs", "cinema"],
        "learner": [
            "learner_inputs prepare",
            "learner_inputs infer",
            "learner_study collect",
            "learner_study summary",
        ],
        "indirect": [
            "indirect prepare",
            "indirect q25",
            "indirect q4",
            "indirect phi",
            "indirect_study",
        ],
        "support": [
            "support_human prepare",
            "support_human summary",
            "support_choice q25",
            "support_choice q4",
            "support_choice phi",
            "support_choice summary",
        ],
        "referents": [
            "referents",
            "referent_study baseline",
            "referent_tasks q25",
            "referent_tasks q4",
            "referent_tasks phi",
            "referent_study models",
        ],
        "meetings": [
            "meeting_archive",
            "meeting_study history",
            "meeting_tasks q25",
            "meeting_tasks q4",
            "meeting_tasks phi",
            "meeting_study results",
        ],
        "verse": [
            "verse_archive prepare",
            "verse_study history",
            "challenge_generate qwen9 --verse",
            "challenge_generate glm9 --verse",
            "challenge_generate ministral14 --verse --slots 6",
            "verse_archive package",
            "verse_study results",
            "verse_fit",
            "verse_control",
            "verse_page",
        ],
        "arithmetic": [
            "sum_archive prepare",
            "sum_study history",
            "challenge_generate qwen9 --arithmetic",
            "challenge_generate glm9 --arithmetic",
            "challenge_generate ministral14 --arithmetic --slots 6",
            "sum_archive package",
            "sum_study results",
        ],
        "twins": [
            "twins",
            "twin_tasks q25",
            "twin_tasks q4",
            "twin_tasks phi",
            "twin_study",
        ],
        "choices": [
            "choice_tasks prepare",
            "choice_study aggregate baseline",
            "choice_study summary baseline",
            "choice_tasks q25",
            "choice_tasks q4",
            "choice_tasks phi",
            "choice_study aggregate models",
            "choice_study summary models",
        ],
        "chorale": [
            "chorale_archive",
            "chorale_measure",
            "chorale_study",
            "chorale_boundaries context",
            "chorale_boundaries study",
            "chorale_listen",
        ],
        "webpage-gaze": [
            "gaze_archive",
            "gaze_study baseline",
            "gaze_predict qvl",
            "gaze_predict ministral",
            "gaze_study summary",
        ],
        "poster-preference": [
            "poster_archive",
            "poster_votes",
            "poster_preference",
            "poster_judges qvl",
            "poster_judges ministral",
            "poster_judges summary",
        ],
        "genres": [
            "genres_cache",
            "genres_history books news poetry recipes reviews reddit",
            "genres_build collect",
            "genres_build separate",
            "genres_build publish",
            "genres_study",
        ],
        "wordplay": [
            "puns",
            "puns_study",
            "pun_choice q25",
            "pun_choice q4",
            "pun_choice phi",
            "pun_selection",
        ],
        "chart-readers": [
            "chart_readers",
            "chart_choice q25",
            "chart_choice q4",
            "chart_choice phi",
            "chart_choice_study",
        ],
        "teams": [
            "teams",
            "team_responses",
            "team_study observed",
            "team_scores",
            "team_study assessment",
            "team_gaps prepare",
            "team_gaps infer",
            "team_gaps summary",
        ],
        "ending": [
            "ending_inputs prepare",
            "ending_inputs infer --threads 6",
            "ending_study",
        ],
        "public": [
            "public_text news",
            "public_text edits",
            "public_score prepare",
            "public_review checks",
            "public_score infer",
            "public_review edits",
            "public_review news",
            "news_detail prepare",
            "news_detail summary",
            "leads assemble",
            "leads prepare",
            "leads infer",
            "lead_study",
        ],
        "revisions": [
            "drafts",
            "challenge_generate qwen9 --revisions",
            "challenge_generate glm9 --revisions",
            "challenge_generate ministral14 --revisions --slots 6",
            "draft_study package",
            "draft_study infer",
            "draft_study summary",
        ],
        "voice": [
            "voice_archive",
            "voice_inputs prepare",
            "voice_inputs package",
            "voice_study infer",
            "voice_study summary",
            "audio_inputs",
            "audio_study infer",
            "audio_study summary",
        ],
        "evidence": [
            "cue_probe base table",
            "cue_probe trained table",
            "cue_probe base direct",
            "cue_probe trained direct",
            "cue_probe summary",
        ],
        "passages": [
            "passage_train",
            "finetune --passages --publish --rank 16 --lr .0001 --batch 12 --accumulate 5 --cap 3000 --dev-cap 128",
            "passage_inputs prepare",
            "passage_inputs infer",
            "passage_study calibrate",
            "passage_study summary",
            "passage_external edits",
            "passage_external news",
            "agreement",
            "export_sft build",
            "export_sft match-private",
        ],
        "period": [
            "period_sources summary",
            "period summary",
            "period_eval",
            "early_links collect",
            "early_links summary",
            "early_links assess",
            "historical_outcomes",
            "common_directions",
        ],
        "archive-text": [
            "archive_fit prepare",
            "archive_supervision",
            "archive_inputs prepare",
            "archive_fit train",
            "archive_supervision --verify --trained --match-private",
            "archive_inputs control",
            "archive_inputs infer",
            "archive_study",
        ],
        "technical": ["technical", "technical_study"],
        "counts": [
            "counts_fit",
            "counts_fit --verify",
            "cue_transfer",
            "counts_infer --inspect",
            "counts_train",
            "counts_infer",
            "counts_study",
            "score_shift counts",
            "matched counts",
            "counts_check",
            "counts_alerts",
            "counts_devices cpu",
            "counts_devices cuda",
            "counts_devices summary",
        ],
        "movie-opinions": [
            "movie_archive",
            "movie_words",
            "movie_comparisons published",
            "movie_study published",
            "movie_reuse prepare",
            "movie_reuse report",
            "challenge_generate qwen9 --movie",
            "challenge_generate glm9 --movie",
            "challenge_generate ministral14 --movie --slots 6",
            "movie_comparisons controlled",
            "movie_study controlled",
            "movie_detector package",
            "movie_detector review",
            "movie_detector counts",
            "movie_detector summary",
        ],
        "training-contrast": [
            "supervision infer direct evidence 743359",
            "supervision train direct constant 743359",
            "supervision infer direct constant 743359",
            "supervision infer table evidence 743359",
            "supervision train table constant 743359",
            "supervision infer table constant 743359",
            "supervision train direct evidence 117731",
            "supervision infer direct evidence 117731",
            "supervision train direct constant 117731",
            "supervision infer direct constant 117731",
            "supervision train table evidence 117731",
            "supervision infer table evidence 117731",
            "supervision train table constant 117731",
            "supervision infer table constant 117731",
            "supervision_study",
            "why_study",
        ],
        "typicality": [
            "typical_fit",
            "typical_study collect",
            "typical_study summary",
            "typical_limits collect",
            "typical_limits summary",
        ],
        "viewer": ["glossary", "field_guide", "explorer", "counts_board"],
    }


def select(start=None, stop=None):
    """Inclusive range. A whole phase or a single numbered command can be a boundary."""
    jobs = {f"{phase}.{n:02}": cmd for phase, batch in steps().items() for n, cmd in enumerate(batch, 1)}
    names = list(jobs)

    def index(arg, first):
        if not arg:
            return 0 if first else len(names) - 1
        matches = [i for i, k in enumerate(names) if k == arg or k.partition(".")[0] == arg]
        if not matches:
            raise ValueError(f"Unknown step {arg!r}. See workflow plan.")
        return matches[0 if first else -1]

    lo, hi = index(start, True), index(stop, False)
    if hi < lo:
        raise ValueError("Stop precedes start")
    return {k: jobs[k] for k in names[lo : hi + 1]}


def inputs():
    yield ROOT / "01_domains/domains.csv"
    yield ROOT / "01_domains/domains.xlsx"
    for path in sorted((ROOT / "02_questions/writing/personal-essay/public").glob("pub-*/reference.txt")):
        yield path
        yield path.parent / "record.json"
    # cifar-anchors is an output, recreated from the original CIFAR-10 bytes.
    for name in (
        "collections.csv",
        "books.jsonl.gz",
        "book-catalog.json",
        "book-rights.jsonl.gz",
        "book-editions.json",
        "archive-headers.json",
        "models.json",
        "challenge.json",
        "files.jsonl.gz",
    ):
        yield RELEASE / "sources" / name


def initialize(folder):
    folder = folder.resolve()
    if folder.is_relative_to(ROOT) or ROOT.is_relative_to(folder):
        raise ValueError("Use a separate scratch directory outside the checkout")
    build = folder / "build"
    state = folder / "origin24-inputs.json"
    files = {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs()}
    if state.exists():
        if load_json(state) != files:
            raise ValueError("Study inputs changed. Use a fresh workspace.")
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("Start in an empty scratch directory or resume an Origin24 workspace")
    folder.mkdir(parents=True, exist_ok=True)
    if not state.exists():
        save_json(state, files)
    for name in [
        "work",
        "logs",
        "origin",
        "models",
        "raw",
        "build/01_domains",
        *(f"build/research/origin24/{s}" for s in ("sources", "data", "model", "results")),
    ]:
        target = (folder / name).resolve()
        if not target.is_relative_to(folder):
            raise ValueError("Unexpected workspace folder")
        target.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        dst = (build / name).resolve()
        if not dst.is_relative_to(build):
            raise ValueError("Unexpected input folder")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dst)
        if sha256(dst) != digest:
            raise ValueError(f"Workspace input changed: {name}")
    return build


def environment(build):
    env = dict(os.environ)
    env.pop("TB_STUDENT", None)
    return {
        **env,
        "TB_ROOT": str(build),
        "TB_MODELS": str(build.parent / "models"),
        "HF_HUB_OFFLINE": "1",
        "HF_DEACTIVATE_ASYNC_LOAD": env.get("HF_DEACTIVATE_ASYNC_LOAD", "1"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "4",
        "PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.75",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
    }


def run(folder, tasks):
    env = environment(initialize(folder))
    for label, spec in tasks.items():
        print(label, spec, flush=True)
        module, *args = spec.split()
        logfile = folder / "logs" / (label + "-" + module + ".txt")
        with logfile.open("ab") as stream:
            # Windows VRAM fragmentation can be avoided by starting a fresh process
            # every few batches. Only resume a scheduled exit that wrote new rows.
            while True:
                target = folder / args[1] if module == "generate" else None
                size = target.stat().st_size if target and target.exists() else 0
                cmd = [sys.executable, "-u", "-m", "turingbench.origin." + module, *args]
                job = subprocess.run(
                    cmd, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
                )
                if job.returncode == 0:
                    break
                if job.returncode == 75 and target and target.is_file() and target.stat().st_size > size:
                    continue
                raise SystemExit(f"Stopped at {label}, exit {job.returncode}. See {logfile}")
    print("Completed", len(tasks), "steps in", folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run"))
    p.add_argument("--workspace", type=Path, help="Empty folder outside checkout, or previous Origin24 build")
    p.add_argument("--start", help="First phase or command ID (inclusive)")
    p.add_argument("--stop", help="Last phase or command ID (inclusive)")
    args = p.parse_args()
    try:
        tasks = select(args.start, args.stop)
        if args.action == "plan":
            for label, cmd in tasks.items():
                print(label.ljust(18), "python -m turingbench.origin." + cmd)
        elif args.workspace:
            run(args.workspace.resolve(), tasks)
        else:
            p.error("run requires --workspace PATH")
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
