"""Recompute published analyses without downloading assets, training or modifying the release."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .catalog import DOMAINS, load_json, save_json, sha256
from .common import RELEASE, ROOT
from .writing import TEXT_DOMAINS

TEXT = tuple(sorted(TEXT_DOMAINS))
# CSV integers and other identifiers must agree exactly. Permit tolerance on explicit
# decimal or exponential values only. In particular, do not round long integers to IEEE floats.
DECIMAL = re.compile(r"[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[Ee][+-]?\d+)?|\d+[Ee][+-]?\d+)")


def plan():
    from . import counts, genres

    def by_domain(where, names):
        return [f"{where}/{n}.json" for n in names]

    return {
        "pairing": ("audit --output research/origin24/results/audit.json", ["audit.json"]),
        "chronology": ("lineage", ["lineage.json", "collections.csv"]),
        "templates": ("template_history summary", ["template-history.json"]),
        "papers": ("abstract_history summary", ["abstract-history.json"]),
        "books": ("book_history summary", ["book-history.json"]),
        "qa-history": ("qa_history summary", ["qa-history.json"]),
        "qa-additional": ("qa_more summary", ["qa-additional.json"]),
        "qa-cache": ("qa_cache summary", ["qa-cache.json"]),
        "page-history": ("page_history summary", ["period/pages.json"]),
        "period": (
            "period summary",
            ["period/selection.json", "period/eligibility.csv", "period/exclusions.csv"],
        ),
        "period-scores": ("period_eval", ["period/scores.json"]),
        "early-links": ("early_links summary", ["period/early-links.json"]),
        "linked-scores": ("early_links assess", ["period/linked-scores.json"]),
        "historical-outcomes": (
            "historical_outcomes",
            [
                "period/outcomes-archive.csv",
                "period/outcomes-archive-plus.csv",
                "period/outcome-checks.csv",
                "period/outcome-checks.json",
            ],
        ),
        "archive-selection": ("archive_set", ["#archive-text/selection.json"]),
        "archive-supervision": ("archive_supervision", ["#archive-text/index.json"]),
        "archive-reader": (
            "archive_study",
            [
                "archive-text/summary.json",
                "archive-text/field-sensitivity.json",
                *by_domain("@archive-text/calibration", TEXT),
            ],
        ),
        "cue-transfer": (
            "cue_transfer",
            ["cue-transfer/summary.json", *by_domain("cue-transfer", counts.NAMES)],
        ),
        "counts": (
            "counts_study",
            [
                "counts/summary.json",
                *by_domain("@counts/calibration", counts.NAMES),
                *by_domain("counts/detail", (*TEXT, *genres.LABELS)),
            ],
        ),
        "explanation-stability": ("why_study", ["stability.json"]),
        "vintage": ("vintage summary", ["vintage.json"]),
        "chinese-history": ("copy_review inventory", ["zh-provenance.json"]),
        "copy-checks": ("copy_review summary", ["copy-archive/summary.json"]),
        "quality": (
            "compare",
            ["outcomes.csv", "outcomes-extra.csv", "numbers/initial.csv", "numbers/initial-extra.csv"],
        ),
        "anchor-review": (
            "anchor_review summary",
            [
                "numbers/summary.json",
                *[f"numbers/{v}-held.csv" for v in ("initial", "corrected", "extended")],
            ],
        ),
        "translation-ratings": ("translation_study --diagnostics", ["news-translation/diagnostics.json"]),
        "translation-scores": ("translation_study", ["news-translation/summary.json"]),
        "translation-spacing": ("news_space summary", ["news-translation/spacing.json"]),
        "scope": ("study_scope", ["coverage.csv"]),
        "cross": (
            "benchmark",
            ["scores.csv", "macro.json", *by_domain("domains", DOMAINS), *by_domain("@calibration", DOMAINS)],
        ),
        "text": (
            "direct_benchmark",
            [
                "direct-scores.csv",
                "direct-macro.json",
                *by_domain("direct", TEXT),
                *by_domain("@direct-calibration", TEXT),
            ],
        ),
        "length": ("short_study summary", ["short-macro.json", *by_domain("short-text", TEXT)]),
        "peers": ("peers", ["text-peers.json"]),
        "peer-review": ("peer_review", ["peer-review.json"]),
        "bands": ("bands", by_domain("score-bands", ["index", *DOMAINS])),
        "languages": ("language_study", ["languages/by-language.json", "languages/by-script.json"]),
        "routing": ("automatic summary", ["automatic.json"]),
        "collisions": ("collisions", ["collisions.json"]),
        "groups": ("groupcheck", ["group-ranks.json", *by_domain("@group-ranks", DOMAINS)]),
        "uncertainty": ("reliability", ["reliability.json"]),
        "evidence": ("influence summary", ["influence.json"]),
        "cue-probe": ("cue_probe summary", ["evidence/summary.json"]),
        "readers": ("human_ratings --summarize-only", ["human-ratings.json"]),
        "fed": ("fed_ratings summary", ["fed.json"]),
        "boundary": ("boundary_study", ["boundary/readers.json"]),
        "boundary-lengths": ("boundary_lengths summary", ["boundary/lengths.json"]),
        "boundary-stories": ("boundary_story summary", ["boundary/stories.json"]),
        "story-location": ("story_location", ["boundary/location.json", "boundary/positions.json"]),
        "dialogue": ("dialogue summary", ["dialog-ratings.json"]),
        "photo-ratings": ("photo_review ratings", ["rated-photo-review.json"]),
        "photo-origin": ("photo_review summary", ["rated-photo-scores.json"]),
        "preferences": ("preferences", ["preferences.csv", "preferences.json", "judge-controls.json"]),
        "transfer": ("transfer summary", ["rated-transfer.json"]),
        "coauthor": ("coauthor_eval summary", ["coauthor.json"]),
        "runtime": ("portability summary", ["portability.json"]),
        "news-detail": ("public_review checks", ["public-audit/checks.json"]),
        "news-markers": ("news_detail summary", ["public-audit/markers.json"]),
        "revisions": ("draft_study summary", ["drafts/summary.json"]),
        "revision-values": ("revision_values summary", ["drafts/values.json"]),
        "visual": ("vision_study summary", ["visual-scores.json", "visual-outcomes.csv"]),
        "actions": ("agent_study summary", ["actions.json", "actions-outcomes.csv"]),
        "turn-prompts": ("turn_prompt summary", ["turn-prompts.json"]),
        "choice-order": ("order_study summary", ["choice-order.json"]),
        "conference": ("conference_eval summary", by_domain("conference", ["poster", "slide-aesthetics"])),
        "page-detail": ("page_detail summary", ["conference/page-detail.json"]),
        "photos": (
            "photo_guard_eval summary",
            by_domain("photo-review", ("paired", "rated", "unrated", "historical", "synthbuster", "lens")),
        ),
        "photo-reference": ("photo_ranks build", ["@photo-review/archive-ranks.json"]),
        "photo-ranks": ("photo_ranks summary", ["photo-review/archive-ranks.json"]),
        "challenge": (
            "challenge_eval summary",
            ["challenge-scores.csv", "challenge-outcomes.csv", "challenge-summary.json"],
        ),
        "consistency": ("consistency", ["consistency.csv", "consistency.json"]),
        "common-directions": (
            "common_directions",
            ["period/common-directions.json", "period/common-directions.csv", "period/common-cells.csv"],
        ),
        "screening": ("screening", ["screening.json", "screening.csv"]),
        "briefs": ("briefs summary", ["briefs.json"]),
        "grounded": ("grounded_review summary", ["grounded.json"]),
        "code-extra": ("extra_tests summary", ["extra-tests.json"]),
        "code-isolation": ("isolate_calls summary", ["extra-single.json"]),
        "code-grid": ("extra_grid summary", ["extra-grid.json"]),
        "graphics": ("graphic_study summary", ["graphics.json"]),
        "new-text": (
            "transfer_review summary",
            [
                p.relative_to(RELEASE / "results").as_posix()
                for p in sorted((RELEASE / "results/text-transfer/assessment").glob("*.json"))
            ],
        ),
        "matched-review": ("matched review", ["matched/review.json", "matched/review-scores.json"]),
        "matched-counts": ("matched counts", ["matched/counts.json", "matched/counts-scores.json"]),
        "shift-review": ("score_shift review", ["score-shift/review.json"]),
        "shift-counts": ("score_shift counts", ["score-shift/counts.json"]),
        "alerts": ("alert_study", ["text-transfer/alerts.json"]),
        "selection": ("selection_bounds", ["text-transfer/selection.json"]),
        "group-alerts": ("group_alerts", ["group-alerts.json"]),
        "link-access": ("link_study", ["link-access.json"]),
        "leads": ("lead_study", ["leads/ratings.json", "leads/identification.json"]),
        "shift": ("generator_shift", ["text-transfer/paired-shifts.json"]),
        "overlap": ("overlap summary", ["text-transfer/overlap.json"]),
        "service": ("service_study", ["text-transfer/service/summary.json"]),
        "service-trace": ("service_trace", ["text-transfer/service/trace.json"]),
        "form": ("form_study", ["form/report.json"]),
        "catalogue": ("catalogue_study", ["catalogue.json"]),
        "writers": ("writer_study", ["writer/summary.json"]),
        "writer-phrases": ("writer_echo summary", ["writer/echo.json"]),
        "length-budget": ("budget summary", ["text-transfer/budget/summary.json"]),
        "ending": ("ending_study", ["ending/summary.json"]),
        "word-checks": ("word_study", ["word-checks/summary.json"]),
        "cinema": ("cinema", ["cinema/summary.json", "cinema/orders.json", "cinema/transitions.json"]),
        "learner": ("learner_study summary", ["learner/summary.json"]),
        "wordplay": ("puns_study", ["wordplay/ratings.json"]),
        "pun-selection": ("pun_selection", ["wordplay/selection.json"]),
        "indirect": ("indirect_study", ["indirect/interpretations.json"]),
        "support": ("support_human summary", ["support/feedback.json"]),
        "support-choices": ("support_choice summary", ["support/choices.json"]),
        "typicality": (
            "typical_fit",
            [
                "typicality/held.json",
                *by_domain("@typicality/main", DOMAINS),
                *by_domain("@typicality/counts", counts.NAMES),
            ],
        ),
        "typical-transfer": ("typical_study summary", ["typicality/transfer.json"]),
        "typical-limits": ("typical_limits summary", ["typicality/limits.json"]),
        "referents-baseline": ("referent_study baseline", ["referents/baseline.json"]),
        "referents": ("referent_study models", ["referents/models.json"]),
        "counts-alerts": ("counts_alerts", ["counts/alerts.json"]),
        "counts-devices": ("counts_devices summary", ["counts/portability/summary.json"]),
        "placements-fit": ("layout_fit", ["@placements.json"]),
        "placements-later": ("layout_study later", ["conference/layout-check/later.json"]),
        "placements-earlier": ("layout_study earlier", ["conference/layout-check/earlier.json"]),
        "meetings-history": ("meeting_study history", ["meetings/history.json"]),
        "meetings": ("meeting_study results", ["meetings/results.json"]),
        "verse-control": ("verse_control", ["verse/controls.json"]),
        "verse-history": ("verse_study history", ["verse/history.json"]),
        "verse": ("verse_study results", ["verse/results.json"]),
        "verse-fit": ("verse_fit", ["verse/reader.json", "verse/test.json"]),
        "arithmetic-history": ("sum_study history", ["arithmetic/history.json"]),
        "arithmetic": ("sum_study results", ["arithmetic/results.json"]),
        "twins": ("twin_study", ["referents/twins.json"]),
        "choices-baseline": ("choice_study summary baseline", ["choices/baseline.json"]),
        "choices": ("choice_study summary models", ["choices/models.json"]),
        "chorale-boundaries": ("chorale_boundaries study", ["~boundary-check.json"]),
        "chorale-measures": ("chorale_measure", ["~measurements.csv"]),
        "chorale": ("chorale_study", ["~summary.json", "~predictions.csv"]),
        "webpage-baseline": ("gaze_study baseline", ["gaze/baseline.json"]),
        "webpage-gaze": ("gaze_study summary", ["gaze/summary.json"]),
        "poster-votes": ("poster_preference", ["poster-preference/readers.json"]),
        "poster-review": ("poster_judges summary", ["poster-preference/judges.json"]),
        "genres": ("genres_study", ["genres/comparisons.json"]),
        "technical": ("technical_study", ["technical.json"]),
        "movie-published": ("movie_study published", ["movie-opinions/published.json"]),
        "movie-continuous": ("movie_reuse report", ["movie-opinions/continuous.json"]),
        "movie-controlled": ("movie_study controlled", ["movie-opinions/controlled.json"]),
        "movie-detector": ("movie_detector summary", ["movie-opinions/detector.json"]),
        "chart-readers": ("chart_choice_study", ["chart-readers/choices.json"]),
        "team-gaps": ("team_gaps summary", ["teams/gaps.json"]),
        "teams": ("team_study observed", ["teams/cooperation.json"]),
        "team-detection": ("team_study assessment", ["teams/assessment.json"]),
        "news": ("public_review news", ["public-audit/news.json"]),
        "edits": ("public_review edits", ["public-audit/edits.json"]),
        "voice": ("voice_study summary", ["voice.json"]),
        "audio": ("audio_study summary", ["voice-controls.json"]),
        "passages": (
            "passage_study summary",
            ["passages/summary.json", "passages/archives.json", *by_domain("passages", TEXT)],
        ),
        "passage-edits": ("passage_external edits", ["passages/edits.json"]),
        "passage-news": ("passage_external news", ["passages/news.json"]),
        "agreement": ("agreement", ["agreement.json"]),
        "training-contrast": ("supervision_study", ["supervision/summary.json"]),
    }


def outputs(keys):
    def output(k):
        for tag, folder in (("@", "model"), ("#", "data"), ("~", "music")):
            if k.startswith(tag):
                return Path(folder) / k[1:]
        return Path("results") / k

    return [output(k) for k in keys]


def availability(root=RELEASE):
    """Report which expected outputs are present. Input files are checked during each analysis."""
    return {
        k: bool(files) and all((root / n).is_file() for n in outputs(files))
        for k, (_, files) in plan().items()
    }


def compare(a, b, field="", csv_mode=False):
    """Check every cell. Only floats within a small absolute or relative tolerance are numerical matches."""
    if type(a) is dict and type(b) is dict:
        if a.keys() != b.keys():
            raise ValueError(field + " fields")
        return max((compare(v, b[k], f"{field}.{k}", csv_mode) for k, v in a.items()), default=0.0)
    if type(a) is list and type(b) is list:
        if len(a) != len(b):
            raise ValueError(field + " length")
        return max(
            (compare(x, y, f"{field}[{i}]", csv_mode) for i, (x, y) in enumerate(zip(a, b, strict=True))),
            default=0.0,
        )
    if a == b and type(a) is type(b):
        return 0.0
    if csv_mode and type(a) is type(b) is str:
        if not (DECIMAL.fullmatch(a) and DECIMAL.fullmatch(b)):
            raise ValueError(field + " content")
        a, b = float(a), float(b)
    if (
        type(a) is type(b) is float
        and math.isfinite(a)
        and math.isfinite(b)
        and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)
    ):
        return abs(a - b)
    raise ValueError(field + " value")


def validate(original, actual):
    if not actual.is_file():
        raise ValueError("Missing output")
    if sha256(original) == sha256(actual):
        return "identical", 0.0
    if original.suffix == ".csv":
        with (
            original.open(encoding="utf-8-sig", newline="") as a,
            actual.open(encoding="utf-8-sig", newline="") as b,
        ):
            delta = compare(list(csv.reader(a)), list(csv.reader(b)), csv_mode=True)
    else:
        delta = compare(load_json(original), load_json(actual))
    return "numeric", delta


def one(label, work, env, keep):
    command, files = plan()[label]
    if not files:
        raise ValueError("No report files")
    names = outputs(files)
    local = work / "research/origin24"
    if not all((RELEASE / n).is_file() for n in names):
        raise ValueError("Incomplete release")
    for n in names:
        # A successful command must actually recreate the requested outputs.
        target = (local / n).resolve()
        if not target.is_relative_to(local) or local.is_relative_to(RELEASE):
            raise ValueError("Expected an isolated workspace")
        target.unlink()
    record = {"files": len(names), "identical": 0, "numeric": 0, "differences": [], "max_difference": 0.0}
    try:
        job = subprocess.run(
            [sys.executable, "-m", "turingbench.origin." + command.split()[0], *command.split()[1:]],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            env=env,
            cwd=work,
            check=False,
        )
        if job.returncode:
            print(job.stdout[-1500:], flush=True)
            raise ValueError("Analysis exited with code " + str(job.returncode))
        for n in names:
            try:
                status, delta = validate(RELEASE / n, local / n)
                record[status] += 1
                record["max_difference"] = max(record["max_difference"], delta)
            except ValueError as e:
                record["differences"].append([n.as_posix(), str(e)])
            if keep and (local / n).is_file():
                dest = keep / n
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local / n, dest)
    finally:
        # Each subsequent analysis consumes the same frozen calibration and references.
        for n in names:
            shutil.copyfile(RELEASE / n, local / n)
    return record


def run(labels, keep=None):
    import numpy
    import scipy

    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Choose unique analyses")
    if keep:
        keep = keep.resolve()
        if keep.is_relative_to(RELEASE.resolve()):
            raise ValueError("Use an output directory outside the study")
        keep.mkdir(parents=True, exist_ok=False)
    info = dict(
        python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, analyses={}
    )
    failed = []
    with tempfile.TemporaryDirectory(prefix="origin-recompute-") as directory:
        work = Path(directory).resolve()
        if work.is_relative_to(RELEASE.resolve()):
            raise ValueError("Choose another temporary directory")
        local = work / "research/origin24"
        for part in ("model", "data", "sources", "results", "sft", "music"):
            shutil.copytree(RELEASE / part, local / part)
        article = Path("02_questions/writing/personal-essay/public")
        for src in (ROOT / article).glob("pub-*/record.json"):
            dst = work / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        (work / "01_domains").mkdir()
        for fmt in ("csv", "xlsx"):
            rel = f"01_domains/domains.{fmt}"
            shutil.copyfile(ROOT / rel, work / rel)
        env = {
            **os.environ,
            "TB_ROOT": str(work),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUTF8": "1",
            "PYTHONPATH": str(ROOT / "src"),
        }
        for label in labels:
            print("Recomputing", label, flush=True)
            try:
                result = one(label, work, env, keep)
            except ValueError as e:
                result = {"differences": [["analysis", str(e)]]}
            info["analyses"][label] = result
            if result["differences"]:
                print("Differences", label, result["differences"][:3], flush=True)
                failed.append(label)
            if keep:
                save_json(keep / "verification.json", info)
    if failed:
        raise ValueError("Review differences in " + ", ".join(failed))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Offline statistical replay, preserving all published artifacts")
    p.add_argument("analyses", nargs="*", help="Default: all")
    p.add_argument("--list", action="store_true")
    p.add_argument("--output", type=Path, help="Keep results in a new directory outside the study")
    p.add_argument(
        "--available",
        action="store_true",
        help="Only compare analyses with all expected outputs present. Report omissions. Default requires all.",
    )
    a = p.parse_args()
    ready = availability()
    if a.available and (a.list or a.analyses):
        p.error("Use --available alone or with --output.")
    if a.list:
        for name, (job, files) in plan().items():
            print(name, len(files), job, "[present]" if ready[name] else "[missing]")
    else:
        if set(a.analyses) - plan().keys():
            p.error("Unknown analysis. Use --list.")
        labels = a.analyses or list(plan())
        skipped = []
        if a.available:
            skipped = [k for k in labels if not ready[k]]
            labels = [k for k in labels if ready[k]]
            if not labels:
                p.error("No analyses have all expected outputs.")
            if skipped:
                print("Absent outputs, not verified:", *skipped, file=sys.stderr)
        res = run(labels, a.output)
        if a.available:
            res["not_verified"] = skipped
            if a.output:
                save_json(a.output / "verification.json", res)
        print(json.dumps(res, indent=2))
