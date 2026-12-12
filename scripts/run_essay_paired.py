"""Freeze and run the bounded Q v3 regression and independent paired essay pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import secrets
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import essay_discriminator as discriminator, essay_generator as generator, essay_fact_check as quality
from turingbench.essay_data import METRIC, bounds, extract, present
from turingbench.essay_discriminator import frozen, immutable, stamp
from turingbench.essay_quality import _call, spec
from turingbench.io import Invalid, digest, read, sha256
from turingbench.model_api import Provider


RUN = ROOT / "outputs/essay-paired-003"
PREVIOUS = ROOT / "outputs/essay-quality-002"
CARDS = ROOT / "03_curation/collections/essay-paired-003/sources.json"
SNAPSHOTS = {"mill": "t.html", "exhibit": "r.html", "path": "y.html"}
CODE = [Path(__file__), *[ROOT / "src/turingbench" / (name + ".py") for name in
        ["essay_fact_check", "essay_quality", "essay_generator", "essay_discriminator", "essay_data", "model_api", "io", "__init__"]]]


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in CODE}


def conditions(card, length):
    return {"instruction":"写中文散文，只输出无题无署名的正文。", "narrative_period":card["period"],
            "point_of_view":card["pov"], "materials":card["materials"],
            "material_scope":"私人叙述作为写作设定。可调整顺序，补足合理动作、感官和比喻，保持素材的事件与不确定性。",
            "length":{k:length[k] for k in ("metric","minimum","maximum")}}


def freeze():
    if RUN.exists():
        raise Invalid("The version directory already exists")
    regression, fresh, controls = [], [], []
    old_authors = set()
    for group in ("regression", "fresh"):
        for item in frozen(PREVIOUS / group / "dataset.json")["items"]:
            row = frozen(PREVIOUS / group / "results" / (item["id"] + ".json"))
            regression.append({"id":item["id"], "conditions":item["conditions"], "text":row["text"],
                               "old_status":row["quality"]["status"], "result_digest":digest(row)})
            old_authors.add(item["source_group"])
    cards = read(CARDS)
    if len(regression) != 11 or {c["id"] for c in cards} != set(SNAPSHOTS) or len(cards) != 3:
        raise Invalid("Expected 11 frozen articles and three preselected author groups")
    # Include all authors from the preceding 20-source split, including its sealed test groups.
    for name in read(ROOT / "03_curation/collections/essay-next-001/record-index.json"):
        old_authors.add("author:" + read(ROOT/name)["source"]["author"])
    for card in cards:
        author = "author:" + card["source"]["author"]
        if author in old_authors:
            raise Invalid("Overlapping author group")
        old_authors.add(author)
        data = (ROOT/"outputs/essay-source-candidates-003"/SNAPSHOTS[card["id"]]).read_bytes()
        start, stop = card["paragraphs"]
        body = present(extract(data, {"page_selector":".end_article","paragraph_start_zero_based":start,
                                      "paragraph_stop_exclusive":stop}))
        b = bounds(body)
        common = conditions(card, b)
        if any(x in json.dumps(common, ensure_ascii=False) for x in (card["source"]["author"], card["source"]["url"], card["source"]["title"])):
            raise Invalid("Source attribution in generator input")
        fresh.append({"id":card["id"], "conditions":common, "human":body, "author_group":author,
                      "reference_characters":b["reference_body_count"], "snapshot_sha256":hashlib.sha256(data).hexdigest(),
                      "body_sha256":digest(body), "classification_order":secrets.SystemRandom().sample(["ai","human"],2)})
        for label, target in (("positive","pass"), ("negative","defect")):
            short = {**common, "materials":[card["test_fact"]], "length":{"metric":METRIC,"minimum":1,"maximum":110}}
            controls.append({"id":card["id"]+"-"+label,"text":card[label],"conditions":short,"expected":target})
    dataset = {"regression":regression,"fresh":fresh,"controls":controls}
    p = Provider.from_env()
    plan = {"schema":"essay-paired-plan/1","created_at":stamp(),"provider":spec(p), "code_sha256":code_hashes(),
            "cards_digest":digest(cards),"dataset_digest":digest(dataset),"systems":{"q":quality.SYSTEM,
            "d":discriminator.SYSTEM,"g":generator.DRAFT_SYSTEM,"edit":generator.EDIT_SYSTEM},
            "thresholds":discriminator.POLICY,"parameters":{"q":[0,5200],"d":[0,1800],"g":[0.7,8192],"edit":[0.4,8192]},
            "budget":{"regression_q":11,"control_q":6,"draft":3,"length_edits":6,"paired_q":6,"paired_d":6,"total":38},
            "network_retries":0, "selection":"three preselected works; complete and length-matched before D; separate symmetric Q-pass stratum",
            "targets":{"regression_valid":11,"known_decisions":3,"controlled_valid_and_correct":6},
            "judgment_roles":"Q developer regression and controlled validation; unchanged D diagnostic pilot; independent human quality pending"}
    immutable(RUN/"dataset.json",dataset)
    immutable(RUN/"plan.json",plan)
    return {"plan":digest(plan),"maximum_calls":38}


def attempt(folder, ident, kind, role, prompt, plan, provider):
    temp, tokens = plan["parameters"][role]
    thinking = "disabled" if provider.protocol == "anthropic" and urlsplit(provider.base_url).hostname == "api.deepseek.com" else None
    trace = _call(folder, ident, kind, plan["systems"][role], prompt,
                  {"temperature":temp,"max_tokens":tokens,"thinking":thinking}, provider)
    if trace["status"] != "received" or trace["receipt"]["stop_reason"] not in ("stop","end_turn"):
        return None
    return trace["raw"]


def checked(raw, parser, *args):
    if raw is None:
        return {"status":"protocol_failure","reason":"failed or truncated call"}
    try:
        return {"status":"valid","prediction":parser(raw,*args)}
    except Invalid as exc:
        return {"status":"protocol_failure","reason":str(exc)}


def run(group):
    plan = frozen(RUN/"plan.json")
    ds = frozen(RUN/"dataset.json",plan["dataset_digest"])
    p = Provider.from_env()
    if spec(p) != plan["provider"] or code_hashes() != plan["code_sha256"]:
        raise Invalid("Provider or implementation drift after freeze")
    folder = RUN/group
    immutable(folder/"started.json",{"plan":digest(plan),"at":stamp()})

    def process(item):
        ident, common = item["id"], item["conditions"]

        def call(kind, role, prompt):
            return attempt(folder, ident, kind, role, prompt, plan, p)

        def q(text, kind):
            return checked(call(kind,"q",quality.prompt(common,text)), quality.prediction, common, text)

        if group != "fresh":
            row = {"id":ident,"quality":q(item["text"],"quality")}
        else:
            raw = call("draft", "g", generator.draft_prompt(common))
            article = present(raw) if raw else ""
            for revision in (1,2):
                if not article or generator.objective(article,common,True)["passed"]:
                    break
                edit = generator.select_edit(article,common,revision)
                patch = call(f"edit{revision}","edit",generator.edit_prompt(common,article,edit))
                if patch:
                    proposed = generator.replace_span(article,edit,present(patch))
                    if generator.distance(proposed,common) < generator.distance(article,common):
                        article = proposed
            objective = generator.objective(article,common,bool(raw))
            row = {"id":ident,"text":article,"objective":objective,"q":{},"d":{}}
            for label in item["classification_order"]:
                text = article if label == "ai" else item["human"]
                if text:
                    row["q"][label] = q(text,"quality-"+label)
                if objective["passed"]:
                    blind_input = json.dumps({"conditions":common,"article":text},ensure_ascii=False)
                    row["d"][label] = checked(call("source-"+label,"d",blind_input), discriminator.prediction,text,plan["thresholds"])
        immutable(folder/"results"/(ident+".json"),row)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(process,ds[group]))
    immutable(folder/"finished.json",{"items":len(ds[group]),"at":stamp()})
    return {"group":group,"items":len(ds[group])}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action",choices=("freeze","regression","controls","fresh"))
    cmd = arg.parse_args().action
    print(json.dumps(freeze() if cmd == "freeze" else run(cmd), ensure_ascii=False))
