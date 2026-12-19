"""Build anonymous review materials and validate full or partial human responses."""
import re
import secrets
from .io import Invalid, digest, fields


SCALES = {
    "preference":["A","B","tie","unsure"], "source":["A","B","unsure"],
    "familiar":["none","A","B","both","unsure"], "qualityA":["pass","issue","unsure"],
    "qualityB":["pass","issue","unsure"], "fairness":["fair","unequal","unsure"],
    "ease":["A","B","tie","unsure"], "structure":["A","B","tie","unsure"], "flow":["A","B","tie","unsure"]}
REQUIRED = ("preference","source","familiar","qualityA","qualityB","fairness")
FACT = ["brief_gap","detail","defect","supported","unsure"]


def make_pack(plan_hash, items, results):
    rng = secrets.SystemRandom()
    pairs, questions, key = [], [], {}
    for item in rng.sample(items,len(items)):
        r = results[item["id"]]
        if not r["objective"]["passed"]:
            continue
        pair = secrets.token_hex(8)
        sides = rng.sample(["ai","human"],2)
        text = {"human":item["human"],"ai":r["text"]}
        key[pair] = {"source_id":item["id"],"A":sides[0],"B":sides[1]}
        pairs.append({"id":pair,"common":item["conditions"],"A":text[sides[0]],"B":text[sides[1]]})
        for side, label in zip(("A","B"),sides):
            q = r["q"].get(label,{}).get("prediction",{})
            findings = [(c["evidence"],None) for c in q.get("claims",[]) if c["status"] in ("defect","uncertain")]
            findings.extend((c["evidence"],name) for name,c in q.get("checks",{}).items()
                            if c["status"] in ("fail","partial","missing","contradicted","uncertain"))
            for e, dimension in findings:
                questions.append({"id":secrets.token_hex(8),"pair":pair,"side":side,
                                  "evidence":e,"dimension":dimension})
    blind = {"plan":plan_hash,"pairs":pairs,"scales":SCALES,"required":list(REQUIRED)}
    facts = {"questions":rng.sample(questions,len(questions)),"scale":FACT}
    version = digest({"blind":blind,"facts":facts})
    return {"version":version,"blind":blind,"facts":facts},key


def validate(review, pack):
    fields(review,{"schema","version","alias","blind","facts","locked","sealed_at","exposure"})
    if (review["schema"] != "paired-essay-review/1" or review["version"] != pack["version"]
            or pack["version"] != digest({"blind":pack["blind"],"facts":pack["facts"]})):
        raise Invalid("Review belongs to another pack")
    if not isinstance(review["alias"],str) or not re.fullmatch(r"[\w.-]{1,40}",review["alias"]):
        raise Invalid("Enter a reviewer alias of 1–40 letters, numbers, dots, dashes or underscores")
    if type(review["locked"]) is not bool or review["exposure"] not in ("unseen","seen","unsure"):
        raise Invalid("Missing exposure or invalid blind seal")
    pairs = {p["id"] for p in pack["blind"]["pairs"]}
    claims = {q["id"] for q in pack["facts"]["questions"]}
    for name, ids, scales in (("blind",pairs,SCALES),("facts",claims,{"verdict":FACT})):
        part = review[name]
        if not isinstance(part,dict) or part.keys()-ids:
            raise Invalid("Unknown item in review")
        for answers in part.values():
            if not isinstance(answers,dict) or answers.keys()-(scales.keys()|{"note"}):
                raise Invalid("Unknown answer field")
            for k,v in answers.items():
                if not isinstance(v,str) or (len(v)>1200 if k=="note" else v not in scales[k]):
                    raise Invalid("Answer not on scale")
    answers = review["blind"]
    complete = sum(set(REQUIRED) <= set(answers.get(p,{})) for p in pairs)
    if review["locked"]:
        if complete != len(pairs) or not isinstance(review["sealed_at"],str) or not re.fullmatch(
                r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z",review["sealed_at"]):
            raise Invalid("Incomplete or invalid blind seal")
    elif review["sealed_at"] is not None or review["facts"]:
        raise Invalid("Material adjudication must follow sealed blind reading")
    selected = sum(sum(k!="note" for k in a) for a in [*answers.values(),*review["facts"].values()])
    if not selected:
        raise Invalid("No judgments to export")
    return {"reviewer":review["alias"],"pack":pack["version"],"review_digest":digest(review),
            "blind_pairs_completed":complete,"pairs_planned":len(pairs),"locked":review["locked"],
            "material_decisions":sum("verdict" in a for a in review["facts"].values()),"exposure":review["exposure"]}
