"""Q v4, rewriting fidelity and independent expression/source audit contracts."""
from __future__ import annotations

import json

from . import audit_prompts, essay_fact_check
from .essay_quality import sentences
from .io import Invalid, fields, loads


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


def array(items):
    return {"type": "array", "items": items}


STRING = {"type": "string"}
IDS = array(STRING)
ISSUE = obj(kind=enum("number", "negation", "scope", "certainty", "causality", "actor", "term",
                      "unsupported", "omission", "brief_gap", "allowed_detail", "structure"),
            severity=enum("none", "minor", "major", "critical", "uncertain"),
            source_ids=IDS, target_ids=IDS, reason=STRING)
DIMENSION = obj(status=enum("pass", "fail", "uncertain"), evidence=IDS, reason=STRING)
SCHEMAS = {
    "quality": obj(materials=array(obj(id=STRING,
        status=enum("covered", "partial", "missing", "contradicted", "uncertain"), evidence=IDS, reason=STRING)),
        dimensions=obj(era=DIMENSION, pov=DIMENSION, coherence=DIMENSION), issues=array(ISSUE)),
    "fidelity": obj(coverage=enum("complete", "incomplete", "uncertain"), issues=array(ISSUE)),
    "brief": obj(materials=array(obj(id=STRING, status=enum("supported", "contradicted", "uncertain"),
        evidence=IDS, reason=STRING)), issues=array(ISSUE)),
    "readability": obj(differences=array(obj(dimension=enum("R", "O", "G"), better=enum("A", "B"),
        severity=enum("minor", "major"), evidence_A=IDS, evidence_B=IDS, reason=STRING)),
        scores=obj(**{key: {"type": ["integer", "null"], "enum": [-2, -1, 0, 1, 2, None]}
                      for key in ("R", "O", "G")}), uncertainty=STRING),
    "discriminator": obj(p_ai={"type": "number", "minimum": 0, "maximum": 1},
        recognized={"type": "boolean"}, evidence=array(obj(sentence_ids=IDS, reason=STRING))),
}


def validate_schema(value, schema):
    """Validate the small schema subset we emit, independently of provider support."""
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "integer": type(value) is int,
             "number": type(value) in (int, float), "boolean": type(value) is bool, "null": value is None}
    if not any(valid[t] for t in types) or ("enum" in schema and value not in schema["enum"]):
        raise Invalid("Invalid audit value type or enum")
    if "minimum" in schema and not schema["minimum"] <= value <= schema["maximum"]:
        raise Invalid("Audit value outside range")
    if isinstance(value, dict):
        fields(value, set(schema["properties"]))
        for key, child in value.items():
            validate_schema(child, schema["properties"][key])
    if isinstance(value, list):
        for child in value:
            validate_schema(child, schema["items"])


def nonempty(value):
    if not isinstance(value, str) or not value.strip():
        raise Invalid("Expected nonempty text")
    return value


def material_map(materials):
    if not isinstance(materials, list) or not materials:
        raise Invalid("Expected nonempty materials")
    return {f"M{i+1}": {"id": f"M{i+1}", "text": nonempty(text)} for i, text in enumerate(materials)}


def material_rules(conditions):
    """Explicit use requirements; legacy string lists remain required facts."""
    items = material_map(conditions["materials"])
    if "material_rules" not in conditions:
        return {key: {"id": key, "role": "fact", "required": True} for key in items}
    rules = conditions["material_rules"]
    if not isinstance(rules, list) or len(rules) != len(items):
        raise Invalid("Each material needs exactly one use rule")
    result = {}
    for rule in rules:
        fields(rule, {"id", "role", "required"})
        if (not isinstance(rule["id"], str) or rule["id"] not in items or rule["id"] in result
                or rule["role"] not in ("fact", "emotion", "background", "unknown")
                or type(rule["required"]) is not bool):
            raise Invalid("Invalid material use rule")
        result[rule["id"]] = dict(rule)
    return result


def sentence_map(text):
    return {s["id"]: s for s in sentences(nonempty(text))}


def context(task):
    if not isinstance(task, dict):
        raise Invalid("Expected an audit task object")
    mode = task.get("mode")
    required = {"quality": {"conditions", "text"}, "fidelity": {"source", "rewrite"},
                "brief": {"source", "materials"}, "readability": {"text_A", "text_B"},
                "discriminator": {"conditions", "text"}, "polish": {"source"}}
    if mode not in required:
        raise Invalid("Unknown audit mode")
    fields(task, {"mode"} | required[mode], {"genre"})
    nonempty(task.get("genre", "散文"))
    if mode in ("quality", "discriminator"):
        conditions = task["conditions"]
        fields(conditions, {"materials"}, {"instruction", "narrative_period", "recalled_period",
            "point_of_view", "material_scope", "length", "material_rules"})
        for key, value in conditions.items():
            if key not in ("materials", "length", "material_rules"):
                nonempty(value)
        material_rules(conditions)
        if "length" in conditions:
            length = conditions["length"]
            fields(length, {"minimum", "maximum"}, {"metric"})
            if (type(length["minimum"]) is not int or type(length["maximum"]) is not int
                    or not 0 <= length["minimum"] <= length["maximum"]):
                raise Invalid("Invalid explicit length bounds")
            if "metric" in length:
                nonempty(length["metric"])
        return material_map(conditions["materials"]), sentence_map(task["text"])
    if mode == "brief":
        return sentence_map(task["source"]), material_map(task["materials"])
    if mode == "fidelity":
        return sentence_map(task["source"]), sentence_map(task["rewrite"])
    if mode == "readability":
        return sentence_map(task["text_A"]), sentence_map(task["text_B"])
    return sentence_map(task["source"]), {}


def request(task, variant="adapted"):
    left, right = context(task)
    mode = task["mode"]
    if variant == "q3":
        if mode != "quality":
            raise Invalid("Historical Q v3 only accepts quality tasks")
        if "material_rules" in task["conditions"]:
            raise Invalid("Historical Q v3 cannot interpret new material rules")
        return {"system": essay_fact_check.SYSTEM,
                "prompt": essay_fact_check.prompt(task["conditions"], task["text"]), "schema": None}
    if variant != "adapted":
        raise Invalid("Unknown prompt variant")
    payload = {"genre": task.get("genre", "散文"), **{k: v for k, v in task.items() if k == "conditions"}}
    compact = lambda side: {k: v["text"] for k, v in side.items()}
    if mode in ("quality", "discriminator"):
        payload.update(material_items=compact(left), material_rules=material_rules(task["conditions"]),
                       sentences=compact(right))
    elif mode == "readability":
        payload.update(text_A=compact(left), text_B=compact(right))
    elif mode == "brief":
        payload.update(source=compact(left), materials=compact(right))
    elif mode == "fidelity":
        payload.update(source=compact(left), rewrite=compact(right))
    else:
        payload["source"] = task["source"]
    schema = SCHEMAS.get(mode)
    if schema:
        payload["output_schema"] = schema
    return {"system": audit_prompts.SYSTEMS[mode], "prompt": json.dumps(payload, ensure_ascii=False),
            "schema": schema}


def locate(ids, side, *, minimum=0):
    if (len(ids) < minimum or any(s not in side for s in ids) or len(set(ids)) != len(ids)):
        raise Invalid("Missing, unknown or duplicate evidence IDs")
    return [dict(side[s]) for s in ids]


def prediction(raw, task, variant="adapted"):
    left, right = context(task)
    mode = task["mode"]
    if variant == "q3":
        if mode != "quality":
            raise Invalid("Historical Q v3 only accepts quality tasks")
        if "material_rules" in task["conditions"]:
            raise Invalid("Historical Q v3 cannot interpret new material rules")
        return essay_fact_check.prediction(raw, task["conditions"], task["text"])
    if variant != "adapted":
        raise Invalid("Unknown prompt variant")
    if mode == "polish":
        return {"status": "generated_pending_checks", "text": nonempty(raw)}
    data = loads(raw)  # No repair, guessing, fenced JSON removal or silent retry.
    validate_schema(data, SCHEMAS[mode])
    if mode in ("quality", "brief"):
        items, evidence_side = (left, right) if mode == "quality" else (right, left)
        ids = [row["id"] for row in data["materials"]]
        if set(ids) != set(items) or len(ids) != len(items):
            raise Invalid("Each material needs exactly one decision")
        for row in data["materials"]:
            nonempty(row["reason"])
            if row["status"] == "missing" and row["evidence"]:
                raise Invalid("Missing material cannot cite a supporting sentence")
            row["quotes"] = locate(row["evidence"], evidence_side,
                                   minimum=0 if row["status"] in ("missing", "uncertain") else 1)
    if mode == "quality":
        for row in data["dimensions"].values():
            nonempty(row["reason"])
            row["quotes"] = locate(row["evidence"], right, minimum=int(row["status"] == "fail"))
    if mode in ("quality", "brief", "fidelity"):
        for issue in data["issues"]:
            nonempty(issue["reason"])
            kind, severity = issue["kind"], issue["severity"]
            if (kind == "allowed_detail") != (severity == "none"):
                raise Invalid("Only allowed details have severity none")
            if kind == "brief_gap" and severity != "uncertain":
                raise Invalid("A brief gap needs review, not automatic blame")
            if kind == "allowed_detail" and mode != "quality":
                raise Invalid("Creative additions are only allowed in generation quality checks")
            if mode == "quality" and kind == "omission":
                rules = material_rules(task["conditions"])
                if issue["source_ids"] and all(s in rules and not rules[s]["required"] for s in issue["source_ids"]):
                    raise Invalid("Omitting optional background is not a content defect")
            issue["source_quotes"] = locate(issue["source_ids"], left, minimum=int(kind == "omission"))
            issue["target_quotes"] = locate(issue["target_ids"], right,
                minimum=int(kind != "omission" and severity != "uncertain"))
        severities = [i["severity"] for i in data["issues"]]
        if mode == "quality":
            rules = material_rules(task["conditions"])
            statuses = [m["status"] for m in data["materials"]
                        if rules[m["id"]]["required"] or m["status"] not in ("partial", "missing")]
            data["coverage"] = {"required": sum(r["required"] for r in rules.values()),
                "required_covered": sum(rules[m["id"]]["required"] and m["status"] == "covered"
                                        for m in data["materials"]),
                "optional_not_fully_used": sum(not rules[m["id"]]["required"] and m["status"] in ("partial", "missing")
                                               for m in data["materials"])}
        else:
            statuses = [m["status"] for m in data.get("materials", [])]
        statuses += [d["status"] for d in data.get("dimensions", {}).values()]
        if mode == "fidelity":
            if data["coverage"] == "incomplete" and not any(i["kind"] == "omission" for i in data["issues"]):
                raise Invalid("Incomplete fidelity needs an omission finding")
            if data["coverage"] == "uncertain" and "uncertain" not in severities:
                raise Invalid("Uncertain coverage needs a finding")
            if data["coverage"] == "complete" and any(i["kind"] == "omission" for i in data["issues"]):
                raise Invalid("Complete coverage contradicts an omission finding")
        defect = bool(set(statuses) & {"partial", "missing", "contradicted", "fail"}
                      or set(severities) & {"minor", "major", "critical"}
                      or data.get("coverage") == "incomplete")
        uncertain = "uncertain" in statuses or "uncertain" in severities
        data["status"] = "defect" if defect else "uncertain" if uncertain else "pass"
        data["needs_review"] = defect or uncertain
        if mode == "fidelity":
            major, minor = severities.count("major"), severities.count("minor")
            data["score"] = (None if uncertain else 0 if "critical" in severities else
                             1 if major >= 2 else 2 if major or minor >= 3 else 3 if minor else 4)
    elif mode == "readability":
        for row in data["differences"]:
            nonempty(row["reason"])
            row["quotes_A"] = locate(row["evidence_A"], left)
            row["quotes_B"] = locate(row["evidence_B"], right)
            if not row["quotes_A"] and not row["quotes_B"]:
                raise Invalid("A reading difference needs evidence")
        uncertain = any(v is None for v in data["scores"].values())
        if uncertain:
            nonempty(data["uncertainty"])
        elif data["uncertainty"].strip():
            raise Invalid("Uncertainty needs an unscored dimension")
        for dimension, score in data["scores"].items():
            if score and not any(d["dimension"] == dimension and d["better"] == ("A" if score > 0 else "B")
                                 for d in data["differences"]):
                raise Invalid("Nonzero readability score needs matching evidence")
        data["status"] = "uncertain" if uncertain else "compared"
    elif mode == "discriminator":
        for row in data["evidence"]:
            nonempty(row["reason"])
            row["quotes"] = locate(row["sentence_ids"], right, minimum=1)
        probability = data["p_ai"]
        data["status"] = ("recognized" if data["recognized"] else "human" if probability <= .35 else
                          "ai" if probability >= .65 else "abstain")
        if data["status"] in ("human", "ai") and not data["evidence"]:
            raise Invalid("Clear source decision needs evidence")
        data["calibrated"] = False
    return data
