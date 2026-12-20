"""Additional, testable domain. Historical Python tasks with hidden assertions in a WASI guest."""

from __future__ import annotations

import argparse
import ast
import re
from collections import Counter
from pathlib import Path

from .common import RAW, read, row, summarize, uid, write
from .samples_text import eligible

JOBS = "work/code-cases.jsonl.gz"
CODE_NAMES = {
    "syntax_ok": "语法可解析",
    "n_nodes": "语法树节点数",
    "n_lines": "统一排版后的行数",
    "code_density": "每行语法节点数",
    "n_func": "函数定义数",
    "n_vars": "标识符种类数",
    "name_length": "标识符平均长度",
    "single_name": "单字母标识符比例",
    "n_branch": "条件分支数",
    "n_loop": "显式循环数",
    "n_raise": "主动抛出异常次数",
    "n_guard": "以条件开头的函数比例",
    "n_return": "返回语句数",
    "n_import": "导入语句数",
    "n_call": "调用表达式数",
    "n_comp": "推导式和生成器数",
    "n_assign": "赋值语句数",
    "n_constant": "不同字面常量数",
    "nest_level": "最大控制嵌套深度",
    "n_compare": "比较表达式数",
    "n_slice": "切片表达式数",
    "n_index": "索引或下标表达式数",
    "n_annotate": "参数类型标注数",
    "n_recur": "按同名调用估计的递归次数",
    "n_bool": "逻辑组合表达式数",
}


def parse(code):
    if len(code) > 40000:
        raise ValueError("Program too long for this research model")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is not None:
                node.body.pop(0)
                if not node.body:
                    node.body = [ast.Pass()]
    return tree


def features(code):
    """Ignore comments, prose docstrings and spacing in both classes."""
    result = dict.fromkeys(CODE_NAMES, 0.0)
    tree = parse(code)
    if tree is None:
        return result
    nodes = list(ast.walk(tree))
    funcs = [n for n in nodes if isinstance(n, ast.FunctionDef)]
    names = {n.id for n in nodes if isinstance(n, ast.Name)}
    literals = {str(n.value) for n in nodes if isinstance(n, ast.Constant)}

    def count(types):
        return sum(isinstance(x, types) for x in nodes)

    def nesting(item, depth=0):
        depth += int(isinstance(item, (ast.If, ast.For, ast.While, ast.Try, ast.With)))
        return max([depth, *(nesting(x, depth) for x in ast.iter_child_nodes(item))])

    sz = max(1, len(names))
    lines = max(1, len(ast.unparse(tree).splitlines()))
    result.update(
        syntax_ok=1,
        n_nodes=len(nodes),
        n_lines=lines,
        code_density=len(nodes) / lines,
        n_func=len(funcs),
        n_vars=len(names),
        name_length=sum(map(len, names)) / sz,
        single_name=sum(len(v) == 1 for v in names) / sz,
        n_branch=count((ast.If, ast.IfExp)),
        n_loop=count((ast.For, ast.While)),
        n_raise=count(ast.Raise),
        n_guard=sum(bool(f.body and isinstance(f.body[0], ast.If)) for f in funcs) / max(1, len(funcs)),
        n_return=count(ast.Return),
        n_import=count((ast.Import, ast.ImportFrom)),
        n_call=count(ast.Call),
        n_comp=count((ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)),
        n_assign=count((ast.Assign, ast.AugAssign, ast.AnnAssign)),
        n_constant=len(literals),
        nest_level=nesting(tree),
        n_compare=count(ast.Compare),
        n_slice=count(ast.Slice),
        n_index=count(ast.Subscript),
        n_annotate=sum(isinstance(n, ast.arg) and n.annotation is not None for n in nodes),
        n_recur=sum(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == f.name
            for f in funcs
            for n in ast.walk(f)
        ),
        n_bool=count(ast.BoolOp),
    )
    return {k: round(float(v), 7) for k, v in result.items()}


def guarded(code):
    """Allow only basic algorithm exercises. This screen complements mandatory guest isolation."""
    tree = parse(code)
    if tree is None:
        return "syntax"
    allowed = {
        "math",
        "collections",
        "heapq",
        "re",
        "typing",
        "itertools",
        "functools",
        "operator",
        "copy",
        "decimal",
        "fractions",
        "array",
        "random",
        "cmath",
        "string",
        "statistics",
        "bisect",
        "queue",
        "datetime",
        "calendar",
        "numbers",
        "sys",
        "__future__",
    }
    excluded = {
        "open",
        "input",
        "exec",
        "eval",
        "compile",
        "exit",
        "quit",
        "SystemExit",
        "breakpoint",
        "globals",
        "locals",
        "setattr",
        "delattr",
        "__import__",
        "getattr",
        "vars",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(k.name not in allowed for k in node.names):
            return "blocked_import"
        if isinstance(node, ast.ImportFrom) and node.module not in allowed:
            return "blocked_import"
        if isinstance(node, ast.Name) and node.id in excluded:
            return "blocked_operation"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in excluded):
            return "blocked_operation"
    return None


def plain(raw):
    fence = chr(96) * 3
    marks = re.findall(fence + r"(?:python3?|py)?\s*\n([\s\S]*?)(?:" + fence + r"|\Z)", raw, re.I)
    return (max(marks, key=len) if marks else raw).strip().replace("\r", "")


def tasks():
    intro = (
        "Solve the following programming exercise in standard Python 3. Give one complete working implementation."
        " Include necessary imports. Use exactly the required function name. No tests, I/O, examples,"
        " explanation or markdown fences. The public example illustrates the interface.\n"
    )
    seen = set()
    for data in read(RAW / "mbpp.jsonl"):
        code, title, checks = data["code"].replace("\r", ""), data["text"], data["test_list"]
        if not eligible(title, code) or len(checks) < 3 or guarded(code):
            continue
        # The first example defines the interface. Tests 2..N remain hidden.
        names = {node.name for node in ast.walk(ast.parse(code)) if isinstance(node, ast.FunctionDef)}
        used = [v for v in re.findall(r"([a-zA-Z_]\w*)\(", checks[0]) if v in names]
        if not used or not eligible(checks[0]):
            continue
        key = re.sub(r"\W+", "", title.casefold())
        if key in seen:
            continue
        seen.add(key)
        prompt = intro + title + "\n" + checks[0]
        tests = "\n".join([data["test_setup_code"] or "", *checks[1:]])
        yield row(
            "python",
            "mbpp.jsonl",
            data["task_id"],
            "mbpp:" + key,
            code,
            year=2021,
            lang="py",
            context="",
            task="program",
            instruction=prompt,
            tests=tests,
            entry=used[0],
            max_tokens=384,
        )
    for data in read(RAW / "he.jsonl.gz"):
        code = data["prompt"] + data["canonical_solution"]
        if not eligible(code) or guarded(code):
            continue
        task = data["task_id"]
        yield row(
            "python",
            "he.jsonl.gz",
            task,
            "humaneval:" + task,
            code,
            year=2021,
            lang="py",
            split="external",
            context="",
            task="program",
            tests=data["test"] + "\ncheck(" + data["entry_point"] + ")\n",
            instruction=intro + data["prompt"],
            entry=data["entry_point"],
            max_tokens=384,
        )


def check_solution(rec, source, run):
    blocked = guarded(source)
    if blocked:
        return blocked
    if not any(isinstance(n, ast.FunctionDef) and n.name == rec["entry"] for n in ast.parse(source).body):
        return "missing_function"
    return run(source + "\n\n" + rec["tests"] + "\n")


def inspect_jobs():
    cases = list(tasks())
    summarize(cases)
    write(JOBS, cases)


def evaluate(human_only=False):
    from .wasi_checks import runner

    tasks_v = list(read(JOBS))
    names = [] if human_only else ["q4", "q25"]
    outputs = {name: {r["case"]: r for r in read("work/code-" + name + ".jsonl")} for name in names}
    report = Counter()
    ready = {}
    history = Path("work/py-outcomes.jsonl")
    if history.exists():
        for r in read(history):
            ready[r["hash"]] = r["status"]
    from .common import dump

    with runner() as run, history.open("a", encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(tasks_v):
            status = {}
            for tag, name in [("human", None), *zip(("ai", "alternative"), names)]:
                code = rec["human"] if not name else plain(outputs[name][rec["case"]]["raw"])
                key = uid("wasi-v1", rec["case"], code, rec["tests"])
                if key not in ready:
                    ready[key] = check_solution(rec, code, run)
                    fh.write(dump({"hash": key, "status": ready[key]}) + "\n")
                    fh.flush()
                status[tag] = ready[key]
                report[(rec["source"], tag, ready[key])] += 1
                rec[tag] = code
            rec["status"] = status
            if i % 100 == 99:
                print("verified", i + 1, len(tasks_v), flush=True)
            if not human_only:
                rec.update(
                    model="q4-python", alt_model="q25-python", clipped=outputs["q4"][rec["case"]]["clipped"]
                )
                for k in ("context", "tests", "entry", "instruction", "max_tokens", "task"):
                    rec.pop(k)
    print(report, flush=True)
    if not human_only:
        write("work/code.jsonl.gz", tasks_v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "references", "evaluate"])
    step = p.parse_args().step
    if step == "prepare":
        inspect_jobs()
    else:
        evaluate(step == "references")
