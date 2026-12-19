"""Read-only AST counts with bounded line references. No identifiers or code are retained."""

from __future__ import annotations

import ast

from .measurement import Ledger

NOTE = "只统计去掉注释和文档字符串的 Python 语法树。没有运行程序。题目和编码习惯也会影响这些数值。"
METHODS = {
    "syntax_ok": "能用当前版本的 Python 建立语法树记 1，否则记 0。不检查运行结果。",
    "n_nodes": "从模块根节点遍历全部语法树节点，含运算符和读写上下文。",
    "n_lines": "移除文档字符串后用 ast.unparse 统一排版，计算行数，至少算 1 行。",
    "code_density": "用语法树节点数除以统一排版的行数。",
    "n_func": "计普通函数定义（FunctionDef），不含异步定义和 lambda。",
    "n_vars": "对 Name 节点的名称去重。包含对外部对象的引用，属性名和仅在形参声明中出现的名字不计。",
    "name_length": "对 Name 节点的名称去重，计算字符长度均值。没有名称时记 0。",
    "single_name": "对 Name 节点的名称去重，计算仅含一个字符的比例。没有名称时记 0。",
    "n_branch": "计 if 语句和条件表达式，elif 作为嵌套 if 计入。",
    "n_loop": "计 for 和 while 语句，不含异步循环和推导式。",
    "n_raise": "计显式的 raise 语句。",
    "n_guard": "在普通函数定义中，算第一条语句为 if 的比例。没有函数时记 0。",
    "n_return": "计 return 语句，包括不带返回表达式的语句。",
    "n_import": "计 import 和 from…import 语句。一条语句导入多个模块仍算一次。",
    "n_call": "计 Call 节点。嵌套调用逐个计算。",
    "n_comp": "计生成器表达式和列表、集合、字典推导式。",
    "n_assign": "计普通、增量和带注解的赋值语句，不计赋值表达式。",
    "n_constant": "将 Constant 节点中的值转成字符串后去重计数。不同类型可能合并。",
    "nest_level": "在树上统计 if、for、while、try 和 with 的最大嵌套层数，条件表达式不加深。",
    "n_compare": "计比较表达式节点，连续比较可能只产生一个节点。",
    "n_slice": "计 Slice 节点，包括省略起点、终点或步长的切片。",
    "n_index": "计下标访问节点，含切片和类型注解中的下标。",
    "n_annotate": "计带类型注解的形参，不含函数的返回类型。",
    "n_recur": "遍历普通函数的子树，统计通过同名 Name 直接调用的次数。名称遮蔽或嵌套函数会干扰判断。",
    "n_bool": "计 and 与 or 的逻辑组合节点。连续同类运算可能合成一个节点。",
}
KINDS = {
    "n_branch": (ast.If, ast.IfExp),
    "n_loop": (ast.For, ast.While),
    "n_raise": ast.Raise,
    "n_return": ast.Return,
    "n_import": (ast.Import, ast.ImportFrom),
    "n_call": ast.Call,
    "n_comp": (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
    "n_assign": (ast.Assign, ast.AugAssign, ast.AnnAssign),
    "n_compare": ast.Compare,
    "n_slice": ast.Slice,
    "n_index": ast.Subscript,
    "n_bool": ast.BoolOp,
    "n_func": ast.FunctionDef,
}


def lines(nodes):
    # Positions are AST start lines in the source, not in a formatter's output.
    numbers = sorted({k for n in nodes if (k := getattr(n, "lineno", None))})[:3]
    if not numbers:
        return ""
    return "对应原文行号举例为第 " + "、".join(map(str, numbers)) + " 行。"


def capture(values, code):
    from .programs import parse

    tree = parse(code)
    q = Ledger(METHODS, NOTE)
    if tree is None:
        for k in METHODS:
            q.add(
                k,
                0,
                "未建立语法树，按测量约定所有字段统一记 0。",
                "输入可能是片段、不同版本的语法或粘贴不完整。不要从零值推断程序结构。",
            )
        return q.finish(values, "python")
    nodes = list(ast.walk(tree))
    q.add("syntax_ok", 1, "已建立语法树。")
    nlines = max(1, len(ast.unparse(tree).splitlines()))
    ratio = f"{len(nodes)} 个语法节点，统一排版后按 {nlines} 行计算。"
    q.add("n_nodes", len(nodes), ratio)
    q.add("n_lines", nlines, ratio)
    q.add("code_density", len(nodes) / nlines, ratio)

    def counted(key, entries):
        items = list(entries)
        q.add(key, len(items), f"命中 {len(items)} 次。" + lines(items))

    for key, kind in KINDS.items():
        counted(key, (n for n in nodes if isinstance(n, kind)))
    funcs = [n for n in nodes if isinstance(n, ast.FunctionDef)]
    guards = [n.body[0] for n in funcs if n.body and isinstance(n.body[0], ast.If)]
    q.add(
        "n_guard",
        len(guards) / max(1, len(funcs)),
        f"{len(funcs)} 个普通函数中有 {len(guards)} 个以条件开头。" + lines(guards),
    )
    counted(
        "n_recur",
        (
            n
            for f in funcs
            for n in ast.walk(f)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == f.name
        ),
    )
    counted("n_annotate", (n for n in nodes if isinstance(n, ast.arg) and n.annotation is not None))
    literals = [n for n in nodes if isinstance(n, ast.Constant)]
    unique = {str(n.value) for n in literals}
    q.add(
        "n_constant", len(unique), f"去重前 {len(literals)} 个，去重后 {len(unique)} 个。" + lines(literals)
    )
    names = {}
    for n in nodes:
        if isinstance(n, ast.Name):
            names.setdefault(n.id, n)
    letters = sum(map(len, names))
    single = [v for k, v in names.items() if len(k) == 1]
    summary = f"去重后共 {len(names)} 个名字、{letters} 个字符，其中单字符 {len(single)} 个。"
    q.add("n_vars", len(names), summary + lines(names.values()))
    q.add("name_length", letters / max(1, len(names)), summary + lines(names.values()))
    q.add("single_name", len(single) / max(1, len(names)), summary + lines(single))

    def levels():
        todo = [(tree, 0)]
        while todo:
            n, d = todo.pop()
            if isinstance(n, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                d += 1
                yield d, n
            todo.extend((child, d) for child in ast.iter_child_nodes(n))

    depths = list(levels())
    peak = max((d for d, n in depths), default=0)
    q.add(
        "nest_level",
        peak,
        f"共 {len(depths)} 个参与计数的控制节点，最深 {peak} 层。" + lines(n for d, n in depths if d == peak),
    )
    return q.finish(values, "python")
