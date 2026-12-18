"""Independent reconstruction of historical event features. No application names or chat text."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby, pairwise
from statistics import fmean, median, pstdev

from .measurement import Ledger

TURN = "同时出现的比例按所有机会作分母。记录只反映谁紧接发言，不能判断当事人是否在线或有意等候。"
NOTES = {
    "proactive-speaking": TURN,
    "restraint": TURN,
    "browser-exploration": "最短距离取决于链接图和指定目标。返回可能是查证资料，不一定意味着迷路。",
    "desktop-workflow": "只读匿名的前台应用编号。频繁回切也可能来自合理的跨应用协作。",
    "game-exploration": "按 11×11 格点的直线距离计。原地复查也可能用于确认有噪声的收益。",
    "game-cooperation": "主研究保留等待。位置、朝向和动作都无法单独说明队友的意图。",
    "error-recovery": "以首次错配后的输入为准，超出窗口的修复不可见。退格可能在修正另一个字符。",
    "interaction-pace": "设备、按键类型和记录的时间精度也会改变节奏。不能区分主动等待与传输延迟。",
}
RULES = {
    "n_events": "计入窗口中的全部记录，包含没有发生变化的步骤。",
    "same_run": "连续相同动作的最长一段除以记录数。",
    "action_entropy": "以每种动作的频率 p 求和 −p log₂(p)。",
    "switch": "从第 2 步起，与前一步不同的比例。",
    "lag2": "从第 3 步起，与前两步中较早一步相同的比例。",
    "breadth": "前台应用编号去重后计数。",
    "main_share": "出现最多的一种应用的记录数除以总记录数。",
    "recur": "曾在更早步骤中出现过的应用记录占比。",
    "new_late": "仅在后半段出现的应用种数，除以后半段的记录数。",
    "pair_back": "从第 4 步起，当前应用出现在之前 3 步内的比例。",
    "gap_return": "同一应用两次相继出现时，记录步号之差，再对全部间隔取平均。",
    "gap_spread": "计算同一应用相继两次出现时的步号差，取总体标准差。",
    "div_shift": "后半段应用种数减去前半段应用种数。奇数时后半段多一项。",
    "trans_var": "相邻应用的有序对去重计数，再除以相邻对总数。",
    "dominant_loop": "将相邻应用对的两个方向合并，取频率最高的一对的占比。相同编号连用也算。",
    "revisit_late": "后半段每条记录的应用，在前半段已出现的比例。",
    "arrival": "只看最后一步。与目标的链接距离为零记 1，否则记 0。",
    "back": "返回标志为 1 的步骤占比。",
    "revisit": "访问已见页面的步骤占比，起始页也算已见。",
    "drift": "到目标的最短链接距离增大的步骤占比。",
    "progress": "到目标的最短链接距离缩短的步骤占比。",
    "sideways": "到目标的最短链接距离不变的步骤占比。",
    "lost_ground": "最后一步的目标距离减去全程最小距离，包含起点。",
    "efficiency": "起始距离减去末尾距离，再除以总步数。",
    "finish_dist": "记录最后一步距目标页面还需的最少跳数。",
    "degree_mid": "各步到达页面的出链数中位数，不含起点。",
    "degree_max": "各步到达页面的出链数最大值，不含起点。",
    "category": "到达页面和目标页共享类别的步骤占比。",
    "offcourse": "连续没有缩短目标距离的最长步数，距离不变也计入。",
    "late_effort": "后半段内距目标更近的步骤占比。奇数时后半段多一步。",
    "step_med": "取全部间隔的中位数，单位为毫秒。",
    "step_cv": "取间隔总体标准差，除以平均间隔加 1 毫秒。",
    "step_q": "第 90 百分位和中位数各加 1 毫秒，再用前者除以后者。",
    "step_peak": "取毫秒间隔的最大值。",
    "step_floor": "取毫秒间隔的最小值。",
    "step_auto": "间隔加 1 后取自然对数。计算相邻项的总体协方差，除以两列标准差之积加 10⁻⁷。",
    "step_auto2": "间隔加 1 后取自然对数。隔一项配对，计算总体协方差，除以两列标准差之积加 10⁻⁷。",
    "step_change": "间隔加 1 后取自然对数。相邻项的差取绝对值后求平均。",
    "step_turn": "比较相邻两次对数间隔的变化。一次增、一次减才算反向，不含持平。",
    "step_unique": "不同毫秒间隔的个数除以间隔总数。",
    "step_long": "比中位间隔两倍还长的记录占比。",
    "step_fast": "不足 40 毫秒的记录占比。",
    "pause_ratio": "分隔符和普通键的中位间隔各加 1 毫秒，取前者与后者的比。缺少某类时用全体中位数。",
    "edit_ratio": "退格键和普通键的中位间隔各加 1 毫秒，取前者与后者的比。缺少某类时用全体中位数。",
    "slowdown": "后半段中位间隔加 1 毫秒，除以前半段中位间隔加 1 毫秒。",
    "more_wrong": "首次错配后继续输入错配字符的步骤占比。",
    "delete": "退格次数除以首次错配后的全部步数。",
    "first_delete": "首次退格之前的步数。未退格时取窗口全长。",
    "unfixed": "起始错配和后续字符按顺序入栈，退格移走最后一项。窗口末仍有错配记 1。",
    "pending": "起始错配和后续字符按顺序入栈，退格移走最后一项。计窗口末剩下的错配数。",
    "backtrack": "起始错配和后续字符已全部删除后，在空栈退格的总次数。",
    "fix_delay": "首次错配后，记录第一次没有剩余错配的步号。一直未清零时取窗口长度加 1。",
    "wrong_after": "第一次清除全部错配后，再输入错配字符的次数。",
    "repeat_wrong": "首次错配之后连续输入错配字符的最长步数。",
    "delete_run": "连续退格的最长步数。",
    "repaired_fast": "首次错配后两步以内曾清零记 1。此后仍可能再次错配。",
    "n_speak": "同一分钟或下一分钟紧接发言的次数。",
    "speak_rate": "紧接发言次数除以机会总数。",
    "silent_streak": "连续未接话的最长机会数。",
    "close_speak": "有收尾标记且紧接发言的机会占比。",
    "other_speak": "提到近期发言的其他成员且紧接发言的机会占比。",
    "near_speak": "距上次发言少于 3 条消息且紧接发言的机会占比。",
    "topic_speak": "双方有相同的较长英文词且紧接发言的机会占比。",
    "offtopic_speak": "没有相同的较长英文词且紧接发言的机会占比。",
    "busy_speak": "此前 22 条消息中至少 7 人发言且紧接发言的机会占比。",
    "distant_speak": "距上次发言超过 4 条消息且紧接发言的机会占比。",
    "early_rate": "只在前半段的机会中算紧接发言的比例。",
    "late_rate": "只在后半段的机会中算紧接发言的比例。奇数时后半段多一项。",
    "wait": "自身等待动作在全部步骤中的比例。",
    "interact": "自身物品交互动作在全部步骤中的比例。",
    "stuck": "按了方向键但没有移动的步骤占全部步骤的比例。",
    "blocked": "方向输入后位置和朝向都未改变的步骤占全部步骤的比例。",
    "blocked_near": "与队友相距至多两格，又有位置和朝向未变的方向输入，除以全部步骤数。",
    "repeat_block": "从第 2 步起，动作与上一步相同且本步方向输入没有改变位置或朝向的比例。",
    "dual_wait": "双方同一步都在等待的步骤占比。",
    "same_action": "同一步做出相同动作的比例，含双方同时等待。",
    "follow": "从第 2 步起，自身方向输入与队友前一步方向输入相同的比例。",
    "change_near": "从第 2 步起，与队友相距至多两格且自身动作改变的比例。",
    "opposite": "相邻两次输入方向正好相反的比例，分母包含所有相邻动作。",
    "search_repeat": "每个格点的首次选择不计入重复。重复次数除以选择总数。",
    "search_stay": "相邻选点完全相同的比例。",
    "search_edge": "至少一个坐标为 0 或 10 的选点占比。",
    "search_corner": "两个坐标都为 0 或 10 的选点占比。",
    "search_step": "计算相邻选点之间的欧氏距离，取平均。",
    "search_spread": "计算相邻选点的欧氏距离，取总体标准差。",
    "search_far": "相邻选点之间距离大于 5 格的比例。",
    "search_near": "相邻选点距离大于 0 且至多为 1.42 格的比例，含斜向邻格。",
    "search_bend": "相邻两次位移的向量内积为负的比例，夹角超过 90° 才计入。",
    "search_late": "后半程平均移动距离减前半程平均移动距离。按移动次数对半分。",
    "search_area": "取覆盖所有点的最小轴对齐矩形，含边缘格点的总数除以 121。",
    "search_finish": "直接计算首个与末个选点之间的欧氏距离。",
    "search_axis": "相邻选点恰好只有一个坐标相同的比例，不含原地停留。",
}


def longest(a, key):
    return max((sum(1 for _ in block) for v, block in groupby(a) if key == v), default=0)


def shared(q, a):
    n = len(a)
    counts = Counter(a)
    run = max(sum(1 for _ in block) for _, block in groupby(a))
    entropy = sum(c / n * math.log2(n / c) for c in counts.values())
    q.add("same_run", run / n, f"最长连续 {run} 步，共 {n} 步。")
    q.add(
        "action_entropy", entropy, f"共 {len(counts)} 类、{n} 步，最常见一类出现 {max(counts.values())} 次。"
    )
    q.fraction("switch", (u != v for u, v in pairwise(a)), start=2)
    q.fraction("lag2", (u == v for u, v in zip(a, a[2:])), start=3)


def desktop(q, r):
    a = r["apps"]
    n = len(a)
    m = n // 2
    left, right = set(a[:m]), set(a[m:])
    common = Counter(a)
    # Record only equality and gaps. Application names and hashable IDs remain local.
    q.add("breadth", len(common), f"共 {n} 步，去重后 {len(common)} 种。")
    top = max(common.values())
    q.add("main_share", top / n, f"最高次数 {top}，总记录 {n}。")
    last = {}
    gaps = []
    hits = []
    for i, k in enumerate(a):
        hits.append(k in last)
        if k in last:
            gaps.append(i - last[k])
        last[k] = i
    q.fraction("recur", hits)
    q.add(
        "new_late", len(right - left) / (n - m), f"后半段新增 {len(right - left)} 种，后半段共 {n - m} 步。"
    )
    q.fraction("pair_back", (a[i] in a[i - 3 : i] for i in range(3, n)), start=4)
    q.summary("gap_return", gaps)
    q.summary("gap_spread", gaps, operation="std")
    q.add("div_shift", len(right) - len(left), f"后半段 {len(right)} 种，前半段 {len(left)} 种。")
    pairs = list(pairwise(a))
    q.add("trans_var", len(set(pairs)) / (n - 1), f"有 {len(set(pairs))} 种有向切换，共 {n - 1} 对。")
    loop = max(Counter(map(frozenset, pairs)).values())
    q.add("dominant_loop", loop / (n - 1), f"该对应用出现 {loop} 次，共 {n - 1} 对。")
    q.fraction("revisit_late", (i in left for i in a[m:]), start=m + 1)


def browser(q, r):
    hops = [tuple(map(float, row)) for row in r["hops"]]
    x, b, h, l, t = zip(*hops)
    n = len(x)
    initial = float(r["initial"])
    delta = [a - b for a, b in pairwise([initial, *x])]
    best = min(initial, min(x))
    remain = f"从 {initial:g} 跳到 {x[-1]:g} 跳，途中最近距离为 {best:g} 跳。"
    q.add("arrival", x[-1] == 0, remain)
    q.add("finish_dist", x[-1], remain)
    q.add("lost_ground", x[-1] - best, remain)
    q.add("efficiency", (initial - x[-1]) / n, remain + f"共 {n} 步。")
    for k, hit in (
        ("back", b),
        ("revisit", h),
        ("category", t),
        ("drift", [v < 0 for v in delta]),
        ("progress", [v > 0 for v in delta]),
        ("sideways", [v == 0 for v in delta]),
    ):
        q.fraction(k, hit)
    q.fraction("late_effort", (v > 0 for v in delta[n // 2 :]), start=n // 2 + 1)
    q.add("degree_mid", median(l), f"共 {len(l)} 次到达，出链数中位数为 {median(l):g}。")
    q.summary("degree_max", l, operation="max")
    run = longest([v <= 0 for v in delta], True)
    q.add("offcourse", run, f"共 {sum(v <= 0 for v in delta)} 步没有接近目标，最长连续 {run} 步。")


def grid(q, r):
    x = [tuple(int(float(z)) for z in p) for p in r["points"]]
    n = len(x)
    delta = [(a - c, b - d) for (a, b), (c, d) in pairwise(x)]
    dist = [math.hypot(*v) for v in delta]
    edge = [sum(u in (0, 10) for u in p) for p in x]
    q.add("search_repeat", 1 - len(set(x)) / n, f"共 {n} 次采样，{len(set(x))} 个不同的点。")
    q.fraction("search_edge", (v >= 1 for v in edge))
    q.fraction("search_corner", (v == 2 for v in edge))
    for k, hit in (
        ("search_stay", [u == 0 for u in dist]),
        ("search_far", [u > 5 for u in dist]),
        ("search_near", [0 < u <= 1.42 for u in dist]),
        ("search_axis", [(a == 0) != (b == 0) for a, b in delta]),
    ):
        q.fraction(k, hit, start=2, prefix="按落点步号记录。")
    q.fraction(
        "search_bend",
        (a * c + b * d < 0 for (a, b), (c, d) in pairwise(delta)),
        start=3,
        prefix="按第二次移动的落点记录。",
    )
    q.summary("search_step", dist)
    q.summary("search_spread", dist, operation="std")
    m = (n - 1) // 2
    early, late = fmean(dist[:m]), fmean(dist[m:])
    q.add("search_late", late - early, f"前 {m} 次平均 {early:.6g} 格，后 {n - 1 - m} 次平均 {late:.6g} 格。")
    w, h = [max(a) - min(a) + 1 for a in zip(*x)]
    q.add("search_area", w * h / 121, f"矩形含 {w} × {h} 个格点，全图 121 个。")
    dx, dy = (abs(b - a) for a, b in zip(x[0], x[-1]))
    q.add("search_finish", math.hypot(dx, dy), f"两轴的绝对位移为 {dx} 和 {dy} 格。")


def teams(q, r):
    a, b, close, still, blocked = zip(*r["events"])
    for k, hit in (
        ("wait", [v == "W" for v in a]),
        ("interact", [v == "I" for v in a]),
        ("stuck", still),
        ("blocked", blocked),
        ("blocked_near", [x and y for x, y in zip(close, blocked)]),
        ("dual_wait", [x == y == "W" for x, y in zip(a, b)]),
        ("same_action", [x == y for x, y in zip(a, b)]),
    ):
        q.fraction(k, hit)
    for k, hit in (
        ("repeat_block", [x == y and z for (x, y), z in zip(pairwise(a), blocked[1:])]),
        ("follow", [x == y and x in "UDLR" for x, y in zip(a[1:], b)]),
        ("change_near", [x != y and z for (x, y), z in zip(pairwise(a), close[1:])]),
        ("opposite", [x + y in ("UD", "DU", "LR", "RL") for x, y in pairwise(a)]),
    ):
        q.fraction(k, hit, start=2)


def repair(q, r):
    a = r["ops"]
    n = len(a)
    wrong = [0]
    cleared = None
    length = 1
    extra = 0
    for i, op in enumerate(a, 1):
        if op == "-":
            if length == 0:
                extra += 1
            else:
                length -= 1
                if wrong and wrong[-1] == length:
                    wrong.pop()
        else:
            if op == "x":
                wrong.append(length)
            length += 1
        if not wrong and cleared is None:
            cleared = i
    after = a[cleared:].count("x") if cleared is not None else 0
    first = (a + "-").index("-")
    end = f"窗口结束时余下错配 {len(wrong)} 个，空栈退格 {extra} 次。"
    start = (
        f"第 {cleared} 步第一次清零，之后又输入了 {after} 个错配字符。" if cleared else f"{n} 步内没有清零。"
    )
    q.fraction("more_wrong", (v == "x" for v in a))
    q.fraction("delete", (v == "-" for v in a))
    q.add("first_delete", first, f"第 {first + 1} 步首次退格。" if first < n else f"共 {n} 步，无退格。")
    q.add("unfixed", bool(wrong), end)
    q.add("pending", len(wrong), end)
    q.add("backtrack", extra, end)
    q.add("fix_delay", cleared or n + 1, start)
    q.add("wrong_after", after, start)
    q.add("repaired_fast", cleared is not None and cleared <= 2, start)
    for k, op in (("repeat_wrong", "x"), ("delete_run", "-")):
        v = longest(a, op)
        q.add(k, v, f"共 {a.count(op)} 次，最长连续 {v} 步。")


def turn(q, r):
    x = r["actions"]
    state = [tuple(map(float, row)) for row in r["state"]]
    n = len(x)
    m = n // 2
    run = longest(x, 0)
    q.add("n_speak", sum(x), f"{n} 个机会中发言 {sum(x)} 次。")
    q.add("silent_streak", run, f"未接话 {n - sum(x)} 次，最长连续 {run} 次。")
    q.fraction("speak_rate", x)
    q.fraction("early_rate", x[:m])
    q.fraction("late_rate", x[m:], start=m + 1)
    checks = {
        "close_speak": lambda s: s[1],
        "other_speak": lambda s: s[2],
        "near_speak": lambda s: s[3] < 3,
        "topic_speak": lambda s: s[6],
        "offtopic_speak": lambda s: not s[6],
        "busy_speak": lambda s: s[5] >= 7,
        "distant_speak": lambda s: s[3] > 4,
    }
    for k, test in checks.items():
        opportunities = [bool(test(v)) for v in state]
        q.fraction(
            k,
            (u and v for u, v in zip(opportunities, x)),
            prefix=f"情境出现 {sum(opportunities)} 次。按全部机会计。",
        )


def timing(q, r):
    ms = [float(z) for z in r["ms"]]
    kinds = [int(float(z)) for z in r["kind"]]
    n = len(ms)
    m = n // 2
    med = median(ms)
    avg = fmean(ms)
    sd = pstdev(ms)
    pos = 0.9 * (n - 1)
    order = sorted(ms)
    a = math.floor(pos)
    p = order[a] + (order[a + 1] - order[a]) * (pos - a)
    q.add("step_med", med, f"共 {n} 个间隔，中位数为 {med:.6g} 毫秒。")
    q.add("step_cv", sd / (avg + 1), f"总体标准差 {sd:.6g}，均值 {avg:.6g}。")
    q.add("step_q", (p + 1) / (med + 1), f"第 90 百分位 {p:.6g}，中位数 {med:.6g}。")
    q.summary("step_peak", ms, operation="max")
    q.summary("step_floor", ms, operation="min")
    log = [math.log1p(v) for v in ms]
    for key, d in [("step_auto", 1), ("step_auto2", 2)]:
        x, y = log[d:], log[:-d]
        u, v = fmean(x), fmean(y)
        cov = fmean((l - u) * (r - v) for l, r in zip(x, y))
        den = pstdev(x) * pstdev(y) + 1e-7
        q.add(key, cov / den, f"共 {n - d} 对，分子 {cov:.6g}，分母 {den:.6g}。")
    change = [b - a for a, b in pairwise(log)]
    q.summary("step_change", map(abs, change))
    q.fraction("step_turn", (u * v < 0 for u, v in pairwise(change)), start=3)
    q.add("step_unique", len(set(ms)) / n, f"{n} 个间隔中有 {len(set(ms))} 种数值。")
    q.fraction("step_long", (v > med * 2 for v in ms), prefix=f"门槛为 {med * 2:.6g} 毫秒。")
    q.fraction("step_fast", (v < 40 for v in ms))
    parts = [[v for k, v in zip(kinds, ms) if k == j] for j in range(3)]
    for key, x, y in [
        ("pause_ratio", parts[1], parts[0]),
        ("edit_ratio", parts[2], parts[0]),
        ("slowdown", ms[m:], ms[:m]),
    ]:
        p = median(x or ms)
        b = median(y or ms)
        q.add(key, (p + 1) / (b + 1), f"两组各有 {len(x)} 和 {len(y)} 条，用 ({p:.6g} + 1) ÷ ({b:.6g} + 1)。")


SPECS = {
    "desktop-workflow": ("apps", desktop),
    "interaction-pace": ("ms", timing),
    "error-recovery": ("ops", repair),
    "browser-exploration": ("hops", browser),
    "proactive-speaking": ("actions", turn),
    "restraint": ("actions", turn),
    "game-cooperation": ("events", teams),
    "game-exploration": ("points", grid),
}


def capture(values, domain, item):
    q = Ledger(RULES, NOTES[domain])
    field, runner = SPECS[domain]
    data = item[field]
    n = len(data)
    q.add("n_events", n, f"共 {n} 条。")
    if field in ("ops", "apps", "actions", "events"):
        shared(q, [r[0] for r in data] if field == "events" else data)
    runner(q, item)
    return q.finish(values, domain)
