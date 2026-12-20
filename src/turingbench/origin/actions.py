"""Observable, identity-independent event summaries for the eight trajectory tasks."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby

import numpy as np

ACTION_NAMES = {
    "n_events": "记录步数",
    "same_run": "最长相同行为占比",
    "action_entropy": "动作分布熵（比特）",
    "switch": "相邻行为变化率",
    "lag2": "隔一步回到相同行为的比例",
    "recur": "已见状态再次出现比例",
    "breadth": "不同状态数",
    "main_share": "最常见状态占比",
    "new_late": "后半程首次出现的应用占比",
    "pair_back": "三步内回切原应用的比例",
    "gap_return": "应用重访的平均间隔",
    "gap_spread": "重访间隔标准差",
    "div_shift": "后半段与前半段的应用种数差",
    "trans_var": "不同有向切换占比",
    "dominant_loop": "最常见两应用切换占比",
    "revisit_late": "后半段旧应用占比",
    "arrival": "窗口内到达目标",
    "back": "返回操作比例",
    "revisit": "重复页比例",
    "drift": "离目标更远的步数占比",
    "progress": "向目标靠近的步数占比",
    "sideways": "目标距离不变比例",
    "lost_ground": "最接近目标后退回的距离",
    "efficiency": "每步缩短的最短路径距离",
    "finish_dist": "最后一步距目标的跳数",
    "degree_mid": "经过页面的出链数中位数",
    "degree_max": "经过页面的最大出链数",
    "category": "与目标同类页面比例",
    "offcourse": "连续未接近目标的最长步数",
    "late_effort": "后半段接近目标的步数占比",
    "step_med": "按键间隔中位数（毫秒）",
    "step_cv": "按键间隔变异系数",
    "step_q": "按键间隔九十分位与中位之比",
    "step_peak": "最长按键间隔（毫秒）",
    "step_floor": "最短按键间隔（毫秒）",
    "step_auto": "相邻对数间隔相关",
    "step_auto2": "隔次对数间隔相关",
    "step_change": "相邻对数间隔绝对变化均值",
    "step_turn": "速度变化反向比例",
    "step_unique": "不同毫秒间隔占比",
    "step_long": "超过中位数两倍的间隔占比",
    "step_fast": "不足 40 毫秒的间隔占比",
    "pause_ratio": "分隔符与普通键间隔中位数之比",
    "edit_ratio": "退格与普通键间隔中位数之比",
    "slowdown": "后半程与前半程间隔中位数之比",
    "more_wrong": "后续错配输入占比",
    "delete": "退格比例",
    "first_delete": "首次退格前的步数",
    "unfixed": "窗口末仍存在错配",
    "pending": "剩余错配字符数",
    "backtrack": "回删到原错配前的步数",
    "fix_delay": "首次消除错配所需步数（超窗加一）",
    "wrong_after": "再次错配次数",
    "repeat_wrong": "连续错配的最长步数",
    "delete_run": "连续退格最长步数",
    "repaired_fast": "两步内消除错配",
    "n_speak": "紧接发言次数",
    "speak_rate": "紧接发言比例",
    "silent_streak": "连续未接话机会数",
    "close_speak": "有收尾词且接话的机会占比",
    "other_speak": "点到他人且接话的机会占比",
    "near_speak": "近期说过话且接话的机会占比",
    "topic_speak": "词语重叠且接话的机会占比",
    "offtopic_speak": "无长词重叠且接话的机会占比",
    "busy_speak": "多人活跃且接话的机会占比",
    "distant_speak": "间隔超过四轮且接话的机会占比",
    "early_rate": "前半段紧接发言比例",
    "late_rate": "后半段紧接发言比例",
    "wait": "等待动作比例",
    "interact": "物品交互动作比例",
    "stuck": "方向输入未改变位置比例",
    "blocked": "方向输入未改变位置或朝向比例",
    "blocked_near": "靠近同伴时位置朝向均未改变的方向输入占比",
    "repeat_block": "连续原地同向输入占比",
    "dual_wait": "双方同时等待比例",
    "same_action": "与同伴同一动作占比",
    "follow": "下一步跟随同伴方向输入占比",
    "change_near": "靠近同伴时切换动作占比",
    "opposite": "相邻反向输入比例",
    "search_repeat": "重复采样格点比例",
    "search_stay": "原地再次采样占比",
    "search_edge": "边界选点占比",
    "search_corner": "角落选点占比",
    "search_step": "平均格点步长",
    "search_spread": "格点步长标准差",
    "search_far": "超过五格的移动占比",
    "search_near": "相邻一格移动占比",
    "search_bend": "折返移动占比",
    "search_late": "后半段与前半段平均步长差",
    "search_area": "采样范围占整张地图面积比",
    "search_finish": "首尾选点距离",
    "search_axis": "只沿一个坐标轴移动的比例",
}


def longest(sequence, target):
    return max([0, *(sum(1 for _ in group) for key, group in groupby(sequence) if key == target)])


def common(actions):
    n = len(actions)
    freq = Counter(actions)
    entropy = -sum(k / n * math.log2(k / n) for k in freq.values())
    run = max(sum(1 for _ in g) for _, g in groupby(actions))
    return dict(
        n_events=n,
        same_run=run / n,
        action_entropy=entropy,
        switch=sum(a != b for a, b in zip(actions, actions[1:])) / max(1, n - 1),
        lag2=sum(a == b for a, b in zip(actions, actions[2:])) / max(1, n - 2),
    )


def desktop(item):
    apps = item["apps"]
    if not isinstance(apps, list) or any(not isinstance(v, (int, str)) for v in apps):
        raise ValueError("请用数组提供匿名窗口编号")
    n, mid = len(apps), len(apps) // 2
    if not 6 <= n <= 300:
        raise ValueError("Expected 6–300 foreground events")
    ids = {}
    a = [ids.setdefault(v, len(ids)) for v in apps]
    returns, last, revisit = [], {}, []
    for i, v in enumerate(a):
        revisit.append(int(v in last))
        if v in last:
            returns.append(i - last[v])
        last[v] = i
    transitions = list(zip(a, a[1:]))
    return dict(
        **common(a),
        breadth=len(set(a)),
        main_share=max(Counter(a).values()) / n,
        recur=sum(revisit) / n,
        new_late=len(set(a[mid:]) - set(a[:mid])) / (n - mid),
        pair_back=sum(v in a[i - 3 : i] for i, v in enumerate(a) if i >= 3) / (n - 3),
        gap_return=np.mean(returns or [0]),
        gap_spread=np.std(returns or [0]),
        div_shift=len(set(a[mid:])) - len(set(a[:mid])),
        trans_var=len(set(transitions)) / (n - 1),
        dominant_loop=max(Counter(tuple(sorted(t)) for t in transitions).values()) / (n - 1),
        revisit_late=sum(v in set(a[:mid]) for v in a[mid:]) / (n - mid),
    )


def navigation(item):
    data = np.array(item["hops"], float)
    if data.ndim != 2 or data.shape[1] != 5 or not 1 <= len(data) <= 12:
        raise ValueError("Expected 1–12 hops with five fields")
    distance, back, revisit, degree, topic = data.T
    if (
        not np.all(np.isfinite(data))
        or not np.all(np.isin(data[:, [1, 2, 4]], [0, 1]))
        or np.any((distance < 0) | (distance > 10))
        or np.any(degree < 0)
        or not np.all(data == np.floor(data))
        or not 0 < float(item["initial"]) <= 10
    ):
        raise ValueError("请核对路径距离、出链数和布尔值")
    progress = -np.diff(np.r_[float(item["initial"]), distance])
    n = len(distance)
    return dict(
        n_events=n,
        arrival=distance[-1] == 0,
        back=back.mean(),
        revisit=revisit.mean(),
        drift=np.mean(progress < 0),
        progress=np.mean(progress > 0),
        sideways=np.mean(progress == 0),
        lost_ground=distance[-1] - min(min(distance), float(item["initial"])),
        efficiency=np.mean(progress),
        finish_dist=distance[-1],
        degree_mid=np.median(degree),
        degree_max=max(degree),
        category=topic.mean(),
        offcourse=longest(progress <= 0, True),
        late_effort=np.mean(progress[n // 2 :] > 0),
    )


def pace(item):
    ms, kind = (np.asarray(item[k], dtype=float) for k in ["ms", "kind"])
    if (
        ms.ndim != 1
        or kind.ndim != 1
        or not np.all(np.isfinite(ms))
        or not 8 <= len(ms) <= 256
        or len(ms) != len(kind)
        or np.any(ms < 0)
        or not np.all(np.isin(kind, [0, 1, 2]))
    ):
        raise ValueError("Expected equal, nonnegative interval and event arrays")
    med = np.median(ms)
    mid = len(ms) // 2
    step = np.log1p(ms)
    adj = np.diff(step)

    def lag(k):
        a, b = step[k:], step[:-k]
        return np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std() + 1e-7)

    def timing(k):
        return np.median(ms[kind == k]) if np.any(kind == k) else med

    return dict(
        n_events=len(ms),
        step_med=med,
        step_cv=ms.std() / (ms.mean() + 1),
        step_q=(np.percentile(ms, 90) + 1) / (med + 1),
        step_peak=max(ms),
        step_floor=min(ms),
        step_auto=lag(1),
        step_auto2=lag(2),
        step_change=np.mean(np.abs(adj)),
        step_turn=np.mean(adj[1:] * adj[:-1] < 0),
        step_unique=len(set(ms)) / len(ms),
        step_long=np.mean(ms > 2 * med),
        step_fast=np.mean(ms < 40),
        pause_ratio=(timing(1) + 1) / (timing(0) + 1),
        edit_ratio=(timing(2) + 1) / (timing(0) + 1),
        slowdown=(np.median(ms[mid:]) + 1) / (np.median(ms[:mid]) + 1),
    )


def repair(item):
    a = item["ops"]
    if not isinstance(a, str) or not 3 <= len(a) <= 60 or set(a) - set("+-x"):
        raise ValueError("Expected +, x and - after the initial error")
    stack, done, extra, again = ["x"], len(a) + 1, 0, 0
    for i, op in enumerate(a, 1):
        if op == "-":
            if stack:
                stack.pop()
            else:
                extra += 1
        else:
            stack.append(op)
            if done < i and op == "x":
                again += 1
        if "x" not in stack:
            done = min(done, i)
    return dict(
        **common(a),
        more_wrong=a.count("x") / len(a),
        delete=a.count("-") / len(a),
        first_delete=a.index("-") if "-" in a else len(a),
        unfixed="x" in stack,
        pending=stack.count("x"),
        backtrack=extra,
        fix_delay=done,
        wrong_after=again,
        repeat_wrong=longest(a, "x"),
        delete_run=longest(a, "-"),
        repaired_fast=done <= 2,
    )


def conversation(item):
    state = np.array(item["state"], float)
    actions = item["actions"]
    if (
        not isinstance(actions, list)
        or state.shape != (len(actions), 9)
        or not 4 <= len(actions) <= 40
        or not set(actions) <= {0, 1}
        or not np.isfinite(state).all()
        or np.any(state < 0)
        or not np.all(np.isin(state[:, [0, 1, 2, 6, 8]], [0, 1]))
    ):
        raise ValueError("Expected 4–40 binary actions with nine state values each")
    x = np.array(actions)
    mid = len(x) // 2
    return dict(
        **common(actions),
        n_speak=sum(x),
        speak_rate=x.mean(),
        silent_streak=longest(x, 0),
        close_speak=np.mean(x * state[:, 1]),
        other_speak=np.mean(x * state[:, 2]),
        near_speak=np.mean(x * (state[:, 3] < 3)),
        topic_speak=np.mean(x * state[:, 6]),
        offtopic_speak=np.mean(x * (state[:, 6] == 0)),
        busy_speak=np.mean(x * (state[:, 5] >= 7)),
        distant_speak=np.mean(x * (state[:, 3] > 4)),
        early_rate=x[:mid].mean(),
        late_rate=x[mid:].mean(),
    )


def game(item):
    events = item["events"]
    if not 3 <= len(events) <= 5000 or any(len(r) != 5 for r in events):
        raise ValueError("Expected a sequence of five-field cooperative actions")
    a, b, near, still, blocked = map(list, zip(*events))
    if set(a + b) - set("UDLRWI") or set(near + still + blocked) - {0, 1}:
        raise ValueError("Invalid move")
    n = len(a)
    return dict(
        **common(a),
        wait=a.count("W") / n,
        interact=a.count("I") / n,
        stuck=sum(still) / n,
        blocked=sum(blocked) / n,
        blocked_near=np.mean([i * j for i, j in zip(near, blocked)]),
        repeat_block=np.mean([a[i] == a[i - 1] and blocked[i] for i in range(1, n)]),
        dual_wait=np.mean([x == y == "W" for x, y in zip(a, b)]),
        same_action=np.mean([x == y for x, y in zip(a, b)]),
        follow=np.mean([x == y and x in "UDLR" for x, y in zip(a[1:], b)]),
        change_near=np.mean([near[i] and a[i] != a[i - 1] for i in range(1, n)]),
        opposite=np.mean([x + y in ("UD", "DU", "LR", "RL") for x, y in zip(a, a[1:])]),
    )


def grid(item):
    a = np.asarray(item["points"], float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not 4 <= len(a) <= 500
        or not np.all((a >= 0) & (a <= 10) & (a == np.floor(a)))
    ):
        raise ValueError("Expected points on an 11×11 grid")
    delta = np.diff(a, axis=0)
    dist = np.linalg.norm(delta, axis=1)
    n = len(a)
    mid = len(dist) // 2
    far = np.sum((a == 0) | (a == 10), axis=1)
    return dict(
        n_events=n,
        search_repeat=1 - len(set(map(tuple, a))) / n,
        search_stay=np.mean(dist == 0),
        search_edge=np.mean(far >= 1),
        search_corner=np.mean(far == 2),
        search_step=dist.mean(),
        search_spread=dist.std(),
        search_far=np.mean(dist > 5),
        search_near=np.mean((dist > 0) & (dist <= 1.42)),
        search_bend=np.mean(np.sum(delta[:-1] * delta[1:], axis=1) < 0),
        search_late=dist[mid:].mean() - dist[:mid].mean(),
        search_area=np.prod(np.ptp(a, axis=0) + 1) / 121,
        search_finish=np.linalg.norm(a[0] - a[-1]),
        search_axis=np.mean(np.sum(delta == 0, axis=1) == 1),
    )


ACTIONS = {
    "browser-exploration": navigation,
    "desktop-workflow": desktop,
    "error-recovery": repair,
    "game-cooperation": game,
    "game-exploration": grid,
    "interaction-pace": pace,
    "proactive-speaking": conversation,
    "restraint": conversation,
}


def features(item, domain):
    vals = ACTIONS[domain](item)
    if not all(math.isfinite(float(v)) for v in vals.values()):
        raise ValueError("Invalid activity values")
    return {k: round(float(v), 7) for k, v in vals.items()}
