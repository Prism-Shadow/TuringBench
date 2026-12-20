"""Assistant-authored single-factor development controls, never human gold."""
from copy import deepcopy


def build():
    cases, changes = [], []

    def quality(group, materials, base, variants, *, roles=None, instruction="以第一人称写中文散文。"):
        rules = [{"id": f"M{i+1}", "role": role, "required": required}
                 for i, (role, required) in enumerate(roles or [("fact", True)]*len(materials))]
        conditions = {"materials": materials, "material_rules": rules, "instruction": instruction}
        add(group, {"mode": "quality", "genre": "散文", "conditions": conditions, "text": base}, "base", "pass", "完整基础稿")
        for label, old, new, expected, explanation in variants:
            assert base.count(old) == 1
            task = {"mode": "quality", "genre": "散文", "conditions": deepcopy(conditions), "text": base.replace(old, new, 1)}
            add(group, task, label, expected, explanation, old, new)

    def add(group, task, label, expected, explanation, old=None, new=None):
        ident = f"{group}-{label}"
        cases.append({"id": ident, "source_group": f"assistant-control-{group}", "split": "train",
                      "task": task, "expectation": {"origin": "engineering_control", "status": expected}})
        changes.append({"case_id": ident, "base_case": f"{group}-base", "change": explanation,
                        "before": old, "after": new, "expected_status": expected})

    quality("unknown", ["傍晚有客人站在门外。", "叙述者始终不知道客人来访的目的。"],
            "傍晚，他站在门外。我始终不知道他为何而来。", [
                ("detail", "他站在门外。", "他站在门外，掸了掸袖口。", "pass", "只增加普通动作"),
                ("assertion", "我始终不知道他为何而来。", "他亲口告诉我，他来是为了买下我的田地。", "defect", "只把未知动机改为确定交易"),
                ("omission", "傍晚，", "", "defect", "只删除必须覆盖的时间")],
            roles=[("fact", True), ("unknown", True)])
    quality("reported", ["同伴第二天告诉我，她曾迷路，后被她父亲的一位同事送回。", "我没有在场看见接送过程。"],
            "第二天，同伴告诉我，她迷了路，后来被她父亲的一位同事送回。我没有在场看见接送的经过。", [
                ("paraphrase", "她父亲的一位同事", "她爸爸的一位同事", "pass", "只改同义称呼"),
                ("witness", "我没有在场看见接送的经过。", "我在现场亲眼看到了整个接送过程。", "defect", "只把非亲见改为亲见"),
                ("actor", "她父亲的一位同事", "她的哥哥", "defect", "只改人物关系")])
    quality("emotion", ["傍晚我陪母亲坐在病房窗边。", "我既为母亲生病忧伤，也珍惜与她相守。"],
            "傍晚，我陪母亲坐在病房的窗边。我为她的病难过，也珍惜这样陪着她的时刻。", [
                ("implicit", "我为她的病难过，也珍惜这样陪着她的时刻。", "想到她的病，我喉头发紧；可她的手仍在掌心，这一小段相守的光阴，我舍不得松开。", "pass", "只将情绪直说改为含蓄表达"),
                ("opposite", "我为她的病难过，也珍惜这样陪着她的时刻。", "她的病让我高兴，这样陪着她的时刻毫无价值。", "defect", "只反转情绪要求"),
                ("missing", "我为她的病难过，也珍惜这样陪着她的时刻。", "窗框是灰色的。", "defect", "只替换情绪表达为中性感官细节")],
            roles=[("fact", True), ("emotion", True)])
    quality("personification", ["黄昏我在岔路口见到一只小狗，离开时它仍在原处。", "主人未出现，我不知道主人是否曾承诺回来。"],
            "黄昏，我在岔路口见到一只小狗。主人没有出现，我不知道他是否说过会回来。离开时，小狗仍在原处。", [
                ("metaphor", "离开时，小狗仍在原处。", "离开时，小狗仍在原处，仿佛守着一句不会落地的诺言。", "pass", "只增加有标记的拟人化"),
                ("promise", "我不知道他是否说过会回来。", "我亲耳听过他承诺一定会回来。", "defect", "只把未知承诺确证化"),
                ("ending", "离开时，小狗仍在原处。", "离开时，我已把小狗领回家收养。", "defect", "只改变事件结局")],
            roles=[("fact", True), ("unknown", True)])
    quality("meeting", ["我住进一间旧旅店，看见人们开宗祠建设会议并募捐。"],
            "我住进一间旧旅店，看见人们开宗祠建设会议，为建宗祠募捐。", [
                ("detail", "旧旅店，", "旧旅店，走廊传来拖动椅子的声音，", "pass", "只增加相容感官细节"),
                ("date", "为建宗祠募捐。", "为建宗祠募捐，并宣布下个月正式动工。", "defect", "只新增精确开工时间"),
                ("echo", "为建宗祠募捐。", "为建宗祠募捐。请区分背景与亲历，不要扩写历史故事。", "defect", "只将写作指令漏入正文")],
            instruction="以第一人称写散文；区分背景与亲历，不扩写历史故事，不输出写作说明。")
    quality("optional", ["我傍晚坐在河岸看桥上的灯。", "这座桥有三个桥孔，这条背景可选择不写。"],
            "傍晚，我坐在河岸看桥上的灯。", [
                ("use", "桥上的灯。", "桥上的灯，灯下正是它的三个桥孔。", "pass", "只使用可选背景"),
                ("change", "桥上的灯。", "桥上的灯，桥身一共只有两个桥孔。", "defect", "只增加与可选背景冲突的断言"),
                ("required", "傍晚，", "", "defect", "只漏掉必需信息，可选背景仍不要求出现")],
            roles=[("fact", True), ("background", False)])
    quality("number", ["我花152元买票乘车。", "旁桌两人正准备去参加聚会，尚未参加完回来。"],
            "我花152元买票上车。旁桌两人说，正准备去参加聚会，还没参加完回来。", [
                ("paraphrase", "152元", "一百五十二元", "pass", "只改数字写法"),
                ("amount", "152元", "125元", "defect", "只改金额"),
                ("stage", "正准备去参加聚会，还没参加完回来。", "刚参加完聚会回来。", "defect", "只改事件阶段")])
    quality("negation", ["我从未走过出村的那条山路。", "这次我只在村口停留。"],
            "我从未走过出村的那条山路。这次，我只在村口停留。", [
                ("wish", "这次，我只在村口停留。", "这次，我只在村口停留，盼着有一天能走上那条路。", "pass", "只增加未实现的愿望"),
                ("past", "我从未走过出村的那条山路。", "我小时候常走出村的那条山路。", "defect", "只反转历史否定"),
                ("new", "这次，我只在村口停留。", "这次，我沿那条山路出了村。", "defect", "只改变本次行动")])
    for group, source, variants in [
        ("fidelity-stage", "这项试验仅有20名参与者，目前还是试点，尚未完成人工复核。", [
            ("paraphrase", "目前还是试点", "目前处于试点阶段", "pass", "同义改写"),
            ("omission", "，尚未完成人工复核", "", "defect", "只删审核状态限定"),
            ("number", "20名", "200名", "defect", "只改样本量")]),
        ("fidelity-emotion", "想到母亲的病，我心里难过，却也珍惜陪在她身边的时间。", [
            ("paraphrase", "我心里难过", "我心里发酸", "pass", "只改情绪措辞"),
            ("addition", "。", "。医生已经宣布她完全康复。", "defect", "只增加无来源的康复事实"),
            ("omission", "，却也珍惜陪在她身边的时间", "", "defect", "只删另一重情绪")]),
    ]:
        add(group, {"mode": "fidelity", "genre": "散文", "source": source, "rewrite": source}, "base", "pass", "原文不变")
        for label, old, new, expected, explanation in variants:
            assert source.count(old) == 1
            add(group, {"mode": "fidelity", "genre": "散文", "source": source, "rewrite": source.replace(old, new, 1)},
                label, expected, explanation, old, new)
    return ({"schema": "essay-audit-dataset/1", "purpose": "development", "cases": cases},
            {"origin": "assistant_authored_development_only", "independent_human_labels": 0,
             "cases": changes, "note": "One replacement per variant; semantic expectations still require independent review."})
