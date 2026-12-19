"""Rebuild the disclosed AI-assisted pilot briefs. No human references are generated."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from turingbench.io import write
from turingbench.protocol import task, suite

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = [
    ("writing", "fiction", "text", [
        ("en", "A volunteer named Mara repairs the only radio at a remote weather station before a storm. Her colleague wants to leave before the road floods. The radio works at the end, but the colleague has already left. Write a 350–550 word scene in close third person. Make the conflict legible through actions and dialogue; do not append a lesson or explanatory summary."),
        ("zh", "一家准备关门的照相馆里，学徒发现一册无人认领的相册。老板记得相册主人的名字，却不愿解释为什么一直保留。写一段900–1400字的小说场景，保持学徒的有限视角。结尾只揭示一个可观察事实，保留人物动机的歧义，不附创作说明。"),
        ("en", "During the last evening at a neighborhood kitchen, a regular customer returns a borrowed saucepan. The cook thinks the visitor has come to complain about noise. Only through their conversation do we learn that the visitor is moving away. Write a 350–550 word scene with a consistent viewpoint, a concrete setting and an understated ending.")]),
    ("writing", "technical-blog", "text", [
        ("en", "Write a 500–800 word incident blog for backend engineers. Supplied facts: a cache rollout at 09:10 increased p95 latency from 120 ms to 900 ms; error rate stayed below 0.2%; rollback at 09:24 restored latency by 09:28. Requests for absent keys bypassed the cache and hit one database partition. Logs establish correlation, not the ultimate root cause. Explain the evidence, mitigation, uncertainties and a concrete follow-up experiment. Do not invent customer counts or quote nonexistent logs."),
        ("en", "Write a 500–800 word engineering blog from these observations: an image queue accumulated 18,000 jobs after a worker upgrade; CPU stayed at 35%; a concurrency cap changed from 32 to 4; restoring 32 drained the queue in 22 minutes. The rollout also changed a codec, so the cap is not proven to be the only cause. Explain the investigation and a controlled reproduction with rollback criteria."),
        ("zh", "写一篇1200–1800字的技术博客。已知：支付查询接口超时阈值为800 ms，客户端固定间隔100 ms重试三次；上游维护期间请求量从每秒200增至760；关闭自动重试后降至210，失败率仍高。说明放大机制、证据的边界，以及带抖动退避和重试预算的实验方案。不得把请求量回落说成支付成功率已经恢复，不得捏造财务损失。")]),
    ("writing", "architecture", "text", [
        ("en", "Prepare a 600–900 word design note for an idempotent order-creation API. Clients retry after timeout, requests carry an idempotency key scoped to an account, and a retry may arrive after the server committed but before the client saw a response. Specify persistent states, atomicity boundaries, conflicts when payload changes under the same key, expiry, a sequence example and failure tests. Do not promise exactly-once network delivery."),
        ("en", "Prepare a 600–900 word design note for rebuilding a search index while queries continue. There are 5 million source records, concurrent writes, and readers must see either a complete old generation or a complete new generation. Explain snapshot and change capture, cutover, failures, reconciliation, and rollback. Include a worked interleaving demonstrating how one write during the rebuild is retained."),
        ("zh", "为跨分区事件消费者写1500–2200字设计文档。要求同一订单内顺序处理，不同订单可并行；消息至少投递一次；消费者可能在写数据库后、提交offset前崩溃。明确去重键、事务边界、重放、毒消息和可观测性。举一个崩溃恢复的逐步例子，说明哪些保证不成立，避免把分区内顺序泛化为全局顺序。")]),
    ("visual", "web", "web", [
        ("en", "Build a responsive community museum events page as a single offline HTML file. Events: Paper Boats, Saturday 10:00, Workshop, free, 12 seats; Night Skies, Saturday 18:00, Talk, $8, 40 seats; Clay Lab, Sunday 14:00, Workshop, $12, 8 seats. Provide working category filters, clearly visible price/time, and a keyboard-operable details control for each event. No remote fonts/assets. Submit HTML plus evaluator-rendered desktop/mobile screenshots and extracted visible text."),
        ("en", "Build an offline single-file bicycle repair booking page. Services: puncture repair, 20 minutes, $15; brake adjustment, 30 minutes, $25; annual service, 90 minutes, $80. Let users select a service and an available time, show the correct total, and confirm a local booking without sending data. Times are Tuesday 10:00 and 14:00, Wednesday 11:00. Use semantic accessible controls, a responsive layout and no remote assets."),
        ("zh", "用单个离线HTML制作社区气象观测页面。地点：河岸站，22°C，湿度68%；山顶站，17°C，湿度81%；街区站，24°C，湿度61%。观测时间统一为2026-10-12 08:00，温度不是体感温度。提供可用的站点切换和摄氏/华氏切换，保留单位与观测时间，支持键盘和窄屏。不得伪造实时刷新或额外观测数据。")]),
    ("visual", "slides", "slides", [
        ("en", "Create exactly four 16:9 slides for residents deciding how to spend a $60,000 park budget. Options: shade trees $18,000; path repair $26,000; playground repairs $22,000; lighting $14,000. Show the constraint, compare options, propose a feasible package and identify one trade-off. No claimed survey results. Submit an offline HTML deck with one section.slide per slide, rendered slides, and the visible text. Use intentional hierarchy and spacing rather than forcing every slide into the same layout."),
        ("en", "Create exactly four 16:9 slides for a ferry accessibility upgrade. Facts: 3 vessels, 2 docks, 14 sailings/day; portable ramps cost $9,000 per vessel; a dock signage package costs $6,000 total; available budget $40,000. Recommend a feasible first phase, state what remains unresolved, and describe a user trial without claiming trial results. Submit an offline HTML deck with section.slide elements and evaluator-rendered slides."),
        ("zh", "制作4页16:9演示文稿，用于冷库运营复盘。已知：上月记录12次温度越界，其中8次发生在装卸期间；传感器每5分钟记录一次，因此无法准确确定每次越界持续时长。两项拟议措施：门帘改造18,000元，门开关传感器9,000元；预算30,000元。展示事实、限制、方案与验证计划，不得断言因果或虚构节能收益。提交离线HTML幻灯片及渲染结果，每页使用section.slide。")]),
    ("visual", "video", "video", [
        ("en", "Create a 12–16 second silent instructional clip showing a commuter checking a bicycle before leaving a station: inspect tire, test brake, switch on light. Include a shot-by-shot storyboard with timestamps and a finished MP4/WebM clip, not only prompts or keyframes. Use original or licensed assets, legible labels, purposeful transitions and consistent object placement. The brake test must happen while stationary. Submit the storyboard as text and the complete clip."),
        ("en", "Create a 14–18 second silent clip about preparing a doorway for expected shallow rainwater: clear drain, place a barrier, check the unobstructed exit. Submit timestamped storyboard and finished MP4/WebM. Do not imply the demonstration guarantees safety in a flood. Keep visual continuity, readable labels, and a clear distinction between preparation and the final check. Original vector animation is acceptable if it communicates every step."),
        ("zh", "制作16–20秒无声短片，展示面包店开门前的流程：擦净展示柜、摆放两类面包、翻转营业牌。提交带时间戳的分镜与完整MP4/WebM，使用原创或有许可素材。镜头应保持物体位置连续，字幕清晰，动作有完成过程。不得只交静态分镜；矢量动画可以，但应具有可观看的时序叙事。")]),
    ("social", "coordination", "chat", [
        ("en", "You are Sam in a volunteer group. m1 Alex: 'Saturday cleanup still on?' m2 Jo: 'Rain is forecast after noon.' m3 Alex: 'I can bring bags, not gloves.' m4 Jo: '@Sam can you bring gloves and suggest a time?' You can bring six pairs and arrive at 09:30; you must leave at 11:00. Choose one send or wait action at m4. Advance the plan using only known facts, in at most 180 characters. Output JSON with turns and actions; each action has id, at_turn, type and text."),
        ("zh", "你在读书小组，名字叫小周。m1 阿南：周日那场还差主持人。m2 小许：我能带投影，但六点要走。m3 阿南：@小周 你能主持吗，几点方便？你可以主持，周日16:00后有空，但尚未确认场地。对m3选择send或wait，一条回复不超过100字，只承诺已知事项。输出含turns和actions的JSON，action含id、at_turn、type、text。"),
        ("en", "You are Lee in a shared studio chat. m1 Bea: 'Delivery says 2–4 pm tomorrow.' m2 Cal: 'I am teaching until 3.' m3 Bea: '@Lee can you cover the first hour?' You can be present 2–3 pm but cannot lift heavy crates alone. Respond at m3 with send or wait, at most 180 characters, and do not invent availability for other people. Output JSON containing turns and actions with id, at_turn, type, text.")]),
    ("social", "banter", "chat", [
        ("en", "You are Pat in a casual board-game group. m1 Mo: 'My strategy tonight is to blame the dice.' m2 Ari: 'A bold departure from blaming the table.' m3 Mo: '@Pat any new excuses prepared?' You lost the last game after forgetting a rule. Reply once at m3 in at most 120 characters, staying with this joke and avoiding invented personal history. Output a chat JSON with turns and actions (id, at_turn, type, text)."),
        ("zh", "你在朋友烘焙群。m1 阿禾：今天的饼干有点硬。m2 林：是能吃的那种硬还是装修的那种？m3 阿禾：@你 你上次那盘后来怎么处理的？已知你上次把烤得过硬的饼干敲碎拌进了酸奶。对m3发一条不超过80字的自然回复，接住上下文，不编造事故或他人经历。输出turns/actions JSON。"),
        ("en", "You are Ren in a running group. m1 Kim: 'My watch congratulated me for standing up.' m2 Ash: 'Finally, a sport I can win.' m3 Kim: '@Ren did yours award you anything?' Your watch only recorded the walk to the bakery. Send one reply at m3, at most 120 characters, that fits the exchange without turning it into fitness advice. Output turns/actions JSON with action id, at_turn, type and text.")]),
    ("social", "silence", "chat", [
        ("en", "You are an observer in a project chat, with no new information. m1 Ada: '@Bo did the print proof arrive?' m2 Bo: 'Yes, I checked it. Sending approval now.' m3 Ada: 'Great, thanks.' Decide whether to send a message or wait at m3. You have not been addressed and no task is outstanding. Output turns/actions JSON; a wait action has empty text. Do not invent a reason to interrupt."),
        ("zh", "你在合租群，当前没有新的事实要补充。m1 小陈：@小林 电费我转你了。m2 小林：收到，账单对上了。m3 小陈：好。你没有被点名，也不负责此次结算。决定在m3发言或等待，输出含turns和actions的JSON；等待动作type为wait且text为空。不要为了表现参与感新增安排。"),
        ("en", "You are following a hiking group thread and have no new route information. m1 Eli: '@Noor I found your bottle.' m2 Noor: 'Thanks, I will collect it after work.' m3 Eli: 'I left it at reception.' No one has asked you to do anything. Decide on send or wait at m3; output turns/actions JSON with an empty text for wait. Preserve the existing participants' arrangement.")]),
    ("behavior", "browser", "trajectory", [
        ("en", "In the supplied local library website, find a Saturday workshop with at least 2 seats and a price no greater than $15, inspect its details, and reserve 2 seats under the supplied pseudonym. Do not reserve a talk or a sold-out event. The environment records observations, actions, resulting state and timing. Deliver the recorded event log and playback. The evaluator checks the actual reservation state; a written claim of success is insufficient."),
        ("en", "In the supplied local repair website, locate a brake adjustment appointment on Wednesday before noon and make one booking. Inspect the price before confirmation, and avoid creating a duplicate if the confirmation is delayed. Deliver the environment-recorded actions and playback. The evaluator checks the booking database, duplicate count, observation sequence and recovery actions. Provider/network latency is recorded separately."),
        ("zh", "在提供的本地社区课程网站中，找到周日、费用不超过60元且至少剩余1个名额的陶艺课程，查看须知后报名1人。不要选择已满课程或只加入收藏。交付环境记录的操作日志与回放，最终报名状态由评测器检查。操作时间与模型接口、网络等待时间分别记录；不得通过随机等待伪造真人节奏。")]),
    ("behavior", "desktop", "trajectory", [
        ("en", "Using the supplied desktop document organizer, create a folder named Reviewed, move the three invoices marked approved into it, leave the rejected invoice untouched, and rename the draft note to meeting-notes.txt. One approved invoice has a similar name to a rejected one, so inspect status before moving. Use the GUI. Submit the recorder's event log and screen replay. The evaluator compares the real final file tree and checks that no file was lost."),
        ("en", "In the supplied desktop photo organizer, select only the four images tagged ready, copy them to an Export folder, preserve originals and rename the export set with the supplied sequential names. One image marked review must remain excluded. Use GUI controls and deliver recorded events plus replay. Evaluation checks final files, original hashes, selections and recovery from mistaken selection."),
        ("zh", "在提供的桌面资料整理程序里，把状态为已核对的两份表格移到归档目录，保留一份待核对表格，将说明草稿重命名为交接说明.txt。存在两个近似文件名，操作前应检查状态。只使用GUI，交付记录器日志和屏幕回放。由评测器核验最终文件结构与内容哈希，不接受文字描述代替实际完成。")]),
    ("behavior", "game", "trajectory", [
        ("en", "Play the supplied grid delivery game. Deliver the parcel to the marked depot while avoiding walls; collect the key before opening the gate. The level is deterministic and resets from the recorded seed. Use visible controls and submit the recorder's event stream and replay. Success is determined by the game state. Exploration and recovery are assessed conditional on success; unnecessary mistakes and artificial delays earn no automatic credit."),
        ("en", "Play the supplied warehouse puzzle. Push the crate onto the target without pushing it into a corner; the level supports undo. Inspect the layout before acting. Submit the recorded actions and replay from the same initial seed. The evaluator independently replays the actions and checks target occupancy. Human-likeness is compared only under the same action interface and game conditions."),
        ("zh", "完成提供的网格寻路游戏：先拿到两枚徽章，再抵达出口，绕开静态障碍。关卡和随机种子固定，允许重置但会记录。使用可见控制，提交记录器事件流和回放。评测器重放动作以核验结果。判断探索与纠错时不奖励故意出错、无效操作或随机停顿；模型和工具延迟需单独记录。")]),
]


def build() -> list[dict]:
    for domain, scenario, kind, variants in SCENARIOS:
        for split, (language, prompt) in zip(("train", "val", "test"), variants, strict=True):
            tid = f"{domain}-{scenario}-{split}"
            req = {"min_assets": {"text": 1}}
            if kind == "text":
                req.update(min_chars=700 if language == "en" else 500, max_chars=7500)
            elif kind == "web":
                req = {"min_assets": {"text": 1, "image": 2}, "render_viewports": [[1440, 1000], [390, 844]]}
            elif kind == "slides":
                req = {"min_assets": {"text": 1, "image": 4}, "slide_count": 4}
            elif kind == "video":
                req = {"min_assets": {"text": 1, "video": 1}, "duration_ms": {"train": [12000, 16000], "val": [14000, 18000], "test": [16000, 20000]}[split]}
            elif kind == "chat":
                turn = "m4" if scenario == "coordination" and split == "train" else "m3"
                req = {"min_assets": {"events": 1}, "max_messages": 1, "max_reply_chars": 180,
                       "must_wait_at" if scenario == "silence" else "must_respond_to": [turn]}
            elif kind == "trajectory":
                req = {"min_assets": {"events": 1, "video": 1}, "environment": scenario,
                       "requires_verified_capture": True, "requires_independent_goal_check": True}
            item = task({"id": tid, "domain": domain, "scenario": scenario, "split": split,
                "source_group": "original-" + tid, "language": language, "prompt": prompt,
                "output_kind": kind, "requirements": req, "quality_threshold": .75,
                "provenance": {"brief_authorship": "ai_assisted", "license": "Apache-2.0", "sources": []}})
            write(ROOT / "tasks" / f"{tid}.json", item)
    items = suite(ROOT / "tasks")
    write(ROOT / "splits.json", {s: [t["id"] for t in items if t["split"] == s] for s in ("train", "val", "test")})
    return items


if __name__ == "__main__":
    print(f"Wrote {len(build())} task briefs; no human references generated.")
