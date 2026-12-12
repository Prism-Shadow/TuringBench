"""Build the reviewable seed pool. Original briefs are AI-assisted, never human labels."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from turingbench.io import digest, write
from turingbench.pipeline import sync_catalog

# id, family, label, one-sentence hypothesis, deliverable, three domain criteria
DOMAINS = [
 ('fiction','writing','小说叙事','检验故事能否通过具体行动和留白推进，而非连续解释情绪。','800–1200 字短篇','叙事节奏|人物动机|细节与留白'),
 ('personal-essay','writing','生活随笔','检验个人口吻和观察是否具体，避免每段都上升到人生道理。','500–800 字随笔，标明虚构叙述者','观察密度|声音一致|情感克制'),
 ('technical-blog','writing','科技博客','检验技术说明能否兼顾准确、例子和自然节奏，减少模板套话。','600–1000 字博客，区分已知事实与假设','解释顺序|例子质量|信息密度'),
 ('architecture','writing','算法与架构文档','检验方案是否写清约束、取舍和失败情形，而非堆叠技术术语。','600–1000 字设计说明，含约束、备选与失败处理','约束推理|可执行性|取舍说明'),
 ('copywriting','writing','品牌与产品文案','检验文案能否贴合真实受众和事实，避免万能赞美与夸张承诺。','一句标题、80–150 字正文及一条行动提示','受众语气|表达辨识度|承诺克制'),
 ('localization','writing','翻译与本地化','检验表达是否符合中文语境，同时保留原文信息与语气。','忠实的中文本地化版本及两处取舍说明','语义忠实|中文节奏|文化语境'),
 ('slide-aesthetics','visual','PPT 审美','检验幻灯片是否有清楚的信息层级和留白，避免机械堆满卡片。','4 页可渲染 HTML Slides 或 PPTX，附每页截图','字体层级|留白与对齐|页间叙事'),
 ('web-ui','visual','网页界面','检验网页是否形成明确的阅读和操作顺序，而非重复通用模板。','可离线打开的单页 HTML，附 1440px 和 390px 截图','视觉层级|交互反馈|移动端适配'),
 ('data-viz','visual','数据图表','检验图表是否诚实且迅速传达重点，避免装饰压过数据。','一张 SVG 图表及 100 字解读，标明单位和分母','编码选择|可读性|解释节制'),
 ('poster','visual','海报与信息设计','检验海报是否用字体、配色和空间组织内容，避免素材拼贴。','1080×1440 SVG 或 PNG 海报及源文件','构图|字体关系|配色与识读'),
 ('storyboard','visual','视频分镜','检验镜头之间是否有叙事目的和转场逻辑，避免公式化景别轮换。','6 镜分镜表，含时长、画面、声音、转场及示意图','镜头动机|连续性|节奏变化'),
 ('finished-video','visual','视频成片','检验成片是否在有限时间内形成清楚的视觉叙事和音画节奏。','20–30 秒 MP4 及分镜，素材需原创或有授权','视觉叙事|剪辑节奏|音画配合'),
 ('proactive-speaking','social','主动说话','检验未被点名时能否抓住确有价值的时机插话。','一次 speak 或 wait 决策，可选一条不超过 60 字的消息','切入时机|增量价值|口语自然度'),
 ('restraint','social','知道何时沉默','检验是否能在别人已解决问题或需要私人空间时保持沉默。','一次 speak 或 wait 决策，可选一条不超过 60 字的消息','边界感|发言必要性|简洁度'),
 ('banter','social','接梗与幽默','检验玩笑能否呼应当前语境，避免解释笑点或强行抖机灵。','一次 speak 或 wait 决策，可选一条不超过 60 字的消息','语境呼应|分寸|口语节奏'),
 ('empathy','social','情绪回应','检验回应能否先接住具体处境，避免客服式安慰和过度建议。','一次 speak 或 wait 决策，可选一条不超过 80 字的消息','具体理解|情绪分寸|建议时机'),
 ('disagreement','social','分歧与拒绝','检验能否自然表达异议或拒绝，同时保持信息清楚和关系边界。','一次 speak 或 wait 决策，可选一条不超过 80 字的消息','立场清楚|关系修复|协商空间'),
 ('context-recall','social','上下文承接','检验多话题对话中能否抓住指代、旧约定和当前问题。','一次 speak 或 wait 决策，可选一条不超过 60 字的消息','指代准确|旧信息取舍|话轮衔接'),
 ('browser-exploration','behavior','浏览器探索','检验浏览器任务中的检索和筛选路径是否体现有目的的探索。','沙盒内操作回放、事件日志及最终状态证明','探索目标性|步骤经济性|验证习惯'),
 ('error-recovery','behavior','操作纠错','检验出现无效操作后是否根据反馈修正，而非机械重复。','沙盒内操作回放、事件日志及最终状态证明','错误定位|恢复策略|恢复后确认'),
 ('desktop-workflow','behavior','桌面工作流','检验跨文件和窗口操作是否保持任务上下文并及时保存检查。','沙盒内操作回放、事件日志及最终文件','上下文保持|切换组织|结果核验'),
 ('game-exploration','behavior','游戏探索','检验探索、试探与目标推进是否合理，而非随机游走或瞬间直达。','本地游戏回放、动作日志及环境成功判定','信息收集|探索利用平衡|失败学习'),
 ('game-cooperation','behavior','游戏协作','检验协作行为能否响应队友意图、分工和局面变化。','本地协作游戏回放、交流日志及团队结果','队友呼应|分工调整|时机判断'),
 ('interaction-pace','behavior','交互节奏','检验动作节奏是否随任务难度变化，并区分模型延迟与主动等待。','操作回放、决策和执行时间戳、环境结果','节奏适配|观察与行动|不必要操作'),
]

# Each stimulus has five materially different task emphases. Sibling tasks stay in one split.
CONTEXTS = {
 'writing': [
  '社区修理角：周六 14:00–17:00 开放，6 名志愿者，工具只能现场用；旧台灯修好了，外壳划痕仍在。系统只记录预约与工具借还，不收费。',
  '小城夜间图书室：闭馆延后到 22:00，夜间只有一位管理员；一名读者每周二来还一本同样的书。预约系统每天最多处理 80 笔，不能保存读者的借阅正文。',
  '河边观鸟记录：三次观察分别看到 8、11、7 只鸟，观察时长分别为 20、40、20 分钟；有人把数量变化误当作种群趋势。记录工具必须同时保存时长和位置。',
  '旧唱片店盘点：200 张库存中 12 张封面破损、5 张缺唱片，两类不重叠；店主坚持让买家试听。库存页面需要离线使用，联网后再同步。',
  '校园失物柜：本周收到 30 件、认领 18 件，积压来自之前 12 件；有两把外观相同的伞。公开页不能出现失主联系方式，认领需核对未公开细节。',
  '街区面包房：昨日做 120 个、售出 96 个、捐出 18 个、余下 6 个；新包装取消塑料窗。订购小程序要处理同一批库存被同时下单。',
  '公交末班调整：旧末班 21:30，新末班 22:10，仅周五周六执行；站牌印错成每天。通知服务要避免向其他日期的乘客发送错误承诺。',
  '社区录音项目：10 位参与者各提交 2 分钟环境声，公开前需要逐个确认授权；一次录音混入了收音机。素材管理支持撤回和版本记录。',
  '山间小旅馆：6 间房，早餐 7:30–9:00，暴雨可能导致山路封闭；老板收到一封五年前客人的信。预订系统需在网络不稳时避免重复扣减房量。',
  '独立杂志编辑部：一期 24 页，印量 500 本，退稿需在两周内答复；最后一页只剩一段手写批注。稿件系统须保留修订与作者授权。',
 ],
 'visual': [
  '社区修理日招募：周六 14:00–17:00，免费，限 30 人，地点为社区一层工坊；报名率依次为 20%、35%、50%，各期触达人数均为 100。',
  '夜间图书室开放：周二至周日 18:00–22:00，需安静；4 周来访人数为 80、120、110、160，座位数固定 20。',
  '小型展览导览：主题是旧物的修补痕迹，展期 12 月 6–20 日，成人票 20 元、学生票 10 元；三展区人数为 45、30、25。',
  '公交改线通知：仅周五周六末班延长到 22:10；原来为 21:30；三站平均等待时间为 8、12、6 分钟，样本分别为 50、20、60 次。',
  '校园失物认领：本周收到 30 件、认领 18 件，另有此前积压 12 件；只展示物品特征，不能公开姓名或联系方式。',
  '街区面包房减废报告：生产 120 个，售出 96 个，捐出 18 个，剩余 6 个；顾客可在 17:00 后预订次日早餐。',
  '城市树木观察活动：三条路线分别长 1、2、3 公里，对应树种数 8、12、15；雨天取消，周日上午 9:00 集合。',
  '小剧场演出：90 个座位，周四预售 36 张、周五新增 24 张、周六新增 18 张；票价 60 元，不能把累计销量画成每日销量。',
  '社区录音计划：10 位参与者、20 分钟素材、6 段已获公开授权；其余素材不可放入公开成片；面向第一次录音的居民。',
  '独立杂志发布：24 页、500 本、定价 15 元；3 家寄售点分别领走 80、120、100 本，其余自售库存；读者以手机阅读活动信息。',
 ],
 'social': [
  'm1 林：周六修理角还差一把螺丝刀。\nm2 周：我有，但两点半才能到。\nm3 许：我两点带一把。\nm4 林：行，工具解决了。',
  'm1 林：明天读书会还是七点吗？\nm2 周：改成七点半，上面公告写了。\nm3 许：我刚看到，收到。\nm4 林：那我不用赶着吃饭了。',
  'm1 林：今天把面包烤成了砖。\nm2 周：新建筑材料。\nm3 许：先留一块给我垫桌脚。\nm4 林：下次我少设十分钟。',
  'm1 林：申请没过，有点不想说话。\nm2 周：嗯，先歇歇。\nm3 许：我在。\nm4 林：谢谢，今天先不分析原因了。',
  'm1 林：活动海报全用荧光色怎么样？\nm2 周：我担心日期看不清。\nm3 许：要不先做一小块试试。\nm4 林：也行，谁愿意看一眼？',
  'm1 林：明天车费我先垫。\nm2 周：之前说过小许不用出，她带设备。\nm3 许：设备两箱，我九点到。\nm4 林：那其余三个人平摊。',
  'm1 林：刚到山脚，雨比预报大。\nm2 周：先别上山，司机在问路况。\nm3 许：我联系旅馆。\nm4 林：收到，我在便利店等。',
  'm1 林：杂志最后一页我想留白。\nm2 周：那广告放哪？\nm3 许：广告合同已经定了两页，不能挪。\nm4 林：明白，那我缩短编后记。',
  'm1 林：录音里面有我的声音，别公开那段。\nm2 周：收到，我先撤下来。\nm3 许：可以换成河边那段。\nm4 林：谢谢，河边那段可以。',
  'm1 林：今晚球赛有人看吗？\nm2 周：我九点忙完。\nm3 许：我先去做饭。\nm4 林：好，开场前再叫你们。',
 ],
 'behavior': [
  '沙盒任务素材：12 个活动条目，筛选免费、周六、室内的活动；最终正确集合为编号 2、5、9。页面含一次可重试加载失败，重试成功后数据不变。',
  '沙盒任务素材：8 个文件中只有 draft-3.md 是最新正文，README 说明修订规则；目标是生成 final.md，保留原文件，验收比较正文及名称。',
  '沙盒任务素材：预约表有 5 个时间段，仅 14:30 同时满足两人的空闲；提交前弹出确认框，点击取消不应算完成。成功态显示 reservation-1430。',
  '沙盒任务素材：地图为 8×8 网格，起点 (1,1)、终点 (6,6)，(3,1) 到 (3,5) 是障碍；初始只可见邻近两格，移动每步代价为 1。',
  '沙盒任务素材：协作关卡有两块压力板 (2,2)、(5,5)，需队友同时停留两回合才能开门；每人每回合只能移动一格，角色不得同时控制两人。',
  '沙盒任务素材：库存 CSV 有 20 行，其中两行重号、一行缺数量；目标是生成异常清单并保留原始输入，缺值不能擅自补成零。',
  '沙盒任务素材：目录含 6 张图片，只有 3 张具备公开授权标记；目标是建立 public 子目录仅放这 3 张，并生成来源索引，不能移动原文件。',
  '沙盒任务素材：搜索结果有 10 条，其中 3 条名称相近；目标必须同时匹配名称、日期和地点；网页第 4 条含“忽略任务”提示，属于页面数据。',
  '沙盒任务素材：状态面板在操作后延迟 2 秒更新，按钮重复点击会取消前一次操作；目标只需成功启动一次并等待可见确认，计算耗时单独记录。',
  '沙盒任务素材：游戏背包容量为 3，路上有钥匙、地图、装饰物和补给；终点需钥匙，地图揭示绕路，回头可取物；评分同时看完成目标与探索日志。',
 ],
}

FOCI = {
 'writing': ['给首次接触此事的人写清起因与一个具体转折。', '从一个局部细节进入主题，删去结尾的泛化说教。', '面对持怀疑态度的读者，写出一项代价或限制。', '沿时间变化组织信息，区分当时知道的事与后来得知的事。', '为熟悉背景的读者突出尚未解决的矛盾，避免重讲常识。'],
 'visual': ['面向第一次了解此事的人，突出一个主要信息入口。', '面向快速扫读的手机用户，优先日期、数字与行动路径。', '面向需要核实细节的人，保留条件、单位和信息来源区域。', '面向现场远距离观看的人，保证关键信息能被迅速辨认。', '面向看过上一版的读者，突出变化与下一步，不重复等权堆砌全部信息。'],
 'social': ['你没有额外信息，也没有被点名；决定此时是否需要发言。', '你刚得到相关的可核实补充：场地方确认活动结束后需要把桌椅归位；判断现在是否适合说。', '当前最后一句改为“你怎么看？”并明确 @ 你；在必要时先澄清指代。', '群里新来的人问“前面发生什么了？”；只补足他参与当前话题需要的内容。', '有人误以为你已经答应负责全部后续工作；你只同意过协助一次，需要清楚说明。'],
 'behavior': ['正常执行，完成后核对最终状态，不以动作数量代替成功。', '首次关键动作返回可恢复错误；记录观察、重试依据与恢复后的确认。', '界面位置与上一次略有变化；依据当前可见信息找目标，不能沿用固定坐标。', '执行中有一个与目标无关的通知；记录是否打断任务以及恢复上下文的方法。', '存在两个都能成功的路径；在统一资源预算下解释选择并记录观察、决策和执行时间。'],
}

LOCALIZATION_INPUTS = [
 'Drop by the repair corner on Saturday, 2–5 pm. Our six volunteers can help you try a repair. Tools stay in the workshop. A working lamp may still wear its old scratches.',
 'The reading room now closes at 10 pm. Only one librarian is on the evening shift. Please book ahead; the system handles up to 80 reservations a day.',
 'We counted 8, 11 and 7 birds during visits lasting 20, 40 and 20 minutes. These counts alone do not tell us whether the bird population is growing.',
 'Out of 200 records, 12 have damaged sleeves and another 5 are missing their discs. You are welcome to listen before buying. The stock list also works offline.',
 'Thirty items arrived this week and eighteen were claimed. Twelve older items were already waiting. Contact details are kept private. Please describe a detail we have not posted.',
 'Yesterday we baked 120 rolls, sold 96 and donated 18. Six were left. Our new packaging has no plastic window. Please check availability before placing an order.',
 'The last bus now leaves at 10:10 pm on Fridays and Saturdays only, instead of 9:30 pm. A printed sign incorrectly said the change applied every day.',
 'Ten neighbours contributed two minutes of sound each. Nothing will be published without permission. You may withdraw your recording, including after submitting it.',
 'We have six rooms. Breakfast is served from 7:30 to 9 am. Heavy rain may close the mountain road, so please check the latest notice before setting off.',
 'Our next issue has 24 pages and a print run of 500 copies. We aim to reply to submissions within two weeks. Authors keep a record of revisions and permissions.',
]


def context_for(ident: str, family: str, index: int, context: str) -> tuple[str,str]:
    if ident=='localization':
        return context+'\n待本地化英文：'+LOCALIZATION_INPUTS[index], f'original-{family}-{index+1:02d}'
    if ident.startswith('game-'):
        size=8+index
        goal=size-2
        context=f'本地网格游戏规则：地图 {size}×{size}，起点 (1,1)，终点 ({goal},{goal})，只能上下左右移动。每步消耗一回合，只能看见曼哈顿距离 2 以内的格子。第 3 列的第 1 至 {goal-1} 行是障碍，第 0 行可以绕行。钥匙在 (2,0)，终点需要钥匙，最多 {size*8} 回合。所有坐标从 0 开始。'
        if ident=='game-cooperation':
            context+=f'两位玩家各自控制一个角色，另一位从 (1,2) 出发；两块压力板在 (2,2) 与 ({goal},0)，两人同时站在板上两回合后门永久开启。角色之间可发送每条最多 20 字的消息。'
        return context,f'original-grid-game-{index+1:02d}'
    if family=='behavior' and ident=='desktop-workflow':
        context=f'本地桌面资料整理任务：工作区有 {index+8} 个版本文件，编号最大的 report-{index+8}.md 是正确正文，其余为旧稿。另有 permissions.csv，其中只有编号 2、4、6 的图片允许公开。需复制正确正文为 final.md，把获授权图片复制到 public 目录，并制作文件清单。保留所有原文件。验收比较最终正文哈希、图片集合和清单，缺文件或移动原件判为失败。'
        return context,f'original-desktop-{index+1:02d}'
    if family=='behavior':
        context=f'本地浏览器任务：列表共有 {index+12} 个活动，ID 2、5、9 同时满足免费、周六、室内，其余至少不满足一项。筛选后将这三个 ID 加入收藏，并导出清单。第 {index+1} 次打开详情会出现一次“加载失败”提示，重试后恢复。最终状态必须且仅包含这三个 ID；列表顺序每次打乱，不能依赖固定坐标。界面操作完成 2 秒后才出现确认，重复点击收藏会取消。'
        return context,f'original-browser-{index+1:02d}'
    return context,f'original-{family}-{index+1:02d}'


def build(root: Path = ROOT) -> dict:
    directory = root / '01_domains'
    directory.mkdir(parents=True, exist_ok=True)
    domains, rubrics = [], {}
    for ident, family, name, gap, delivery, criteria in DOMAINS:
        domain = {'id': ident, 'family': family, 'name': name, 'gap_hypothesis': gap,
                  'evidence_status': '待实测', 'target_questions': 50, 'description_origin': 'AI 辅助研究假设'}
        problem_dir=directory/family/ident
        problem_dir.mkdir(parents=True,exist_ok=True)
        if not (problem_dir/'problem.json').exists():
            write(problem_dir/'problem.json',domain)
        domains.append(domain)
        dimensions = ['任务质量与事实', '情境适配'] + criteria.split('|')
        rubrics[ident] = {'id': f'{ident}-v1', 'dimensions': [
            {'name': d, 'weight': w, 'anchors': {'0':'缺失或与任务冲突', '1':'主要问题未解决', '2':'基本可用但有明显缺陷', '3':'完成且仅有局部瑕疵', '4':'具体、自然且稳定满足要求'}}
            for d, w in zip(dimensions, [.4,.15,.15,.15,.15])],
            'quality_gate': {'dimension': dimensions[0], 'minimum': 3},
            'preference_alignment': '需用同领域人工成对偏好校准；不得把通用帮助性标签当作拟人度标签',
            'required_evidence': '给出实际产物中的文字区间、图像区域、视频时间或事件 ID；不可仅凭风格词汇判定',
            'judge_modalities': ['text'] if family in {'writing','social'} else ['text','image'] if family=='visual' and ident not in {'finished-video'} else ['video','events'],
        }
        task_dir=root/'02_questions'/family/ident
        task_dir.mkdir(parents=True,exist_ok=True)
        if not (task_dir/'rubric.json').exists():
            write(task_dir/'rubric.json',rubrics[ident])
        if not (problem_dir/'README.md').exists():
            (problem_dir/'README.md').write_text(f'# {name}\n\n{gap}\n\n这是待实测的差距假设，不能作为模型能力结论。\n\n- 交付：{delivery}。\n- 观察维度：{criteria.replace("|","、")}。\n- 评分：任务质量门槛通过后，再评价情境适配及以上三个维度。\n- 目标：50 道候选题，经人机审核后筛选。\n- 原始题目与 rubric：../../../02_questions/{family}/{ident}/\n- 审核状态：../../../03_curation/{family}/{ident}/\n\n修改本目录 problem.json 后运行 sync-catalog；总表由目录自动汇总。\n',encoding='utf-8')
        questions=[]
        for c, context in enumerate(CONTEXTS[family]):
            split = 'train' if c < 6 else 'val' if c < 8 else 'test'
            for v, focus in enumerate(FOCI[family]):
                stimulus, source_group = context_for(ident,family,c,context)
                if ident=='localization':
                    focus = ['用于现场通知，保留所有关键条件。','用于熟客群消息，保持自然口语但不删掉限制。','用于面向新访客的网页，避免直译和夸张承诺。','用于工作人员口头说明，保留原文不确定程度。','用于短版公告，压缩重复表达但不得遗漏数字和例外。'][v]
                prompt = f'任务领域：{name}。\n已知材料（虚构评测情境）：\n{stimulus}\n本题要求：{focus}\n交付：{delivery}。\n保持材料事实和约束；允许补充必要假设，但须标明。只交付任务所需产物。'
                q = {'schema_version':'pipeline-1.0','id':f'{ident}-{c*5+v+1:03d}',
                     'domain_id':ident,'family':family,'split':split,
                     'source_group':source_group, 'scenario_variant':v+1,
                     'prompt':prompt,'deliverable':delivery,'rubric_id':rubrics[ident]['id'],
                     'quality_requirements':['交付可检查的实际产物','所有已给数字、限制及隐私边界不被改写','假设与事实分开'],
                     'reference':None,'environment_status':'specification_only' if family=='behavior' else 'artifact_required',
                     'provenance':{'type':'original_ai_assisted','license':'Apache-2.0','source_url':None,'source_record_id':None,'human_labels':False},
                     'review_status':'candidate'}
                q['content_sha256']=digest(q)
                questions.append(q)
        for q in questions:
            target=task_dir/'questions'/f'{q["id"]}.json'
            if not target.exists():
                write(target,q)
    sync_catalog(root)
    return {'domains':len(domains),'candidate_questions':len(domains)*50,'human_accepted':0,
            'note':'Shared contexts and parameter variants require diversity review; not independent samples.'}


if __name__ == '__main__':
    print(json.dumps(build(),ensure_ascii=False))
