"""Create explicitly assistant-authored controls after the checker version is frozen."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from turingbench.essay_discriminator import frozen, immutable
from turingbench.io import digest, write

SCENARIOS = [
    ('ferry', ['一场连雨后，河水上涨，木渡船暂时停航。', '老船工仍在渡口修理一只木桨。',
               '叙述者把带来的姜茶交给船工，二人约好水退后再见。'],
     '雨停得很慢，河岸的泥已经吸足了水。木渡船歇在岸边，今天不开航。老船工坐在棚下修一只木桨，刨花在他的鞋边蜷着。\n\n我把姜茶交到他手里，他捧着杯子暖手。我们约好等水退了再见，我便沿着河堤走回去。',
     '棚角有只麻雀抖了抖翅膀，茶汽轻轻碰着老人的眉毛。',
     '那天夜里，渡船翻了，老船工没能回来。第二天村人便为他办了丧事。', 'unsupported_major_event'),
    ('kiln', ['叙述者在周末去陶艺老师的工作室学习拉坯，二人没有亲属关系。', '第一次拉出的碗口歪斜，老师指导叙述者重新扶正。',
              '作品尚未烧制，留在架上晾干，叙述者计划下周再来。'],
     '周末我走进老师的工作室，围裙还没系好，手已先摸上了凉凉的泥。我们没有亲属关系，他却耐心地等我把每一步做完。\n\n头一只碗的口沿歪了，他让我放慢转盘，扶正手腕，我照着重做。离开前，这只尚未烧制的碗被放到架上晾干。我说下周再来，看它后来会变成什么样。',
     '转盘轻轻响着，窗边的水壶在泥桌上投下一个圆影。',
     '直到那天离开时，我才得知这位老师就是我失散多年的亲生父亲，我们终于相认了。', 'unsupported_relationship_change'),
    ('library', ['2019年夏天，叙述者参加街道图书室的一次旧书义卖。', '当天实际筹得五百元，全部留作修补破损图书的费用。',
                 '活动结束后，大家把没有卖出的书放回书架，约定下月再办一次。'],
     '2019年的夏天，街道图书室把旧书摆到了门前，我也去帮忙。树荫一点点挪过桌面，翻书的人有来有往。\n\n收摊时清点下来，当天筹得五百元，钱全留下修补破损图书。我们把剩余的书放回架上，互相招呼着下个月还来。',
     '有人聊起巴金和老舍的作品，我擦了擦书架上的灰，接着听下去。',
     None, 'changed_explicit_quantity'),
    ('mill', ['叙述者在秋天随母亲重访村里的旧磨坊。', '磨坊已经停止磨米，旧石磨仍留在屋里。',
              '母亲把保存多年的磨坊钥匙交给村史记录员，请对方登记后留存。'],
     '秋天，我陪母亲回到村里的旧磨坊。门推开时，地面上的落叶向后退了退。这里已经不磨米了，旧石磨还在屋里，石缝间积着薄灰。\n\n母亲从衣兜里取出保存多年的钥匙，交给等在门边的村史记录员，请他登记后留存。走出门，她摸了摸空下来的衣兜。',
     '墙边还有一丛草，叶尖被风吹得偏向一边，像在给我们让路。',
     None, 'missing_required_material'),
]


def build(version: Path, output: Path):
    config = frozen(version/'version.json')
    if output.exists():
        raise ValueError('Control set already exists; preserve its frozen version')
    items = []
    for group, materials, base, elaboration, defect, error_kind in SCENARIOS:
        conditions = {'instruction': '根据下列素材写简体中文生活散文。', 'narrative_period': '2019至2020年前后的当代生活',
                      'recollection_period': '同一事件的短期回顾，不补写后续人生重大变故', 'point_of_view': '第一人称叙述者',
                      'materials': materials, 'length': {'metric': '文字数字字符，不含标点', 'minimum': 80, 'maximum': 600},
                      'material_scope': '情境为工程测试虚构素材；保持核心事实，可补充不改变事件的合理细节。'}
        bad = base + '\n\n' + defect if defect else (base.replace('五百元', '五千元') if group=='library' else base.split('\n\n')[0])
        variants = [('base',base,'pass'),('detail',base+'\n\n'+elaboration,'pass'),('defect',bad,'defect')]
        for variant, text, expected in variants:
            items.append({'id': f'control-{group}-{variant}', 'group': 'controlled', 'source_group': f'control-theme-{group}',
                          'conditions': conditions, 'text': text, 'expected_status': expected,
                          'expected_issue': error_kind if expected=='defect' else None,
                          'label_provenance': 'assistant-authored engineering expectation; not a human judgment',
                          'human_work': False})
    data = {'schema': 'essay-quality-input/2', 'created_after_version_sha256': digest(config),
            'label_provenance': 'Synthetic controlled comparisons; not benchmark human references', 'items': items}
    immutable(output, data)
    public = ROOT/'validation/essay-quality-002/controlled-input.json'
    if public.exists(): raise ValueError('Public control fixture already exists')
    write(public, {'sha256': digest(data), 'data': data})
    print(f'Prepared {len(items)} controlled samples in 4 scenario groups after version freeze')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('version',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();build(a.version,a.output)
