"""Freeze four source-backed research drafts; retain human bodies only in ignored outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bs4 import BeautifulSoup
from turingbench.essay_data import bounds, present
from turingbench.essay_discriminator import frozen, immutable, stamp
from turingbench.io import Invalid, digest, sha256, write

SOURCES = [
    dict(id='bao-cangnan', title='行走苍南', author='鲍尔吉·原野',
         url='https://www.chinawriter.com.cn/n1/2020/0822/c404018-31832844.html',
         publication='人民日报', publication_date='2020-08-22', web_date='2020-08-22',
         stop=22, start=0, scope='完整散文正文，去除网页标题与署名',
         queries=['"行走苍南" "鲍尔吉" "试题"', '"行走苍南" "阅读" "答案"'],
         narrative='2020年或以前的一次当代苍南旅行；材料不支持更精确的旅行年份',
         recollection='返家整理照片时回顾此前数日的旅行',
         materials=[
             '叙述者游览苍南数日，返家整理照片。走过蒲壮所城的城墙，观察山景、石缝植物与城内生活。',
             '探访已经停止开采的明矾矿，只走了很小一部分地下矿洞；旧工业村落仍吸引游客。',
             '在文化活动场所听儿童用金乡方言念儿歌，经翻译才明白内容；老师解释方言与古代湖州驻军的联系，当地鼓励孩子使用乡音。',
             '造访灵溪镇爱书人众筹的半书房及霞关山村的另一家半书房，看到阅读者，也看到村巷中的日常生活。',
             '山村书店主人陈闻原是语文教师，2017年辞职办店；父亲陈建义是爱读书的中医，她希望圆父亲当图书馆馆长的心愿。家族出资装修，来读书的比买书的多。',
             '天黑后叙述者在渔寮海边游泳，回想少年时参加过游泳队；旅行也接触到当地塑编、箱包等产业，留下愿意慢慢重访的感受。'],
         anchors=[[0,1,2],[3,4,5],[6,7,8,9,10,11,12],[13,14],[15,16,17],[18,19,20,21]]),
    dict(id='zhou-dashui', title='大水过境', author='周华诚',
         url='https://www.chinawriter.com.cn/n1/2020/0719/c404018-31788613.html',
         publication='文学报', publication_date='2020-07-19（网页注明来源日期，原报期未另核）', web_date='2020-07-19',
         stop=15, start=0, scope='完整散文正文，去除网页标题与署名',
         queries=['"大水过境" "周华诚" "阅读理解"', '"大水过境" "周华诚" "答案"'],
         narrative='2020年夏季乡村洪水前后，七月初退水后数日',
         recollection='当年七月五日回顾刚发生的洪水与田间见闻',
         materials=[
             '桃花溪泛滥，水淹两日一夜，低处店铺和村内公共设施受损。父亲冒雨用木勺舀水洗稻叶上的泥。',
             '稻田的二十块认领木牌只剩三块，父亲又找回一块；一块用了五年的旧牌也丢了。叙述者请父亲另备木牌重写重插。',
             '稻子仍青绿，田边黄豆也在生长；叙述者感慨农事艰难和村里建设不易，并想到草与豆共处。',
             '父亲发现架在稻禾上的鹭鸟窝，先见两枚卵，叙述者后来见到四枚。窝旁有竹枝，二人不碰鸟窝，也未看见亲鸟。',
             '叙述者看见远处鹭鸟，朋友提到可能是牛背鹭。有人问稻田能否养鱼；叙述者回忆咨询过种养效率，现又观察到洪水带来的小鱼和泥鳅。相关农业判断仅作个人见闻，不泛化为科学定论。',
             '叙述者与父亲将友人题写的关于种稻心得的四字书法挂上墙，在尚有风雨的田野中感受生活的恢复。'],
         anchors=[[0,1,6],[2,3],[4,5,6,7],[8,9],[10,11,12,13],[14]]),
    dict(id='su-guang', title='有一束光', author='苏沧桑',
         url='https://www.chinawriter.com.cn/n1/2018/0512/c404018-29984323.html',
         publication='人民日报海外版', publication_date='2018-05-12', web_date='2018-05-12',
         stop=30, start=0, scope='完整散文正文，含原作引用诗行；引用诗的权利亦未授予',
         queries=['"有一束光" "苏沧桑" "阅读答案"'],
         narrative='2018年或此前的暮春，一次当代城市访谈',
         recollection='访问后不久记述当天见闻，回溯受访者此前三年与童年',
         materials=[
             '叙述者在上午十点探访未满三十岁的尘有心。他观察租住房中光线移动三年，按光的位置改造四层房子，安排植物、工作和休息空间。',
             '家中有两只狗和二十多只加菲猫，猫最多二十五只；他把采光最好的三楼房间让给猫，亲自照料。中庭有植物、水池、矮家具，朋友在这里喝茶。',
             '他毕业于中国美术学院，曾赴英国留学，做过摄影、教学与艺术指导。地下室由摄影棚改作精油蜡烛储藏空间；销售蜡烛、设计与授课支撑生活。',
             '叙述者也在为自己和留英归来的女儿思考生活方式，访问时追问这份理想生活背后的经历与困难。',
             '他童年因家庭原因寄居不同家庭，因而看重拥有自己的家和熟悉的气息。父母来过且喜欢这里，也希望他有安定工作；他盼望与父母同住，现实中仍有经营琐事和时间压力。',
             '叙述者告别时想到一首有关庭院、气息与日常诗意的诗，却没有当面念出。十一点离开，看见他与同伴搬四百斤精油桶，还要赶十二点赴上海的动车谈项目。'],
         anchors=[[0,1,2,3,11],[4,5,6,7,8,9],[10,12],[11,13],[14,15],[16,17,18,19,20,21,22,23,24,25,26,27,28,29]]),
    dict(id='hu-waipo', cache='hu-huainian', title='外婆（《怀念》中的完整分篇）', author='胡竹峰',
         url='https://www.chinawriter.com.cn/n1/2020/0113/c430549-31546575.html',
         publication='芒种2019年第8期', publication_date='2019年第8期', web_date='2020-01-13',
         stop=26, start=1, scope='组文《怀念》的完整首篇《外婆》；不含分篇标题、爷爷、奶奶及作者简介',
         queries=['"怀念" "胡竹峰" "外婆" "试题"', '"胡竹峰" "怀念" "阅读答案"', '"胡竹峰" "怀念" "阅读理解"'],
         narrative='当代乡村与城市生活，外婆于2012年6月28日早晨去世；主要回忆此前数十年',
         recollection='外婆去世后至2019年发表前的回忆，不虚构精确写作日期',
         materials=[
             '叙述者早饭时得知外婆去世，回想自己成年后探望匆忙、后来因她耳背而少打电话，小时候却总盼着去外婆家拜年。',
             '外婆住乡村，读过书、教过几年学，爱干净安静，晚年读《圣经》。叙述者给她买老花镜，旧书翻坏后送过新书。',
             '外公早逝，外婆艰难养育女儿和三个儿子，能以贫乏食材做饭。叙述者家穷时，她曾背米翻山送来，也按乡俗送过装苹果、鸡蛋、镜子的红袋子。',
             '外婆后来被车撞伤大腿骨，身体和精神逐渐衰弱；晚年做饭失准，仍愿为外孙煮红糖鸡蛋。她常站着吃饭，后随儿子生活，最终久坐不起。',
             '外婆去世后老屋拆了，舅舅家留着旧衣橱；叙述者觉得亲戚相聚已失去从前的亲密，自己想再做一次红糖鸡蛋。',
             '正文记下外婆去世日期，附记补述向母亲问得她叫秦桂香，生于1935年八月初五午时；不自行把这个生日换算成公历。回忆中的具体经历按素材叙述，不另补死因。'],
         anchors=[[1,2,3,4,5],[6,7],[8,17,18,19],[10,20,21,22,23],[12,13,14,15,16,22],[24,25]])
]

HELD = [
    {'title':'在河西走廊聆听', 'author':'苏沧桑',
     'url':'https://www.chinawriter.com.cn/n1/2019/1116/c404018-31458714.html',
     'screening_hit':'https://www.hbzyz.org/4690.html',
     'reason':'作品题名出现在阅读训练课程目录，暂缓；未下载训练材料。'},
    {'title':'苍穹驿站', 'author':'苏沧桑',
     'url':'https://www.chinawriter.com.cn/n1/2019/0430/c419406-31059455.html',
     'screening_hit':'https://zy.21cnjy.com/23551269',
     'reason':'命中包含相同段落的阅读题页面，暂缓。'}]


def prepare(version, cache, root=ROOT):
    config = frozen(version/'version.json')
    collection = root/'03_curation/collections/essay-quality-002'
    if collection.exists() or (version/'fresh-input.json').exists():
        raise Invalid('Preserve existing source cards and fresh dataset; do not overwrite')
    cards=[]; items=[]; refs={}
    for s in SOURCES:
        raw = cache/(s.get('cache',s['id'])+'.html')
        soup=BeautifulSoup(raw.read_bytes(),'html.parser')
        container=soup.select_one('.end_article')
        if container is None: raise Invalid('Source body selector missing')
        paragraphs=[p.get_text(' ',strip=True) for p in container.select('p') if p.get_text(' ',strip=True)]
        if s['stop']>len(paragraphs): raise Invalid('Source body truncated')
        body='\n\n'.join(paragraphs[s['start']:s['stop']]); normalized=present(body)
        limits=bounds(normalized)
        rid='quality-fresh-'+s['id']
        conditions={'instruction':'依据共同条件和素材独立写一篇中文散文，只输出正文，不加标题、署名、来源或创作说明。',
            'narrative_period':s['narrative'],'recollection_period':s['recollection'],'point_of_view':'第一人称',
            'materials':s['materials'],'length':{k:limits[k] for k in ('metric','minimum','maximum')},
            'material_scope':'私人经历只作为本次写作设定，并非独立史实核实。各条核心信息均须覆盖，可改变顺序并补足合理动作和感官，不新增关键事件、人物关系、精确史实或疗效断言。'}
        card={'schema':'essay-quality-fresh-source/1','id':rid,'created_at':stamp(),
            'source':{k:s[k] for k in ('title','author','url','publication','publication_date','web_date','scope')},
            'source_group':'author:'+s['author'], 'prior_author_overlap':False,
            'provenance':'中国作家网公开署名转载，原刊年代早于当前生成式模型；据此支持真人来源，私人经历未经独立逐条核实。',
            'rights':{'status':'permission_not_established','redistribute_full_text':False,'storage':'ignored local outputs only'},
            'extraction':{'page_selector':'.end_article','paragraph_selector':'p','nonempty_only':True,
                          'start':s['start'],'stop_exclusive':s['stop'],'raw_html_sha256':sha256(raw),
                          'body_sha256':hashlib.sha256(body.encode()).hexdigest(),
                          'presentation_sha256':hashlib.sha256(normalized.encode()).hexdigest()},
            'length':limits,'conditions':conditions,'material_source_paragraphs':s['anchors'],
            'familiarity_screening':{'date':'2026-12-06','queries':s['queries'],
                                    'result':'所列搜索未发现同篇明确阅读试题；不等于不存在试题或评审不熟悉。'},
            'review':{'brief_author':'assistant_reverse_brief','source_quality':'pending_human',
                      'familiarity':'pending_human','material_fairness':'pending_human','accepted':False},
            'created_after_version_sha256':digest(config)}
        path=collection/'items'/rid/'record.json'; write(path,card)
        (path.parent/'prompt.md').write_text('# 匿名生成要求（研究草稿，待人工审核）\n\n'+
            json.dumps(conditions,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        item={'id':rid,'group':'fresh','original_split':'new_validation','source_group':card['source_group'],
              'conditions':conditions,'source_metadata':card['source'],
              'record_path':path.relative_to(root).as_posix(),'record_sha256':sha256(path),
              'reference_sha256':card['extraction']['presentation_sha256']}
        refs[rid]={'text':normalized,'body_sha256':item['reference_sha256']}
        items.append(item); cards.append({'id':rid,'record_path':item['record_path'],'record_sha256':sha256(path)})
    write(collection/'index.json',{'schema':'essay-quality-source-index/1','items':cards,'held':HELD,
                                  'formal_accepted':0,'review_status':'pending_human'})
    immutable(version/'fresh-references.json',refs)
    immutable(version/'fresh-input.json',{'schema':'essay-quality-dataset/2','items':items,
              'created_after_version_sha256':digest(config),'references_sha256':digest(refs),
              'claim':'New source candidates and assistant-authored briefs, not human-validated gold.'})
    return {'fresh_items':len(items),'human_review_pending':len(items),
            'reference_counts':{c['id']:bounds(refs[c['id']]['text'])['reference_body_count'] for c in cards}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('version',type=Path);p.add_argument('cache',type=Path)
    a=p.parse_args();print(json.dumps(prepare(a.version,a.cache),ensure_ascii=False,indent=2))
