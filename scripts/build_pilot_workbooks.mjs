import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const pilot = path.join(root, '03_curation/pilots/pilot-001');
const output = path.join(root, 'outputs/pilot-001-workbooks');
const data = JSON.parse(await fs.readFile(path.join(pilot, 'reviewer-data.json'), 'utf8'));
await fs.mkdir(output, { recursive: true });
const font = { name: 'Helvetica Neue', size: 10, color: '#242A30' };

function base(wb, name, title, last, widths, rows) {
  const sh = wb.worksheets.add(name);
  sh.showGridLines = false;
  sh.getRange(`A1:${last}${rows}`).format.font = font;
  sh.getRange(`A1:${last}${rows}`).format.verticalAlignment = 'center';
  sh.getRange(`A1:${last}${rows}`).format.rowHeight = 14;
  sh.getRange(`A1:A${rows}`).format.columnWidth = 2.83203125;
  for (const [column, width] of Object.entries(widths)) sh.getRange(`${column}1:${column}${rows}`).format.columnWidth = width;
  sh.getRange('B2').values = [[title]];
  sh.getRange('B2').format.font = { ...font, size: 14, color: '#233B50' };
  sh.getRange('B2').format.rowHeight = 22;
  sh.getRange(`B2:${last}2`).format.borders = { bottom: { style: 'thin', color: '#CCD7DF' } };
  sh.getRange('B3').values = [[name]];
  return sh;
}

function header(sh, range, labels, name, tableEnd) {
  sh.getRange(range).values = [labels];
  const start = range.split(':')[0];
  sh.tables.add(`${start}:${tableEnd}`, true, name);
  sh.getRange(range).format.fill = '#F2F2F2';
  sh.getRange(range).format.font = { ...font, bold: true };
  sh.getRange(range).format.horizontalAlignment = 'center';
  sh.getRange(range).format.wrapText = false;
}

for (const slot of ['A', 'B']) {
  const wb = Workbook.create();
  const rows = slot === 'A' ? data.materials : [...data.materials].reverse();
  const review = base(wb, '审核', `TuringBench 30 题独立审核 ${slot}`, 'J',
    { B: 30, C: 28, D: 12, E: 12, F: 12, G: 12, H: 12, I: 12, J: 58 }, 40);
  review.getRange('B5').values = [['审核人 ID']];
  review.getRange('I5').values = [['完成时间']];
  review.getRange('B6').values = [['独立性确认']];
  review.getRange('I6').values = [['已选结论']];
  review.getRange('J6').formulas = [['=COUNTIFS(I9:I38,"接受")+COUNTIFS(I9:I38,"修订")+COUNTIFS(I9:I38,"淘汰")']];
  review.getRange('J6').format.horizontalAlignment = 'right';
  for (const address of ['C5', 'C6', 'J5']) review.getRange(address).format.fill = '#FFF4D6';
  review.getRange('C6').dataValidation = { rule: { type: 'list', values: ['已独立完成'] } };
  review.getRange('B9:J38').values = rows.map(m => [m.id, m.title, null, null, null, null, null, null, null]);
  header(review, 'B8:J8', ['题号', '题目', '题意清楚', '材料足够', '可评分', '偏好相关', '差异性', '结论', '整体理由'], `Review${slot}`, 'J38');
  review.getRange('D9:J38').format.fill = '#FFF9E9';
  review.getRange('D9:H38').setNumberFormat('0');
  review.getRange('D9:I38').format.horizontalAlignment = 'center';
  review.getRange('J9:J38').format.wrapText = true;
  review.dataValidations.add({ range: 'D9:H38', rule: { type: 'whole', operator: 'between', formula1: 1, formula2: 5 } });
  review.getRange('I9:I38').dataValidation = { rule: { type: 'list', values: ['接受', '修订', '淘汰'] } };
  review.freezePanes.freezeRows(8);
  review.freezePanes.freezeColumns(3);

  const issues = base(wb, '问题定位', '引用具体原文，说明需要改什么', 'E',
    { B: 30, C: 25, D: 74, E: 74 }, 40);
  issues.getRange('B5').values = [['修订或淘汰时必填。多条问题可在表末新增行，重复题号即可。']];
  issues.getRange('B9:E38').values = rows.map(m => [m.id, null, null, null]);
  header(issues, 'B8:E8', ['题号', '问题字段', '原文片段', '问题说明'], `Issues${slot}`, 'E38');
  issues.getRange('C9:E38').format.fill = '#FFF9E9';
  issues.getRange('C9:C38').dataValidation = { rule: { type: 'list', values: ['prompt', 'deliverable', 'quality_requirements'] } };
  issues.getRange('D9:E38').format.wrapText = true;
  issues.freezePanes.freezeRows(8);
  issues.freezePanes.freezeColumns(2);

  const material = base(wb, '题目材料', '完整题目与版本信息', 'F',
    { B: 30, C: 28, D: 112, E: 24, F: 36 }, 38);
  material.getRange('B5').values = [['训练集试审。原文与哈希由题库生成，请在审核和问题定位页填写意见。']];
  material.getRange('B9:F38').values = rows.map(m => [m.id, m.title, m.question.prompt, m.source_group, m.question_sha256]);
  header(material, 'B8:F8', ['题号', '题目', '完整题目', '来源组', '题目 SHA-256'], `Materials${slot}`, 'F38');
  material.getRange('B9:F38').format.wrapText = true;
  for (let i = 0; i < rows.length; i++) {
    const lines = rows[i].question.prompt.split('\n').reduce((n, s) => n + Math.max(1, Math.ceil(s.length / 55)), 0);
    material.getRange(`B${9 + i}:F${9 + i}`).format.rowHeight = Math.min(400, lines * 15 + 12);
  }
  material.freezePanes.freezeRows(8);
  material.freezePanes.freezeColumns(3);

  const guide = base(wb, '填写说明', '先独立判断，再讨论分歧', 'C', { B: 28, C: 116 }, 28);
  const guidance = [
    ['审核对象', '评价题目本身，不是给尚未生成的模型作品打分。'],
    ['填写顺序', '先读题目材料和试审网页中的评分锚点，再填写审核页。首轮不查看另一位审核者意见或协调者 AI 笔记。'],
    ['审核人 ID', '在审核!C5 填能由项目协调者对应到实际审核者的 ID。A、B 只是表单编号。'],
    ['完成时间', '审核!J5 填带时区的完成时间，例如 2026-12-05T15:30:00+08:00。'],
    ['独立性确认', '实际独立完成后，在审核!C6 选择“已独立完成”。身份与独立性仍需协调者核实。'],
    ['题意清楚', '角色、目标、交付和约束能否被一致理解？'],
    ['材料足够', '是否给足完成任务需要的素材、信息和产物交付条件？'],
    ['可评分', '另一位评审能否依照规则定位对错和质量差异？'],
    ['偏好相关', '是否测到该场景的自然度或审美，而非迎合固定词汇或颜色？'],
    ['差异性', '与同一来源组题目相比，是否改变了有意义的能力要求？共享主题也要考虑。'],
    ['1–5 分含义', '1 无法使用；2 需大改；3 可用但有局部问题；4 仅有轻微问题；5 该维度清楚充分。'],
    ['接受', '五项均至少 3 分，填写整体理由。接受题目不等于基准已经可发布。'],
    ['修订 / 淘汰', '在问题定位页至少填写一条字段、逐字原文和问题说明，整体理由仍必填。'],
    ['多条问题', '在问题定位表末新增行，重复题号；不要把多段不连续原文拼成一个引文。'],
    ['保存与交接', '将本表另存为个人填写副本，交回协调者。部分完成可提交已填完整的题，空白题不算审核。'],
    ['版本与排序', '不要改写题目材料、题号或哈希。排序应使用整张表的筛选功能，按题号汇总。'],
    ['评分锚点', '完整 0–4 分产物锚点见同目录上一层 index.html 的各题展开项。它与本表 1–5 分题目质量量表不同。'],
    ['样本关系', '30 题来自 18 个声明来源组、13 个主题簇，全部为 train。不能作为 30 个独立测试样本计算显著性。'],
    ['待补证据', '真人参照、评分器校准和模型运行结果尚未提供。当前表单没有人工评分或接受结论。'],
  ];
  guide.getRange(`B7:C${6 + guidance.length}`).values = guidance;
  header(guide, 'B6:C6', ['项目', '说明'], `Guide${slot}`, `C${6 + guidance.length}`);
  guide.getRange(`C7:C${6 + guidance.length}`).format.wrapText = true;
  for (let i = 0; i < guidance.length; i++) guide.getRange(`B${7 + i}:C${7 + i}`).format.rowHeight = Math.ceil(guidance[i][1].length / 55) * 15;

  wb.recalculate();
  if (review.getRange('J6').values[0][0] !== 0) throw new Error('Blank form must have zero selected decisions');
  review.getRange('I9').values = [['修订']];
  if (review.getRange('J6').values[0][0] !== 1) throw new Error('Decision count does not recalculate');
  if (review.getRange('D9').values[0][0] != null) throw new Error('A selected decision must not fill scores');
  review.getRange('I9').values = [[null]];
  wb.recalculate();
  for (const [sheetName, range] of [['审核', 'B2:J14'], ['问题定位', 'B2:E12'], ['题目材料', 'B2:F10'], ['填写说明', 'B2:C25']]) {
    const preview = await wb.render({ sheetName, range, scale: 1, format: 'png' });
    await fs.writeFile(path.join(output, `${slot}-${sheetName}.png`), new Uint8Array(await preview.arrayBuffer()));
  }
  const exported = await SpreadsheetFile.exportXlsx(wb);
  await exported.save(path.join(output, `reviewer-${slot}.xlsx`));
  console.log(JSON.stringify({ reviewer: slot, rows: rows.length, decisions: review.getRange('J6').values[0][0], path: path.join(output, `reviewer-${slot}.xlsx`) }));
}
