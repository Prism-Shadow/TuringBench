import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { FileBlob, SpreadsheetFile } from '@oai/artifact-tool';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const pilot = path.join(root, '03_curation/pilots/pilot-001');
const data = JSON.parse(await fs.readFile(path.join(pilot, 'reviewer-data.json'), 'utf8'));
const results = [];
for (const slot of ['A', 'B']) {
  const wb = await SpreadsheetFile.importXlsx(await FileBlob.load(path.join(pilot, `forms/reviewer-${slot}.xlsx`)));
  const review = wb.worksheets.getItem('审核');
  const material = wb.worksheets.getItem('题目材料');
  const expected = slot === 'A' ? data.materials : [...data.materials].reverse();
  assert.deepEqual(review.getRange('B9:B38').values.flat(), expected.map(m => m.id));
  assert.deepEqual(material.getRange('D9:D38').values.flat(), expected.map(m => m.question.prompt));
  assert.deepEqual(material.getRange('F9:F38').values.flat(), expected.map(m => m.question_sha256));
  for (const value of review.getRange('D9:J38').values.flat()) assert.ok(value == null || value === '');
  for (const cell of ['C5', 'C6', 'J5']) assert.ok(review.getRange(cell).values[0][0] == null || review.getRange(cell).values[0][0] === '');
  assert.equal(review.getRange('J6').values[0][0], 0);
  review.getRange('I9').values = [['修订']];
  wb.recalculate();
  assert.equal(review.getRange('J6').values[0][0], 1);
  assert.ok(review.getRange('D9').values[0][0] == null || review.getRange('D9').values[0][0] === '');
  review.getRange('I9').values = [[null]];
  wb.recalculate();
  assert.equal(review.getRange('J6').values[0][0], 0);
  results.push({ slot, questions: expected.length, saved_values_and_versions_match: true,
    human_inputs_blank: true, saved_workbook_recalculation_verified: true });
}
console.log(JSON.stringify(results, null, 2));
await fs.writeFile(path.join(root, 'outputs/pilot-001-workbooks/verification.json'), JSON.stringify(results, null, 2));
