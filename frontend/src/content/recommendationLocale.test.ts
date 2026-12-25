import { expect, it } from 'vitest';
import { localizeAnswer, localizeItemName, localizeKbText, localizeQuestion, localizeReason } from './recommendationLocale';

it('localizes the contamination question and its four answer choices', () => {
  expect(localizeQuestion('contamination', 'Đồ vật có bị bẩn hoặc dính chất lạ không?', 'en')).toBe('Is the item dirty or contaminated?');
  expect(localizeAnswer('contamination', 'clean', 'Sạch / chỉ còn dư lượng thông thường', 'en')).toBe('Clean / ordinary residue only');
  expect(localizeAnswer('contamination', 'food', 'Dính thức ăn hoặc dầu mỡ', 'en')).toBe('Food or grease');
  expect(localizeAnswer('contamination', 'hazardous', 'Dính hóa chất / dịch cơ thể / chất không rõ', 'en')).toBe('Chemicals / bodily fluids / unknown substance');
  expect(localizeAnswer('contamination', 'unknown', 'Không chắc', 'en')).toBe('Unsure');
});

it('localizes names and authored guidance for featured objects without mislabeling dynamic safety advice', () => {
  expect(localizeItemName('foam_box', 'Hộp xốp đựng thức ăn', 'en')).toBe('Foam food container');
  expect(localizeKbText('cardboard', 'Bạn đang xem hướng dẫn cho thùng carton', 'headline', 0, 'en')).toBe('Guidance for a cardboard box');
  expect(localizeKbText('cardboard', 'Không bỏ carton đẫm dầu, hóa chất chung với giấy sạch.', 'avoid', 0, 'en')).toBe('Do not mix oil-soaked or chemically contaminated cardboard with clean paper.');
  expect(localizeKbText('plastic_bottle', 'Dynamic safety response from API', 'baseAdvice', 0, 'en')).toBe('Dynamic safety response from API');
});

it('localizes combined dynamic advice and its safety steps using the API answers', () => {
  const context = { answers: { condition: 'usable', contamination: 'food' } };
  const combined = localizeKbText(
    'plastic_bag',
    'Gạt thức ăn còn bám nếu làm được an toàn. Nếu túi còn dùng được, hãy kiểm tra tình trạng.',
    'baseAdvice',
    0,
    'en',
    context,
  );
  expect(combined).toContain('Remove visible food residue');
  expect(combined).toContain('Reuse it only if it is clean');
  expect(combined).toContain('Verify local acceptance');
  expect(combined).not.toContain('Gạt thức ăn');

  const safety = localizeKbText(
    'plastic_bag',
    'Không rửa hoặc trộn vật có thể dính hóa chất.',
    'step',
    0,
    'en',
    { answers: { contamination: 'hazardous' }, safetyOverride: true },
  );
  expect(safety).toContain('Do not rinse');
  expect(safety).not.toContain('Không');
});

it('localizes generated explanation reasons while preserving Vietnamese output', () => {
  const selected = 'Bạn đã chọn vật thể: túi nilon mua hàng; hệ thống không suy ra vật thể cụ thể từ nhãn YOLO.';
  expect(localizeReason('plastic_bag', selected, 'en')).toContain('You selected shopping bag');
  expect(localizeReason('plastic_bag', selected, 'vi')).toBe(selected);
});
