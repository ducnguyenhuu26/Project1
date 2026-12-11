// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { Detection, QuickCard } from '../types';

vi.mock('../lib/language', () => ({ useLanguage: () => ({ t: (viText: string) => viText }) }));
import { ActionCard } from './ActionCard';

afterEach(cleanup);

it('keeps technical details in the assistant request instead of the action card', () => {
  const onAskAssistant = vi.fn();
  const card: QuickCard = {
    mode: 'kb_object', match_status: 'matched', object_id: 'cardboard', object_name: 'Thùng carton',
    category_id: 'paper', stream_id: 'recyclable', stream_label: 'Tái chế', bin_label: 'TÁI CHẾ',
    bin_color: '#1d4ed8', tone: 'recyclable', priority: 5, headline: 'Hướng dẫn cho thùng carton',
    primary_advice: 'Giữ khô', do_now: ['Làm phẳng hộp'], avoid_now: ['Tránh dầu mỡ'], cautions: [],
    quick_chips: [{ question_id: 'contamination', label: 'Có dính chất lạ?', selected: null,
      options: [{ id: 'clean', label: 'Không thấy' }, { id: 'unknown', label: 'Không rõ' }] }],
    answers: { contamination: 'clean' }, why: 'Giấy sạch dễ thu hồi hơn', next_step: null,
    sources: [{ id: 'EPA-R', title: 'US EPA', scope: 'general', url: 'https://www.epa.gov/recycle/how-do-i-recycle-common-recyclables' }],
  };
  const detection: Detection = {
    id: 'det-1', class_id: 1, category_id: 'paper', label: 'Giấy', material_id: 'paper',
    confidence: .9, bbox_xyxy: [1, 1, 30, 30], quick_card: card, match_status: 'matched',
    origin: 'ai', status: 'supported', model_version: 'fixture',
  };
  render(<ActionCard detection={detection} selectedCategory="paper" onAskAssistant={onAskAssistant} />);
  expect(screen.queryByText(/Xem giải thích kỹ thuật/)).toBeNull();
  expect(screen.queryByText('Giấy sạch dễ thu hồi hơn')).toBeNull();
  expect(screen.getByRole('button', { name: 'Không thấy' }).className).not.toContain('is-selected');
  fireEvent.click(screen.getByRole('button', { name: 'Hỏi Trợ lý AI chi tiết hơn' }));
  expect(onAskAssistant).toHaveBeenCalledWith({
    prompt: expect.stringContaining('Thùng carton'), objectId: 'cardboard', answers: {},
  });
});
