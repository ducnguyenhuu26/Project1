// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { Detection, QuickCard } from '../types';

const languageState = vi.hoisted(() => ({ language: 'vi' as 'vi' | 'en' }));
vi.mock('../lib/language', () => ({ useLanguage: () => ({
  language: languageState.language,
  t: (viText: string, englishText: string) => languageState.language === 'vi' ? viText : englishText,
}) }));
import { ActionCard } from './ActionCard';

afterEach(() => {
  cleanup();
  languageState.language = 'vi';
});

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

it('renders English category guidance and labels without Vietnamese API copy', () => {
    languageState.language = 'en';
    const card: QuickCard = {
      mode: 'kb_object', match_status: 'matched', object_id: 'cardboard', object_name: 'Thùng carton',
      category_id: 'paper', stream_id: 'recyclable', stream_label: 'Tái chế', bin_label: 'TÁI CHẾ',
      bin_color: '#1d4ed8', tone: 'recyclable', priority: 5, headline: 'Hướng dẫn cho thùng carton',
      primary_advice: 'Giữ khô', do_now: ['Làm phẳng hộp'], avoid_now: ['Tránh dầu mỡ'], cautions: [],
      quick_chips: [{ question_id: 'condition', label: 'Đồ vật còn sử dụng được không?', options: [{ id: 'usable', label: 'Còn dùng được' }] }],
      answers: {}, why: null, next_step: 'Hỏi nơi thu gom', sources: [],
    };
    const detection: Detection = {
      id: 'det-en', class_id: 1, category_id: 'paper', label: 'paper', material_id: 'paper',
      confidence: .9, bbox_xyxy: [1, 1, 30, 30], quick_card: card, match_status: 'matched',
      origin: 'ai', status: 'supported', model_version: 'fixture',
    };

    render(<ActionCard detection={detection} selectedCategory="paper" />);
    expect(screen.getByText('Paper / cardboard item')).toBeTruthy();
    expect(screen.getByText('Is the item still usable?:')).toBeTruthy();
    expect(screen.getByText('Keep paper dry, flatten it, and separate it from wet waste.')).toBeTruthy();
    expect(screen.queryByText('Thùng carton')).toBeNull();
    expect(screen.queryByText('Làm phẳng hộp')).toBeNull();
    expect(screen.queryByText('TÁI CHẾ')).toBeNull();
});
