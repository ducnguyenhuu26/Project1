// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { Detection, QuickCard } from '../types';

const mockPostQuickAdvice = vi.fn();
const languageState = vi.hoisted(() => ({ language: 'vi' as 'vi' | 'en' }));
vi.mock('../lib/language', () => ({ useLanguage: () => ({
  language: languageState.language,
  t: (viText: string, englishText: string) => languageState.language === 'vi' ? viText : englishText,
}) }));
vi.mock('../lib/api', () => ({ postQuickAdvice: (...args: unknown[]) => mockPostQuickAdvice(...args) }));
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

it('renders cross_class_hint button and calls postQuickAdvice with hint category', async () => {
  mockPostQuickAdvice.mockReset();
  const baseCard: QuickCard = {
    mode: 'coarse_fallback', match_status: 'unknown_object', object_id: null, object_name: 'Chưa xác định rõ (nghi nhóm Giấy)',
    category_id: 'paper', stream_id: 'unknown', stream_label: 'Chưa xác định (cần kiểm tra)', bin_label: 'CHƯA XÁC ĐỊNH · CẦN KIỂM TRA',
    bin_color: '#64748b', tone: 'neutral', priority: 4, headline: 'Hệ thống chưa xác định chắc chắn món đồ này',
    primary_advice: 'Kiểm tra chất liệu thực tế', do_now: ['Chọn món gần đúng'], avoid_now: ['Không mặc định bỏ vào thùng tái chế'], cautions: [],
    quick_chips: [], answers: {}, why: null, next_step: null, sources: [],
  };
  const nextCard: QuickCard = {
    ...baseCard, mode: 'kb_object', match_status: 'matched', object_id: 'milk_carton',
    object_name: 'Hộp sữa giấy nhiều lớp', category_id: 'composite_packaging', stream_id: 'special_collection',
    stream_label: 'Thu gom riêng', bin_label: 'THU GOM RIÊNG',
  };
  mockPostQuickAdvice.mockResolvedValueOnce(nextCard);
  const detection: Detection = {
    id: 'det-2', class_id: 1, category_id: 'paper', yolo_category_id: 'paper', label: 'Giấy', material_id: 'paper',
    confidence: 0.85, bbox_xyxy: [1, 1, 30, 30], quick_card: baseCard, match_status: 'unknown_object',
    origin: 'ai', status: 'supported', model_version: 'fixture',
    cross_class_hint: {
      object_id: 'milk_carton', name_vi: 'Hộp sữa giấy nhiều lớp',
      category_id: 'composite_packaging', raw_similarity: 0.33, is_hazardous: false,
    },
  };
  render(<ActionCard detection={detection} selectedCategory="paper" />);
  expect(screen.getByText('CHƯA XÁC ĐỊNH · CẦN KIỂM TRA')).toBeTruthy();
  expect(screen.getByText('Stage 2 CLIP: Chưa xác định (UNKNOWN)')).toBeTruthy();
  expect(screen.getByText(/Gợi ý ngoài nhóm YOLO/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Hộp sữa giấy nhiều lớp' }));
  await waitFor(() => {
    expect(mockPostQuickAdvice).toHaveBeenCalledWith(expect.objectContaining({
      object_id: 'milk_carton',
      category_id: 'composite_packaging',
      match_status: 'matched',
      source: 'corrected',
    }));
    expect(screen.queryByText(/Gợi ý ngoài nhóm YOLO/)).toBeNull();
  });
});

it('renders Stage 2 override badge text and note when stage2_override is true', () => {
  const card: QuickCard = {
    mode: 'kb_object', match_status: 'matched', object_id: 'fruit_peel', object_name: 'Vỏ trái cây',
    category_id: 'organic', stream_id: 'organic', stream_label: 'Hữu cơ', bin_label: 'HỮU CƠ',
    bin_color: '#15803d', tone: 'organic', priority: 4, headline: 'Phân loại vào rác hữu cơ',
    primary_advice: 'Tách khỏi túi nilon', do_now: ['Cho vào thùng hữu cơ'], avoid_now: ['Không lẫn nhựa'], cautions: [],
    quick_chips: [], answers: {}, why: null, next_step: null, sources: [],
  };
  const detection: Detection = {
    id: 'det-3', class_id: 5, category_id: 'organic', yolo_category_id: 'textile',
    label: 'Rác hữu cơ', material_id: 'organic', confidence: 0.79, clip_confidence: 0.91,
    bbox_xyxy: [1, 1, 30, 30], quick_card: card, match_status: 'matched',
    item_name_vi: 'Vỏ trái cây', stage2_override: true,
    override_note_vi: 'CLIP không khớp nhóm Vải và tự điều chỉnh sang Rác hữu cơ (Vỏ trái cây).',
    origin: 'ai', status: 'supported', model_version: 'fixture',
  };
  render(<ActionCard detection={detection} selectedCategory="organic" />);
  expect(screen.getByText(/Stage 2 CLIP \(Tự sửa từ textile\): Vỏ trái cây \(91%\)/)).toBeTruthy();
  expect(screen.getByText(/CLIP không khớp nhóm Vải và tự điều chỉnh sang Rác hữu cơ/)).toBeTruthy();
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
