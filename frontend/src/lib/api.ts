import type { Health, Knowledge, Material, Scan } from '../types';

const API = (import.meta as ImportMeta & { env: { VITE_API_URL?: string } }).env.VITE_API_URL || '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init);
  let body: unknown;
  try { body = await response.json(); } catch { body = null; }
  if (!response.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    const message = typeof detail === 'string' ? detail : (detail as { message?: string } | null)?.message;
    const fallback: Record<number, string> = {
      413: 'Ảnh vượt giới hạn dung lượng hoặc 24 megapixel. Hãy chọn ảnh nhỏ hơn.',
      415: 'Định dạng ảnh chưa hỗ trợ. Hãy dùng JPEG, PNG hoặc WebP.',
      422: 'Máy chủ không đọc được ảnh này. Hãy thử xuất lại dưới dạng JPEG hoặc PNG.',
      503: 'Dịch vụ nhận diện hiện tạm ngưng. Mở thư viện SOICTERRA để tiếp tục tra cứu.',
    };
    throw new Error(message || fallback[response.status] || `Máy chủ trả về lỗi ${response.status}. Hãy thử lại.`);
  }
  return body as T;
}

export const getKnowledge = (language: 'vi' | 'en' = 'vi') => request<Knowledge>(`/api/v1/waste-types?lang=${language}`);
export const getHealth = () => request<Health>('/api/v1/health');
export const getQuickAdvice = (categoryId: string, language: 'vi' | 'en' = 'vi') =>
  request<Material>(`/api/v1/quick-advice?category_id=${encodeURIComponent(categoryId)}&lang=${language}`);
export function postScan(file: File, signal: AbortSignal, language: 'vi' | 'en' = 'vi') {
  const form = new FormData(); form.append('image', file);
  return request<Scan>(`/api/v1/scans?lang=${language}`, { method: 'POST', body: form, signal });
}
export const postChat = (message: string, categoryIds: string[], language: 'vi' | 'en' = 'vi') => request<{ answer?: string }>(`/api/v1/chat?lang=${language}`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ message, category_ids: categoryIds }),
});
