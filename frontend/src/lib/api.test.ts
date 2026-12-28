import { afterEach, expect, it, vi } from 'vitest';
import { API_BASE } from './apiBase';
import { postChat } from './api';

afterEach(() => vi.unstubAllGlobals());

it('sends the selected chat language without changing the existing chat payload', async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ answer: 'Hello' }),
  });
  vi.stubGlobal('fetch', fetchMock);

  await postChat('How should I sort this?', ['plastic'], [], {}, 'en');

  expect(fetchMock).toHaveBeenCalledOnce();
  const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
  expect(url).toBe(`${API_BASE}/api/v1/chat`);
  expect(JSON.parse(init.body as string)).toMatchObject({
    message: 'How should I sort this?',
    lang: 'en',
    category_ids: ['plastic'],
  });
});
