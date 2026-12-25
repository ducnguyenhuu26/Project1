// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';

const languageState = vi.hoisted(() => ({ language: 'en' as 'en' | 'vi' }));
vi.mock('../lib/language', () => ({
  useLanguage: () => ({
    language: languageState.language,
    t: (vietnamese: string, english: string) => languageState.language === 'en' ? english : vietnamese,
  }),
}));

import { EnvironmentalNews } from './EnvironmentalNews';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  languageState.language = 'en';
});

it('localizes the default waste thumbnail tag but keeps the original article content', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      items: [],
      latest_items: [{
        title: 'Bài báo tiếng Việt gốc',
        summary: 'Mô tả tiếng Việt gốc',
        url: 'https://example.test/article',
        publisher: 'Báo gốc',
        publisher_url: 'https://example.test',
        published_at: null,
        topics: ['rác thải', 'ô nhiễm công cộng'],
        image_url: null,
      }],
      older_items: [{
        title: 'Bài báo thứ hai',
        summary: '',
        url: 'https://example.test/article-two',
        publisher: 'Báo gốc',
        publisher_url: 'https://example.test',
        published_at: null,
        topics: ['nhựa và tái chế'],
        image_url: null,
      }],
      updated_at: null,
      refresh_after_seconds: 3600,
      partial_failure: false,
      available: true,
    }),
  }));
  const view = render(<EnvironmentalNews />);

  await waitFor(() => expect(screen.getAllByText('WASTE').length).toBeGreaterThan(0));
  expect(screen.getByText('PUBLIC POLLUTION')).toBeTruthy();
  expect(screen.getAllByText('PLASTICS & RECYCLING').length).toBeGreaterThan(0);
  expect(screen.getByText('Bài báo tiếng Việt gốc')).toBeTruthy();
  expect(screen.getByText('Mô tả tiếng Việt gốc')).toBeTruthy();

  languageState.language = 'vi';
  view.rerender(<EnvironmentalNews />);
  expect(screen.getAllByText('rác thải').length).toBeGreaterThan(0);
  expect(screen.getByText('ô nhiễm công cộng')).toBeTruthy();
  expect(screen.getAllByText('nhựa và tái chế').length).toBeGreaterThan(0);
});
