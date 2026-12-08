// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { Scan } from '../types';
import { postScan } from '../lib/api';
import { RealtimeCameraModal } from './RealtimeCameraModal';

vi.mock('../lib/api', () => ({ postScan: vi.fn() }));
vi.mock('../lib/language', () => ({ useLanguage: () => ({ t: (viText: string) => viText }) }));

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it('sends one camera frame and freezes that exact result for Scan Studio', async () => {
  const stop = vi.fn();
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: {
    getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop }] }),
  } });
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
  Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', { configurable: true, value: 1280 });
  Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', { configurable: true, value: 720 });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(callback => callback(new Blob(['frame'], { type: 'image/jpeg' })));
  const scan: Scan = { mode: 'real', model_version: 'v8', taxonomy_version: 'v1', supported_category_ids: ['plastic'], image_width: 640, image_height: 360, inference_ms: 220, detections: [], summary: [], advice: [], warnings: [] };
  vi.mocked(postScan).mockResolvedValue(scan);
  const onFreeze = vi.fn();
  const onClose = vi.fn();
  const view = render(<RealtimeCameraModal open materials={[]} palette={{}} onClose={onClose} onFreeze={onFreeze}/>);
  await waitFor(() => expect(postScan).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(screen.getByRole('button', { name: /Chốt khung hình/ }).hasAttribute('disabled')).toBe(false));
  const frame = vi.mocked(postScan).mock.calls[0][0];
  expect(frame.type).toBe('image/jpeg');
  fireEvent.click(screen.getByRole('button', { name: /Chốt khung hình/ }));
  expect(onFreeze).toHaveBeenCalledWith(expect.any(File), scan);
  expect((onFreeze.mock.calls[0][0] as File).size).toBe(frame.size);
  expect(onClose).toHaveBeenCalledTimes(1);
  view.unmount();
  expect(stop).toHaveBeenCalled();
});

it('filters live overlay boxes immediately and sends updated confidence to postScan', async () => {
  const stop = vi.fn();
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: {
    getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop }] }),
  } });
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
  Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', { configurable: true, value: 1280 });
  Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', { configurable: true, value: 720 });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(callback => callback(new Blob(['frame'], { type: 'image/jpeg' })));
  const scan: Scan = {
    mode: 'real', model_version: 'v8', taxonomy_version: 'v1', supported_category_ids: ['plastic', 'textile'],
    image_width: 640, image_height: 360, inference_ms: 220,
    detections: [
      { id: 'd1', class_id: 5, category_id: 'textile', label: 'Vải / quần áo', material_id: 'textile', confidence: 0.35, bbox_xyxy: [10, 10, 80, 80], origin: 'ai', status: 'supported', model_version: 'v8' },
      { id: 'd2', class_id: 0, category_id: 'plastic', label: 'Nhựa', material_id: 'plastic', confidence: 0.88, bbox_xyxy: [90, 20, 200, 180], origin: 'ai', status: 'supported', model_version: 'v8' },
    ],
    summary: [], advice: [], warnings: [],
  };
  vi.mocked(postScan).mockResolvedValue(scan);
  const view = render(<RealtimeCameraModal open materials={[]} palette={{}} onClose={vi.fn()} onFreeze={vi.fn()}/>);
  await waitFor(() => expect(postScan).toHaveBeenCalledTimes(1));
  expect(vi.mocked(postScan).mock.calls[0][2]).toBe(0.25);
  expect(screen.getByText(/Vải \/ quần áo 35%/)).toBeTruthy();
  expect(screen.getByText(/Nhựa 88%/)).toBeTruthy();

  fireEvent.change(screen.getByLabelText('Ngưỡng độ tin cậy camera'), { target: { value: '0.6' } });
  expect(screen.queryByText(/Vải \/ quần áo/)).toBeNull();
  expect(screen.getByText(/Nhựa 88%/)).toBeTruthy();

  await waitFor(() => expect(vi.mocked(postScan).mock.calls.some(call => call[2] === 0.6)).toBe(true));
  view.unmount();
});
