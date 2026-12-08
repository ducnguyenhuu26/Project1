import { describe, expect, it } from 'vitest';
import {
  buildFrozenFileName,
  computeScaledFrameSize,
  getRealtimeStatusTone,
} from './cameraFrame';

describe('cameraFrame helpers', () => {
  it('scales landscape and portrait frames to fit maxEdge without upscaling small frames', () => {
    expect(computeScaledFrameSize(1280, 720)).toEqual({ width: 640, height: 360 });
    expect(computeScaledFrameSize(720, 1280)).toEqual({ width: 360, height: 640 });
    expect(computeScaledFrameSize(320, 240)).toEqual({ width: 320, height: 240 });
    expect(computeScaledFrameSize(16, 12)).toEqual({ width: 32, height: 32 });
  });

  it('formats deterministic frozen frame filenames', () => {
    expect(buildFrozenFileName(new Date('2026-12-08T15:30:45.123Z'))).toBe(
      'realtime-2026-12-08-15-30-45.jpg',
    );
  });

  it('derives the expected HUD badge tone across all camera states', () => {
    expect(getRealtimeStatusTone({ cameraErrorCode: 'denied', paused: false, liveError: '' })).toBe('is-error');
    expect(getRealtimeStatusTone({ cameraErrorCode: '', paused: true, mode: 'real', liveError: '' })).toBe('is-paused');
    expect(getRealtimeStatusTone({ cameraErrorCode: '', paused: false, mode: 'real', liveError: '' })).toBe('is-real');
    expect(getRealtimeStatusTone({ cameraErrorCode: '', paused: false, mode: 'demo', liveError: 'err' })).toBe('is-demo');
    expect(getRealtimeStatusTone({ cameraErrorCode: '', paused: false, liveError: 'err' })).toBe('is-error');
    expect(getRealtimeStatusTone({ cameraErrorCode: '', paused: false, liveError: '' })).toBe('is-demo');
  });
});
