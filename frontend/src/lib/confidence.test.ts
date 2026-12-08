import { describe, expect, it } from 'vitest';
import {
  clampConfidence,
  filterDetectionsByConfidence,
  isPresetActive,
  MAX_CONFIDENCE,
  MIN_CONFIDENCE,
  passesConfidence,
} from './confidence';

describe('confidence helpers', () => {
  it('clamps and rounds values into [0.1, 0.9]', () => {
    expect(clampConfidence(0.01)).toBe(MIN_CONFIDENCE);
    expect(clampConfidence(0.99)).toBe(MAX_CONFIDENCE);
    expect(clampConfidence(0.45000001)).toBe(0.45);
  });

  it('matches active presets within floating-point tolerance', () => {
    expect(isPresetActive(0.5, 0.5)).toBe(true);
    expect(isPresetActive(0.5004, 0.5)).toBe(true);
    expect(isPresetActive(0.55, 0.5)).toBe(false);
  });

  it('keeps detections without confidence and filters scored ones by threshold', () => {
    const items = [
      { id: 'manual', confidence: null },
      { id: 'low', confidence: 0.35 },
      { id: 'exact', confidence: 0.5 },
      { id: 'high', confidence: 0.88 },
    ];
    expect(passesConfidence(items[0], 0.9)).toBe(true);
    expect(passesConfidence(items[1], 0.5)).toBe(false);
    expect(filterDetectionsByConfidence(items, 0.5).map((item) => item.id)).toEqual([
      'manual',
      'exact',
      'high',
    ]);
  });
});
