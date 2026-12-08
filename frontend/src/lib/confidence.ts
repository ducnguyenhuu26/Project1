import type { Detection } from '../types';

export const DEFAULT_CONFIDENCE = 0.25;
export const MIN_CONFIDENCE = 0.1;
export const MAX_CONFIDENCE = 0.9;
export const CONFIDENCE_STEP = 0.05;

export const CONFIDENCE_PRESETS = [
  { value: 0.25, vi: '25% Nhạy', en: '25% Sensitive' },
  { value: 0.5, vi: '50% Cân bằng', en: '50% Balanced' },
  { value: 0.7, vi: '70% Chặt', en: '70% Strict' },
] as const;

export function clampConfidence(value: number): number {
  return Math.min(MAX_CONFIDENCE, Math.max(MIN_CONFIDENCE, Number(value.toFixed(2))));
}

export function isPresetActive(current: number, preset: number): boolean {
  return Math.abs(current - preset) < 0.001;
}

export function passesConfidence(detection: Pick<Detection, 'confidence'>, threshold: number): boolean {
  return detection.confidence == null || detection.confidence >= threshold;
}

export function filterDetectionsByConfidence<T extends Pick<Detection, 'confidence'>>(
  detections: T[],
  threshold: number,
): T[] {
  return detections.filter((detection) => passesConfidence(detection, threshold));
}
