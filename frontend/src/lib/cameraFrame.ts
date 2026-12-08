export const MAX_FRAME_EDGE = 640;
export const FRAME_JPEG_QUALITY = 0.82;

export function computeScaledFrameSize(
  videoWidth: number,
  videoHeight: number,
  maxEdge = MAX_FRAME_EDGE,
): { width: number; height: number } {
  const scale = Math.min(1, maxEdge / Math.max(videoWidth, videoHeight));
  return {
    width: Math.max(32, Math.round(videoWidth * scale)),
    height: Math.max(32, Math.round(videoHeight * scale)),
  };
}

export async function captureVideoFrameAsFile(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  maxEdge = MAX_FRAME_EDGE,
  quality = FRAME_JPEG_QUALITY,
): Promise<File | null> {
  const { width, height } = computeScaledFrameSize(video.videoWidth, video.videoHeight, maxEdge);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((result) => resolve(result), 'image/jpeg', quality),
  );
  if (!blob) return null;
  return new File([blob], 'realtime-frame.jpg', { type: 'image/jpeg' });
}

export function buildFrozenFileName(now = new Date()): string {
  const stamp = now.toISOString().slice(0, 19).replace(/[:T]/g, '-');
  return `realtime-${stamp}.jpg`;
}

export function getRealtimeStatusTone(state: {
  cameraErrorCode: string;
  paused: boolean;
  mode?: string;
  liveError: string;
}): 'is-error' | 'is-paused' | 'is-real' | 'is-demo' {
  if (state.cameraErrorCode) return 'is-error';
  if (state.paused) return 'is-paused';
  if (state.mode === 'real') return 'is-real';
  if (state.mode === 'demo') return 'is-demo';
  if (state.liveError) return 'is-error';
  return 'is-demo';
}
