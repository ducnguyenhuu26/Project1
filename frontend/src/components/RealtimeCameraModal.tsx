import { useEffect, useRef, useState } from 'react';
import { Camera, Pause, Play, RefreshCw, VideoOff, X } from 'lucide-react';
import { postScan } from '../lib/api';
import {
  buildFrozenFileName,
  captureVideoFrameAsFile,
  getRealtimeStatusTone,
} from '../lib/cameraFrame';
import {
  clampConfidence,
  CONFIDENCE_PRESETS,
  CONFIDENCE_STEP,
  DEFAULT_CONFIDENCE,
  filterDetectionsByConfidence,
  isPresetActive,
  MAX_CONFIDENCE,
  MIN_CONFIDENCE,
} from '../lib/confidence';
import { useLanguage } from '../lib/language';
import type { Material, Scan } from '../types';

type Props = {
  open: boolean;
  materials: Material[];
  palette: Record<string, string>;
  confidence?: number;
  onConfidenceChange?: (value: number) => void;
  onClose: () => void;
  onFreeze: (file: File, scan: Scan) => void;
};

type CameraErrorCode = '' | 'unsupported' | 'denied';

const REAL_PACING_MS = 120; // Khoảng nghỉ ngắn ở chế độ real giúp CPU không bị quá tải
const DEMO_PACING_MS = 1000; // Nhịp chậm hơn ở chế độ demo để tránh gửi thừa khi chưa có weights

export function RealtimeCameraModal({ open, materials, palette, confidence, onConfidenceChange, onClose, onFreeze }: Props) {
  const { t } = useLanguage();
  const tRef = useRef(t);
  tRef.current = t;
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraReady, setCameraReady] = useState(false);
  const [pageVisible, setPageVisible] = useState(!document.hidden);
  const [cameraErrorCode, setCameraErrorCode] = useState<CameraErrorCode>('');
  const [paused, setPaused] = useState(false);

  const [liveScan, setLiveScan] = useState<Scan | null>(null);
  const [liveError, setLiveError] = useState('');
  const [fps, setFps] = useState<number | null>(null);
  const [localConfidence, setLocalConfidence] = useState(confidence ?? DEFAULT_CONFIDENCE);
  const lastFrameRef = useRef<{ file: File; scan: Scan } | null>(null);
  const activeConfidence = onConfidenceChange ? (confidence ?? DEFAULT_CONFIDENCE) : localConfidence;
  const confidenceRef = useRef(activeConfidence);
  confidenceRef.current = activeConfidence;

  function setConfidenceValue(value: number) {
    const clamped = clampConfidence(value);
    if (onConfidenceChange) onConfidenceChange(clamped);
    else setLocalConfidence(clamped);
  }

  // Đóng modal bằng phím Escape
  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') onCloseRef.current();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const updateVisibility = () => setPageVisible(!document.hidden);
    document.addEventListener('visibilitychange', updateVisibility);
    updateVisibility();
    return () => document.removeEventListener('visibilitychange', updateVisibility);
  }, [open]);

  // 1. Khởi tạo & dọn dẹp luồng Camera khi mở/đóng modal hoặc đổi camera trước/sau
  useEffect(() => {
    if (!open) return;
    let active = true;

    async function startCamera() {
      setCameraErrorCode('');
      setLiveError('');
      setCameraReady(false);
      setPaused(false);
      setLiveScan(null);
      setFps(null);
      lastFrameRef.current = null;

      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraErrorCode('unsupported');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (!active) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          if (active) setCameraReady(true);
        }
      } catch {
        if (!active) return;
        setCameraErrorCode('denied');
      }
    }

    void startCamera();
    return () => {
      active = false;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    };
  }, [open, facingMode]);

  // Đồng bộ tạm dừng/phát tiếp thẻ <video> để hộp nhận diện khớp khung hình đứng yên
  useEffect(() => {
    const video = videoRef.current;
    if (!open || !cameraReady || !video) return;
    if (paused) {
      video.pause();
    } else {
      void video.play().catch(() => {});
    }
  }, [open, cameraReady, paused]);

  // 2. Vòng lặp Request-Paced Loop: xong frame trước mới gửi frame sau
  useEffect(() => {
    if (!open || !cameraReady || paused || !pageVisible) return;

    let cancelled = false;
    let timerId: number | null = null;
    let activeController: AbortController | null = null;

    async function captureAndPredict() {
      if (cancelled) return;
      const video = videoRef.current;
      if (!video || !video.videoWidth || !video.videoHeight) {
        timerId = window.setTimeout(captureAndPredict, 200);
        return;
      }

      const canvas = canvasRef.current ?? document.createElement('canvas');
      canvasRef.current = canvas;
      const frameFile = await captureVideoFrameAsFile(video, canvas);
      if (cancelled) return;
      if (!frameFile) {
        timerId = window.setTimeout(captureAndPredict, 250);
        return;
      }

      const controller = new AbortController();
      activeController = controller;
      let timedOut = false;
      const reqTimeout = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, 15_000);
      const cycleStart = performance.now();
      let nextDelay = REAL_PACING_MS;

      try {
        const result = await postScan(frameFile, controller.signal, confidenceRef.current);
        if (cancelled) return;

        lastFrameRef.current = { file: frameFile, scan: result };
        setLiveScan(result);
        setLiveError('');
        nextDelay = result.mode === 'demo' ? DEMO_PACING_MS : REAL_PACING_MS;

        const cycleMs = Math.max(1, performance.now() - cycleStart);
        setFps(Number((1000 / (cycleMs + nextDelay)).toFixed(1)));
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') {
          if (!timedOut) return;
          nextDelay = DEMO_PACING_MS;
          setLiveError(
            tRef.current(
              'Quá thời gian chờ phản hồi khung hình (15 giây). Đang thử lại…',
              'Frame request timed out (15s). Retrying…',
            ),
          );
          return;
        }
        nextDelay = DEMO_PACING_MS;
        setLiveError(
          err instanceof Error
            ? err.message
            : tRef.current('Mất kết nối tới API nhận diện.', 'Lost connection to detection API.'),
        );
      } finally {
        window.clearTimeout(reqTimeout);
        if (activeController === controller) activeController = null;
        if (!cancelled) {
          timerId = window.setTimeout(captureAndPredict, nextDelay);
        }
      }
    }

    void captureAndPredict();
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      activeController?.abort();
    };
  }, [open, cameraReady, paused, pageVisible]);

  if (!open) return null;

  // 3. Chốt khung hình hiện tại đưa vào ScanStudio để xem hướng dẫn & sửa nhãn
  function handleFreeze() {
    const frame = lastFrameRef.current;
    if (!frame) return;
    const frozenFile = new File([frame.file], buildFrozenFileName(), { type: 'image/jpeg' });
    const filteredDetections = filterDetectionsByConfidence(frame.scan.detections, activeConfidence);
    onFreeze(frozenFile, { ...frame.scan, detections: filteredDetections });
    onClose();
  }

  const visibleLiveDetections = liveScan
    ? filterDetectionsByConfidence(liveScan.detections, activeConfidence)
    : [];
  const statusTone = getRealtimeStatusTone({
    cameraErrorCode,
    paused,
    mode: liveScan?.mode,
    liveError,
  });

  const cameraErrorText =
    cameraErrorCode === 'unsupported'
      ? t('Trình duyệt hiện tại không hỗ trợ truy cập camera trực tiếp.', 'This browser does not support live camera access.')
      : cameraErrorCode === 'denied'
        ? t('Không thể mở camera. Hãy kiểm tra quyền truy cập hoặc thiết bị camera.', 'Could not start camera. Please check camera permission or hardware.')
        : '';

  const materialName = (id: string | null, fallback: string) =>
    materials.find((m) => m.id === id)?.name ?? fallback;

  return (
    <div
      className="camera-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={t('Quét rác Realtime qua Camera', 'Realtime Camera Waste Detection')}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="camera-modal realtime-modal">
        <div className="camera-head">
          <span>
            <Camera size={16} /> {t('CAMERA REALTIME', 'REALTIME CAMERA')}
          </span>
          <div className="realtime-hud-pills">
            <span className={`rt-badge ${statusTone}`}>
              {cameraErrorCode
                ? t('CAMERA KHÔNG KHẢ DỤNG', 'CAMERA UNAVAILABLE')
                : paused
                  ? t('ĐÃ TẠM DỪNG', 'PAUSED')
                  : liveScan?.mode === 'real'
                    ? `AI LIVE · ${liveScan.inference_ms ?? '—'} ms · ${fps ?? '—'} ${t('khung/s', 'frames/s')}`
                    : liveScan?.mode === 'demo'
                      ? t('DEMO MODE (Chưa nạp best.pt)', 'DEMO MODE (No checkpoint)')
                      : liveError
                        ? t('LỖI KẾT NỐI API', 'API ERROR')
                        : t('ĐANG KHỞI ĐỘNG…', 'INITIALIZING…')}
            </span>
            <button type="button" onClick={onClose} aria-label={t('Đóng camera', 'Close camera')}>
              <X size={18} />
            </button>
          </div>
        </div>

        <div className="camera-stage realtime-stage">
          {cameraErrorCode ? (
            <div className="camera-error">
              <VideoOff size={32} />
              <p>{cameraErrorText}</p>
            </div>
          ) : (
            <>
              <video ref={videoRef} playsInline muted className="camera-video" />
              {liveScan && (
                <svg
                  className="box-overlay realtime-overlay"
                  viewBox={`0 0 ${liveScan.image_width} ${liveScan.image_height}`}
                  preserveAspectRatio="xMidYMid meet"
                  aria-hidden="true"
                >
                  {visibleLiveDetections.map((d) => {
                    const color = palette[d.category_id ?? ''] ?? '#cb1028';
                    const [x1, y1, x2, y2] = d.bbox_xyxy;
                    const confText =
                      liveScan.mode === 'real' && d.confidence != null
                        ? ` ${Math.round(d.confidence * 100)}%`
                        : '';
                    return (
                      <g key={d.id}>
                        <rect
                          x={x1}
                          y={y1}
                          width={x2 - x1}
                          height={y2 - y1}
                          fill="none"
                          stroke={color}
                          strokeWidth={Math.max(2, liveScan.image_width / 260)}
                        />
                        <text
                          x={x1 + 5}
                          y={Math.max(20, y1 - 6)}
                          fill={color}
                          fontFamily="Arial,sans-serif"
                          fontWeight="700"
                          fontSize={Math.max(15, liveScan.image_width / 34)}
                        >
                          {materialName(d.category_id, d.label)}
                          {confText}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </>
          )}
        </div>

        {liveScan?.mode === 'demo' && !liveError && (
          <p className="realtime-demo-note">
            {t(
              'Chế độ DEMO đang bật: khung AI sẽ xuất hiện khi nạp checkpoint best.pt thật. Bạn vẫn có thể bấm Chốt khung hình để kiểm tra luồng.',
              'DEMO mode is active: live AI boxes appear once a real best.pt checkpoint is loaded. You can still freeze a frame to test the flow.',
            )}
          </p>
        )}

        {liveError && <p className="realtime-error" role="alert">{liveError}</p>}
        <p className="camera-privacy-note">{t('Khung hình camera được gửi tới API để nhận diện. Đóng cửa sổ này để dừng camera.','Camera frames are sent to the detection API. Close this window to stop the camera.')}</p>

        <div className="realtime-confidence-bar">
          <div className="realtime-confidence-meta">
            <label htmlFor="realtime-confidence-slider">{t('Độ tin cậy tối thiểu', 'Min confidence')}</label>
            <span className="confidence-value">{Math.round(activeConfidence * 100)}%</span>
          </div>
          <input
            id="realtime-confidence-slider"
            className="confidence-range"
            type="range"
            min={MIN_CONFIDENCE}
            max={MAX_CONFIDENCE}
            step={CONFIDENCE_STEP}
            value={activeConfidence}
            aria-label={t('Ngưỡng độ tin cậy camera', 'Camera confidence threshold')}
            onChange={(e) => setConfidenceValue(Number(e.target.value))}
          />
          <div className="confidence-presets">
            {CONFIDENCE_PRESETS.map((preset) => (
              <button
                key={preset.value}
                type="button"
                className={`confidence-preset${isPresetActive(activeConfidence, preset.value) ? ' active' : ''}`}
                onClick={() => setConfidenceValue(preset.value)}
              >
                {Math.round(preset.value * 100)}%
              </button>
            ))}
          </div>
        </div>

        <div className="camera-actions">
          <div className="realtime-left-controls">
            <button
              type="button"
              className="camera-switch"
              onClick={() => setFacingMode((m) => (m === 'environment' ? 'user' : 'environment'))}
              disabled={!!cameraErrorCode}
            >
              <RefreshCw size={15} /> {t('Đổi camera', 'Switch')}
            </button>
            <button
              type="button"
              className="camera-switch"
              onClick={() => setPaused((p) => !p)}
              disabled={!cameraReady || !!cameraErrorCode}
            >
              {paused ? <Play size={15} /> : <Pause size={15} />}
              {paused ? t('Tiếp tục', 'Resume') : t('Tạm dừng', 'Pause')}
            </button>
          </div>

          <button
            type="button"
            className="choose"
            onClick={handleFreeze}
            disabled={!cameraReady || !!cameraErrorCode || !liveScan}
          >
            <Camera size={16} />{' '}
            {t('Chốt khung hình & Xem hướng dẫn', 'Freeze Frame & View Advice')}
          </button>
        </div>
      </div>
    </div>
  );
}
