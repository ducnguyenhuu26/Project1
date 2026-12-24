import { useEffect, useState, type CSSProperties } from 'react';
import { AlertTriangle, CheckCircle2, Cpu, MessageCircle, ShieldAlert, Sparkles } from 'lucide-react';
import '../actionCard.css';
import { postQuickAdvice } from '../lib/api';
import { useLanguage } from '../lib/language';
import type { AdviceChatRequest, Detection, QuickCard } from '../types';

type Props = {
  detection: Detection | null;
  selectedCategory: string;
  correctionCategory?: string;
  onSelectObjectId?: (objectId: string) => void;
  onAskAssistant?: (request: AdviceChatRequest) => void;
};

export function ActionCard({ detection, selectedCategory, correctionCategory, onSelectObjectId, onAskAssistant }: Props) {
  const { t } = useLanguage();
  const [card, setCard] = useState<QuickCard | null>(detection?.quick_card ?? null);
  const [busyChip, setBusyChip] = useState(false);
  const [chipError, setChipError] = useState('');

  useEffect(() => {
    setChipError('');
    if (correctionCategory && correctionCategory !== detection?.category_id) {
      // User manually overrode YOLO/CLIP class in the dropdown -> fetch honest category fallback immediately.
      const ctrl = new AbortController();
      setBusyChip(true);
      postQuickAdvice(
        {
          object_id: null,
          category_id: correctionCategory,
          match_status: 'coarse_only',
          source: 'corrected',
          detected_category_id: detection?.yolo_category_id ?? detection?.category_id ?? undefined,
        },
        ctrl.signal,
      )
        .then(setCard)
        .catch((err) => {
          if (!ctrl.signal.aborted) setChipError(err instanceof Error ? err.message : 'Không cập nhật được gợi ý.');
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setBusyChip(false);
        });
      return () => ctrl.abort();
    }
    setCard(detection?.quick_card ?? null);
    return undefined;
  }, [detection, correctionCategory]);

  if (!detection || !card) return null;

  async function updateAnswers(nextAnswers: Record<string, string>) {
    if (!card) return;
    setBusyChip(true);
    setChipError('');
    try {
      const updated = await postQuickAdvice({
        object_id: card.object_id,
        category_id: card.category_id,
        answers: nextAnswers,
        match_status: card.match_status,
        source: correctionCategory ? 'corrected' : 'detected',
        detected_category_id: detection?.yolo_category_id ?? detection?.category_id ?? undefined,
      });
      setCard(updated);
    } catch (err) {
      setChipError(err instanceof Error ? err.message : 'Không cập nhật được lời khuyên.');
    } finally {
      setBusyChip(false);
    }
  }

  async function chooseCandidate(objectId: string, categoryOverride?: string) {
    setBusyChip(true);
    setChipError('');
    try {
      const updated = await postQuickAdvice({
        object_id: objectId,
        category_id: categoryOverride ?? selectedCategory,
        answers: {},
        match_status: 'matched',
        source: 'corrected',
        detected_category_id: detection?.yolo_category_id ?? detection?.category_id ?? undefined,
      });
      setCard(updated);
      onSelectObjectId?.(objectId);
    } catch (err) {
      setChipError(err instanceof Error ? err.message : 'Không đổi được đồ vật.');
    } finally {
      setBusyChip(false);
    }
  }

  const isUnknown = card.match_status === 'unknown_object' || card.mode === 'coarse_fallback';
  const isDanger = card.tone === 'danger';
  const yoloLabel = detection.yolo_category_id ?? detection.category_id ?? '—';
  const yoloPct = detection.confidence != null ? `${Math.round(detection.confidence * 100)}%` : '';
  const clipPct = detection.clip_confidence != null ? `${Math.round(detection.clip_confidence * 100)}%` : '';

  const askPrompt = isUnknown
    ? `Hệ thống chưa xác định chắc chắn món đồ này (Stage 1 nghi nhóm ${card.category_id}, chưa khớp tên cụ thể trong 201 mục KB). Hãy hướng dẫn mình cách phân loại và xử lý an toàn cho món đồ này.`
    : `Mình vừa quét được "${card.object_name}" (luồng đề xuất: ${card.stream_label}). Mình cần lưu ý gì thêm khi phân loại và xử lý tại nhà?`;

  return (
    <article
      className="action-card"
      style={{ '--action-bin-color': card.bin_color } as CSSProperties}
      aria-live="polite"
    >
      <div className="action-card-top">
        <div>
          <div className="action-card-eyebrow">
            {isDanger ? <ShieldAlert size={14} /> : <CheckCircle2 size={14} />}
            <span>{t('HÀNH ĐỘNG ĐỀ XUẤT NGAY · 0 CÚ BẤM', 'INSTANT ACTION CARD · ZERO-CLICK')}</span>
          </div>
          <h4 className="action-card-title">{card.object_name}</h4>
        </div>
        <span className="action-bin-badge" style={{ background: card.bin_color }}>
          {card.bin_label}
        </span>
      </div>

      <div className="action-trace-bar">
        <span className="action-trace-pill">
          <Cpu size={12} /> Stage 1 YOLO: {yoloLabel} {yoloPct}
        </span>
        <span>→</span>
        <span
          className={`action-trace-pill${
            detection.stage2_override ? ' is-override' : isUnknown ? ' is-unknown' : ''
          }`}
        >
          <Sparkles size={12} />
          {detection.stage2_override
            ? `Stage 2 CLIP (Tự sửa từ ${yoloLabel}): ${detection.item_name_vi ?? card.object_name}${clipPct ? ` (${clipPct})` : ''}`
            : detection.match_status === 'matched'
              ? `Stage 2 CLIP: ${detection.item_name_vi ?? card.object_name}${clipPct ? ` (${clipPct})` : ''}`
              : detection.match_status === 'unknown_object'
                ? 'Stage 2 CLIP: Chưa xác định (UNKNOWN)'
                : 'Stage 2: Dùng trực tiếp nhóm YOLO'}
        </span>
        {detection.override_note_vi && (
          <span>· {detection.override_note_vi}</span>
        )}
      </div>

      <p className="action-headline">{card.headline}</p>

      <div className="action-columns">
        <div className="action-box">
          <strong>{t('Việc nên làm ngay', 'Do this now')}</strong>
          <ol>
            {card.do_now.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
          {card.cautions.map((c, i) => (
            <p className="action-caution" key={i}>
              ⚠ {c}
            </p>
          ))}
        </div>

        <div className="action-box is-avoid">
          <strong>{t('Cần tránh', 'Avoid')}</strong>
          <ul>
            {card.avoid_now.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
          {card.next_step && (
            <p className="action-caution">
              <strong>Tiếp theo:</strong> {card.next_step}
            </p>
          )}
        </div>
      </div>

      {card.quick_chips.length > 0 && (
        <div className="action-chips-block">
          {card.quick_chips.map((chip) => (
            <div className="action-chips-row" key={chip.question_id}>
              <span className="action-chips-label">{chip.label}:</span>
              {chip.options.map((opt) => (
                <button
                  type="button"
                  key={opt.id}
                  disabled={busyChip}
                  className={`action-chip-btn${chip.selected === opt.id ? ' is-selected' : ''}`}
                  onClick={() => updateAnswers({
                    ...Object.fromEntries(card.quick_chips.filter((item) => item.selected).map((item) => [item.question_id, item.selected!])),
                    [chip.question_id]: opt.id,
                  })}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          ))}
        </div>
      )}

      {!!detection.top_candidates?.length && (
        <div className="action-candidates">
          <span>{isUnknown ? 'Món gần nhất cùng nhóm trong KB:' : 'Không đúng món? Đổi nhanh cùng nhóm:'}</span>
          {detection.top_candidates.map((cand) => (
            <button
              type="button"
              key={cand.object_id}
              disabled={busyChip}
              className={`action-candidate-btn${card.object_id === cand.object_id ? ' is-active' : ''}`}
              onClick={() => chooseCandidate(cand.object_id)}
            >
              {cand.name_vi} ({Math.round(cand.prob * 100)}%)
            </button>
          ))}
        </div>
      )}

      {detection.cross_class_hint && !correctionCategory && card.object_id !== detection.cross_class_hint.object_id && (
        <div className={`action-cross-hint${detection.cross_class_hint.is_hazardous ? ' is-hazard' : ''}`}>
          <span>
            {detection.cross_class_hint.is_hazardous
              ? '⚠ Cảnh báo ngoài 6 nhóm YOLO — có phải:'
              : 'Gợi ý ngoài nhóm YOLO — có phải:'}
          </span>
          <button
            type="button"
            disabled={busyChip}
            className="action-candidate-btn"
            onClick={() => chooseCandidate(detection.cross_class_hint!.object_id, detection.cross_class_hint!.category_id)}
          >
            {detection.cross_class_hint.name_vi}
          </button>
        </div>
      )}

      {chipError && (
        <p className="result-warning" role="alert">
          <AlertTriangle size={14} /> {chipError}
        </p>
      )}

      <div className="action-footer">
        <button
          type="button"
          className="action-chat-btn"
          onClick={() => onAskAssistant?.({
            prompt: askPrompt,
            objectId: card.object_id,
            answers: Object.fromEntries(card.quick_chips.filter((chip) => chip.selected).map((chip) => [chip.question_id, chip.selected!])),
          })}
        >
          <MessageCircle size={15} />
          {isUnknown ? 'Món lạ? Hỏi Trợ lý AI ngay' : 'Hỏi Trợ lý AI chi tiết hơn'}
        </button>
        <small>{card.stream_label}</small>
      </div>

    </article>
  );
}
