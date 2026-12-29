import { localizeItemName, safetyAdvice, situationalAdvice } from '../content/recommendationLocale';
import { useEffect, useState, type CSSProperties } from 'react';
import { AlertTriangle, CheckCircle2, Cpu, MessageCircle, ShieldAlert, Sparkles } from 'lucide-react';
import '../actionCard.css';
import { postQuickAdvice } from '../lib/api';
import { useLanguage } from '../lib/language';
import { englishMaterial, materialName, streamName } from '../content/materialLocale';
import type { AdviceChatRequest, Detection, QuickCard } from '../types';

export type ConfirmedObject = {
  objectId: string;
  nameVi: string;
  categoryId: string;
  card: QuickCard;
  source: 'hint' | 'candidate';
};

type Props = {
  detection: Detection | null;
  selectedCategory: string;
  correctionCategory?: string;
  confirmedCard?: QuickCard | null;
  confirmedMeta?: Omit<ConfirmedObject, 'card'> | null;
  onSelectObjectId?: (objectId: string) => void;
  onConfirmObject?: (payload: ConfirmedObject) => void;
  onAskAssistant?: (request: AdviceChatRequest) => void;
};

export function ActionCard({
  detection,
  selectedCategory,
  correctionCategory,
  confirmedCard,
  confirmedMeta,
  onSelectObjectId,
  onConfirmObject,
  onAskAssistant,
}: Props) {
  const { t, language } = useLanguage();
  const [card, setCard] = useState<QuickCard | null>(confirmedCard ?? detection?.quick_card ?? null);
  const [busyChip, setBusyChip] = useState(false);
  const [chipError, setChipError] = useState('');

  useEffect(() => {
    setChipError('');
    if (confirmedCard) {
      setCard(confirmedCard);
      return undefined;
    }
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
          if (!ctrl.signal.aborted) setChipError(err instanceof Error ? err.message : t('Không cập nhật được gợi ý.','Could not update the suggestion.'));
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setBusyChip(false);
        });
      return () => ctrl.abort();
    }
    setCard(detection?.quick_card ?? null);
    return undefined;
  }, [detection, correctionCategory, confirmedCard]);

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
      setChipError(err instanceof Error ? err.message : t('Không cập nhật được lời khuyên.','Could not update the guidance.'));
    } finally {
      setBusyChip(false);
    }
  }

  async function chooseCandidate(objectId: string, categoryOverride?: string, source: 'hint' | 'candidate' = 'candidate') {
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
      onConfirmObject?.({
        objectId,
        nameVi: updated.object_name,
        categoryId: updated.category_id,
        card: updated,
        source,
      });
    } catch (err) {
      setChipError(err instanceof Error ? err.message : t('Không đổi được đồ vật.','Could not change the item.'));
    } finally {
      setBusyChip(false);
    }
  }

  const isUnknown = card.match_status === 'unknown_object' || card.mode === 'coarse_fallback';
  const isDanger = card.tone === 'danger';
  const yoloLabel = detection.yolo_category_id ?? detection.category_id ?? '—';
  const yoloPct = detection.confidence != null ? `${Math.round(detection.confidence * 100)}%` : '';
  const clipPct = detection.clip_confidence != null ? `${Math.round(detection.clip_confidence * 100)}%` : '';
  const englishCopy = language === 'en' ? englishMaterial(card.category_id) : undefined;
  const englishGroup = materialName(card.category_id, 'en', card.category_id);
  const isUnidentified = card.match_status === 'unknown_object';
  const displayedName = language !== 'en'
    ? card.object_name
    : isUnidentified
      ? `Unidentified item (possibly ${englishGroup.toLowerCase()})`
      : localizeItemName(card.object_id ?? '', `${englishGroup} item`, language);
  const reported = Object.fromEntries(card.quick_chips.filter((chip) => chip.selected).map((chip) => [chip.question_id, chip.selected!]));
  const hasReported = Object.keys(reported).length > 0;
  // The server decides the stream and the safety override; English copy must follow that decision, not just the material group.
  const isSafetyCase = Boolean(card.safety_override) && hasReported;
  const englishDo = !englishCopy
    ? undefined
    : isSafetyCase
      ? [safetyAdvice(card.answers)]
      : isUnidentified
        ? [
          'Check the actual material, then pick the closest suggestion or look the item up in the knowledge base below.',
          'Keep it separate for now if it may be multilayer packaging, a battery, an electronic device, or soiled with grease or chemicals.',
          `Only if you confirm the material is ${englishGroup.toLowerCase()}: ${englishCopy.do[0]}`,
        ]
        : situationalAdvice(reported) ?? englishCopy.do;
  const englishAvoid = !englishCopy
    ? undefined
    : isUnidentified
      ? [
        'Do not put it in recycling until its material and cleanliness are confirmed.',
        'Do not mix it with wet or hazardous waste while unsure.',
      ]
      : englishCopy.avoid;
  const optionLabels: Record<string, Record<string, string>> = {
    condition: { usable: 'Still usable', damaged: 'Damaged / no longer usable', unknown: 'Unknown' },
    contamination: { clean: 'Clean / ordinary residue only', food: 'Food or grease', hazardous: 'Chemical / bodily-fluid / unknown substance', unknown: 'Unsure' },
    material: { coated_paper: 'Non-stick coated paper', plastic_film: 'Plastic film', unknown: 'Unknown' },
    pressure: { yes: 'Pressurized or unsure', no: 'Empty (per label)' },
    sharp: { yes: 'Yes', no: 'No exposed sharp edge / protected' },
    hot: { yes: 'Fully cool', no: 'Not yet / unsure' },
    battery_state: { active_incident: 'Unusually hot, smoking, or burning', damaged: 'Swollen, leaking, or damaged but not hot/smoking', unknown: 'Unknown condition', normal: 'No visible issue' },
    bulb_type: { fluorescent: 'Fluorescent / compact fluorescent', led: 'LED', unknown: 'Unknown' },
    chemical_state: { yes: 'Contains residue / unsure', no: 'Empty but previously held chemicals' },
    coating: { yes: 'Painted / chemically coated or unsure', no: 'Untreated wood' },
  };
  const questionLabels: Record<string, string> = {
    condition: 'Is the item still usable?',
    contamination: 'Is the item dirty or contaminated?',
    material: 'Do you know what the lining is made of?',
    pressure: 'Could the aerosol still be pressurized or contain chemicals?',
    sharp: 'Is a dangerous sharp edge exposed?',
    hot: 'Is the cigarette fully extinguished and cool?',
    battery_state: 'Is the battery hot, smoking, swollen, leaking, damaged, or of unknown condition?',
    bulb_type: 'What type of light bulb is it?',
    chemical_state: 'Could the container still hold chemicals or unknown contents?',
    coating: 'Is the wood painted or chemically coated?',
  };

  const askPrompt = isUnknown
    ? t(`Hệ thống chưa xác định chắc chắn món đồ này, YOLO gợi ý nhóm ${card.category_id} nhưng chưa khớp tên cụ thể trong 201 mục KB. Hãy hướng dẫn mình cách phân loại và xử lý an toàn cho món đồ này.`,`YOLO detected an item in the ${materialName(card.category_id, language, card.category_id)} group, but it did not match a specific item in the 201-entry knowledge base. How should I sort and handle it safely?`)
    : t(`Mình vừa quét được "${card.object_name}" (luồng đề xuất: ${card.stream_label}). Mình cần lưu ý gì thêm khi phân loại và xử lý tại nhà?`,`I scanned a ${displayedName} (suggested stream: ${streamName(card.stream_id, language, card.stream_label)}). What else should I consider when sorting and handling it at home?`);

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
          <h4 className="action-card-title">{displayedName}</h4>
        </div>
        <span className="action-bin-badge" style={{ background: card.bin_color }}>
          {streamName(card.stream_id, language, card.bin_label)}
        </span>
      </div>

      <div className="action-trace-bar">
        <span className="action-trace-pill">
          <Cpu size={12} /> Stage 1 YOLO: {language === 'en' ? materialName(yoloLabel, language, yoloLabel) : yoloLabel} {yoloPct}
        </span>
        <span>→</span>
        <span
          className={`action-trace-pill${
            detection.stage2_override ? ' is-override' : isUnknown ? ' is-unknown' : ''
          }`}
        >
          <Sparkles size={12} />
          {detection.stage2_override
            ? `Stage 2 CLIP (${t("Tự sửa từ","corrected from")} ${yoloLabel}): ${language === 'en' ? displayedName : detection.item_name_vi ?? card.object_name}${clipPct ? ` (${clipPct})` : ''}`
            : detection.match_status === 'matched'
              ? `Stage 2 CLIP: ${language === 'en' ? displayedName : detection.item_name_vi ?? card.object_name}${clipPct ? ` (${clipPct})` : ''}`
              : detection.match_status === 'unknown_object'
                ? t('Stage 2 CLIP: Chưa xác định (UNKNOWN)', 'Stage 2 CLIP: UNKNOWN')
                : t('Stage 2: Dùng trực tiếp nhóm YOLO','Stage 2: Using the YOLO group directly')}
        </span>
        {detection.override_note_vi && language === 'vi' && (
          <span>· {detection.override_note_vi}</span>
        )}
        {confirmedMeta && (
          <>
            <span>→</span>
            <span className="action-trace-pill is-confirmed">
              <CheckCircle2 size={12} /> {confirmedMeta.source === 'hint' ? t('Xác nhận gợi ý CLIP', 'Confirmed CLIP hint') : t('Chọn nhanh KB', 'Selected KB item')}: {localizeItemName(confirmedMeta.objectId, confirmedMeta.nameVi, language)} ({language === 'en' ? materialName(confirmedMeta.categoryId, language, confirmedMeta.categoryId) : confirmedMeta.categoryId})
            </span>
          </>
        )}
      </div>

      <p className="action-headline">{!englishCopy
        ? card.headline
        : isUnidentified
          ? 'The system could not identify this item with confidence, so it has not been assigned to a recycling stream.'
          : isSafetyCase
            ? 'Safety comes first for the condition you reported.'
            : `General handling guidance for ${englishCopy.name.toLowerCase()}.`}</p>

      <div className="action-columns">
        <div className="action-box">
          <strong>{t('Việc nên làm ngay', 'Do this now')}</strong>
          <ol>
            {(englishDo ?? card.do_now).map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
          {(englishCopy ? [englishCopy.caution] : card.cautions).map((c, i) => (
            <p className="action-caution" key={i}>
              ⚠ {c}
            </p>
          ))}
        </div>

        <div className="action-box is-avoid">
          <strong>{t('Cần tránh', 'Avoid')}</strong>
          <ul>
            {(englishAvoid ?? card.avoid_now).map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
          {card.next_step && (
            <p className="action-caution">
              <><strong>{t('Tiếp theo:','Next:')}</strong> {englishCopy?.vn_tip ?? card.next_step}</>
            </p>
          )}
        </div>
      </div>

      {card.quick_chips.length > 0 && (
        <div className="action-chips-block">
          {card.quick_chips.map((chip) => (
            <div className="action-chips-row" key={chip.question_id}>
              <span className="action-chips-label">{language === 'en' ? questionLabels[chip.question_id] ?? 'Item condition:' : chip.label}:</span>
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
                  {language === 'en' ? optionLabels[chip.question_id]?.[opt.id] ?? 'Other / unsure' : opt.label}
                </button>
              ))}
            </div>
          ))}
        </div>
      )}

      {!!detection.top_candidates?.length && (
        <div className="action-candidates">
          <span>{isUnknown ? t('Món gần nhất cùng nhóm trong KB:','Closest item in this group:') : t('Không đúng món? Đổi nhanh cùng nhóm:','Wrong item? Choose another in this group:')}</span>
          {detection.top_candidates.map((cand) => (
            <button
              type="button"
              key={cand.object_id}
              disabled={busyChip}
              className={`action-candidate-btn${card.object_id === cand.object_id ? ' is-active' : ''}`}
              onClick={() => chooseCandidate(cand.object_id, undefined, 'candidate')}
            >
              {language === 'en' ? `${localizeItemName(cand.object_id, `Similar ${materialName(cand.category_id, language, 'item').toLowerCase()}`, language)} (${Math.round(cand.prob * 100)}%)` : `${cand.name_vi} (${Math.round(cand.prob * 100)}%)`}
            </button>
          ))}
        </div>
      )}

      {detection.cross_class_hint && !correctionCategory && card.object_id !== detection.cross_class_hint.object_id && confirmedMeta?.objectId !== detection.cross_class_hint.object_id && (
        <div className={`action-cross-hint${detection.cross_class_hint.is_hazardous ? ' is-hazard' : ''}`}>
          <span>
            {detection.cross_class_hint.is_hazardous
              ? t('⚠ Cảnh báo ngoài 6 nhóm YOLO — có phải:', '⚠ Potential hazard outside the six YOLO groups. Is this:')
              : t('Gợi ý ngoài nhóm YOLO — có phải:', 'Possible match outside the YOLO group. Is this:')}
          </span>
          <button
            type="button"
            disabled={busyChip}
            className="action-candidate-btn"
            onClick={() => chooseCandidate(detection.cross_class_hint!.object_id, detection.cross_class_hint!.category_id, 'hint')}
          >
            {localizeItemName(detection.cross_class_hint.object_id, detection.cross_class_hint.name_vi, language)}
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
          {isUnknown ? t('Món lạ? Hỏi Trợ lý AI ngay','Unfamiliar item? Ask the AI assistant') : t('Hỏi Trợ lý AI chi tiết hơn','Ask the AI assistant for details')}
        </button>
        <small>{streamName(card.stream_id, language, card.stream_label)}</small>
      </div>

    </article>
  );
}
