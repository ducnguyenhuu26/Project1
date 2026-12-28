export type Material = {
  id: string; name: string; ai_class: number | null; examples: string[]; synonyms?: string[];
  description: string; do: string[]; avoid: string[]; caution: string; vn_tip: string;
};

export type ClipCandidate = {
  object_id: string;
  name_vi: string;
  category_id: string;
  prob: number;
  raw_similarity: number;
};

export type CrossClassHint = {
  object_id: string;
  name_vi: string;
  category_id: string;
  raw_similarity: number;
  is_hazardous: boolean;
};

export type QuickChipOption = { id: string; label: string };
export type QuickChip = {
  question_id: string;
  label: string;
  selected?: string | null;
  options: QuickChipOption[];
};

export type QuickCard = {
  mode: 'kb_object' | 'coarse_fallback';
  match_status: string;
  object_id: string | null;
  object_name: string;
  category_id: string;
  stream_id: string;
  stream_label: string;
  bin_label: string;
  bin_color: string;
  tone: string;
  priority: number;
  headline: string;
  primary_advice: string;
  do_now: string[];
  avoid_now: string[];
  cautions: string[];
  quick_chips: QuickChip[];
  answers: Record<string, string>;
  why?: string | null;
  next_step?: string | null;
  sources: { id: string; title: string; scope: string; url: string }[];
  notice?: string | null;
  review_status?: string | null;
  safety_override?: boolean;
};

export type Detection = {
  id: string; class_id: number; category_id: string | null; label: string; material_id: string | null;
  advice_id?: string | null; confidence: number | null; bbox_xyxy: [number, number, number, number];
  origin: string; status: string; model_version: string | null;
  merged_count?: number;
  yolo_category_id?: string | null;
  kb_object_id?: string | null;
  item_name_vi?: string | null;
  match_status?: string | null;
  stage2_override?: boolean;
  override_note_vi?: string | null;
  clip_confidence?: number | null;
  raw_similarity?: number | null;
  cross_class_hint?: CrossClassHint | null;
  top_candidates?: ClipCandidate[];
  quick_card?: QuickCard | null;
};

export type Scan = {
  mode: string; model_version: string | null; taxonomy_version: string; supported_category_ids: string[];
  image_width: number; image_height: number; inference_ms?: number | null;
  stage1_ms?: number | null; stage2_ms?: number | null; stage2_enabled?: boolean; filtered_non_waste?: number;
  detections: Detection[];
  summary: { category_id: string; material_id: string; advice_id?: string | null; name: string; estimated_count: number }[];
  advice: Material[]; warnings: string[];
};

export type Category = { id: string; name_vi: string; detection_supported: boolean; object_type_id: string | null; classification_level: string; material_id: string };
export type Knowledge = { materials: Material[]; categories: Category[]; faq: { question: string; answer: string }[]; updated_at: string; sources: string[]; taxonomy_version: string };
export type HistoryEntry = { id?: string; when: string; detected?: string[]; final?: string[]; corrected?: boolean };
export type AdviceChatContext = { objectId?: string | null; answers?: Record<string, string> };
export type AdviceChatRequest = AdviceChatContext & { prompt: string };
export type ChatMessage = { role: 'assistant' | 'user'; text: string; source?: 'groq' | 'knowledge_base'; groundedIn?: string; sources?: { id: string; title: string; url: string }[] };
export type Health = { status: string; mode: string; model_status: string; model_version: string | null; stage2_clip_ready?: boolean; stage2_model?: string | null; clip_catalog_count?: number; supported_category_ids: string[] };
export type RecommendationResult = { status: string; object_id?: string; category_id?: string; stream_id?: string; stream_label?: string; headline?: string; assessment?: string; recommendation?: string; friendly_advice?: string; context_response?: string; answers?: Record<string, string>; practical_steps?: string[]; why?: string; next_step?: string; review_status?: string; sources?: { id: string; title: string; scope: string; url: string }[]; avoid?: string[]; cautions?: string[]; reasons?: string[]; notice?: string; safety_override?: boolean; local_collection_verified?: boolean };
export type ItemSession = { confirmedObjectId: string; answers: Record<string, string>; recommendation: RecommendationResult | null };
