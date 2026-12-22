export type ClinicalModule =
  | "chat"
  | "calculators"
  | "reviewer"
  | "status";

export type ClinicalSpecialty =
  | "General / Internal Medicine"
  | "Pediatrics"
  | "Diabetology & Cardiology";

export const CLINICAL_SPECIALTIES: ClinicalSpecialty[] = [
  "General / Internal Medicine",
  "Pediatrics",
  "Diabetology & Cardiology",
];

export interface CitationMetadata {
  chunk_id: string;
  source_id?: string;
  source_org: string;
  title: string;
  year: number | null;
  evidence_tier: number;
  source_url: string;
  parent_section: string;
  license?: string;
  needs_freshness_review: boolean;
  is_expired?: boolean;
  text: string;
  topic_key?: string | null;
  direction?: string | null;
  region?: string | null;
  score?: number;
}

export type HonestyFlagType =
  | "unsupported_claim"
  | "evidence_conflict"
  | "guideline_origin_mismatch"
  | "uncited_dose_removed"
  | "uncited_statement_removed"
  | "claim_unsupported_removed";

export interface HonestyFlag {
  flag_type: HonestyFlagType;
  sentence_index: number | null;
  sentence: string;
  reason: string;
  cited_chunk_ids: string[];
  conflicting_regions: string[];
  conflicting_sources: string[];
}

export interface RedFlagAlert {
  detected: boolean;
  category: string | null;
  banner: string | null;
  matched_terms: string[];
}

export interface OrchestratorResponse {
  answer: string;
  red_flag: RedFlagAlert;
  citations: CitationMetadata[];
  cited_chunk_ids?: string[];
  retrieved_chunk_ids?: string[];
  honesty_flags: HonestyFlag[];
  intent?: string;
  index_version: string;
  latency_ms: number;
  fallback_used: boolean;
  conv_id?: string | null;
  history_saved?: boolean;
  disclaimer?: string;
}

export type FeedbackReason = "helpful" | "incorrect" | "unsafe";

export interface MessageFeedback {
  rating: "up" | "down";
  reason: FeedbackReason;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  redFlag?: RedFlagAlert | null;
  citations?: CitationMetadata[];
  honestyFlags?: HonestyFlag[];
  indexVersion?: string;
  fallbackUsed?: boolean;
  truncated?: boolean;
  isStreaming?: boolean;
  isError?: boolean;
  failed?: boolean;
  retryable?: boolean;
  requiresSignOut?: boolean;
  loadedFromHistory?: boolean;
  wakingElapsedSeconds?: number | null;
  feedback?: MessageFeedback | null;
}

export interface Conversation {
  id: string;
  title: string;
  specialty: ClinicalSpecialty;
  updatedAt: string;
  messages: ChatMessage[];
  messagesLoaded?: boolean;
  loadedFromHistory?: boolean;
  isAutoSeeded?: boolean;
  turnCount?: number;
}

export interface HistoryCitationMetadata {
  chunk_id: string;
  title: string;
  source_org: string;
  year: number | null;
  section: string;
  source_url: string;
  evidence_tier: number;
  license: string;
  commercial_use: boolean | null;
  needs_freshness_review: boolean;
}

export interface HistoryConversationHeader {
  conv_id: string;
  title: string;
  specialty: string;
  created_at: string;
  updated_at: string;
  turn_count: number;
  expires_at: number;
}

export interface HistoryTurn {
  conv_id: string;
  turn_id: string;
  question_text: string;
  answer_text: string;
  citations: HistoryCitationMetadata[];
  cited_chunk_ids: string[];
  honesty_flag_codes: string[];
  red_flag_category: string | null;
  index_version: string;
  truncated: boolean;
  fallback_used: boolean;
  created_at: string;
  expires_at: number;
}

export interface HistoryListResponse {
  conversations: HistoryConversationHeader[];
  next_token: string | null;
}

export interface HistoryConversationDetailResponse {
  conversation: HistoryConversationHeader;
  turns: HistoryTurn[];
}

export interface HistoryDeleteResponse {
  deleted_count: number;
}

export type PatientPregnancyStatus =
  | ""
  | "not_pregnant"
  | "pregnant"
  | "breastfeeding";

export interface PatientContext {
  age: string;
  sex: "" | "female" | "male" | "other";
  weight_kg: string;
  pregnancy: PatientPregnancyStatus;
  allergies: string;
  egfr: string;
  current_meds: string;
}

export interface StructuredPatientContextPayload {
  age_years?: number;
  sex?: "female" | "male" | "other";
  weight_kg?: number;
  pregnancy?: "not_pregnant" | "pregnant" | "breastfeeding";
  allergies?: string[];
  egfr?: number;
  medications?: string[];
}

export interface JsonSchemaProperty {
  type?: string;
  title?: string;
  description?: string;
  enum?: string[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  anyOf?: Array<{ type?: string; minimum?: number; maximum?: number }>;
}

export interface CalculatorInfo {
  calculator_id: string;
  name: string;
  category: string;
  description: string;
  required_fields: string[];
  input_schema: {
    properties?: Record<string, JsonSchemaProperty>;
    required?: string[];
  };
  published_reference: string;
  clinical_signoff_status: "pending_clinician_signoff";
}

export interface CalculatorOutput {
  calculator_id: string;
  result_value: number;
  unit: string;
  interpretation: string;
  formula_working: string;
  published_reference: string;
  clinical_signoff_status: "pending_clinician_signoff";
  disclaimer: string;
}

export interface ReviewerDoctorProfile {
  sub: string;
  email: string;
  full_name: string;
  nmc_registration_no?: string | null;
  state_medical_council?: string | null;
  specialty?: string | null;
  verification_status: "UNVERIFIED" | "PENDING" | "VERIFIED" | "REJECTED";
  verified_at?: string | null;
  annual_reverify_due?: string | null;
  decision_reason?: string | null;
  reviewed_by?: string | null;
  updated_at?: string | null;
}
