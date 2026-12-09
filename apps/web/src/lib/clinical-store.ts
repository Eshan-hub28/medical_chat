import { create } from "zustand";

import type {
  ChatMessage,
  CitationMetadata,
  ClinicalModule,
  ClinicalSpecialty,
  Conversation,
  HistoryConversationDetailResponse,
  HistoryConversationHeader,
  HonestyFlag,
  HonestyFlagType,
  MessageFeedback,
  PatientContext,
} from "@/lib/clinical-types";
import { CLINICAL_SPECIALTIES } from "@/lib/clinical-types";

export const DEFAULT_PATIENT_CONTEXT: PatientContext = {
  age: "",
  sex: "",
  weight_kg: "",
  pregnancy: false,
  allergies: "",
  egfr: "",
  current_meds: "",
};

const LEGACY_CHAT_STORAGE_PREFIX = "docpedia_chats_v1_";

export function purgeLegacyChatLocalStorage(): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    const keysToRemove: string[] = [];
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const key = window.localStorage.key(i);
      if (key && key.startsWith(LEGACY_CHAT_STORAGE_PREFIX)) {
        keysToRemove.push(key);
      }
    }
    for (const key of keysToRemove) {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Ignore storage access errors cleanly
  }
}

export function generateConversationUuid(): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID().toLowerCase();
  }
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto?.getRandomValues === "function") {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function normalizeSpecialty(raw: string): ClinicalSpecialty {
  const matched = CLINICAL_SPECIALTIES.find((s) => s === raw);
  return matched ?? "General / Internal Medicine";
}

function makeConversation(
  specialty: ClinicalSpecialty = "General / Internal Medicine"
): Conversation {
  return {
    id: generateConversationUuid(),
    title: "New clinical consultation",
    specialty,
    updatedAt: new Date().toISOString(),
    messages: [],
    messagesLoaded: true,
    turnCount: 0,
  };
}

function toHistoryCitationMetadata(
  raw: HistoryConversationDetailResponse["turns"][number]["citations"][number]
): CitationMetadata {
  return {
    chunk_id: raw.chunk_id,
    title: raw.title,
    source_org: raw.source_org,
    year: raw.year,
    parent_section: raw.section,
    source_url: raw.source_url,
    evidence_tier: raw.evidence_tier,
    license: raw.license,
    needs_freshness_review: raw.needs_freshness_review,
    text: "passage text not stored",
  };
}

function toHistoryFlags(codes: string[]): HonestyFlag[] {
  const valid: Set<HonestyFlagType> = new Set([
    "unsupported_claim",
    "evidence_conflict",
    "guideline_origin_mismatch",
    "uncited_dose_removed",
  ]);
  return codes
    .filter((code): code is HonestyFlagType => valid.has(code as HonestyFlagType))
    .map((flagType) => ({
      flag_type: flagType,
      sentence_index: null,
      sentence: "",
      reason: `Recorded guardrail code: ${flagType}`,
      cited_chunk_ids: [],
      conflicting_regions: [],
      conflicting_sources: [],
    }));
}

interface ClinicalWorkspaceState {
  doctorSub: string | null;
  activeModule: ClinicalModule;
  specialty: ClinicalSpecialty;
  patientContext: PatientContext;
  conversations: Conversation[];
  activeConversationId: string | null;
  historyNextToken: string | null;
  selectedCitationId: string | null;
  activeCitations: CitationMetadata[];

  initForDoctor: (sub: string) => void;
  setConversationsFromHistory: (
    headers: HistoryConversationHeader[],
    nextToken?: string | null,
    options?: { append?: boolean }
  ) => void;
  setConversationDetail: (detail: HistoryConversationDetailResponse) => void;
  removeConversation: (id: string) => void;
  clearAllConversations: () => void;

  setActiveModule: (module: ClinicalModule) => void;
  setSpecialty: (specialty: ClinicalSpecialty) => void;
  updatePatientContext: (patch: Partial<PatientContext>) => void;
  resetPatientContext: () => void;

  createConversation: () => string;
  selectConversation: (id: string) => void;
  appendMessage: (conversationId: string, msg: ChatMessage) => void;
  updateMessage: (
    conversationId: string,
    messageId: string,
    updater: (prev: ChatMessage) => ChatMessage
  ) => void;
  truncateAfterMessage: (conversationId: string, messageId: string) => void;
  setMessageFeedback: (
    conversationId: string,
    messageId: string,
    feedback: MessageFeedback
  ) => void;

  selectCitation: (chunkId: string | null, citations?: CitationMetadata[]) => void;
  resetWorkspace: () => void;
}

export const useClinicalStore = create<ClinicalWorkspaceState>((set, get) => ({
  doctorSub: null,
  activeModule: "chat",
  specialty: "General / Internal Medicine",
  patientContext: { ...DEFAULT_PATIENT_CONTEXT },
  conversations: [],
  activeConversationId: null,
  historyNextToken: null,
  selectedCitationId: null,
  activeCitations: [],

  initForDoctor: (sub: string) => {
    purgeLegacyChatLocalStorage();
    if (get().doctorSub === sub && get().conversations.length > 0) {
      return;
    }
    const fresh = makeConversation(get().specialty);
    set({
      doctorSub: sub,
      conversations: [fresh],
      activeConversationId: fresh.id,
      historyNextToken: null,
      activeCitations: [],
      selectedCitationId: null,
    });
  },

  setConversationsFromHistory: (
    headers: HistoryConversationHeader[],
    nextToken: string | null = null,
    options?: { append?: boolean }
  ) =>
    set((state) => {
      const existingById = new Map(state.conversations.map((c) => [c.id, c]));
      const activeLocal = state.conversations.find((c) => c.id === state.activeConversationId);
      const serverConversations: Conversation[] = headers.map((hdr) => {
        const existing = existingById.get(hdr.conv_id);
        return {
          id: hdr.conv_id,
          title: hdr.title,
          specialty: normalizeSpecialty(hdr.specialty),
          updatedAt: hdr.updated_at,
          messages: existing?.messages ?? [],
          messagesLoaded: existing?.messagesLoaded ?? false,
          loadedFromHistory: existing?.loadedFromHistory ?? true,
          turnCount: hdr.turn_count,
        };
      });

      let finalList: Conversation[];
      if (options?.append) {
        const merged = [...state.conversations];
        for (const item of serverConversations) {
          if (!existingById.has(item.id)) {
            merged.push(item);
          }
        }
        finalList = merged;
      } else {
        const keepDraft =
          activeLocal &&
          activeLocal.messages.length === 0 &&
          !headers.some((h) => h.conv_id === activeLocal.id)
            ? [activeLocal]
            : [];
        const merged = [...keepDraft, ...serverConversations];
        finalList = merged.length > 0 ? merged : [makeConversation(state.specialty)];
      }
      const nextActive =
        finalList.find((c) => c.id === state.activeConversationId)?.id ?? finalList[0].id;
      return {
        conversations: finalList,
        activeConversationId: nextActive,
        historyNextToken: nextToken ?? null,
      };
    }),

  setConversationDetail: (detail: HistoryConversationDetailResponse) =>
    set((state) => {
      const messages: ChatMessage[] = [];
      for (const turn of detail.turns) {
        messages.push({
          id: `${turn.turn_id}-u`,
          role: "user",
          content: turn.question_text,
          createdAt: turn.created_at,
        });
        messages.push({
          id: `${turn.turn_id}-a`,
          role: "assistant",
          content: turn.answer_text,
          createdAt: turn.created_at,
          citations: turn.citations.map(toHistoryCitationMetadata),
          honestyFlags: toHistoryFlags(turn.honesty_flag_codes),
          redFlag: turn.red_flag_category
            ? {
                detected: true,
                category: turn.red_flag_category,
                banner: `Urgent clinical red-flag recorded (${turn.red_flag_category}).`,
                matched_terms: [],
              }
            : null,
          indexVersion: turn.index_version,
          fallbackUsed: turn.fallback_used,
          truncated: turn.truncated,
          isStreaming: false,
        });
      }

      const convObj: Conversation = {
        id: detail.conversation.conv_id,
        title: detail.conversation.title,
        specialty: normalizeSpecialty(detail.conversation.specialty),
        updatedAt: detail.conversation.updated_at,
        messages,
        messagesLoaded: true,
        loadedFromHistory: true,
        turnCount: detail.conversation.turn_count,
      };
      const found = state.conversations.some((c) => c.id === convObj.id);
      const conversations = found
        ? state.conversations.map((c) => (c.id === convObj.id ? convObj : c))
        : [convObj, ...state.conversations];
      const lastAssistantWithCitations = [...messages]
        .reverse()
        .find((m) => m.role === "assistant" && (m.citations?.length ?? 0) > 0);
      return {
        conversations,
        activeConversationId: convObj.id,
        specialty: convObj.specialty,
        activeCitations: lastAssistantWithCitations?.citations ?? [],
        selectedCitationId: null,
      };
    }),

  removeConversation: (id: string) =>
    set((state) => {
      const remaining = state.conversations.filter((c) => c.id !== id);
      const nextList = remaining.length > 0 ? remaining : [makeConversation(state.specialty)];
      const nextActive =
        state.activeConversationId === id ? nextList[0].id : state.activeConversationId;
      const activeConv = nextList.find((c) => c.id === nextActive);
      const lastAssistantWithCitations = activeConv
        ? [...activeConv.messages]
            .reverse()
            .find((m) => m.role === "assistant" && (m.citations?.length ?? 0) > 0)
        : undefined;
      return {
        conversations: nextList,
        activeConversationId: nextActive,
        activeCitations: lastAssistantWithCitations?.citations ?? [],
        selectedCitationId: null,
      };
    }),

  clearAllConversations: () =>
    set((state) => {
      const fresh = makeConversation(state.specialty);
      return {
        conversations: [fresh],
        activeConversationId: fresh.id,
        historyNextToken: null,
        activeCitations: [],
        selectedCitationId: null,
      };
    }),

  setActiveModule: (activeModule) => set({ activeModule }),

  setSpecialty: (specialty) =>
    set((state) => {
      const conversations = state.conversations.map((c) =>
        c.id === state.activeConversationId ? { ...c, specialty } : c
      );
      return { specialty, conversations };
    }),

  updatePatientContext: (patch) =>
    set((state) => ({
      patientContext: { ...state.patientContext, ...patch },
    })),

  resetPatientContext: () =>
    set({
      patientContext: { ...DEFAULT_PATIENT_CONTEXT },
    }),

  createConversation: () => {
    const conv = makeConversation(get().specialty);
    set((state) => ({
      conversations: [conv, ...state.conversations],
      activeConversationId: conv.id,
      activeModule: "chat",
      activeCitations: [],
      selectedCitationId: null,
    }));
    return conv.id;
  },

  selectConversation: (id) =>
    set((state) => {
      const conv = state.conversations.find((c) => c.id === id);
      if (!conv) {
        return state;
      }
      const lastAssistantWithCitations = [...conv.messages]
        .reverse()
        .find((m) => m.role === "assistant" && (m.citations?.length ?? 0) > 0);
      return {
        activeConversationId: conv.id,
        specialty: conv.specialty,
        activeModule: "chat",
        activeCitations: lastAssistantWithCitations?.citations ?? [],
        selectedCitationId: null,
      };
    }),

  appendMessage: (conversationId, msg) =>
    set((state) => {
      const conversations = state.conversations.map((c) => {
        if (c.id !== conversationId) return c;
        const nextMessages = [...c.messages, msg];
        const nextTitle =
          c.messages.length === 0 && msg.role === "user"
            ? msg.content.trim().slice(0, 80)
            : c.title;
        return {
          ...c,
          title: nextTitle,
          updatedAt: msg.createdAt,
          messages: nextMessages,
          messagesLoaded: true,
        };
      });
      return {
        conversations,
        activeCitations:
          msg.citations && msg.citations.length > 0 ? msg.citations : state.activeCitations,
      };
    }),

  updateMessage: (conversationId, messageId, updater) =>
    set((state) => {
      let nextCitations = state.activeCitations;
      const conversations = state.conversations.map((c) => {
        if (c.id !== conversationId) return c;
        return {
          ...c,
          updatedAt: new Date().toISOString(),
          messages: c.messages.map((m) => {
            if (m.id !== messageId) return m;
            const updated = updater(m);
            if (updated.citations && updated.citations.length > 0) {
              nextCitations = updated.citations;
            }
            return updated;
          }),
        };
      });
      return { conversations, activeCitations: nextCitations };
    }),

  truncateAfterMessage: (conversationId, messageId) =>
    set((state) => {
      const conversations = state.conversations.map((c) => {
        if (c.id !== conversationId) return c;
        const idx = c.messages.findIndex((m) => m.id === messageId);
        if (idx < 0) return c;
        return { ...c, messages: c.messages.slice(0, idx) };
      });
      return { conversations };
    }),

  setMessageFeedback: (conversationId, messageId, feedback) =>
    set((state) => {
      const conversations = state.conversations.map((c) => {
        if (c.id !== conversationId) return c;
        return {
          ...c,
          messages: c.messages.map((m) => (m.id === messageId ? { ...m, feedback } : m)),
        };
      });
      return { conversations };
    }),

  selectCitation: (chunkId, citations) =>
    set((state) => ({
      selectedCitationId: chunkId,
      activeCitations: citations ?? state.activeCitations,
    })),

  resetWorkspace: () =>
    set({
      doctorSub: null,
      activeModule: "chat",
      specialty: "General / Internal Medicine",
      patientContext: { ...DEFAULT_PATIENT_CONTEXT },
      conversations: [],
      activeConversationId: null,
      historyNextToken: null,
      selectedCitationId: null,
      activeCitations: [],
    }),
}));
