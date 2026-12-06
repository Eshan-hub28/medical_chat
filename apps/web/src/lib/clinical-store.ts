import { create } from "zustand";

import type {
  ChatMessage,
  CitationMetadata,
  ClinicalModule,
  ClinicalSpecialty,
  Conversation,
  MessageFeedback,
  PatientContext,
} from "@/lib/clinical-types";

export const DEFAULT_PATIENT_CONTEXT: PatientContext = {
  age: "",
  sex: "",
  weight_kg: "",
  pregnancy: false,
  allergies: "",
  egfr: "",
  current_meds: "",
};

function storageKeyForDoctor(sub: string): string {
  return `docpedia_chats_v1_${sub}`;
}

function makeConversation(specialty: ClinicalSpecialty = "General / Internal Medicine"): Conversation {
  return {
    id: `conv_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    title: "New clinical consultation",
    specialty,
    updatedAt: new Date().toISOString(),
    messages: [],
  };
}

function persistConversations(sub: string | null, conversations: Conversation[]): void {
  if (!sub || typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(storageKeyForDoctor(sub), JSON.stringify(conversations));
  } catch {
    // Ignore storage quota errors cleanly
  }
}

function loadPersistedConversations(sub: string): Conversation[] {
  if (typeof window === "undefined") {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(storageKeyForDoctor(sub));
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as Conversation[]) : [];
  } catch {
    return [];
  }
}

interface ClinicalWorkspaceState {
  doctorSub: string | null;
  activeModule: ClinicalModule;
  specialty: ClinicalSpecialty;
  patientContext: PatientContext;
  conversations: Conversation[];
  activeConversationId: string | null;
  selectedCitationId: string | null;
  activeCitations: CitationMetadata[];

  initForDoctor: (sub: string) => void;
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
  selectedCitationId: null,
  activeCitations: [],

  initForDoctor: (sub: string) => {
    if (get().doctorSub === sub && get().conversations.length > 0) {
      return;
    }
    const loaded = loadPersistedConversations(sub);
    const conversations = loaded.length > 0 ? loaded : [makeConversation(get().specialty)];
    const first = conversations[0];
    const lastAssistantWithCitations = [...first.messages]
      .reverse()
      .find((m) => m.role === "assistant" && (m.citations?.length ?? 0) > 0);
    set({
      doctorSub: sub,
      conversations,
      activeConversationId: first.id,
      specialty: first.specialty,
      activeCitations: lastAssistantWithCitations?.citations ?? [],
      selectedCitationId: null,
    });
  },

  setActiveModule: (activeModule) => set({ activeModule }),

  setSpecialty: (specialty) =>
    set((state) => {
      const conversations = state.conversations.map((c) =>
        c.id === state.activeConversationId ? { ...c, specialty } : c
      );
      persistConversations(state.doctorSub, conversations);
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
    set((state) => {
      const conversations = [conv, ...state.conversations];
      persistConversations(state.doctorSub, conversations);
      return {
        conversations,
        activeConversationId: conv.id,
        activeModule: "chat",
        activeCitations: [],
        selectedCitationId: null,
      };
    });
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
            ? msg.content.trim().slice(0, 48)
            : c.title;
        return {
          ...c,
          title: nextTitle,
          updatedAt: msg.createdAt,
          messages: nextMessages,
        };
      });
      persistConversations(state.doctorSub, conversations);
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
      persistConversations(state.doctorSub, conversations);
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
      persistConversations(state.doctorSub, conversations);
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
      persistConversations(state.doctorSub, conversations);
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
      selectedCitationId: null,
      activeCitations: [],
    }),
}));
