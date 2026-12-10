import type {
  APIEnvelope,
  AuditLogListData,
  AuthenticationReportData,
  BehaviourEventPayload,
  DecisionData,
  DecisionHistoryData,
  HealthLiveness,
  HealthReadiness,
  LivenessChallengeData,
  MediaAssetItem,
  MediaCapabilities,
  SessionHistoryData,
  SessionListData,
  TokenResponse,
  UserProfile,
  VerificationSessionItem,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  code: string;
  retryAfterSeconds?: number;

  constructor(
    message: string,
    status: number,
    code = "API_ERROR",
    retryAfterSeconds?: number
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  return (configured && configured.trim() ? configured.trim() : DEFAULT_BASE_URL).replace(/\/+$/, "");
}

let tokenGetter: () => string | null = () => null;
let unauthorizedHandler: () => void = () => {};

export function configureApiAuth(
  getToken: () => string | null,
  onUnauthorized: () => void
): void {
  tokenGetter = getToken;
  unauthorizedHandler = onUnauthorized;
}

function parseRetryAfter(headerValue: string | null): number | undefined {
  if (!headerValue) return undefined;
  const parsed = Number.parseInt(headerValue, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  requiresAuth = true,
  timeoutMs = 30000
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  if (requiresAuth) {
    const token = tokenGetter();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }

  const controller = new AbortController();
  const externalSignal = options.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...options,
      headers,
      signal: controller.signal,
    });
  } finally {
    window.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }

  if (response.status === 401) {
    if (requiresAuth) {
      unauthorizedHandler();
    }
  }

  if (!response.ok) {
    const retryAfter = parseRetryAfter(response.headers.get("Retry-After"));
    let safeMessage = `Request failed (${response.status}).`;
    let code = `HTTP_${response.status}`;

    try {
      const payload = (await response.json()) as {
        detail?: unknown;
        error?: { message?: string; code?: string };
      };
      if (payload?.error?.message) {
        safeMessage = payload.error.message;
        code = payload.error.code || code;
      } else if (typeof payload?.detail === "string") {
        safeMessage = payload.detail;
      }
    } catch {
      // Keep generic safe message if response body is not JSON
    }

    if (response.status === 500 || response.status >= 504) {
      safeMessage = "The server encountered an internal error. Please try again later.";
    } else if (response.status === 429 && retryAfter) {
      safeMessage = `${safeMessage} Retry after ${retryAfter} seconds.`;
    }

    throw new ApiError(safeMessage, response.status, code, retryAfter);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("Received an invalid or empty response from the server.", 502);
  }
}

export const apiClient = {
  // Health & Capabilities
  getLiveness: (signal?: AbortSignal) => requestJson<HealthLiveness>("/health", { signal }, false),
  getReadiness: (signal?: AbortSignal) => requestJson<HealthReadiness>("/health/ready", { signal }, false),
  getMediaCapabilities: async (signal?: AbortSignal): Promise<MediaCapabilities> => {
    const env = await requestJson<APIEnvelope<MediaCapabilities>>(
      "/api/v1/media/capabilities",
      { signal },
      false
    );
    if (!env.data) throw new ApiError("Media capabilities unavailable.", 502);
    return env.data;
  },

  // Auth
  login: (email: string, password: string) =>
    requestJson<TokenResponse>(
      "/api/v1/auth/login",
      {
        method: "POST",
        body: JSON.stringify({ email, password }),
      },
      false
    ),
  register: (email: string, password: string) =>
    requestJson<UserProfile>(
      "/api/v1/auth/register",
      {
        method: "POST",
        body: JSON.stringify({ email, password }),
      },
      false
    ),
  logout: () =>
    requestJson<{ message: string; revoked_at: string }>("/api/v1/auth/logout", {
      method: "POST",
    }),
  getMe: () => requestJson<UserProfile>("/api/v1/auth/me"),

  // Sessions
  createSession: async (
    verificationType: "multimodal_auth" | "video_kyc",
    sessionReference?: string
  ): Promise<VerificationSessionItem> => {
    const env = await requestJson<APIEnvelope<VerificationSessionItem>>(
      "/api/v1/sessions",
      {
        method: "POST",
        body: JSON.stringify({
          verification_type: verificationType,
          session_reference: sessionReference || undefined,
        }),
      }
    );
    if (!env.data) throw new ApiError("Failed to create verification session.", 502);
    return env.data;
  },
  listSessions: async (skip = 0, limit = 20, signal?: AbortSignal): Promise<SessionListData> => {
    const env = await requestJson<APIEnvelope<SessionListData>>(
      `/api/v1/sessions?skip=${skip}&limit=${limit}`,
      { signal }
    );
    return env.data || { items: [], total: 0, skip, limit };
  },
  getSessionMedia: async (sessionId: string, signal?: AbortSignal): Promise<MediaAssetItem[]> => {
    const env = await requestJson<APIEnvelope<MediaAssetItem[]>>(
      `/api/v1/media/session/${encodeURIComponent(sessionId)}`,
      { signal }
    );
    return env.data || [];
  },

  // Media Upload
  uploadMedia: async (
    mediaType: "video" | "audio",
    sessionId: string,
    file: File
  ): Promise<MediaAssetItem> => {
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("file", file);
    const env = await requestJson<APIEnvelope<MediaAssetItem>>(
      `/api/v1/media/upload/${mediaType}`,
      {
        method: "POST",
        body: form,
      },
      true,
      120000
    );
    if (!env.data) throw new ApiError("Upload did not return an asset record.", 502);
    return env.data;
  },

  // Modalities & Decision
  runVideoAnalysis: (assetId: string) =>
    requestJson<APIEnvelope<Record<string, unknown>>>(
      `/api/v1/media/${encodeURIComponent(assetId)}/analyze/video`,
      { method: "POST", body: JSON.stringify({ allow_experimental: true }) }
    ),
  runAudioAnalysis: (assetId: string) =>
    requestJson<APIEnvelope<Record<string, unknown>>>(
      `/api/v1/media/${encodeURIComponent(assetId)}/analyze/audio`,
      { method: "POST", body: JSON.stringify({ allow_experimental: true }) }
    ),
  createLivenessChallenge: async (sessionId: string): Promise<LivenessChallengeData> => {
    const res = await requestJson<APIEnvelope<LivenessChallengeData>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/liveness-challenge`,
      { method: "POST", body: JSON.stringify({}) }
    );
    if (!res.data) {
      throw new ApiError("Liveness challenge response missing data.", 500, "EMPTY_RESPONSE");
    }
    return res.data;
  },
  runLivenessAnalysis: (assetId: string, challengeId?: string) =>
    requestJson<APIEnvelope<Record<string, unknown>>>(
      `/api/v1/media/${encodeURIComponent(assetId)}/analyze/liveness`,
      {
        method: "POST",
        body: JSON.stringify({
          allow_experimental: true,
          ...(challengeId ? { challenge_id: challengeId } : {}),
        }),
      }
    ),
  recordBehaviourEvents: (sessionId: string, events: BehaviourEventPayload[]) =>
    requestJson<APIEnvelope<{ session_id: string; accepted_count: number; ignored_count: number }>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/behaviour/events`,
      { method: "POST", body: JSON.stringify({ events }) }
    ),
  runBehaviourAnalysis: (sessionId: string) =>
    requestJson<APIEnvelope<Record<string, unknown>>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/analyze/behaviour`,
      { method: "POST", body: JSON.stringify({}) }
    ),
  runFusionAnalysis: (sessionId: string) =>
    requestJson<APIEnvelope<Record<string, unknown>>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/analyze/fusion`,
      { method: "POST", body: JSON.stringify({}) }
    ),
  evaluateDecision: async (
    sessionId: string,
    stepUpAvailable = false
  ): Promise<DecisionData> => {
    const env = await requestJson<APIEnvelope<DecisionData>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/decision`,
      {
        method: "POST",
        body: JSON.stringify({ step_up_available: stepUpAvailable }),
      }
    );
    if (!env.data) throw new ApiError("Decision evaluation returned no data.", 502);
    return env.data;
  },

  // Reports, History & Audit Logs
  listDecisions: async (
    params: {
      sessionId?: string;
      decisionStatus?: string;
      skip?: number;
      limit?: number;
    },
    signal?: AbortSignal
  ): Promise<DecisionHistoryData> => {
    const qs = new URLSearchParams();
    if (params.sessionId) qs.set("session_id", params.sessionId);
    if (params.decisionStatus) qs.set("decision_status", params.decisionStatus);
    qs.set("skip", String(params.skip ?? 0));
    qs.set("limit", String(params.limit ?? 20));
    const env = await requestJson<APIEnvelope<DecisionHistoryData>>(
      `/api/v1/decisions?${qs.toString()}`,
      { signal }
    );
    return env.data || { items: [], total: 0, skip: 0, limit: 20 };
  },
  getSessionHistory: async (sessionId: string, signal?: AbortSignal): Promise<SessionHistoryData> => {
    const env = await requestJson<APIEnvelope<SessionHistoryData>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/history`,
      { signal }
    );
    if (!env.data) throw new ApiError("Session history unavailable.", 404);
    return env.data;
  },
  getSessionReport: async (sessionId: string, signal?: AbortSignal): Promise<AuthenticationReportData> => {
    const env = await requestJson<APIEnvelope<AuthenticationReportData>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/report`,
      { signal }
    );
    if (!env.data) throw new ApiError("Session report unavailable.", 404);
    return env.data;
  },
  listAuditLogs: async (
    params: {
      resourceReference?: string;
      skip?: number;
      limit?: number;
    },
    signal?: AbortSignal
  ): Promise<AuditLogListData> => {
    const qs = new URLSearchParams();
    if (params.resourceReference) qs.set("resource_reference", params.resourceReference);
    qs.set("skip", String(params.skip ?? 0));
    qs.set("limit", String(params.limit ?? 20));
    const env = await requestJson<APIEnvelope<AuditLogListData>>(
      `/api/v1/audit-logs?${qs.toString()}`,
      { signal }
    );
    return env.data || { items: [], total: 0, skip: 0, limit: 20 };
  },
};
