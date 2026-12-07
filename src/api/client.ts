import type {
  AuditLogEntry,
  AuthUser,
  ChatMessage,
  ClinicalCitation,
  ScanAnalysis,
  ScanModality,
  ScanSummaryItem,
  UserRole,
} from "../types";

export class ApiError extends Error {
  public readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export interface AuthSessionTokens {
  accessToken: string;
  refreshToken: string;
  user: AuthUser;
}

export interface ApiClientConfig {
  getAccessToken: () => string | null;
  getRefreshToken: () => string | null;
  onTokensRefreshed: (tokens: { accessToken: string; refreshToken: string }) => void;
  onSessionExpired: () => void;
}

export function createApiClient(config: ApiClientConfig) {
  async function request<T>(
    path: string,
    init: RequestInit = {},
    retryOn401 = true,
    retryOnNonJson = true
  ): Promise<T> {
    const headers = new Headers(init.headers);
    const token = config.getAccessToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(path, { ...init, headers });

    if (res.status === 401 && retryOn401 && config.getRefreshToken()) {
      const refreshRes = await fetch("/api/auth/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refreshToken: config.getRefreshToken() }),
      });

      let refreshed: { accessToken?: string; refreshToken?: string } | null = null;
      if (refreshRes.ok) {
        const refreshText = await refreshRes.text();
        try {
          refreshed = JSON.parse(refreshText) as { accessToken?: string; refreshToken?: string };
        } catch {
          refreshed = null;
        }
      }

      if (refreshed?.accessToken && refreshed?.refreshToken) {
        config.onTokensRefreshed({
          accessToken: refreshed.accessToken,
          refreshToken: refreshed.refreshToken,
        });
        return request<T>(path, init, false, retryOnNonJson);
      } else {
        config.onSessionExpired();
      }
    }

    const text = await res.text();
    let payload: Record<string, unknown> | null = null;
    if (text) {
      try {
        payload = JSON.parse(text) as Record<string, unknown>;
      } catch {
        payload = null;
      }
    }

    if (!res.ok) {
      if (!payload && retryOnNonJson && (res.status === 502 || res.status === 503 || res.status === 504)) {
        await new Promise((r) => setTimeout(r, 400));
        return request<T>(path, init, retryOn401, false);
      }
      const errMsg =
        typeof payload?.error === "string" ? payload.error : `Request failed (${res.status})`;
      throw new ApiError(errMsg, res.status);
    }

    if (!payload) {
      if (retryOnNonJson) {
        await new Promise((r) => setTimeout(r, 400));
        return request<T>(path, init, retryOn401, false);
      }
      const looksHtml = text.trimStart().startsWith("<");
      throw new ApiError(
        looksHtml
          ? `API route ${path} returned an HTML page instead of JSON (server may be restarting or unavailable).`
          : `Server returned an unexpected empty or non-JSON response (${res.status}) for ${path}.`,
        502
      );
    }
    return payload as T;
  }

  return {
    register(data: {
      email: string;
      password: string;
      fullName: string;
      requestedRole: UserRole;
      medicalLicense?: string;
      specialty?: string;
    }) {
      return request<AuthSessionTokens>("/api/auth/register", {
        method: "POST",
        body: JSON.stringify(data),
      });
    },

    login(data: { email: string; password: string }) {
      return request<AuthSessionTokens>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify(data),
      });
    },

    demoSession(role: "doctor" | "standard") {
      return request<AuthSessionTokens>("/api/auth/demo-session", {
        method: "POST",
        body: JSON.stringify({ role }),
      });
    },

    logout(refreshToken: string | null) {
      return request<{ ok: boolean }>("/api/auth/logout", {
        method: "POST",
        body: JSON.stringify({ refreshToken }),
      });
    },

    analyzeScan(
      file: File,
      modality: ScanModality,
      clinicalNotes: string,
      sequenceHint = "auto_detect"
    ) {
      const formData = new FormData();
      formData.append("scan", file);
      formData.append("modality", modality);
      formData.append("sequenceHint", sequenceHint);
      formData.append("clinicalNotes", clinicalNotes);
      return request<ScanAnalysis>("/api/scans/analyze", {
        method: "POST",
        body: formData,
      });
    },

    diagnoseChat(params: { scanId: string; message: string; clinicalNotes?: string }) {
      return request<{
        scanId: string;
        messageId: string;
        reply: string;
        citations: ClinicalCitation[];
        model: string;
      }>("/api/chat/diagnose", {
        method: "POST",
        body: JSON.stringify(params),
      });
    },

    listScans() {
      return request<{ scans: ScanSummaryItem[] }>("/api/scans");
    },

    getScanDetail(scanId: string) {
      return request<{ scan: ScanAnalysis; messages: ChatMessage[] }>(`/api/scans/${scanId}`);
    },

    listAuditLogs() {
      return request<{ logs: AuditLogEntry[] }>("/api/audit/logs");
    },
  };
}
