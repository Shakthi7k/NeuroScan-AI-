/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useState } from "react";
import { ApiError, createApiClient } from "./api/client";
import { TopBar } from "./components/TopBar";
import { LandingSection } from "./components/LandingSection";
import { ScanWorkbench } from "./components/ScanWorkbench";
import { CaseHistoryView } from "./components/CaseHistoryView";
import { ArchitectureView } from "./components/ArchitectureView";
import { AuthModal } from "./components/AuthModal";
import type {
  AppSection,
  AuthUser,
  ChatMessage,
  ScanAnalysis,
  ScanModality,
  ScanSequenceHint,
  UserRole,
} from "./types";

export default function App() {
  const [activeSection, setActiveSection] = useState<AppSection>("overview");
  const [darkMode, setDarkMode] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);

  // Tokens are stored strictly in React component memory (never localStorage or sessionStorage).
  const [user, setUser] = useState<AuthUser | null>(null);
  const [sessionApi] = useState(() => {
    let accessToken: string | null = null;
    let refreshToken: string | null = null;
    const client = createApiClient({
      getAccessToken: () => accessToken,
      getRefreshToken: () => refreshToken,
      onTokensRefreshed: (tokens) => {
        accessToken = tokens.accessToken;
        refreshToken = tokens.refreshToken;
      },
      onSessionExpired: () => {
        accessToken = null;
        refreshToken = null;
        setUser(null);
      },
    });
    return {
      client,
      setTokens: (nextAccess: string | null, nextRefresh: string | null) => {
        accessToken = nextAccess;
        refreshToken = nextRefresh;
      },
      getRefreshToken: () => refreshToken,
    };
  });

  const [activeScan, setActiveScan] = useState<ScanAnalysis | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [darkMode]);

  const handleLogin = useCallback(
    async (email: string, password: string) => {
      const session = await sessionApi.client.login({ email, password });
      sessionApi.setTokens(session.accessToken, session.refreshToken);
      setUser(session.user);
    },
    [sessionApi]
  );

  const handleRegister = useCallback(
    async (payload: {
      email: string;
      password: string;
      fullName: string;
      requestedRole: UserRole;
      medicalLicense?: string;
      specialty?: string;
    }) => {
      const session = await sessionApi.client.register(payload);
      sessionApi.setTokens(session.accessToken, session.refreshToken);
      setUser(session.user);
    },
    [sessionApi]
  );

  const handleDemoSession = useCallback(
    async (role: "doctor" | "standard") => {
      const session = await sessionApi.client.demoSession(role);
      sessionApi.setTokens(session.accessToken, session.refreshToken);
      setUser(session.user);
    },
    [sessionApi]
  );

  const handleLogout = useCallback(async () => {
    const rt = sessionApi.getRefreshToken();
    sessionApi.setTokens(null, null);
    setUser(null);
    if (rt) {
      await sessionApi.client.logout(rt).catch(() => undefined);
    }
  }, [sessionApi]);

  const handleAnalyzeFile = useCallback(
    async (file: File, modality: ScanModality, notes: string, sequenceHint: ScanSequenceHint) => {
      const result = await sessionApi.client.analyzeScan(file, modality, notes, sequenceHint);
      if (!result || !result.probabilities || !result.gradcamSummary) {
        throw new Error("Received incomplete scan analysis payload from server.");
      }
      setActiveScan(result);
      setChatMessages([]);
    },
    [sessionApi]
  );

  const handleSendChat = useCallback(
    async (scanId: string, message: string, notes: string) => {
      const userMsg: ChatMessage = {
        id: `local-${Date.now()}`,
        role: "user",
        content: message,
        createdAt: new Date().toISOString(),
      };
      setChatMessages((prev) => [...prev, userMsg]);

      try {
        const res = await sessionApi.client.diagnoseChat({
          scanId,
          message,
          clinicalNotes: notes,
        });
        const assistantMsg: ChatMessage = {
          id: res.messageId,
          role: "assistant",
          content: res.reply,
          citations: res.citations,
          createdAt: new Date().toISOString(),
        };
        setChatMessages((prev) => [...prev, assistantMsg]);
      } catch (err) {
        setChatMessages((prev) => prev.filter((m) => m.id !== userMsg.id));
        throw err;
      }
    },
    [sessionApi]
  );

  const handleTestRbacProbe = useCallback(
    async (scanId: string): Promise<string> => {
      try {
        await sessionApi.client.diagnoseChat({
          scanId,
          message: "Unauthorized RBAC verification probe",
        });
        return "Unexpected 200 OK";
      } catch (err) {
        if (err instanceof ApiError) {
          return `HTTP ${err.status}: ${err.message}`;
        }
        return "Request blocked.";
      }
    },
    [sessionApi]
  );

  const handleLoadScan = useCallback(
    async (scanId: string) => {
      const detail = await sessionApi.client.getScanDetail(scanId);
      setActiveScan(detail.scan);
      setChatMessages(detail.messages);
      setActiveSection("workbench");
    },
    [sessionApi]
  );

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F8FB] dark:bg-[#070B12] text-[#0B1526] dark:text-[#F1F5FA] transition-colors">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-4 focus:py-2 focus:bg-[#0284C7] focus:text-white focus:rounded-lg text-sm font-medium"
      >
        Skip to main workspace
      </a>

      <TopBar
        activeSection={activeSection}
        onNavigate={setActiveSection}
        user={user}
        onOpenAuth={() => setAuthModalOpen(true)}
        onLogout={() => void handleLogout()}
      />

      <main id="main-content" className="flex-1">
        {activeSection === "overview" && (
          <LandingSection
            onNavigate={setActiveSection}
            onOpenAuth={() => setAuthModalOpen(true)}
            user={user}
          />
        )}

        {activeSection === "workbench" && (
          <ScanWorkbench
            user={user}
            activeScan={activeScan}
            chatMessages={chatMessages}
            darkMode={darkMode}
            onToggleDarkMode={() => setDarkMode((d) => !d)}
            onOpenAuth={() => setAuthModalOpen(true)}
            onAnalyzeFile={handleAnalyzeFile}
            onSendChat={handleSendChat}
            onTestRbacProbe={handleTestRbacProbe}
          />
        )}

        {activeSection === "history" && (
          <CaseHistoryView
            user={user}
            onOpenAuth={() => setAuthModalOpen(true)}
            onLoadScan={handleLoadScan}
            fetchScans={async () => (await sessionApi.client.listScans()).scans}
            fetchAuditLogs={async () => (await sessionApi.client.listAuditLogs()).logs}
          />
        )}

        {activeSection === "architecture" && <ArchitectureView />}
      </main>

      <footer className="border-t border-[#DCE4EE] dark:border-[#1C2738] bg-white dark:bg-[#0A1019] px-6 py-5">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-[#52647A] dark:text-[#899CB5]">
          <span>NeuroScan AI · Brain MRI Classification &amp; Grad-CAM Decision Support Prototype</span>
          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              className="hover:text-[#0B1526] dark:hover:text-white transition-colors underline-offset-4 hover:underline rounded-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              {darkMode ? "Switch to Light Clinical Mode" : "Switch to Dark Reading Room"}
            </button>
            <span aria-hidden="true">·</span>
            <button
              type="button"
              onClick={() => setActiveSection("architecture")}
              className="hover:text-[#0B1526] dark:hover:text-white transition-colors underline-offset-4 hover:underline rounded-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              Pipeline Architecture
            </button>
            <span aria-hidden="true">·</span>
            <span>Not for standalone primary diagnosis</span>
          </div>
        </div>
      </footer>

      <AuthModal
        isOpen={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onLogin={handleLogin}
        onRegister={handleRegister}
        onDemoSession={handleDemoSession}
      />
    </div>
  );
}
