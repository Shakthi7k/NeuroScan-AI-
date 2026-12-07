/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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

  // Tokens are stored strictly in React memory (never localStorage or sessionStorage).
  const [user, setUser] = useState<AuthUser | null>(null);
  const accessTokenRef = useRef<string | null>(null);
  const refreshTokenRef = useRef<string | null>(null);

  const [activeScan, setActiveScan] = useState<ScanAnalysis | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [darkMode]);

  const api = useMemo(
    () =>
      createApiClient({
        getAccessToken: () => accessTokenRef.current,
        getRefreshToken: () => refreshTokenRef.current,
        onTokensRefreshed: (tokens) => {
          accessTokenRef.current = tokens.accessToken;
          refreshTokenRef.current = tokens.refreshToken;
        },
        onSessionExpired: () => {
          accessTokenRef.current = null;
          refreshTokenRef.current = null;
          setUser(null);
        },
      }),
    []
  );

  const handleLogin = useCallback(
    async (email: string, password: string) => {
      const session = await api.login({ email, password });
      accessTokenRef.current = session.accessToken;
      refreshTokenRef.current = session.refreshToken;
      setUser(session.user);
    },
    [api]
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
      const session = await api.register(payload);
      accessTokenRef.current = session.accessToken;
      refreshTokenRef.current = session.refreshToken;
      setUser(session.user);
    },
    [api]
  );

  const handleDemoSession = useCallback(
    async (role: "doctor" | "standard") => {
      const session = await api.demoSession(role);
      accessTokenRef.current = session.accessToken;
      refreshTokenRef.current = session.refreshToken;
      setUser(session.user);
    },
    [api]
  );

  const handleLogout = useCallback(async () => {
    const rt = refreshTokenRef.current;
    accessTokenRef.current = null;
    refreshTokenRef.current = null;
    setUser(null);
    if (rt) {
      await api.logout(rt).catch(() => undefined);
    }
  }, [api]);

  const handleAnalyzeFile = useCallback(
    async (file: File, modality: ScanModality, notes: string, sequenceHint: ScanSequenceHint) => {
      const result = await api.analyzeScan(file, modality, notes, sequenceHint);
      if (!result || !result.probabilities || !result.gradcamSummary) {
        throw new Error("Received incomplete scan analysis payload from server.");
      }
      setActiveScan(result);
      setChatMessages([]);
    },
    [api]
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
        const res = await api.diagnoseChat({ scanId, message, clinicalNotes: notes });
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
    [api]
  );

  const handleTestRbacProbe = useCallback(
    async (scanId: string): Promise<string> => {
      try {
        await api.diagnoseChat({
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
    [api]
  );

  const handleLoadScan = useCallback(
    async (scanId: string) => {
      const detail = await api.getScanDetail(scanId);
      setActiveScan(detail.scan);
      setChatMessages(detail.messages);
      setActiveSection("workbench");
    },
    [api]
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
            fetchScans={async () => (await api.listScans()).scans}
            fetchAuditLogs={async () => (await api.listAuditLogs()).logs}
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
              className="hover:text-[#0B1526] dark:hover:text-white transition-colors underline-offset-4 hover:underline"
            >
              {darkMode ? "Switch to Light Clinical Mode" : "Switch to Dark Reading Room"}
            </button>
            <span aria-hidden="true">·</span>
            <button
              type="button"
              onClick={() => setActiveSection("architecture")}
              className="hover:text-[#0B1526] dark:hover:text-white transition-colors underline-offset-4 hover:underline"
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
