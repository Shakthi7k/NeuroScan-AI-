import React, { useEffect, useRef, useState } from "react";
import { X, ShieldCheck, UserCheck } from "lucide-react";
import { NeuroScanLogo } from "./NeuroScanLogo";
import type { UserRole } from "../types";

interface AuthModalProps {
  isOpen: boolean;
  onClose: () => void;
  onLogin: (email: string, password: string) => Promise<void>;
  onRegister: (payload: {
    email: string;
    password: string;
    fullName: string;
    requestedRole: UserRole;
    medicalLicense?: string;
    specialty?: string;
  }) => Promise<void>;
  onDemoSession: (role: "doctor" | "standard") => Promise<void>;
}

export const AuthModal: React.FC<AuthModalProps> = ({
  isOpen,
  onClose,
  onLogin,
  onRegister,
  onDemoSession,
}) => {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [requestedRole, setRequestedRole] = useState<UserRole>("doctor");
  const [medicalLicense, setMedicalLicense] = useState("");
  const [specialty, setSpecialty] = useState("Neuroradiology");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const loginTabRef = useRef<HTMLButtonElement>(null);
  const registerTabRef = useRef<HTMLButtonElement>(null);

  const handleClose = () => {
    setError(null);
    onClose();
  };

  useEffect(() => {
    if (!isOpen) return;
    previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeBtnRef.current?.focus();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setError(null);
        onClose();
        return;
      }
      if (e.key === "Tab" && modalRef.current) {
        const focusable = Array.from(
          modalRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      if (previousFocusRef.current && document.contains(previousFocusRef.current)) {
        previousFocusRef.current.focus();
      }
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const nextMode =
        e.key === "Home"
          ? "login"
          : e.key === "End"
            ? "register"
            : mode === "login"
              ? "register"
              : "login";
      setMode(nextMode);
      setError(null);
      (nextMode === "login" ? loginTabRef.current : registerTabRef.current)?.focus();
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === "login") {
        await onLogin(email, password);
      } else {
        await onRegister({
          email,
          password,
          fullName,
          requestedRole,
          medicalLicense: requestedRole === "doctor" ? medicalLicense : undefined,
          specialty: requestedRole === "doctor" ? specialty : undefined,
        });
      }
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDemo = async (role: "doctor" | "standard") => {
    setError(null);
    setSubmitting(true);
    try {
      await onDemoSession(role);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to initialize demo session.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      open
      className="fixed inset-0 z-50 m-0 h-screen w-screen max-h-none max-w-none flex items-center justify-center bg-slate-950/60 backdrop-blur-xs p-4 border-0"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
    >
      <div
        ref={modalRef}
        className="w-full max-w-lg bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-6 space-y-5 shadow-xl max-h-[92vh] overflow-y-auto"
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <NeuroScanLogo className="w-8 h-8 shrink-0 mt-0.5" />
            <div>
              <h2 id="auth-modal-title" className="text-lg font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
                {mode === "login" ? "Clinician & Reviewer Sign In" : "Register Account & Verify Role"}
              </h2>
              <p className="text-xs text-[#42546B] dark:text-[#9EB0C7] mt-1">
                Doctor-only Clinical Decision Support requires a verified clinician role.
              </p>
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={handleClose}
            aria-label="Close sign in dialog"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] focus-visible:outline-2 focus-visible:outline-sky-600"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>

        {/* Mode Segmented Control */}
        <div
          className="grid grid-cols-2 gap-1 p-1 bg-[#EEF2F7] dark:bg-[#131D2D] rounded-lg"
          role="tablist"
          aria-label="Authentication mode"
        >
          <button
            ref={loginTabRef}
            type="button"
            role="tab"
            tabIndex={mode === "login" ? 0 : -1}
            aria-selected={mode === "login"}
            aria-controls="auth-form-panel"
            onKeyDown={handleTabKeyDown}
            onClick={() => {
              setMode("login");
              setError(null);
            }}
            className={`min-h-[40px] text-xs font-medium rounded-md transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
              mode === "login"
                ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                : "text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white"
            }`}
          >
            Sign In
          </button>
          <button
            ref={registerTabRef}
            type="button"
            role="tab"
            tabIndex={mode === "register" ? 0 : -1}
            aria-selected={mode === "register"}
            aria-controls="auth-form-panel"
            onKeyDown={handleTabKeyDown}
            onClick={() => {
              setMode("register");
              setError(null);
            }}
            className={`min-h-[40px] text-xs font-medium rounded-md transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
              mode === "register"
                ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                : "text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white"
            }`}
          >
            Create Account
          </button>
        </div>

        {/* Instant Evaluation Sandbox Sessions */}
        <div className="bg-[#F6F8FB] dark:bg-[#070B12] border border-[#DCE4EE] dark:border-[#1C2738] rounded-lg p-3.5 space-y-2.5">
          <p className="text-xs font-medium text-[#42546B] dark:text-[#9EB0C7]">
            Quick RBAC Evaluation Sessions
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleDemo("doctor")}
              className="min-h-[40px] px-3 py-2 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white text-xs font-medium inline-flex items-center justify-center gap-1.5 transition-colors disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              <ShieldCheck className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Demo Verified Doctor</span>
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleDemo("standard")}
              className="min-h-[40px] px-3 py-2 rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#0D1420] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] text-[#0B1526] dark:text-[#F1F5FA] text-xs font-medium inline-flex items-center justify-center gap-1.5 transition-colors disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              <UserCheck className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Demo Standard User (403)</span>
            </button>
          </div>
        </div>

        {error && (
          <div
            id="auth-error-alert"
            role="alert"
            className="p-3 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-xs text-rose-800 dark:text-rose-200"
          >
            {error}
          </div>
        )}

        <form id="auth-form-panel" onSubmit={handleSubmit} className="space-y-4" aria-describedby={error ? "auth-error-alert" : undefined}>
          {mode === "register" && (
            <>
              <div>
                <label htmlFor="auth-fullname" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Full Name
                </label>
                <input
                  id="auth-fullname"
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Dr. Marcus Chen"
                  className="w-full min-h-[40px] px-3 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
                />
              </div>

              <div>
                <label htmlFor="auth-role" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Account Role
                </label>
                <select
                  id="auth-role"
                  value={requestedRole}
                  onChange={(e) => setRequestedRole(e.target.value as UserRole)}
                  className="w-full min-h-[40px] px-3 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
                >
                  <option value="doctor">Verified Clinician (Doctor — Full CDS Chat Access)</option>
                  <option value="standard">Standard User (Scan Viewer Only — No CDS Chat)</option>
                  <option value="unverified">Unverified Account (Restricted)</option>
                </select>
              </div>

              {requestedRole === "doctor" && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="auth-license" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                      Medical License ID
                    </label>
                    <input
                      id="auth-license"
                      type="text"
                      required
                      value={medicalLicense}
                      onChange={(e) => setMedicalLicense(e.target.value)}
                      placeholder="MD-48291"
                      className="w-full min-h-[40px] px-3 py-2 text-sm font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
                    />
                  </div>
                  <div>
                    <label htmlFor="auth-specialty" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                      Clinical Specialty
                    </label>
                    <input
                      id="auth-specialty"
                      type="text"
                      value={specialty}
                      onChange={(e) => setSpecialty(e.target.value)}
                      placeholder="Neuroradiology"
                      className="w-full min-h-[40px] px-3 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
                    />
                  </div>
                </div>
              )}
            </>
          )}

          <div>
            <label htmlFor="auth-email" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              Email Address
            </label>
            <input
              id="auth-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="clinician@hospital.org"
              className="w-full min-h-[40px] px-3 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
            />
          </div>

          <div>
            <label htmlFor="auth-password" className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 8 characters"
              className="w-full min-h-[40px] px-3 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-sky-600"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full min-h-[44px] py-2.5 px-4 rounded-lg bg-slate-900 dark:bg-sky-600 hover:bg-slate-800 dark:hover:bg-sky-700 text-white text-sm font-medium transition-colors disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
          >
            {submitting
              ? "Verifying..."
              : mode === "login"
                ? "Sign In"
                : "Create Verified Account"}
          </button>
        </form>
      </div>
    </dialog>
  );
};
