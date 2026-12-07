import React from "react";
import { ShieldAlert } from "lucide-react";
import { NeuroScanLogo } from "./NeuroScanLogo";
import type { AppSection, AuthUser } from "../types";

interface TopBarProps {
  activeSection: AppSection;
  onNavigate: (section: AppSection) => void;
  user: AuthUser | null;
  onOpenAuth: () => void;
  onLogout: () => void;
}

const NAV_ITEMS: Array<{ id: AppSection; label: string }> = [
  { id: "workbench", label: "Workbench" },
  { id: "history", label: "Case History" },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeSection,
  onNavigate,
  user,
  onOpenAuth,
  onLogout,
}) => {
  return (
    <div className="sticky top-0 z-40 bg-white/95 dark:bg-[#070B12]/95 backdrop-blur-sm border-b border-[#DCE4EE] dark:border-[#1C2738]">
      <header className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
        {/* Zone 1: Single-element Brand Lockup */}
        <button
          type="button"
          onClick={() => onNavigate("overview")}
          className="inline-flex items-center gap-2.5 text-base font-bold tracking-tight text-[#0B1526] dark:text-[#F1F5FA] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-sky-600 rounded-md"
        >
          <NeuroScanLogo className="w-7 h-7 shrink-0" />
          <span>NeuroScan AI</span>
        </button>

        {/* Zone 2: Clean single-line text navigation links */}
        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-6">
          {NAV_ITEMS.map((item) => {
            const isActive = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                aria-current={isActive ? "page" : undefined}
                className={`min-h-[40px] px-1 text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-sky-600 ${
                  isActive
                    ? "border-[#0284C7] dark:border-[#38BDF8] text-[#0B1526] dark:text-white"
                    : "border-transparent text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="flex items-center shrink-0">
          {user ? (
            <button
              type="button"
              onClick={onLogout}
              className="min-h-[40px] px-4 py-2 text-xs font-medium rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-[#F1F5FA] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
              title={`Signed in as ${user.fullName} (${user.role})`}
            >
              {user.role === "doctor" ? `${user.fullName} · Sign Out` : `${user.fullName} · Switch Account`}
            </button>
          ) : (
            <button
              type="button"
              onClick={onOpenAuth}
              className="min-h-[40px] px-4 py-2 text-xs font-medium rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              Clinician Sign In
            </button>
          )}
        </div>
      </header>

      {/* Mobile navigation row */}
      <nav
        aria-label="Mobile navigation"
        className="md:hidden flex items-center gap-4 px-6 pb-2 overflow-x-auto border-t border-[#E6ECF3] dark:border-[#131D2D]"
      >
        {NAV_ITEMS.map((item) => {
          const isActive = activeSection === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              aria-current={isActive ? "page" : undefined}
              className={`min-h-[40px] text-xs font-medium whitespace-nowrap shrink-0 border-b-2 ${
                isActive
                  ? "border-[#0284C7] dark:border-[#38BDF8] text-[#0B1526] dark:text-white"
                  : "border-transparent text-[#42546B] dark:text-[#9EB0C7]"
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Clinical Decision Support Prototype Disclaimer */}
      <div
        role="note"
        aria-label="Clinical safety disclaimer"
        className="bg-[#FFFBEB] dark:bg-[#171206] border-t border-[#FDE68A]/90 dark:border-amber-900/60 px-6 py-1.5"
      >
        <div className="max-w-[1440px] mx-auto flex items-center gap-2 text-xs text-amber-950 dark:text-amber-200">
          <ShieldAlert className="w-3.5 h-3.5 shrink-0 text-amber-700 dark:text-amber-400" aria-hidden="true" />
          <span className="leading-snug">
            Clinical Decision Support Prototype: Automated Brain MRI predictions, Grad-CAM maps, and CDS chat require board-certified radiologist review and do not constitute a standalone medical diagnosis.
          </span>
        </div>
      </div>
    </div>
  );
};
