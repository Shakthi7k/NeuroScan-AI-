import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Lock, RefreshCw, ArrowUpRight, ShieldAlert, Search } from "lucide-react";
import type { AuditLogEntry, AuthUser, ScanSummaryItem, TumorClass } from "../types";

interface CaseHistoryViewProps {
  user: AuthUser | null;
  onOpenAuth: () => void;
  onLoadScan: (scanId: string) => Promise<void>;
  fetchScans: () => Promise<ScanSummaryItem[]>;
  fetchAuditLogs: () => Promise<AuditLogEntry[]>;
}

const FILTER_CLASSES: Array<{ id: "all" | TumorClass; label: string }> = [
  { id: "all", label: "All Classes" },
  { id: "glioma", label: "Glioma" },
  { id: "meningioma", label: "Meningioma" },
  { id: "pituitary", label: "Pituitary" },
  { id: "notumor", label: "No Tumor" },
];

export const CaseHistoryView: React.FC<CaseHistoryViewProps> = ({
  user,
  onOpenAuth,
  onLoadScan,
  fetchScans,
  fetchAuditLogs,
}) => {
  const [scans, setScans] = useState<ScanSummaryItem[]>([]);
  const [logs, setLogs] = useState<AuditLogEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [classFilter, setClassFilter] = useState<"all" | TumorClass>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const filterTabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const loadData = useCallback(async () => {
    if (!user || user.role !== "doctor") return;
    setLoading(true);
    setError(null);
    try {
      const [scanRows, logRows] = await Promise.all([fetchScans(), fetchAuditLogs()]);
      setScans(scanRows);
      setLogs(logRows);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load clinical audit records.");
    } finally {
      setLoading(false);
    }
  }, [user, fetchScans, fetchAuditLogs]);

  useEffect(() => {
    if (!user || user.role !== "doctor") return;
    let cancelled = false;
    void Promise.all([fetchScans(), fetchAuditLogs()])
      .then(([scanRows, logRows]) => {
        if (cancelled) return;
        setScans(scanRows);
        setLogs(logRows);
        setError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load clinical audit records.");
      });
    return () => {
      cancelled = true;
    };
  }, [user, fetchScans, fetchAuditLogs]);

  const handleFilterTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    const idx = FILTER_CLASSES.findIndex((fc) => fc.id === classFilter);
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight") {
      nextIdx = (idx + 1) % FILTER_CLASSES.length;
    } else if (e.key === "ArrowLeft") {
      nextIdx = (idx - 1 + FILTER_CLASSES.length) % FILTER_CLASSES.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = FILTER_CLASSES.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      const nextFilter = FILTER_CLASSES[nextIdx].id;
      setClassFilter(nextFilter);
      filterTabRefs.current[nextFilter]?.focus();
    }
  };

  const filteredScans = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return scans.filter((s) => {
      if (classFilter !== "all" && s.predictedClass !== classFilter) return false;
      if (q) {
        const hay = `${s.filename} ${s.modality} ${s.predictedClass} ${s.gradcamSummary?.dominant_region ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [scans, classFilter, searchQuery]);

  if (!user || user.role !== "doctor") {
    return (
      <section className="max-w-[1440px] mx-auto px-6 py-12">
        <div className="max-w-xl mx-auto bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-8 text-center space-y-4">
          <div className="w-12 h-12 rounded-lg bg-[#EEF2F7] dark:bg-[#131D2D] flex items-center justify-center mx-auto">
            <Lock className="w-6 h-6 text-[#42546B] dark:text-[#9EB0C7]" aria-hidden="true" />
          </div>
          <h1 className="text-xl font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Clinician Case History &amp; Audit Trail Restricted (403)
          </h1>
          <p className="text-sm text-[#42546B] dark:text-[#9EB0C7] leading-relaxed">
            {user
              ? `Your current session (${user.fullName}, role: ${user.role}) does not hold verified clinician privileges. Case archives and diagnostic threads are strictly restricted to authenticated doctors.`
              : "Sign in with a verified doctor account to inspect persisted scan analyses, Grad-CAM summaries, diagnostic chat threads, and RBAC security logs."}
          </p>
          <button
            type="button"
            onClick={onOpenAuth}
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
          >
            Sign In as Verified Clinician
          </button>
        </div>
      </section>
    );
  }

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-8 space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Clinical Case Archive &amp; RBAC Audit Log
          </h1>
          <p className="text-xs font-mono text-[#52647A] dark:text-[#899CB5] mt-1">
            Authenticated Clinician: {user.fullName} · License {user.medicalLicense} · {user.specialty}
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadData()}
          disabled={loading}
          className="min-h-[40px] px-4 py-2 rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#0D1420] text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] inline-flex items-center gap-2 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden="true" />
          <span>Refresh Records</span>
        </button>
      </div>

      {error && (
        <div role="alert" className="p-4 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-sm text-rose-800 dark:text-rose-200 flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Analyzed Scans Table */}
      <section aria-labelledby="cases-table-heading" className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-[#DCE4EE] dark:border-[#1C2738] flex flex-wrap items-center justify-between gap-4">
          <h2 id="cases-table-heading" className="text-base font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Analyzed Scan Sessions ({filteredScans.length})
          </h2>

          <div className="flex flex-wrap items-center gap-3">
            {/* Search Box */}
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#52647A] dark:text-[#899CB5] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
              <label htmlFor="case-search-input" className="sr-only">
                Filter scan archive by filename or anatomical region
              </label>
              <input
                id="case-search-input"
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search scan or region..."
                className="min-h-[36px] pl-8 pr-3 py-1.5 text-xs rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-[#F6F8FB] dark:bg-[#070B12] text-[#0B1526] dark:text-[#F1F5FA] w-48 focus-visible:outline-2 focus-visible:outline-sky-600"
              />
            </div>

            {/* Class Filter Segmented Control */}
            <div
              role="tablist"
              aria-label="Filter cases by class"
              className="flex items-center gap-1 p-1 bg-[#EEF2F7] dark:bg-[#131D2D] rounded-lg overflow-x-auto"
            >
              {FILTER_CLASSES.map((fc) => (
                <button
                  key={fc.id}
                  ref={(el) => {
                    filterTabRefs.current[fc.id] = el;
                  }}
                  type="button"
                  role="tab"
                  tabIndex={classFilter === fc.id ? 0 : -1}
                  aria-selected={classFilter === fc.id}
                  aria-controls="analyzed-scans-table"
                  onKeyDown={handleFilterTabKeyDown}
                  onClick={() => setClassFilter(fc.id)}
                  className={`min-h-[30px] px-2.5 text-xs font-medium rounded-md whitespace-nowrap transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                    classFilter === fc.id
                      ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                      : "text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white"
                  }`}
                >
                  {fc.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {filteredScans.length === 0 ? (
          <div className="p-8 text-center text-sm text-[#52647A] dark:text-[#899CB5]">
            {scans.length === 0
              ? "No scans analyzed yet. Upload a Brain MRI in the Workbench to populate your clinical case log."
              : "No analyzed scans match the active class filter or search query."}
          </div>
        ) : (
          <div id="analyzed-scans-table" className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <caption className="sr-only">
                Analyzed brain MRI scan sessions with predicted tumor class, calibrated confidence, and Grad-CAM anatomical region
              </caption>
              <thead>
                <tr className="border-b border-[#DCE4EE] dark:border-[#1C2738] text-xs font-mono text-[#52647A] dark:text-[#899CB5] bg-[#F6F8FB] dark:bg-[#070B12]">
                  <th scope="col" className="py-3 px-4 font-medium">Timestamp</th>
                  <th scope="col" className="py-3 px-4 font-medium">File / Modality</th>
                  <th scope="col" className="py-3 px-4 font-medium">Prediction</th>
                  <th scope="col" className="py-3 px-4 font-medium text-right">Confidence</th>
                  <th scope="col" className="py-3 px-4 font-medium">Grad-CAM Region</th>
                  <th scope="col" className="py-3 px-4 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEF2F7] dark:divide-[#131D2D]">
                {filteredScans.map((s) => (
                  <tr key={s.id} className="hover:bg-[#F6F8FB] dark:hover:bg-[#131D2D]/60 transition-colors">
                    <td className="py-3 px-4 font-mono text-xs text-[#52647A] dark:text-[#899CB5] tabular-nums whitespace-nowrap">
                      {new Date(s.createdAt).toLocaleString()}
                    </td>
                    <td className="py-3 px-4">
                      <div className="font-medium text-[#0B1526] dark:text-[#F1F5FA] truncate max-w-[180px]">
                        {s.filename}
                      </div>
                      <div className="text-xs font-mono text-[#52647A] dark:text-[#899CB5]">{s.modality}</div>
                    </td>
                    <td className="py-3 px-4 font-medium capitalize text-[#0B1526] dark:text-white">
                      {s.predictedClass}
                    </td>
                    <td className="py-3 px-4 font-mono text-xs text-right tabular-nums text-[#0B1526] dark:text-[#F1F5FA]">
                      {(s.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 text-xs text-[#42546B] dark:text-[#9EB0C7] max-w-[260px] truncate">
                      {s.gradcamSummary?.dominant_region ?? "—"}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <button
                        type="button"
                        onClick={() => void onLoadScan(s.id)}
                        className="min-h-[36px] px-3 py-1.5 rounded-md text-xs font-medium text-[#0369A1] dark:text-[#38BDF8] hover:bg-sky-50 dark:hover:bg-sky-950/40 inline-flex items-center gap-1 whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
                      >
                        <span>Reopen</span>
                        <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Audit Logs */}
      <section aria-labelledby="audit-table-heading" className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-[#DCE4EE] dark:border-[#1C2738]">
          <h2 id="audit-table-heading" className="text-base font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Authentication &amp; RBAC Security Audit Trail
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <caption className="sr-only">
              Authentication and role-based access control security audit trail
            </caption>
            <thead>
              <tr className="border-b border-[#DCE4EE] dark:border-[#1C2738] font-mono text-[#52647A] dark:text-[#899CB5] bg-[#F6F8FB] dark:bg-[#070B12]">
                <th scope="col" className="py-2.5 px-4 font-medium">Time</th>
                <th scope="col" className="py-2.5 px-4 font-medium">Event</th>
                <th scope="col" className="py-2.5 px-4 font-medium">Role</th>
                <th scope="col" className="py-2.5 px-4 font-medium text-right">HTTP</th>
                <th scope="col" className="py-2.5 px-4 font-medium">Detail</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEF2F7] dark:divide-[#131D2D] font-mono">
              {logs.map((log) => (
                <tr key={log.id}>
                  <td className="py-2.5 px-4 text-[#52647A] dark:text-[#899CB5] whitespace-nowrap tabular-nums">
                    {new Date(log.created_at).toLocaleTimeString()}
                  </td>
                  <td className="py-2.5 px-4 text-[#0B1526] dark:text-[#F1F5FA]">{log.action}</td>
                  <td className="py-2.5 px-4 text-[#52647A] dark:text-[#899CB5]">{log.user_role ?? "none"}</td>
                  <td
                    className={`py-2.5 px-4 text-right tabular-nums ${
                      log.status_code >= 400
                        ? "text-rose-700 dark:text-rose-400 font-semibold"
                        : "text-emerald-700 dark:text-emerald-400"
                    }`}
                  >
                    {log.status_code}
                  </td>
                  <td className="py-2.5 px-4 text-[#42546B] dark:text-[#9EB0C7] truncate max-w-[320px]">
                    {log.detail ?? log.resource}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
