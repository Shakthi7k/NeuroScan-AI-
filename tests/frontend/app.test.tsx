import "@testing-library/jest-dom/vitest";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "../../src/App";
import { ApiError, createApiClient } from "../../src/api/client";

function jsonResponse(data: unknown, status = 200): Response {
  const serialized = JSON.stringify(data);
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => serialized,
    json: async () => data,
  } as unknown as Response;
}

function createMockFetch(role: "doctor" | "standard") {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();

    if (url === "/api/auth/demo-session") {
      return jsonResponse({
        accessToken: "mock-access-token",
        refreshToken: "mock-refresh-token",
        user: {
          id: "u-1",
          email: role === "doctor" ? "elena@neuroscan.example" : "alex@neuroscan.example",
          fullName: role === "doctor" ? "Dr. Elena Vance, MD" : "Alex Rivera",
          role,
          medicalLicense: role === "doctor" ? "MD-48291" : null,
          specialty: role === "doctor" ? "Neuroradiology" : null,
        },
      });
    }

    if (url === "/api/scans/analyze") {
      return jsonResponse({
        id: "scan-123",
        filename: "patient_axial_t1c.png",
        modality: "brain_mri",
        predictedClass: "glioma",
        confidence: 0.912,
        probabilities: {
          glioma: 0.912,
          meningioma: 0.052,
          pituitary: 0.02,
          notumor: 0.016,
        },
        gradcamSummary: {
          dominant_region: "right hemisphere (radiological left) — anterior / frontal convexity",
          laterality: "right hemisphere (radiological left)",
          anatomical_zone: "anterior / frontal convexity",
          anatomic_compartment: "intra-axial parenchyma",
          radiologic_features: ["ring enhancement", "peritumoral edema"],
          calibration_note: "Dual-view calibration confirms intra-axial ring-enhancing core.",
          peak_coordinates_norm: { x: 0.34, y: 0.31 },
          lesion_radius_norm: 0.12,
          peak_activation: 0.94,
          high_salience_coverage_pct: 9.2,
          crop_bbox: { xMin: 10, yMin: 10, xMax: 240, yMax: 240 },
          summary_text: "Grad-CAM peak activation (0.94) localized to right frontal lobe.",
        },
        originalImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
        claheImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
        gradcamImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
        clinicalNotes: "Focal seizures",
        inferenceMs: 38,
        createdAt: new Date().toISOString(),
      });
    }

    if (url === "/api/chat/diagnose") {
      if (role !== "doctor" || !init?.headers) {
        return jsonResponse({ error: "Forbidden: Doctor-only access required." }, 403);
      }
      return jsonResponse({
        scanId: "scan-123",
        messageId: "msg-1",
        reply: "Consider high-grade glioma [kb-glioma-01] with T2/FLAIR correlation.",
        citations: [
          {
            id: "kb-glioma-01",
            title: "WHO CNS5 & BraTS Subregion Features of Diffuse Glioma",
            source: "WHO CNS5",
          },
        ],
        model: "gemini-4-hydrogen",
      });
    }

    return jsonResponse({ error: "Not found" }, 404);
  });
}

describe("NeuroScan AI Frontend UI & RBAC", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders disclaimer, uploads scan without sample cases, toggles Grad-CAM/Original, and enforces RBAC chat gating", async () => {
    global.fetch = createMockFetch("standard") as unknown as typeof fetch;

    render(<App />);

    expect(screen.getByRole("note", { name: /clinical safety disclaimer/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /open scan workbench/i }));

    // Confirm sample cases are removed
    expect(screen.queryByText(/Sample Clinical MRI Cases/i)).not.toBeInTheDocument();

    // Locked state before doctor sign-in
    expect(screen.getByText(/Clinician Verification Required/i)).toBeInTheDocument();

    // Upload a real file through the file input and analyze
    const fileInput = screen.getByLabelText(/Upload Scan Image/i) as HTMLInputElement;
    const mockFile = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], "patient_axial_t1c.png", {
      type: "image/png",
    });
    fireEvent.change(fileInput, { target: { files: [mockFile] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Scan/i }));

    await waitFor(() => {
      expect(screen.getAllByText("91.2%")[0]).toBeInTheDocument();
    });
    expect(screen.getByText(/intra-axial parenchyma/i)).toBeInTheDocument();

    // Toggle Original vs Grad-CAM tabs
    const originalTab = screen.getByRole("tab", { name: "Original" });
    fireEvent.click(originalTab);
    expect(originalTab).toHaveAttribute("aria-selected", "true");

    const gradcamTab = screen.getByRole("tab", { name: "Grad-CAM" });
    fireEvent.click(gradcamTab);
    expect(gradcamTab).toHaveAttribute("aria-selected", "true");

    // Sign in as verified doctor via modal and verify chat unlocks & sends message
    global.fetch = createMockFetch("doctor") as unknown as typeof fetch;
    fireEvent.click(screen.getByRole("button", { name: /Clinician Sign In/i }));
    fireEvent.click(screen.getByRole("button", { name: /Demo Verified Doctor/i }));

    await waitFor(() => {
      expect(screen.getByText("Verified Doctor")).toBeInTheDocument();
    });

    const input = screen.getByLabelText(/Ask diagnostic decision support question/i);
    fireEvent.change(input, { target: { value: "Review differential diagnosis" } });
    fireEvent.click(screen.getByRole("button", { name: /Send diagnostic question/i }));

    await waitFor(() => {
      expect(screen.getByText(/Consider high-grade glioma/i)).toBeInTheDocument();
    });
  });

  it("renders untrusted diagnostic text safely without XSS execution and supports AuthModal Escape/Tab keyboard controls", async () => {
    global.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/auth/demo-session") {
        return jsonResponse({
          accessToken: "mock-access-token",
          refreshToken: "mock-refresh-token",
          user: {
            id: "u-doc",
            email: "elena@neuroscan.example",
            fullName: "Dr. Elena Vance, MD",
            role: "doctor",
            medicalLicense: "MD-48291",
            specialty: "Neuroradiology",
          },
        });
      }
      if (url === "/api/scans/analyze") {
        return jsonResponse({
          id: "scan-xss",
          filename: "slice.png",
          modality: "brain_mri",
          predictedClass: "notumor",
          confidence: 0.94,
          probabilities: { notumor: 0.94, glioma: 0.03, meningioma: 0.02, pituitary: 0.01 },
          gradcamSummary: {
            dominant_region: "midline / central axis",
            laterality: "midline",
            anatomical_zone: "parenchyma",
            anatomic_compartment: "preserved parenchyma",
            radiologic_features: ["preserved midline symmetry"],
            peak_coordinates_norm: { x: 0.5, y: 0.5 },
            lesion_radius_norm: 0.05,
            peak_activation: 0.19,
            high_salience_coverage_pct: 0.4,
            crop_bbox: { xMin: 5, yMin: 5, xMax: 245, yMax: 245 },
            summary_text: "<img src=x onerror=alert(1)> No focal mass detected.",
          },
          originalImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
          claheImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
          gradcamImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
          clinicalNotes: "<script>window.__xss=true</script>",
          inferenceMs: 25,
          createdAt: new Date().toISOString(),
        });
      }
      return jsonResponse({ error: "Not found" }, 404);
    }) as unknown as typeof fetch;

    const { container } = render(<App />);

    // Open AuthModal, verify ArrowRight switches tab, and Escape closes it cleanly
    const signInTrigger = screen.getByRole("button", { name: /Clinician Sign In/i });
    fireEvent.click(signInTrigger);
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    const tablist = screen.getByRole("tablist", { name: /Authentication mode/i });
    fireEvent.keyDown(tablist, { key: "ArrowRight" });
    expect(screen.getByRole("tab", { name: /Create Account/i })).toHaveAttribute("aria-selected", "true");

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    // Navigate to Workbench and analyze scan returning untrusted HTML strings
    fireEvent.click(screen.getByRole("button", { name: /open scan workbench/i }));
    const fileInput = screen.getByLabelText(/Upload Scan Image/i) as HTMLInputElement;
    const mockFile = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], "slice.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [mockFile] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Scan/i }));

    await waitFor(() => {
      expect(screen.getByText(/<img src=x onerror=alert\(1\)> No focal mass detected\./)).toBeInTheDocument();
    });

    // Ensure no injected <img src="x"> element exists in DOM
    expect(container.querySelector('img[src="x"]')).toBeNull();
  });

  it("supports CaseHistoryView filtering, search, and reopening a scan into the Workbench", async () => {
    global.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/auth/demo-session") {
        return jsonResponse({
          accessToken: "doc-token",
          refreshToken: "doc-refresh",
          user: {
            id: "u-doc",
            email: "elena@neuroscan.example",
            fullName: "Dr. Elena Vance, MD",
            role: "doctor",
            medicalLicense: "MD-48291",
            specialty: "Neuroradiology",
          },
        });
      }
      if (url === "/api/scans") {
        return jsonResponse({
          scans: [
            {
              id: "scan-g1",
              filename: "frontal_glioma.png",
              modality: "brain_mri",
              predictedClass: "glioma",
              confidence: 0.93,
              probabilities: { glioma: 0.93, meningioma: 0.04, pituitary: 0.02, notumor: 0.01 },
              gradcamSummary: {
                dominant_region: "right frontal lobe",
                laterality: "right hemisphere",
                anatomical_zone: "anterior / frontal convexity",
                peak_coordinates_norm: { x: 0.35, y: 0.3 },
                peak_activation: 0.92,
                high_salience_coverage_pct: 8.5,
                summary_text: "Right frontal hyperintense lesion.",
              },
              clinicalNotes: null,
              inferenceMs: 31,
              createdAt: "2026-12-01T10:00:00.000Z",
            },
            {
              id: "scan-n1",
              filename: "healthy_control.png",
              modality: "brain_mri",
              predictedClass: "notumor",
              confidence: 0.96,
              probabilities: { glioma: 0.01, meningioma: 0.01, pituitary: 0.02, notumor: 0.96 },
              gradcamSummary: {
                dominant_region: "midline / symmetric parenchyma",
                laterality: "midline",
                anatomical_zone: "parenchyma",
                peak_coordinates_norm: { x: 0.5, y: 0.5 },
                peak_activation: 0.18,
                high_salience_coverage_pct: 0.2,
                summary_text: "No focal lesion detected.",
              },
              clinicalNotes: null,
              inferenceMs: 22,
              createdAt: "2026-12-02T10:00:00.000Z",
            },
          ],
        });
      }
      if (url === "/api/audit/logs") {
        return jsonResponse({
          logs: [
            {
              id: 1,
              user_id: "u-doc",
              user_role: "doctor",
              action: "SCAN_ANALYZED",
              resource: "/api/scans/scan-g1",
              status_code: 200,
              detail: "glioma (93.0%)",
              created_at: "2026-12-01T10:00:01.000Z",
            },
          ],
        });
      }
      if (url === "/api/scans/scan-g1") {
        return jsonResponse({
          scan: {
            id: "scan-g1",
            filename: "frontal_glioma.png",
            modality: "brain_mri",
            predictedClass: "glioma",
            confidence: 0.93,
            probabilities: { glioma: 0.93, meningioma: 0.04, pituitary: 0.02, notumor: 0.01 },
            gradcamSummary: {
              dominant_region: "right frontal lobe",
              laterality: "right hemisphere",
              anatomical_zone: "anterior / frontal convexity",
              peak_coordinates_norm: { x: 0.35, y: 0.3 },
              peak_activation: 0.92,
              high_salience_coverage_pct: 8.5,
              summary_text: "Right frontal hyperintense lesion.",
            },
            originalImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
            claheImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
            gradcamImageDataUrl: "data:image/png;base64,iVBORw0KGgo=",
            clinicalNotes: null,
            inferenceMs: 31,
            createdAt: "2026-12-01T10:00:00.000Z",
          },
          messages: [],
        });
      }
      return jsonResponse({ error: "Not found" }, 404);
    }) as unknown as typeof fetch;

    render(<App />);

    // Open Case History before doctor sign-in -> shows 403 restriction
    fireEvent.click(screen.getAllByRole("button", { name: /^Case History$/i })[0]);
    expect(
      screen.getByText(/Clinician Case History & Audit Trail Restricted \(403\)/i)
    ).toBeInTheDocument();

    // Sign in as doctor via CTA
    fireEvent.click(screen.getByRole("button", { name: /Sign In as Verified Clinician/i }));
    fireEvent.click(screen.getByRole("button", { name: /Demo Verified Doctor/i }));

    await waitFor(() => {
      expect(screen.getByText("frontal_glioma.png")).toBeInTheDocument();
      expect(screen.getByText("healthy_control.png")).toBeInTheDocument();
    });

    // Keyboard End focuses & selects "No Tumor" filter tab
    const allClassesTab = screen.getByRole("tab", { name: /All Classes/i });
    const noTumorTab = screen.getByRole("tab", { name: /No Tumor/i });
    fireEvent.keyDown(allClassesTab, { key: "End" });
    expect(noTumorTab).toHaveFocus();
    expect(screen.queryByText("frontal_glioma.png")).not.toBeInTheDocument();
    expect(screen.getByText("healthy_control.png")).toBeInTheDocument();

    // Switch back to All Classes and filter via search input
    fireEvent.keyDown(noTumorTab, { key: "Home" });
    expect(allClassesTab).toHaveFocus();
    const searchInput = screen.getByLabelText(/Filter scan archive/i);
    fireEvent.change(searchInput, { target: { value: "frontal_glioma" } });
    expect(screen.getByText("frontal_glioma.png")).toBeInTheDocument();
    expect(screen.queryByText("healthy_control.png")).not.toBeInTheDocument();

    // Reopen scan transitions into Workbench with the selected case
    fireEvent.click(screen.getByRole("button", { name: /Reopen/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/Scan Analysis & Clinical Decision Support Workbench/i)
      ).toBeInTheDocument();
      expect(screen.getByText(/Right frontal hyperintense lesion\./i)).toBeInTheDocument();
    });
  });

  it("handles 401 refresh rotation, expired sessions, and non-JSON HTML responses cleanly in createApiClient", async () => {
    let accessToken: string | null = "expired-token";
    const refreshToken: string | null = "valid-refresh";
    const onTokensRefreshed = vi.fn((tokens: { accessToken: string; refreshToken: string }) => {
      accessToken = tokens.accessToken;
    });
    const onSessionExpired = vi.fn();

    global.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const authHeader = new Headers(init?.headers).get("Authorization");
      if (url === "/api/scans") {
        if (authHeader === "Bearer expired-token") {
          return jsonResponse({ error: "Expired token" }, 401);
        }
        return jsonResponse({ scans: [] });
      }
      if (url === "/api/auth/refresh") {
        return jsonResponse({ accessToken: "fresh-token", refreshToken: "fresh-refresh" });
      }
      if (url === "/api/audit/logs") {
        return {
          ok: true,
          status: 200,
          text: async () => "<!doctype html><html><body>Starting</body></html>",
        } as unknown as Response;
      }
      return jsonResponse({ error: "Not found" }, 404);
    }) as unknown as typeof fetch;

    const client = createApiClient({
      getAccessToken: () => accessToken,
      getRefreshToken: () => refreshToken,
      onTokensRefreshed,
      onSessionExpired,
    });

    const listRes = await client.listScans();
    expect(listRes.scans).toEqual([]);
    expect(onTokensRefreshed).toHaveBeenCalledWith({
      accessToken: "fresh-token",
      refreshToken: "fresh-refresh",
    });

    // HTML response raises structured ApiError instead of SyntaxError
    await expect(client.listAuditLogs()).rejects.toThrowError(ApiError);

    // Failed refresh notifies onSessionExpired
    accessToken = "expired-token";
    global.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/auth/refresh") {
        return jsonResponse({ error: "Revoked" }, 401);
      }
      return jsonResponse({ error: "Unauthorized" }, 401);
    }) as unknown as typeof fetch;

    await expect(client.listScans()).rejects.toThrowError("Unauthorized");
    expect(onSessionExpired).toHaveBeenCalledTimes(1);
  });
});

