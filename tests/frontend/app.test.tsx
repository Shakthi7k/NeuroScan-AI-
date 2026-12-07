import "@testing-library/jest-dom/vitest";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "../../src/App";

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
});

