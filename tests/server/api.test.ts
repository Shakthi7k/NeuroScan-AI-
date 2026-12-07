// @vitest-environment node
import { describe, expect, it, vi } from "vitest";
import request from "supertest";
import sharp from "sharp";
import { createApp } from "../../server/app.ts";
import { createDatabase } from "../../server/db.ts";
import type { GeminiClientLike } from "../../server/gemini.ts";

async function makeSyntheticBrainPng(): Promise<Buffer> {
  const size = 128;
  const rgb = Buffer.alloc(size * size * 3, 0);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x - 64) / 42;
      const dy = (y - 64) / 48;
      const r = Math.sqrt(dx * dx + dy * dy);
      if (r < 0.95) {
        let val = 105;
        // Simulated right-frontal focal hyperintensity
        const lx = x - 44;
        const ly = y - 42;
        if (lx * lx + ly * ly < 110) val = 235;
        const idx = (y * size + x) * 3;
        rgb[idx] = val;
        rgb[idx + 1] = val;
        rgb[idx + 2] = val;
      }
    }
  }
  return sharp(rgb, { raw: { width: size, height: size, channels: 3 } })
    .png()
    .toBuffer();
}

describe("NeuroScan AI Backend API & RBAC", () => {
  it("enforces 401 unauthenticated and 403 non-doctor RBAC on doctor-only diagnostic chat", async () => {
    const db = createDatabase(":memory:");
    const capturedPrompts: Array<{ contents: string; systemInstruction?: string }> = [];
    const mockGemini: GeminiClientLike = {
      models: {
        generateContent: vi.fn(async ({ contents, config }) => {
          capturedPrompts.push({ contents, systemInstruction: config?.systemInstruction });
          return {
            text: "Differential includes high-grade glioma [kb-glioma-01]. Recommend multiplanar T1+C and perfusion MRI.",
          };
        }),
      },
    };

    const { app } = createApp({ db, geminiClient: mockGemini, skipRemoteVision: true });

    // 1. Register a standard (non-doctor) user
    const stdRes = await request(app).post("/api/auth/register").send({
      email: "reviewer@hospital.org",
      password: "Password123!",
      fullName: "Alex Reviewer",
      requestedRole: "standard",
    });
    expect(stdRes.status).toBe(201);
    expect(stdRes.body.user.role).toBe("standard");
    const standardToken = stdRes.body.accessToken as string;

    // 2. Register a verified doctor
    const docRes = await request(app).post("/api/auth/register").send({
      email: "dr.vance@hospital.org",
      password: "Password123!",
      fullName: "Dr. Elena Vance",
      requestedRole: "doctor",
      medicalLicense: "MD-48291",
      specialty: "Neuroradiology",
    });
    expect(docRes.status).toBe(201);
    expect(docRes.body.user.role).toBe("doctor");
    const doctorToken = docRes.body.accessToken as string;

    // 3. Reject spoofed non-image upload via magic bytes check
    const spoofedRes = await request(app)
      .post("/api/scans/analyze")
      .attach("scan", Buffer.from("not a real jpeg image payload"), {
        filename: "exploit.jpg",
        contentType: "image/jpeg",
      });
    expect(spoofedRes.status).toBe(400);

    // 4. Analyze a valid synthetic brain MRI PNG
    const brainPng = await makeSyntheticBrainPng();
    const scanRes = await request(app)
      .post("/api/scans/analyze")
      .field("modality", "brain_mri")
      .field("clinicalNotes", "Focal right frontal hyperintensity")
      .attach("scan", brainPng, {
        filename: "../../evil_path/mri_slice.png",
        contentType: "image/png",
      });

    expect(scanRes.status).toBe(200);
    expect(scanRes.body.filename).toBe("mri_slice.png");
    expect(Object.keys(scanRes.body.probabilities)).toEqual([
      "glioma",
      "meningioma",
      "pituitary",
      "notumor",
    ]);
    expect(scanRes.body.gradcamImageDataUrl).toMatch(/^data:image\/png;base64,/);
    expect(scanRes.body.claheImageDataUrl).toMatch(/^data:image\/png;base64,/);
    expect(scanRes.body.gradcamSummary.dominant_region).toBeTruthy();
    expect(scanRes.body.gradcamSummary.anatomic_compartment).toBeTruthy();
    expect(Array.isArray(scanRes.body.gradcamSummary.radiologic_features)).toBe(true);

    const scanId = scanRes.body.id as string;

    // 5. Unauthenticated request to doctor-only chat must return 401
    const unauthChat = await request(app).post("/api/chat/diagnose").send({
      scanId,
      message: "What is the differential diagnosis?",
    });
    expect(unauthChat.status).toBe(401);

    // 6. Standard (non-doctor) user calling doctor-only chat must return 403 Forbidden
    const stdChat = await request(app)
      .post("/api/chat/diagnose")
      .set("Authorization", `Bearer ${standardToken}`)
      .send({
        scanId,
        message: "What is the differential diagnosis?",
      });
    expect(stdChat.status).toBe(403);

    // 7. Standard user calling doctor-only case history must also return 403
    const stdHistory = await request(app)
      .get("/api/scans")
      .set("Authorization", `Bearer ${standardToken}`);
    expect(stdHistory.status).toBe(403);

    // 8. Verified doctor calling doctor-only chat succeeds with scan + RAG context
    const docChat = await request(app)
      .post("/api/chat/diagnose")
      .set("Authorization", `Bearer ${doctorToken}`)
      .send({
        scanId,
        message: "Summarize differential diagnosis and next imaging sequences.",
      });
    expect(docChat.status).toBe(200);
    expect(docChat.body.reply).toContain("kb-glioma-01");
    expect(docChat.body.citations.length).toBe(4);
    expect(capturedPrompts[0].systemInstruction).toContain("Grad-CAM Localization");
    expect(capturedPrompts[0].systemInstruction).toContain("RETRIEVED MULTI-DATASET CLINICAL GUIDELINES");
  });

  it("classifies symmetric normal brains as notumor rather than defaulting to pituitary adenoma", async () => {
    const { analyzeMedicalScan } = await import("../../server/vision.ts");

    const buildBrainSlice = async (kind: "notumor" | "glioma" | "meningioma" | "pituitary") => {
      const size = 256;
      const rgb = Buffer.alloc(size * size * 3, 0);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const dx = (x - 128) / 86;
          const dy = (y - 128) / 100;
          const r = Math.sqrt(dx * dx + dy * dy);
          if (r < 0.98) {
            let val = r > 0.89 ? 210 : 108;
            const cdx = (x - 128) / 34;
            const cdy = (y - 135) / 40;
            const cr = Math.sqrt(cdx * cdx + cdy * cdy);
            if (cr < 1.0) val += Math.round(52 * Math.exp(-cr * cr * 1.4));
            if (Math.hypot(x - 114, y - 108) < 10 || Math.hypot(x - 142, y - 108) < 10) val = 30;

            if (kind === "glioma") {
              const d = Math.hypot(x - 84, y - 92);
              if (d < 22) val = d < 9 ? 85 : 242;
            } else if (kind === "meningioma") {
              const d = Math.hypot(x - 196, y - 108);
              if (d < 20) val = 244;
            } else if (kind === "pituitary") {
              const d = Math.hypot(x - 128, y - 150);
              if (d < 13) val = 248;
            }
            val = Math.max(0, Math.min(255, val));
            const idx = (y * size + x) * 3;
            rgb[idx] = val;
            rgb[idx + 1] = val;
            rgb[idx + 2] = val;
          }
        }
      }
      return sharp(rgb, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer();
    };

    const normalRes = await analyzeMedicalScan(await buildBrainSlice("notumor"), "normal.png", "brain_mri", {
      skipRemoteVision: true,
    });
    expect(normalRes.predictedClass).toBe("notumor");

    const gliomaRes = await analyzeMedicalScan(await buildBrainSlice("glioma"), "glioma.png", "brain_mri", {
      skipRemoteVision: true,
    });
    expect(gliomaRes.predictedClass).toBe("glioma");

    const meningiomaRes = await analyzeMedicalScan(
      await buildBrainSlice("meningioma"),
      "meningioma.png",
      "brain_mri",
      { skipRemoteVision: true }
    );
    expect(meningiomaRes.predictedClass).toBe("meningioma");

    const pituitaryRes = await analyzeMedicalScan(
      await buildBrainSlice("pituitary"),
      "pituitary.png",
      "brain_mri",
      { skipRemoteVision: true }
    );
    expect(pituitaryRes.predictedClass).toBe("pituitary");
  });

  it("always returns JSON errors on unmatched /api/* routes instead of HTML fallback", async () => {
    const db = createDatabase(":memory:");
    const { app } = createApp({ db, skipRemoteVision: true });
    const res = await request(app).get("/api/nonexistent-endpoint");
    expect(res.status).toBe(404);
    expect(res.headers["content-type"]).toMatch(/application\/json/);
    expect(res.body.error).toBe("API endpoint not found.");
  });

  it("correctly classifies tilted normal brain MRIs with gyri, ventricles, and choroid plexus as notumor", async () => {
    const { analyzeMedicalScan } = await import("../../server/vision.ts");

    const buildTiltedNormal = async (tiltRad: number) => {
      const size = 256;
      const rgb = Buffer.alloc(size * size * 3, 0);
      const cos = Math.cos(tiltRad);
      const sin = Math.sin(tiltRad);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const rx = (x - 128) * cos - (y - 128) * sin + 128;
          const ry = (x - 128) * sin + (y - 128) * cos + 128;
          const dx = (rx - 128) / 84;
          const dy = (ry - 128) / 98;
          const r = Math.sqrt(dx * dx + dy * dy);
          if (r < 0.98) {
            let val = 102;
            if (r > 0.89) val = 215;
            else if (r > 0.84) val = 28;
            else if (r > 0.72) {
              const angle = Math.atan2(dy, dx);
              const fold = Math.sin(angle * 14) * 0.04;
              val = r + fold > 0.78 ? 132 : 95;
            } else {
              val = 128 + Math.round(12 * Math.sin(rx * 0.14) * Math.cos(ry * 0.14));
            }
            if (Math.abs(rx - 128) < 2 && r < 0.84) val = 175;
            const vL = Math.hypot((rx - 114) / 8, (ry - 112) / 22);
            const vR = Math.hypot((rx - 142) / 8, (ry - 112) / 22);
            if (vL < 1.0 || vR < 1.0) val = 22;
            if (Math.hypot(rx - 112, ry - 126) < 3.5 || Math.hypot(rx - 144, ry - 126) < 3.5) {
              val = 210;
            }
            if (Math.hypot(rx - 128, ry - 134) < 3) val = 205;
            val = Math.max(0, Math.min(255, val));
            const idx = (y * size + x) * 3;
            rgb[idx] = val;
            rgb[idx + 1] = val;
            rgb[idx + 2] = val;
          }
        }
      }
      return sharp(rgb, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer();
    };

    for (const tilt of [0, 0.12, -0.17]) {
      const res = await analyzeMedicalScan(await buildTiltedNormal(tilt), "normal_tilt.png", "brain_mri", {
        skipRemoteVision: true,
      });
      expect(res.predictedClass).toBe("notumor");
      expect(res.probabilities.notumor).toBeGreaterThan(0.7);
    }
  });

  it("enforces security headers, CORS allowlist, input bounds, SQLi safety, and doctor-only audit logs", async () => {
    const db = createDatabase(":memory:");
    const { app } = createApp({ db, skipRemoteVision: true });

    // Security headers and trusted vs untrusted CORS origin checks
    const trustedRes = await request(app)
      .get("/api/health")
      .set("Origin", "https://neuroscan-preview.run.app");
    expect(trustedRes.status).toBe(200);
    expect(trustedRes.headers["x-powered-by"]).toBeUndefined();
    expect(trustedRes.headers["x-content-type-options"]).toBe("nosniff");
    expect(trustedRes.headers["referrer-policy"]).toBe("no-referrer");
    expect(trustedRes.headers["x-dns-prefetch-control"]).toBe("off");
    expect(trustedRes.headers["x-permitted-cross-domain-policies"]).toBe("none");
    expect(trustedRes.headers["x-frame-options"]).toBeUndefined();
    expect(trustedRes.headers["access-control-allow-origin"]).toBe("https://neuroscan-preview.run.app");

    const untrustedRes = await request(app)
      .get("/api/health")
      .set("Origin", "https://evil-run.app");
    expect(untrustedRes.status).toBe(200);
    expect(untrustedRes.headers["access-control-allow-origin"]).toBeUndefined();

    // Malformed JSON returns 400 JSON error without stack trace leak
    const badJson = await request(app)
      .post("/api/auth/login")
      .set("Content-Type", "application/json")
      .send("{invalid-json");
    expect(badJson.status).toBe(400);
    expect(badJson.body.error).toBe("Malformed JSON request body.");

    // Oversized password (>128 chars) is rejected with 400
    const longPwdRes = await request(app).post("/api/auth/register").send({
      email: "bounded@hospital.org",
      password: "A".repeat(129),
      fullName: "Bounded User",
      requestedRole: "standard",
    });
    expect(longPwdRes.status).toBe(400);

    // SQL injection payload in login email fails cleanly with 401 (never 500 or auth bypass)
    const sqliLogin = await request(app).post("/api/auth/login").send({
      email: "' OR 1=1 --",
      password: "Password123!",
    });
    expect(sqliLogin.status).toBe(401);

    // Register standard user and verified doctor to verify /api/audit/logs & /api/scans/:id bounds
    const stdRes = await request(app).post("/api/auth/register").send({
      email: "std.audit@hospital.org",
      password: "Password123!",
      fullName: "Standard Reviewer",
      requestedRole: "standard",
    });
    const docRes = await request(app).post("/api/auth/register").send({
      email: "doc.audit@hospital.org",
      password: "Password123!",
      fullName: "Dr. Audit Lead",
      requestedRole: "doctor",
      medicalLicense: "MD-99412",
      specialty: "Neuroradiology",
    });

    const unauthLogs = await request(app).get("/api/audit/logs");
    expect(unauthLogs.status).toBe(401);

    const stdLogs = await request(app)
      .get("/api/audit/logs")
      .set("Authorization", `Bearer ${stdRes.body.accessToken}`);
    expect(stdLogs.status).toBe(403);

    const docLogs = await request(app)
      .get("/api/audit/logs")
      .set("Authorization", `Bearer ${docRes.body.accessToken}`);
    expect(docLogs.status).toBe(200);
    expect(Array.isArray(docLogs.body.logs)).toBe(true);
    expect(docLogs.body.logs.length).toBeGreaterThan(0);

    const invalidIdRes = await request(app)
      .get(`/api/scans/${"x".repeat(65)}`)
      .set("Authorization", `Bearer ${docRes.body.accessToken}`);
    expect(invalidIdRes.status).toBe(400);
  });

  it("rotates refresh tokens, revokes on logout, enforces duplicate email & clinician verification gates, and expands RAG synonyms", async () => {
    const { ClinicalRagIndex } = await import("../../server/rag.ts");
    const db = createDatabase(":memory:");
    const { app } = createApp({ db, skipRemoteVision: true });

    // 1. Missing license rejected for doctor role (400)
    const missingLicRes = await request(app).post("/api/auth/register").send({
      email: "nolic@hospital.org",
      password: "Password123!",
      fullName: "No License",
      requestedRole: "doctor",
      medicalLicense: "bad",
    });
    expect(missingLicRes.status).toBe(400);

    // 2. Institutional verification code gate when configured
    const prevCode = process.env.CLINICIAN_VERIFICATION_CODE;
    process.env.CLINICIAN_VERIFICATION_CODE = "INST-2026-MED";
    try {
      const badCodeRes = await request(app).post("/api/auth/register").send({
        email: "gated.doc@hospital.org",
        password: "Password123!",
        fullName: "Dr. Gate Check",
        requestedRole: "doctor",
        medicalLicense: "MD-55401",
        verificationCode: "WRONG",
      });
      expect(badCodeRes.status).toBe(403);

      const okCodeRes = await request(app).post("/api/auth/register").send({
        email: "gated.doc@hospital.org",
        password: "Password123!",
        fullName: "Dr. Gate Check",
        requestedRole: "doctor",
        medicalLicense: "MD-55401",
        verificationCode: "INST-2026-MED",
      });
      expect(okCodeRes.status).toBe(201);

      // 3. Duplicate email returns 409 Conflict
      const dupRes = await request(app).post("/api/auth/register").send({
        email: "gated.doc@hospital.org",
        password: "Password123!",
        fullName: "Dr. Gate Duplicate",
        requestedRole: "standard",
      });
      expect(dupRes.status).toBe(409);

      // 4. Refresh token rotation invalidates old refresh token
      const initialRefresh = okCodeRes.body.refreshToken as string;
      const rotatedRes = await request(app)
        .post("/api/auth/refresh")
        .send({ refreshToken: initialRefresh });
      expect(rotatedRes.status).toBe(200);
      expect(rotatedRes.body.accessToken).toBeTruthy();
      expect(rotatedRes.body.refreshToken).toBeTruthy();
      expect(rotatedRes.body.refreshToken).not.toBe(initialRefresh);

      const reuseOldRes = await request(app)
        .post("/api/auth/refresh")
        .send({ refreshToken: initialRefresh });
      expect(reuseOldRes.status).toBe(401);

      // 5. Access token cannot be passed as refresh token
      const accessAsRefresh = await request(app)
        .post("/api/auth/refresh")
        .send({ refreshToken: rotatedRes.body.accessToken });
      expect(accessAsRefresh.status).toBe(401);

      // 6. Logout revokes active refresh token
      const logoutRes = await request(app)
        .post("/api/auth/logout")
        .send({ refreshToken: rotatedRes.body.refreshToken });
      expect(logoutRes.status).toBe(200);

      const postLogoutRefresh = await request(app)
        .post("/api/auth/refresh")
        .send({ refreshToken: rotatedRes.body.refreshToken });
      expect(postLogoutRefresh.status).toBe(401);
    } finally {
      if (prevCode === undefined) delete process.env.CLINICIAN_VERIFICATION_CODE;
      else process.env.CLINICIAN_VERIFICATION_CODE = prevCode;
    }

    // 7. RAG synonym expansion retrieves class-appropriate clinical references
    const rag = new ClinicalRagIndex();
    expect(rag.retrieve("glioma", "intra-axial", "gbm necrosis idh", 2)[0].tumor_class).toBe(
      "glioma"
    );
    expect(rag.retrieve("pituitary", "midline", "sella chiasm", 2)[0].tumor_class).toBe(
      "pituitary"
    );
    expect(rag.retrieve("meningioma", "convexity", "dural tail cleft", 2)[0].tumor_class).toBe(
      "meningioma"
    );
    expect(rag.retrieve("notumor", "symmetric", "normal ventricles", 2)[0].tumor_class).toBe(
      "notumor"
    );
  });
});




