import crypto from "node:crypto";
import express from "express";
import multer from "multer";
import type { Request, Response, NextFunction } from "express";
import type { DatabaseSync } from "node:sqlite";
import { createDatabase, writeAuditLog } from "./db.ts";
import type { ChatMessageRecord, ScanRecord, UserRecord, UserRole } from "./db.ts";
import {
  comparePassword,
  hashPassword,
  isValidMedicalLicense,
  issueTokenPair,
  optionalAuth,
  requireAuth,
  requireDoctor,
  verifyRefreshToken,
} from "./auth.ts";
import type { AuthenticatedRequest } from "./auth.ts";
import {
  analyzeMedicalScan,
  MAX_UPLOAD_BYTES,
  validateImageMagicBytes,
} from "./vision.ts";
import { ClinicalRagIndex } from "./rag.ts";
import { generateDoctorDiagnosticReply } from "./gemini.ts";
import type { GeminiClientLike } from "./gemini.ts";

export interface AppDependencies {
  db?: DatabaseSync;
  ragIndex?: ClinicalRagIndex;
  geminiClient?: GeminiClientLike;
  skipRemoteVision?: boolean;
  disableRateLimit?: boolean;
}

function isAllowedCorsOrigin(origin: string, allowedOrigins: string[]): boolean {
  if (allowedOrigins.includes(origin)) return true;
  try {
    const parsed = new URL(origin);
    if (parsed.protocol === "https:" && parsed.hostname.endsWith(".run.app")) {
      return true;
    }
    const appUrl = process.env.APP_URL?.trim();
    if (appUrl && appUrl !== "MY_APP_URL" && parsed.origin === new URL(appUrl).origin) {
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

function createRateLimiter(maxRequests: number, windowMs: number, disabled = false) {
  const buckets = new Map<string, { count: number; resetAt: number }>();
  return (req: Request, res: Response, next: NextFunction): void => {
    if (disabled || process.env.NODE_ENV === "test") {
      next();
      return;
    }
    const now = Date.now();
    const key = req.ip || req.socket.remoteAddress || "unknown";
    let bucket = buckets.get(key);
    if (!bucket || now >= bucket.resetAt) {
      bucket = { count: 0, resetAt: now + windowMs };
      buckets.set(key, bucket);
    }
    bucket.count += 1;
    if (buckets.size > 2000) {
      for (const [k, b] of buckets.entries()) {
        if (now >= b.resetAt) buckets.delete(k);
      }
    }
    if (bucket.count > maxRequests) {
      res.status(429).json({ error: "Too many requests. Please wait briefly and try again." });
      return;
    }
    next();
  };
}

export function createApp(deps: AppDependencies = {}) {
  const db = deps.db ?? createDatabase();
  const ragIndex = deps.ragIndex ?? new ClinicalRagIndex();
  const app = express();
  app.disable("x-powered-by");

  const authRateLimit = createRateLimiter(40, 5 * 60 * 1000, deps.disableRateLimit);
  const inferenceRateLimit = createRateLimiter(60, 5 * 60 * 1000, deps.disableRateLimit);

  const allowedOrigins = (process.env.CORS_ORIGIN ?? "http://localhost:3000")
    .split(",")
    .map((o) => o.trim())
    .filter(Boolean);

  app.use((req: Request, res: Response, next: NextFunction) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Referrer-Policy", "no-referrer");
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
    res.setHeader("X-DNS-Prefetch-Control", "off");
    res.setHeader("X-Permitted-Cross-Domain-Policies", "none");

    const origin = req.headers.origin;
    if (origin && isAllowedCorsOrigin(origin, allowedOrigins)) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Vary", "Origin");
      res.setHeader("Access-Control-Allow-Credentials", "true");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    }
    if (req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
  });

  app.use(express.json({ limit: "2mb" }));

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: MAX_UPLOAD_BYTES },
  });

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({
      status: "ok",
      service: "NeuroScan AI API",
      disclaimer: "Clinical decision-support prototype; not a standalone medical diagnosis.",
    });
  });

  // --- Authentication & Role Verification Routes ---
  app.post("/api/auth/register", authRateLimit, async (req: Request, res: Response) => {
    try {
      const {
        email,
        password,
        fullName,
        requestedRole,
        medicalLicense,
        specialty,
        verificationCode,
      } = req.body ?? {};
      if (
        typeof email !== "string" ||
        !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim()) ||
        email.trim().length > 160 ||
        typeof password !== "string" ||
        password.length < 8 ||
        password.length > 128
      ) {
        res.status(400).json({
          error: "Valid email and password (8 to 128 characters) are required.",
        });
        return;
      }
      if (typeof fullName !== "string" || fullName.trim().length < 2 || fullName.trim().length > 100) {
        res.status(400).json({ error: "Full name (2 to 100 characters) is required." });
        return;
      }

      const normalizedEmail = email.trim().toLowerCase();
      const existing = db.prepare("SELECT id FROM users WHERE email = ?").get(normalizedEmail);
      if (existing) {
        res.status(409).json({ error: "An account with this email already exists." });
        return;
      }

      let role: UserRole = "standard";
      let verifiedLicense: string | null = null;
      let verifiedSpecialty: string | null = null;

      if (requestedRole === "doctor") {
        if (typeof medicalLicense !== "string" || !isValidMedicalLicense(medicalLicense)) {
          res.status(400).json({
            error: "Clinician registration requires a valid medical license ID (e.g. MD-48291 or NPI-928471).",
          });
          return;
        }
        const requiredCode = process.env.CLINICIAN_VERIFICATION_CODE?.trim();
        if (requiredCode && verificationCode !== requiredCode) {
          res.status(403).json({
            error: "Clinician registration requires a valid institutional verification code.",
          });
          return;
        }
        role = "doctor";
        verifiedLicense = medicalLicense.trim().toUpperCase();
        verifiedSpecialty =
          typeof specialty === "string" && specialty.trim()
            ? specialty.trim().slice(0, 80)
            : "Neuroradiology";
      } else if (requestedRole === "unverified") {
        role = "unverified";
      }

      const user: UserRecord = {
        id: crypto.randomUUID(),
        email: normalizedEmail,
        full_name: fullName.trim(),
        password_hash: await hashPassword(password),
        role,
        medical_license: verifiedLicense,
        specialty: verifiedSpecialty,
        created_at: new Date().toISOString(),
      };

      db.prepare(
        `INSERT INTO users (id, email, full_name, password_hash, role, medical_license, specialty, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        user.id,
        user.email,
        user.full_name,
        user.password_hash,
        user.role,
        user.medical_license,
        user.specialty,
        user.created_at
      );

      const tokens = issueTokenPair(db, user);
      writeAuditLog(db, {
        userId: user.id,
        userRole: user.role,
        action: "USER_REGISTER",
        resource: "/api/auth/register",
        statusCode: 201,
      });

      res.status(201).json({
        user: {
          id: user.id,
          email: user.email,
          fullName: user.full_name,
          role: user.role,
          medicalLicense: user.medical_license,
          specialty: user.specialty,
        },
        ...tokens,
      });
    } catch {
      res.status(500).json({ error: "Unable to complete registration." });
    }
  });

  app.post("/api/auth/login", authRateLimit, async (req: Request, res: Response) => {
    try {
      const { email, password } = req.body ?? {};
      if (
        typeof email !== "string" ||
        typeof password !== "string" ||
        password.length === 0 ||
        password.length > 128
      ) {
        res.status(400).json({ error: "Valid email and password (max 128 characters) are required." });
        return;
      }

      const user = db
        .prepare("SELECT * FROM users WHERE email = ?")
        .get(email.trim().toLowerCase()) as UserRecord | undefined;

      if (!user || !(await comparePassword(password, user.password_hash))) {
        writeAuditLog(db, {
          userId: user?.id ?? null,
          userRole: user?.role ?? null,
          action: "LOGIN_FAILED",
          resource: "/api/auth/login",
          statusCode: 401,
        });
        res.status(401).json({ error: "Invalid email or password." });
        return;
      }

      db.prepare("DELETE FROM refresh_tokens WHERE expires_at < ?").run(new Date().toISOString());
      const tokens = issueTokenPair(db, user);
      writeAuditLog(db, {
        userId: user.id,
        userRole: user.role,
        action: "USER_LOGIN",
        resource: "/api/auth/login",
        statusCode: 200,
      });

      res.json({
        user: {
          id: user.id,
          email: user.email,
          fullName: user.full_name,
          role: user.role,
          medicalLicense: user.medical_license,
          specialty: user.specialty,
        },
        ...tokens,
      });
    } catch {
      res.status(500).json({ error: "Unable to authenticate at this time." });
    }
  });

  app.post("/api/auth/demo-session", authRateLimit, async (req: Request, res: Response) => {
    try {
      const requestedRole = req.body?.role === "standard" ? "standard" : "doctor";
      const demoEmail =
        requestedRole === "doctor"
          ? "elena.vance@neuroscan.example"
          : "alex.rivera@neuroscan.example";

      let user = db
        .prepare("SELECT * FROM users WHERE email = ?")
        .get(demoEmail) as UserRecord | undefined;

      if (!user) {
        const ephemeralSecret = crypto.randomBytes(24).toString("hex");
        user = {
          id: crypto.randomUUID(),
          email: demoEmail,
          full_name:
            requestedRole === "doctor"
              ? "Dr. Elena Vance, MD"
              : "Alex Rivera (Standard Reviewer)",
          password_hash: await hashPassword(ephemeralSecret),
          role: requestedRole,
          medical_license: requestedRole === "doctor" ? "MD-48291" : null,
          specialty: requestedRole === "doctor" ? "Neuroradiology" : null,
          created_at: new Date().toISOString(),
        };
        db.prepare(
          `INSERT INTO users (id, email, full_name, password_hash, role, medical_license, specialty, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          user.id,
          user.email,
          user.full_name,
          user.password_hash,
          user.role,
          user.medical_license,
          user.specialty,
          user.created_at
        );
      }

      const tokens = issueTokenPair(db, user);
      writeAuditLog(db, {
        userId: user.id,
        userRole: user.role,
        action: "DEMO_SESSION_ISSUED",
        resource: "/api/auth/demo-session",
        statusCode: 200,
      });

      res.json({
        user: {
          id: user.id,
          email: user.email,
          fullName: user.full_name,
          role: user.role,
          medicalLicense: user.medical_license,
          specialty: user.specialty,
        },
        ...tokens,
      });
    } catch {
      res.status(500).json({ error: "Failed to issue demo session." });
    }
  });

  app.post("/api/auth/refresh", (req: Request, res: Response) => {
    const refreshToken = req.body?.refreshToken;
    if (typeof refreshToken !== "string") {
      res.status(400).json({ error: "Refresh token is required." });
      return;
    }
    const payload = verifyRefreshToken(refreshToken);
    if (!payload || !payload.jti) {
      res.status(401).json({ error: "Invalid refresh token." });
      return;
    }
    const stored = db
      .prepare("SELECT revoked FROM refresh_tokens WHERE token_id = ?")
      .get(payload.jti) as { revoked: number } | undefined;

    if (!stored || stored.revoked === 1) {
      res.status(401).json({ error: "Refresh token has been revoked." });
      return;
    }

    const user = db.prepare("SELECT * FROM users WHERE id = ?").get(payload.sub) as
      | UserRecord
      | undefined;
    if (!user) {
      res.status(401).json({ error: "User account not found." });
      return;
    }

    db.prepare("UPDATE refresh_tokens SET revoked = 1 WHERE token_id = ?").run(payload.jti);
    const tokens = issueTokenPair(db, user);
    res.json(tokens);
  });

  app.post("/api/auth/logout", (req: Request, res: Response) => {
    const refreshToken = req.body?.refreshToken;
    if (typeof refreshToken === "string") {
      const payload = verifyRefreshToken(refreshToken);
      if (payload?.jti) {
        db.prepare("UPDATE refresh_tokens SET revoked = 1 WHERE token_id = ?").run(payload.jti);
      }
    }
    res.json({ ok: true });
  });

  app.get("/api/auth/me", requireAuth(db), (req: AuthenticatedRequest, res: Response) => {
    res.json({
      user: {
        id: req.user!.sub,
        email: req.user!.email,
        fullName: req.user!.fullName,
        role: req.user!.role,
        medicalLicense: req.user!.medicalLicense,
        specialty: req.user!.specialty,
      },
    });
  });

  // --- Scan Upload, Preprocessing, Classification & Grad-CAM Endpoint ---
  app.post(
    "/api/scans/analyze",
    inferenceRateLimit,
    optionalAuth,
    upload.single("scan"),
    async (req: AuthenticatedRequest, res: Response) => {
      try {
        if (!req.file) {
          res.status(400).json({ error: "Please upload a brain scan image (PNG, JPEG, or WebP)." });
          return;
        }

        const validation = validateImageMagicBytes(req.file.buffer, req.file.mimetype);
        if (!validation.valid) {
          res.status(400).json({ error: validation.reason });
          return;
        }

        const rawModality = typeof req.body?.modality === "string" ? req.body.modality.trim() : "brain_mri";
        const modality = ["brain_mri", "chest_xray", "custom_scan"].includes(rawModality)
          ? rawModality
          : "brain_mri";

        const rawNotes = typeof req.body?.clinicalNotes === "string" ? req.body.clinicalNotes.trim() : "";
        const clinicalNotes = rawNotes ? rawNotes.slice(0, 1200) : null;
        const sequenceHint =
          typeof req.body?.sequenceHint === "string" ? req.body.sequenceHint.trim().slice(0, 64) : "auto_detect";

        const analysis = await analyzeMedicalScan(
          req.file.buffer,
          req.file.originalname,
          modality,
          { skipRemoteVision: deps.skipRemoteVision, sequenceHint }
        );

        const scanId = crypto.randomUUID();
        const createdAt = new Date().toISOString();

        db.prepare(
          `INSERT INTO scans (
            id, user_id, original_filename, modality, predicted_class, confidence,
            probabilities_json, gradcam_summary_json, original_image_b64, clahe_image_b64,
            gradcam_image_b64, clinical_notes, inference_ms, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          scanId,
          req.user?.sub ?? null,
          analysis.sanitizedFilename,
          modality,
          analysis.predictedClass,
          analysis.confidence,
          JSON.stringify(analysis.probabilities),
          JSON.stringify(analysis.gradcamSummary),
          analysis.originalImageB64,
          analysis.claheImageB64,
          analysis.gradcamImageB64,
          clinicalNotes,
          analysis.inferenceMs,
          createdAt
        );

        writeAuditLog(db, {
          userId: req.user?.sub ?? null,
          userRole: req.user?.role ?? "anonymous",
          action: "SCAN_ANALYZED",
          resource: `/api/scans/${scanId}`,
          statusCode: 200,
          detail: `${analysis.predictedClass} (${(analysis.confidence * 100).toFixed(1)}%)`,
        });

        res.json({
          id: scanId,
          filename: analysis.sanitizedFilename,
          modality,
          predictedClass: analysis.predictedClass,
          confidence: analysis.confidence,
          probabilities: analysis.probabilities,
          gradcamSummary: analysis.gradcamSummary,
          originalImageDataUrl: `data:image/png;base64,${analysis.originalImageB64}`,
          claheImageDataUrl: `data:image/png;base64,${analysis.claheImageB64}`,
          gradcamImageDataUrl: `data:image/png;base64,${analysis.gradcamImageB64}`,
          clinicalNotes,
          inferenceMs: analysis.inferenceMs,
          createdAt,
          disclaimer:
            "Clinical Decision Support Prototype: Automated predictions and Grad-CAM heatmaps require board-certified radiologist verification and are not a standalone medical diagnosis.",
        });
      } catch (error) {
        if (error instanceof multer.MulterError && error.code === "LIMIT_FILE_SIZE") {
          res.status(413).json({ error: "Scan file exceeds the 10 MB upload limit." });
          return;
        }
        res.status(500).json({ error: "Failed to analyze uploaded scan image." });
      }
    }
  );

  // --- Doctor-Only Diagnostic Chat (Strict RBAC: 401/403) ---
  app.post(
    "/api/chat/diagnose",
    inferenceRateLimit,
    requireDoctor(db),
    async (req: AuthenticatedRequest, res: Response) => {
      try {
        const { scanId, message, clinicalNotes } = req.body ?? {};
        if (typeof scanId !== "string" || !scanId.trim()) {
          res.status(400).json({ error: "A valid scanId is required." });
          return;
        }
        if (typeof message !== "string" || !message.trim()) {
          res.status(400).json({ error: "Diagnostic prompt message cannot be empty." });
          return;
        }

        const scan = db.prepare("SELECT * FROM scans WHERE id = ?").get(scanId.trim()) as
          | ScanRecord
          | undefined;
        if (!scan) {
          res.status(404).json({ error: "Scan record not found." });
          return;
        }

        const effectiveNotes =
          typeof clinicalNotes === "string" && clinicalNotes.trim()
            ? clinicalNotes.trim().slice(0, 1200)
            : scan.clinical_notes;

        if (typeof clinicalNotes === "string" && clinicalNotes.trim() !== (scan.clinical_notes ?? "")) {
          db.prepare("UPDATE scans SET clinical_notes = ? WHERE id = ?").run(
            effectiveNotes,
            scan.id
          );
        }

        const historyRows = db
          .prepare(
            "SELECT role, content FROM chat_messages WHERE scan_id = ? ORDER BY created_at ASC"
          )
          .all(scan.id) as Array<{ role: "user" | "assistant"; content: string }>;

        const probabilities = JSON.parse(scan.probabilities_json) as Record<string, number>;
        const gradcamSummary = JSON.parse(scan.gradcam_summary_json);
        const ragSnippets = ragIndex.retrieve(
          scan.predicted_class,
          gradcamSummary.summary_text ?? "",
          message.trim(),
          4
        );

        const result = await generateDoctorDiagnosticReply(
          {
            predictedClass: scan.predicted_class,
            confidence: scan.confidence,
            probabilities,
            modality: scan.modality,
            gradcamSummary,
            clinicalNotes: effectiveNotes,
            ragSnippets,
            history: historyRows,
            doctorPrompt: message.trim(),
          },
          deps.geminiClient
        );

        const now = new Date().toISOString();
        const userMsgId = crypto.randomUUID();
        const assistantMsgId = crypto.randomUUID();

        db.prepare(
          `INSERT INTO chat_messages (id, scan_id, user_id, role, content, citations_json, created_at)
           VALUES (?, ?, ?, 'user', ?, NULL, ?)`
        ).run(userMsgId, scan.id, req.user!.sub, message.trim(), now);

        db.prepare(
          `INSERT INTO chat_messages (id, scan_id, user_id, role, content, citations_json, created_at)
           VALUES (?, ?, ?, 'assistant', ?, ?, ?)`
        ).run(
          assistantMsgId,
          scan.id,
          req.user!.sub,
          result.reply,
          JSON.stringify(result.citations),
          new Date(Date.now() + 1).toISOString()
        );

        writeAuditLog(db, {
          userId: req.user!.sub,
          userRole: req.user!.role,
          action: "DOCTOR_CDS_CHAT",
          resource: `/api/scans/${scan.id}/chat`,
          statusCode: 200,
          detail: `Model=${result.model}; Citations=${result.citations.map((c) => c.id).join(",")}`,
        });

        res.json({
          scanId: scan.id,
          messageId: assistantMsgId,
          reply: result.reply,
          citations: result.citations,
          ragSnippets: ragSnippets.map((s) => ({
            id: s.id,
            title: s.title,
            source: s.source,
            score: s.score,
          })),
          model: result.model,
        });
      } catch (error) {
        const msg = error instanceof Error ? error.message : "Diagnostic AI service error.";
        const statusCode = msg.includes("GEMINI_API_KEY") ? 503 : 502;
        res.status(statusCode).json({ error: msg });
      }
    }
  );

  // --- Doctor-Only Case History & Audit Endpoints ---
  app.get("/api/scans", requireDoctor(db), (_req: AuthenticatedRequest, res: Response) => {
    try {
      const rows = db
        .prepare(
          `SELECT id, original_filename, modality, predicted_class, confidence,
                  probabilities_json, gradcam_summary_json, clinical_notes, inference_ms, created_at
           FROM scans ORDER BY created_at DESC LIMIT 30`
        )
        .all() as Array<Omit<ScanRecord, "original_image_b64" | "clahe_image_b64" | "gradcam_image_b64" | "user_id">>;

      res.json({
        scans: rows.map((row) => ({
          id: row.id,
          filename: row.original_filename,
          modality: row.modality,
          predictedClass: row.predicted_class,
          confidence: row.confidence,
          probabilities: JSON.parse(row.probabilities_json),
          gradcamSummary: JSON.parse(row.gradcam_summary_json),
          clinicalNotes: row.clinical_notes,
          inferenceMs: row.inference_ms,
          createdAt: row.created_at,
        })),
      });
    } catch {
      res.status(500).json({ error: "Failed to load scan records." });
    }
  });

  app.get("/api/scans/:id", requireDoctor(db), (req: AuthenticatedRequest, res: Response) => {
    try {
      const scanId = typeof req.params.id === "string" ? req.params.id.trim() : "";
      if (!scanId || scanId.length > 64) {
        res.status(400).json({ error: "Invalid scan identifier." });
        return;
      }

      const scan = db.prepare("SELECT * FROM scans WHERE id = ?").get(scanId) as
        | ScanRecord
        | undefined;
      if (!scan) {
        res.status(404).json({ error: "Scan not found." });
        return;
      }
      const messages = db
        .prepare("SELECT * FROM chat_messages WHERE scan_id = ? ORDER BY created_at ASC")
        .all(scan.id) as unknown as ChatMessageRecord[];

      res.json({
        scan: {
          id: scan.id,
          filename: scan.original_filename,
          modality: scan.modality,
          predictedClass: scan.predicted_class,
          confidence: scan.confidence,
          probabilities: JSON.parse(scan.probabilities_json),
          gradcamSummary: JSON.parse(scan.gradcam_summary_json),
          originalImageDataUrl: `data:image/png;base64,${scan.original_image_b64}`,
          claheImageDataUrl: `data:image/png;base64,${scan.clahe_image_b64}`,
          gradcamImageDataUrl: `data:image/png;base64,${scan.gradcam_image_b64}`,
          clinicalNotes: scan.clinical_notes,
          inferenceMs: scan.inference_ms,
          createdAt: scan.created_at,
        },
        messages: messages.map((m) => ({
          id: m.id,
          role: m.role,
          content: m.content,
          citations: m.citations_json ? JSON.parse(m.citations_json) : [],
          createdAt: m.created_at,
        })),
      });
    } catch {
      res.status(500).json({ error: "Failed to load scan case details." });
    }
  });

  app.get("/api/audit/logs", requireDoctor(db), (_req: AuthenticatedRequest, res: Response) => {
    try {
      const logs = db
        .prepare("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT 50")
        .all();
      res.json({ logs });
    } catch {
      res.status(500).json({ error: "Failed to load audit logs." });
    }
  });

  // Ensure unmatched /api/* paths return JSON 404 instead of falling through to SPA index.html
  app.use("/api", (_req: Request, res: Response) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  // Multer, JSON parse & global error sanitizer (no stack traces leaked)
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (res.headersSent) {
      next(err);
      return;
    }
    if (err instanceof multer.MulterError) {
      const status = err.code === "LIMIT_FILE_SIZE" ? 413 : 400;
      const message =
        err.code === "LIMIT_FILE_SIZE"
          ? "Uploaded file exceeds 10 MB limit."
          : `Upload error: ${err.message}`;
      res.status(status).json({ error: message });
      return;
    }
    if (err instanceof SyntaxError && "body" in err) {
      res.status(400).json({ error: "Malformed JSON request body." });
      return;
    }
    res.status(500).json({ error: "Unexpected server error." });
  });

  return { app, db, ragIndex };
}
