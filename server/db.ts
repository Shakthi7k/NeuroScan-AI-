import { DatabaseSync } from "node:sqlite";
import fs from "node:fs";
import path from "node:path";

export type UserRole = "doctor" | "standard" | "unverified";

export interface UserRecord {
  id: string;
  email: string;
  full_name: string;
  password_hash: string;
  role: UserRole;
  medical_license: string | null;
  specialty: string | null;
  created_at: string;
}

export interface ScanRecord {
  id: string;
  user_id: string | null;
  original_filename: string;
  modality: string;
  predicted_class: string;
  confidence: number;
  probabilities_json: string;
  gradcam_summary_json: string;
  original_image_b64: string;
  clahe_image_b64: string;
  gradcam_image_b64: string;
  clinical_notes: string | null;
  inference_ms: number;
  created_at: string;
}

export interface ChatMessageRecord {
  id: string;
  scan_id: string;
  user_id: string;
  role: "user" | "assistant";
  content: string;
  citations_json: string | null;
  created_at: string;
}

export interface AuditLogRecord {
  id: string;
  user_id: string | null;
  user_role: string | null;
  action: string;
  resource: string;
  status_code: number;
  detail: string | null;
  created_at: string;
}

export function createDatabase(dbPath?: string): DatabaseSync {
  const resolvedPath =
    dbPath ?? process.env.NEUROSCAN_DB_PATH ?? path.resolve(process.cwd(), "data", "neuroscan.db");

  if (resolvedPath !== ":memory:") {
    fs.mkdirSync(path.dirname(resolvedPath), { recursive: true });
  }

  const db = new DatabaseSync(resolvedPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      email TEXT UNIQUE NOT NULL,
      full_name TEXT NOT NULL,
      password_hash TEXT NOT NULL,
      role TEXT NOT NULL CHECK(role IN ('doctor', 'standard', 'unverified')),
      medical_license TEXT,
      specialty TEXT,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS refresh_tokens (
      token_id TEXT PRIMARY KEY,
      user_id TEXT NOT NULL,
      expires_at TEXT NOT NULL,
      revoked INTEGER NOT NULL DEFAULT 0,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS scans (
      id TEXT PRIMARY KEY,
      user_id TEXT,
      original_filename TEXT NOT NULL,
      modality TEXT NOT NULL,
      predicted_class TEXT NOT NULL,
      confidence REAL NOT NULL,
      probabilities_json TEXT NOT NULL,
      gradcam_summary_json TEXT NOT NULL,
      original_image_b64 TEXT NOT NULL,
      clahe_image_b64 TEXT NOT NULL,
      gradcam_image_b64 TEXT NOT NULL,
      clinical_notes TEXT,
      inference_ms INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
    );

    CREATE TABLE IF NOT EXISTS chat_messages (
      id TEXT PRIMARY KEY,
      scan_id TEXT NOT NULL,
      user_id TEXT NOT NULL,
      role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
      content TEXT NOT NULL,
      citations_json TEXT,
      created_at TEXT NOT NULL,
      FOREIGN KEY (scan_id) REFERENCES scans(id) ON DELETE CASCADE,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS audit_logs (
      id TEXT PRIMARY KEY,
      user_id TEXT,
      user_role TEXT,
      action TEXT NOT NULL,
      resource TEXT NOT NULL,
      status_code INTEGER NOT NULL,
      detail TEXT,
      created_at TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_scans_created_at ON scans(created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_chat_messages_scan_created ON chat_messages(scan_id, created_at ASC);
    CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user ON refresh_tokens(user_id);
    CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON audit_logs(created_at DESC);
  `);

  return db;
}

export function writeAuditLog(
  db: DatabaseSync,
  entry: {
    userId: string | null;
    userRole: string | null;
    action: string;
    resource: string;
    statusCode: number;
    detail?: string;
  }
): void {
  const stmt = db.prepare(`
    INSERT INTO audit_logs (id, user_id, user_role, action, resource, status_code, detail, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `);
  stmt.run(
    crypto.randomUUID(),
    entry.userId,
    entry.userRole,
    entry.action,
    entry.resource,
    entry.statusCode,
    entry.detail ?? null,
    new Date().toISOString()
  );
}
