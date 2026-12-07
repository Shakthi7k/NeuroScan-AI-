import crypto from "node:crypto";
import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import type { Request, Response, NextFunction } from "express";
import type { DatabaseSync } from "node:sqlite";
import type { UserRecord, UserRole } from "./db.ts";
import { writeAuditLog } from "./db.ts";

export interface AuthPayload {
  sub: string;
  email: string;
  fullName: string;
  role: UserRole;
  medicalLicense: string | null;
  specialty: string | null;
  type: "access" | "refresh";
  jti?: string;
}

export interface AuthenticatedRequest extends Request {
  user?: AuthPayload;
}

const EPHEMERAL_ACCESS_SECRET = crypto.randomBytes(32).toString("hex");
const EPHEMERAL_REFRESH_SECRET = crypto.randomBytes(32).toString("hex");

function getAccessSecret(): string {
  return process.env.JWT_ACCESS_SECRET?.trim() || EPHEMERAL_ACCESS_SECRET;
}

function getRefreshSecret(): string {
  return process.env.JWT_REFRESH_SECRET?.trim() || EPHEMERAL_REFRESH_SECRET;
}

export function isValidMedicalLicense(license: string): boolean {
  return /^[A-Z]{2,5}-\d{4,10}$/i.test(license.trim());
}

export function issueTokenPair(
  db: DatabaseSync,
  user: UserRecord
): { accessToken: string; refreshToken: string } {
  const accessPayload: AuthPayload = {
    sub: user.id,
    email: user.email,
    fullName: user.full_name,
    role: user.role,
    medicalLicense: user.medical_license,
    specialty: user.specialty,
    type: "access",
  };

  const refreshId = crypto.randomUUID();
  const refreshPayload: AuthPayload = {
    ...accessPayload,
    type: "refresh",
    jti: refreshId,
  };

  const accessToken = jwt.sign(accessPayload, getAccessSecret(), {
    expiresIn: "15m",
    algorithm: "HS256",
  });
  const refreshToken = jwt.sign(refreshPayload, getRefreshSecret(), {
    expiresIn: "7d",
    algorithm: "HS256",
  });

  const expiresAt = new Date(Date.now() + 7 * 24 * 60 * 60 * 1000).toISOString();
  db.prepare(
    "INSERT INTO refresh_tokens (token_id, user_id, expires_at, revoked) VALUES (?, ?, ?, 0)"
  ).run(refreshId, user.id, expiresAt);

  return { accessToken, refreshToken };
}

export function verifyAccessToken(token: string): AuthPayload | null {
  try {
    const decoded = jwt.verify(token, getAccessSecret(), { algorithms: ["HS256"] }) as AuthPayload;
    if (decoded.type !== "access") return null;
    return decoded;
  } catch {
    return null;
  }
}

export function verifyRefreshToken(token: string): AuthPayload | null {
  try {
    const decoded = jwt.verify(token, getRefreshSecret(), { algorithms: ["HS256"] }) as AuthPayload;
    if (decoded.type !== "refresh" || !decoded.jti) return null;
    return decoded;
  } catch {
    return null;
  }
}

export function extractBearerToken(req: Request): string | null {
  const header = req.headers.authorization;
  if (!header || !header.startsWith("Bearer ")) return null;
  const token = header.slice(7).trim();
  return token.length > 0 ? token : null;
}

export function optionalAuth(req: AuthenticatedRequest, _res: Response, next: NextFunction): void {
  const token = extractBearerToken(req);
  if (token) {
    const payload = verifyAccessToken(token);
    if (payload) {
      req.user = payload;
    }
  }
  next();
}

export function requireAuth(db: DatabaseSync) {
  return (req: AuthenticatedRequest, res: Response, next: NextFunction): void => {
    const token = extractBearerToken(req);
    if (!token) {
      writeAuditLog(db, {
        userId: null,
        userRole: null,
        action: "AUTH_DENIED",
        resource: req.path,
        statusCode: 401,
        detail: "Missing bearer token",
      });
      res.status(401).json({ error: "Authentication required. Please sign in." });
      return;
    }

    const payload = verifyAccessToken(token);
    if (!payload) {
      writeAuditLog(db, {
        userId: null,
        userRole: null,
        action: "AUTH_DENIED",
        resource: req.path,
        statusCode: 401,
        detail: "Invalid or expired access token",
      });
      res.status(401).json({ error: "Invalid or expired session token." });
      return;
    }

    req.user = payload;
    next();
  };
}

export function requireDoctor(db: DatabaseSync) {
  const authGuard = requireAuth(db);
  return (req: AuthenticatedRequest, res: Response, next: NextFunction): void => {
    authGuard(req, res, () => {
      if (!req.user || req.user.role !== "doctor") {
        writeAuditLog(db, {
          userId: req.user?.sub ?? null,
          userRole: req.user?.role ?? null,
          action: "RBAC_FORBIDDEN",
          resource: req.path,
          statusCode: 403,
          detail: "Non-doctor attempted access to doctor-only clinical endpoint",
        });
        res.status(403).json({
          error:
            "Forbidden: Doctor-only access required. Verify a clinician role with medical license credentials to use Clinical Decision Support.",
        });
        return;
      }
      next();
    });
  };
}

export async function hashPassword(plain: string): Promise<string> {
  return bcrypt.hash(plain, 10);
}

export async function comparePassword(plain: string, hash: string): Promise<boolean> {
  return bcrypt.compare(plain, hash);
}
