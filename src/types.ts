export type UserRole = "doctor" | "standard" | "unverified";
export type TumorClass = "glioma" | "meningioma" | "pituitary" | "notumor";
export type ScanModality = "brain_mri" | "chest_xray" | "custom_scan";
export type ScanSequenceHint = "auto_detect" | "t1_ce_axial" | "t1_ce_sellar" | "t2_flair";
export type AppSection = "overview" | "workbench" | "history" | "architecture";

export interface AuthUser {
  id: string;
  email: string;
  fullName: string;
  role: UserRole;
  medicalLicense: string | null;
  specialty: string | null;
}

export interface GradCamSummary {
  dominant_region: string;
  laterality: string;
  anatomical_zone: string;
  anatomic_compartment?: string;
  radiologic_features?: string[];
  calibration_note?: string;
  peak_coordinates_norm: { x: number; y: number };
  lesion_radius_norm?: number;
  peak_activation: number;
  high_salience_coverage_pct: number;
  crop_bbox: { xMin: number; yMin: number; xMax: number; yMax: number };
  summary_text: string;
}

export interface ScanAnalysis {
  id: string;
  filename: string;
  modality: ScanModality;
  predictedClass: TumorClass;
  confidence: number;
  probabilities: Record<TumorClass, number>;
  gradcamSummary: GradCamSummary;
  originalImageDataUrl: string;
  claheImageDataUrl: string;
  gradcamImageDataUrl: string;
  clinicalNotes: string | null;
  inferenceMs: number;
  createdAt: string;
  disclaimer?: string;
}

export interface ScanSummaryItem {
  id: string;
  filename: string;
  modality: ScanModality;
  predictedClass: TumorClass;
  confidence: number;
  probabilities: Record<TumorClass, number>;
  gradcamSummary: GradCamSummary;
  clinicalNotes: string | null;
  inferenceMs: number;
  createdAt: string;
}

export interface ClinicalCitation {
  id: string;
  title: string;
  source: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: ClinicalCitation[];
  createdAt: string;
}

export interface AuditLogEntry {
  id: string;
  user_id: string | null;
  user_role: string | null;
  action: string;
  resource: string;
  status_code: number;
  detail: string | null;
  created_at: string;
}
