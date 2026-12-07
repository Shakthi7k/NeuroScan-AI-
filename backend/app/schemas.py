"""Pydantic v2 request and response schemas for NeuroScan AI FastAPI backend."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

UserRole = Literal["doctor", "standard", "unverified"]
TumorClass = Literal["glioma", "meningioma", "pituitary", "notumor"]
ScanModality = Literal["brain_mri", "chest_xray", "custom_scan"]


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=120)
    requested_role: UserRole = "standard"
    medical_license: Optional[str] = None
    specialty: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class UserPublic(BaseModel):
    id: str
    email: str
    full_name: str
    role: UserRole
    medical_license: Optional[str] = None
    specialty: Optional[str] = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserPublic


class GradCamSummarySchema(BaseModel):
    dominant_region: str
    laterality: str
    anatomical_zone: str
    peak_coordinates_norm: Dict[str, float]
    peak_activation: float
    high_salience_coverage_pct: float
    summary_text: str


class ScanAnalyzeResponse(BaseModel):
    id: str
    filename: str
    modality: ScanModality
    predicted_class: TumorClass
    confidence: float
    probabilities: Dict[str, float]
    gradcam_summary: GradCamSummarySchema
    clahe_image_b64: str
    gradcam_image_b64: str
    disclaimer: str


class DiagnosticChatRequest(BaseModel):
    scan_id: str
    message: str = Field(..., min_length=1, max_length=2000)
    clinical_notes: Optional[str] = Field(default=None, max_length=1200)


class CitationSchema(BaseModel):
    id: str
    title: str
    source: str


class DiagnosticChatResponse(BaseModel):
    scan_id: str
    reply: str
    citations: List[CitationSchema]
    model: str
