import React, { useState } from "react";
import { ArrowRight, ScanLine } from "lucide-react";
import type { AppSection, AuthUser } from "../types";

interface LandingSectionProps {
  onNavigate: (section: AppSection) => void;
  onOpenAuth: () => void;
  user: AuthUser | null;
}

const HERO_IMAGE = "/src/assets/images/hero_neuro_workstation_1796668960811.jpg";

export const LandingSection: React.FC<LandingSectionProps> = ({
  onNavigate,
  onOpenAuth,
  user,
}) => {
  const [heroImgFailed, setHeroImgFailed] = useState(false);

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-10 space-y-12">
      {/* Hero Split */}
      <section aria-labelledby="hero-heading" className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-6 flex flex-col justify-between bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-8">
          <div className="space-y-5">
            <p className="text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">
              Brain MRI Classification · Grad-CAM Explainability · Doctor-Only CDS
            </p>
            <h1
              id="hero-heading"
              className="text-3xl sm:text-4xl lg:text-[2.65rem] font-bold tracking-tight leading-[1.14] text-[#0B1526] dark:text-[#F1F5FA]"
            >
              Explainable Brain MRI Triage with Clinician-Gated Decision Support
            </h1>
            <p className="text-base leading-relaxed text-[#42546B] dark:text-[#9EB0C7] max-w-xl">
              Manual brain scan review faces heavy caseloads, inter-observer variability, and the risk of delayed subtle findings. NeuroScan AI pairs anatomical MRI preprocessing and Grad-CAM spatial heatmaps with a verified, doctor-only clinical decision support chat.
            </p>
          </div>

          <div className="pt-8 flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => onNavigate("workbench")}
              className="min-h-[44px] px-6 py-2.5 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white text-sm font-medium inline-flex items-center gap-2 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              <span>Open Scan Workbench</span>
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </button>
            {!user && (
              <button
                type="button"
                onClick={onOpenAuth}
                className="min-h-[44px] px-5 py-2.5 rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#131D2D] text-[#0B1526] dark:text-[#F1F5FA] hover:bg-[#EEF2F7] dark:hover:bg-[#1A2639] text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
              >
                Verify Clinician Role
              </button>
            )}
          </div>
        </div>

        <div className="lg:col-span-6 relative rounded-xl overflow-hidden border border-[#DCE4EE] dark:border-[#1C2738] bg-[#04070D] min-h-[300px]">
          {!heroImgFailed ? (
            <img
              src={HERO_IMAGE}
              alt="Neuroradiology diagnostic workstation displaying axial brain MRI slices on calibrated monitors"
              referrerPolicy="no-referrer"
              onError={() => setHeroImgFailed(true)}
              className="w-full h-full lg:h-full object-cover"
            />
          ) : (
            <div className="w-full h-full flex flex-col items-center justify-center p-8 text-center bg-gradient-to-br from-[#0D1420] to-[#04070D] text-slate-300">
              <ScanLine className="w-10 h-10 text-[#38BDF8] mb-3" aria-hidden="true" />
              <p className="text-sm font-medium">Neuroradiology Diagnostic Workstation</p>
            </div>
          )}
          {/* Subtle calibrated reticle corner marks */}
          <div aria-hidden="true" className="pointer-events-none absolute top-3 left-3 w-4 h-4 border-t border-l border-[#38BDF8]/60" />
          <div aria-hidden="true" className="pointer-events-none absolute top-3 right-3 w-4 h-4 border-t border-r border-[#38BDF8]/60" />
          <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#04070D]/95 via-[#04070D]/60 to-transparent p-6">
            <p className="text-xs font-mono text-slate-100">
              Primary Modality: T1+C / T2 / FLAIR Brain MRI · Configurable Custom X-Ray Dataset Support
            </p>
          </div>
        </div>
      </section>

      {/* 4-Class Modality Specification Strip */}
      <section aria-labelledby="classes-heading" className="border-t border-[#DCE4EE] dark:border-[#1C2738] pt-8">
        <div className="flex flex-wrap items-baseline justify-between gap-4 mb-6">
          <h2 id="classes-heading" className="text-xl font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Four-Class Intracranial Classification Scope
          </h2>
          <p className="text-xs font-mono text-[#52647A] dark:text-[#899CB5]">
            DenseNet-121 / EfficientNet-B3 · Contour Crop + CLAHE · Anatomically Safe Augmentations
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            {
              code: "01. Glioma",
              focus: "Intra-axial parenchymal mass",
              detail:
                "Evaluates irregular ring enhancement, central necrosis, and infiltrative T2/FLAIR peritumoral edema.",
            },
            {
              code: "02. Meningioma",
              focus: "Extra-axial dural-based mass",
              detail:
                "Assesses well-circumscribed dural convexity lesions, CSF cleft sign, and dural tail morphology.",
            },
            {
              code: "03. Pituitary",
              focus: "Sellar & parasellar region",
              detail:
                "Localizes sellar expansion and suprasellar extension toward the optic chiasm and cavernous sinus.",
            },
            {
              code: "04. No Tumor",
              focus: "Preserved cranial symmetry",
              detail:
                "Confirms symmetric hemispheres and ventricular caliber while reminding clinicians to inspect full 3D series.",
            },
          ].map((item) => (
            <div
              key={item.code}
              className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] hover:border-[#0284C7]/45 dark:hover:border-[#38BDF8]/45 transition-colors rounded-xl p-5 space-y-2"
            >
              <h3 className="text-base font-semibold text-[#0B1526] dark:text-[#F1F5FA]">{item.code}</h3>
              <p className="text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">{item.focus}</p>
              <p className="text-sm text-[#42546B] dark:text-[#9EB0C7] leading-relaxed">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
