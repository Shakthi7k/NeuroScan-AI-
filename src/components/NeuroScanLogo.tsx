import React from "react";

interface NeuroScanLogoProps {
  className?: string;
}

export const NeuroScanLogo: React.FC<NeuroScanLogoProps> = ({ className = "w-8 h-8" }) => {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="neuroscan-mark-bg" x1="2" y1="2" x2="30" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0369A1" />
          <stop offset="100%" stopColor="#0284C7" />
        </linearGradient>
      </defs>
      {/* Precision PACS Frame */}
      <rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="url(#neuroscan-mark-bg)" />
      <rect
        x="2"
        y="2"
        width="28"
        height="28"
        rx="7"
        stroke="rgba(255,255,255,0.22)"
        strokeWidth="1"
      />
      {/* Calibrated Scan Reticle Corners */}
      <path
        d="M7.5 10.5V8.5C7.5 7.95 7.95 7.5 8.5 7.5H10.5M21.5 7.5H23.5C24.05 7.5 24.5 7.95 24.5 8.5V10.5M24.5 21.5V23.5C24.5 24.05 24.05 24.5 23.5 24.5H21.5M10.5 24.5H8.5C7.95 24.5 7.5 24.05 7.5 23.5V21.5"
        stroke="#BAE6FD"
        strokeWidth="1.2"
        strokeLinecap="round"
        opacity="0.85"
      />
      {/* Bilateral Cerebral Silhouette & Midsagittal Axis */}
      <path
        d="M15.2 9.4C12.2 9.6 9.8 12.1 9.8 15.6C9.8 18.9 11.7 21.7 14.8 22.3C15.1 22.35 15.3 22.1 15.3 21.8V9.9C15.3 9.6 15.28 9.4 15.2 9.4Z"
        stroke="#FFFFFF"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M16.8 9.4C19.8 9.6 22.2 12.1 22.2 15.6C22.2 18.9 20.3 21.7 17.2 22.3C16.9 22.35 16.7 22.1 16.7 21.8V9.9C16.7 9.6 16.72 9.4 16.8 9.4Z"
        stroke="#FFFFFF"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Cortical Gyri & Focal Localization Node */}
      <path
        d="M12.2 14.3C12.9 14.1 13.7 14.5 14 15.2M19.8 14.3C19.1 14.1 18.3 14.5 18 15.2M12.4 18.2C13.2 18.4 14 18.0 14.3 17.4"
        stroke="#E0F2FE"
        strokeWidth="1.2"
        strokeLinecap="round"
      />
      <circle cx="19.2" cy="17.8" r="1.9" fill="#38BDF8" stroke="#FFFFFF" strokeWidth="1" />
    </svg>
  );
};
