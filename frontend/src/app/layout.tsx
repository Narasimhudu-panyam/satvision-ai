import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { SiteFrame } from "@/components/site-frame";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "SatVision AI · Earth observation workspace", template: "%s · SatVision AI" },
  description: "A local-first workspace for satellite image enhancement, scientific image inspection, and geospatial metadata preservation.",
};

export const viewport: Viewport = { themeColor: "#f4f9ff", width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="en" data-scroll-behavior="smooth"><body><SiteFrame>{children}</SiteFrame></body></html>;
}
