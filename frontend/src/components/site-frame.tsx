import type { ReactNode } from "react";
import { SiteHeader } from "@/components/site-header";
import { SessionVaultProvider } from "@/lib/session-vault";

export function SiteFrame({ children }: { children: ReactNode }) {
  return (
    <SessionVaultProvider>
      <SiteHeader />
      {children}
      <footer className="site-footer">
        <span>SatVision AI · Local satellite image processing</span>
        <span>AI outputs are estimates; verify against sensor-specific references.</span>
      </footer>
    </SessionVaultProvider>
  );
}
