"use client";

import { Activity, CheckCircle2, Cpu, HardDrive, RefreshCw, Server, XCircle } from "lucide-react";
import { formatBytes } from "@/lib/api";
import { useRuntime } from "@/components/runtime";

export function SystemCard({ large = false }: { large?: boolean }) {
  const runtime = useRuntime();
  const connected = runtime.health?.status === "ok";
  return (
    <section className={`system-card${large ? " system-card--large" : ""}`} aria-label="Live backend status">
      <div className="system-card__heading">
        <span className={`status-dot${connected ? " status-dot--online" : " status-dot--offline"}`} />
        <strong>System status</strong>
        <span className="system-card__live">{connected ? "Live" : "Local"}</span>
      </div>
      {runtime.error ? (
        <div className="system-offline" role="status"><XCircle size={16} /><span>Backend unavailable</span></div>
      ) : !runtime.health ? (
        <div className="system-offline" role="status"><RefreshCw className="spin" size={15} /><span>Checking local API…</span></div>
      ) : (
        <>
          <div className="system-card__row"><Server size={15} /><span>Service</span><b>{connected ? "Online" : "Not ready"}</b></div>
          <div className="system-card__row"><Cpu size={15} /><span>GPU</span><b>{runtime.system?.cuda_available ? runtime.system.gpu_name ?? "CUDA available" : "CPU mode"}</b></div>
          <div className="system-card__row"><HardDrive size={15} /><span>VRAM</span><b>{runtime.system?.cuda_available ? formatBytes(runtime.system.gpu_vram_bytes) : "Not available"}</b></div>
          <div className="system-card__row"><Activity size={15} /><span>Queue</span><b>{runtime.health.queue_depth} waiting</b></div>
          <p className="system-card__note"><CheckCircle2 size={14} /> Usage and CPU telemetry are not exposed by this backend.</p>
        </>
      )}
    </section>
  );
}
