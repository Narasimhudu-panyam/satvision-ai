"use client";

import { useEffect, useState } from "react";
import { api, type HealthInfo, type ModelCapability, type SystemInfo } from "@/lib/api";

export type RuntimeState = {
  health: HealthInfo | null;
  system: SystemInfo | null;
  models: ModelCapability[];
  error: string | null;
  checkedAt: Date | null;
};

const empty: RuntimeState = { health: null, system: null, models: [], error: null, checkedAt: null };

export function useRuntime(pollMs = 15000): RuntimeState {
  const [state, setState] = useState<RuntimeState>(empty);

  useEffect(() => {
    let active = true;
    const refresh = async () => {
      const [health, system, models] = await Promise.allSettled([api.health(), api.system(), api.models()]);
      if (!active) return;
      const failure = [health, system, models].find((item) => item.status === "rejected");
      setState({
        health: health.status === "fulfilled" ? health.value : null,
        system: system.status === "fulfilled" ? system.value : null,
        models: models.status === "fulfilled" ? models.value.models : [],
        error: failure?.status === "rejected"
          ? (failure.reason instanceof Error ? failure.reason.message : "A local system request failed.")
          : null,
        checkedAt: new Date(),
      });
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), pollMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [pollMs]);

  return state;
}
