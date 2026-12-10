"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ImageResource, Job } from "@/lib/api";

const STORAGE_KEY = "satvision.session.v1";
const SESSION_TTL_MS = 12 * 60 * 60 * 1000;
const MAX_RESOURCES = 20;

type SessionState = {
  resources: ImageResource[];
  selectedImageId: string | null;
  selectedJob: Job | null;
};

type Vault = SessionState & {
  ready: boolean;
  addResource: (resource: ImageResource) => void;
  selectImage: (imageId: string | null) => void;
  selectJob: (job: Job | null) => void;
  forgetResource: (imageId: string) => void;
};

const emptyState: SessionState = { resources: [], selectedImageId: null, selectedJob: null };
const VaultContext = createContext<Vault | null>(null);

function restore(): SessionState {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return emptyState;
    const parsed = JSON.parse(raw) as SessionState;
    const recent = parsed.resources
      .filter((entry) => Date.now() - entry.saved_at < SESSION_TTL_MS)
      .slice(-MAX_RESOURCES);
    return {
      resources: recent,
      selectedImageId: recent.some((item) => item.image_id === parsed.selectedImageId)
        ? parsed.selectedImageId
        : recent.at(-1)?.image_id ?? null,
      selectedJob: parsed.selectedJob ?? null,
    };
  } catch {
    return emptyState;
  }
}

export function SessionVaultProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<SessionState>(emptyState);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    setState(restore());
    setReady(true);
  }, []);

  useEffect(() => {
    if (!ready) return;
    if (state.resources.length === 0 && !state.selectedJob) {
      sessionStorage.removeItem(STORAGE_KEY);
    } else {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }
  }, [ready, state]);

  const addResource = useCallback((resource: ImageResource) => {
    setState((current) => ({
      ...current,
      resources: [...current.resources.filter((item) => item.image_id !== resource.image_id), resource].slice(-MAX_RESOURCES),
      selectedImageId: resource.image_id,
      selectedJob: null,
    }));
  }, []);
  const selectImage = useCallback((imageId: string | null) => {
    setState((current) => ({ ...current, selectedImageId: imageId, selectedJob: null }));
  }, []);
  const selectJob = useCallback((job: Job | null) => {
    setState((current) => ({ ...current, selectedJob: job }));
  }, []);
  const forgetResource = useCallback((imageId: string) => {
    setState((current) => ({
      ...current,
      resources: current.resources.filter((item) => item.image_id !== imageId),
      selectedImageId: current.selectedImageId === imageId ? null : current.selectedImageId,
      selectedJob: current.selectedJob?.image_id === imageId ? null : current.selectedJob,
    }));
  }, []);

  const value = useMemo<Vault>(
    () => ({ ...state, ready, addResource, selectImage, selectJob, forgetResource }),
    [state, ready, addResource, selectImage, selectJob, forgetResource],
  );
  return <VaultContext.Provider value={value}>{children}</VaultContext.Provider>;
}

export function useSessionVault(): Vault {
  const value = useContext(VaultContext);
  if (!value) throw new Error("useSessionVault must be used within SessionVaultProvider");
  return value;
}
