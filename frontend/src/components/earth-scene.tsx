"use client";

import dynamic from "next/dynamic";
import { useReducedMotion } from "motion/react";
import { EarthFallback } from "@/components/earth-canvas";

const EarthCanvas = dynamic(() => import("@/components/earth-canvas").then((module) => module.default), {
  ssr: false,
  loading: () => <EarthFallback />,
});

export function EarthScene() {
  const reduceMotion = useReducedMotion();
  return reduceMotion ? <EarthFallback /> : <EarthCanvas />;
}
