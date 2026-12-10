import type { Metadata } from "next";
import { ProcessingWorkspace } from "@/components/workspace";

export const metadata: Metadata = { title: "Enhance an image" };
export default function EnhancePage() { return <main className="page-wrap workspace-page"><ProcessingWorkspace active="/enhance" /></main>; }
