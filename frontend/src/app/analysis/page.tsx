import type { Metadata } from "next";
import { AnalysisPage } from "@/components/secondary-pages";

export const metadata: Metadata = { title: "Image analysis" };
export default function Page() { return <main><AnalysisPage /></main>; }
