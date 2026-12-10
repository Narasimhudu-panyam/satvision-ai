import type { Metadata } from "next";
import { HistoryPage } from "@/components/secondary-pages";

export const metadata: Metadata = { title: "Processing history" };
export default function Page() { return <main><HistoryPage /></main>; }
