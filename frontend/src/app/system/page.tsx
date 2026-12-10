import type { Metadata } from "next";
import { SystemPage } from "@/components/secondary-pages";

export const metadata: Metadata = { title: "System status" };
export default function Page() { return <main><SystemPage /></main>; }
