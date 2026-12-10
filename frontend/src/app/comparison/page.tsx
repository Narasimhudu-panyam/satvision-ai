import type { Metadata } from "next";
import { ComparisonPage } from "@/components/workspace";

export const metadata: Metadata = { title: "Image comparison" };
export default function Page() { return <main><ComparisonPage /></main>; }
