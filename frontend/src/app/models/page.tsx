import type { Metadata } from "next";
import { ModelsPage } from "@/components/secondary-pages";

export const metadata: Metadata = { title: "Model catalogue" };
export default function Page() { return <main><ModelsPage /></main>; }
