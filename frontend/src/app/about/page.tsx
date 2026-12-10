import type { Metadata } from "next";
import { AboutPage } from "@/components/secondary-pages";

export const metadata: Metadata = { title: "About SatVision AI" };
export default function Page() { return <main><AboutPage /></main>; }
