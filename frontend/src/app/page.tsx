import { Hero } from "@/components/hero";
import { ProcessingWorkspace } from "@/components/workspace";

export default function HomePage() {
  return <main><Hero /><section className="home-workspace" id="workspace"><ProcessingWorkspace active="/enhance" /></section></main>;
}
