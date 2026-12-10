"use client";

import Link from "next/link";
import { useState } from "react";
import { ArrowDown, ArrowRight, Cpu, Globe2, Layers3, Play, ScanLine, Satellite, Sparkles } from "lucide-react";
import { motion } from "motion/react";
import { EarthScene } from "@/components/earth-scene";
import { useRuntime } from "@/components/runtime";
import { formatBytes } from "@/lib/api";

export function Hero() {
  const runtime = useRuntime();
  const [expanded, setExpanded] = useState(false);
  return (
    <>
      <section className="hero" id="earth">
        <div className="hero__sky" aria-hidden="true" />
        <div className="hero__copy">
          <p className="eyebrow"><span className="eyebrow__line" /> Earth observation AI platform</p>
          <h1>SatVision AI</h1>
          <h2>See more in every pixel.</h2>
          <p className="hero__description">A professional workspace for satellite image enhancement, resolution improvement, and geospatial analysis—built around scientific data integrity.</p>
          <div className="hero__actions">
            <Link className="button button--primary" href="/enhance"><Play size={17} fill="currentColor" /> Enhance an image</Link>
            <button className="button button--outline" onClick={() => document.getElementById("earth")?.scrollIntoView({ behavior: "smooth" })}><Globe2 size={18} /> Explore Earth</button>
          </div>
        </div>
        <div className="hero__earth"><EarthScene /></div>
        <div className="hero__telemetry" aria-label="Live platform capabilities">
          <div><span className="hero__telemetry-icon"><Sparkles size={22} /></span><span><b>Super-resolution</b><small>Native ×3 NIR · ×4 RGB*</small></span></div>
          <div><span className="hero__telemetry-icon"><Layers3 size={22} /></span><span><b>Multi-format</b><small>PNG · JPEG · GeoTIFF</small></span></div>
          <div><span className="hero__telemetry-icon"><Cpu size={22} /></span><span><b>Local inference</b><small>{runtime.system?.cuda_available ? `${runtime.system.gpu_name} · ${formatBytes(runtime.system.gpu_vram_bytes)}` : runtime.system ? "CPU available · CUDA unavailable" : "Checking device…"}</small></span></div>
          <div><span className="hero__telemetry-icon"><Globe2 size={22} /></span><span><b>Geospatial aware</b><small>CRS · transform · metadata</small></span></div>
          <small className="hero__asterisk">*Subject to model availability and input compatibility.</small>
        </div>
        <div className="hero__scroll"><span>Explore the workspace</span><ArrowDown size={15} /></div>
        <div className="hero__fineprint">Earth visualization: NASA/GSFC Scientific Visualization Studio · Blue Marble Next Generation</div>
      </section>
      <section className="capability-ribbon" aria-label="Platform capabilities">
        <div><ScanLine /><span><b>Image enhancement</b><small>AI models and safe interpolation</small></span></div>
        <div><Layers3 /><span><b>Multi-source data</b><small>RGB, NIR and multispectral imagery</small></span></div>
        <div><Globe2 /><span><b>Geospatial processing</b><small>Preserved transforms and nodata</small></span></div>
        <div><Satellite /><span><b>Memory-aware inference</b><small>Local tiled processing where supported</small></span></div>
      </section>
      <div className="home-intro">
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
          <p className="eyebrow">Your image, your workflow</p>
          <h2>From observation to insight.</h2>
        </motion.div>
        <button className="text-button" onClick={() => setExpanded(!expanded)} aria-expanded={expanded}>{expanded ? "Hide notes" : "How it works"}<ArrowRight size={16} /></button>
      </div>
      {expanded && <p className="home-method">Upload a source image, inspect its bands and metadata, then select a compatible model and scale. Learned reconstructions are model estimates; scientific output files retain their native precision and geospatial metadata where supported. A display preview is a separate 8-bit derivative.</p>}
    </>
  );
}
