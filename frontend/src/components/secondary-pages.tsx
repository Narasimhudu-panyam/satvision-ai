"use client";

import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import Link from "next/link";
import { Activity, ArrowDownToLine, ArrowRight, CheckCircle2, Clock3, Cpu, FileImage, Globe2, HardDrive, Info, Layers3, LoaderCircle, RefreshCw, ShieldCheck, Trash2, XCircle } from "lucide-react";
import { WorkspaceSidebar } from "@/components/workspace";
import { useRuntime } from "@/components/runtime";
import { api, formatBytes, formatDuration, type Job } from "@/lib/api";
import { useSessionVault } from "@/lib/session-vault";

function PageShell({ active, eyebrow, title, lede, children }: { active: string; eyebrow: string; title: string; lede: string; children: ReactNode }) {
  return <div className="page-wrap workspace-page"><WorkspaceSidebar active={active} /><section className="content-panel"><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p className="page-lede">{lede}</p>{children}</section></div>;
}

export function AnalysisPage() {
  const vault = useSessionVault();
  const job = vault.selectedJob;
  const resource = vault.resources.find((item) => item.image_id === job?.image_id) ?? vault.resources.find((item) => item.image_id === vault.selectedImageId);
  const info = resource?.inspection;
  const metrics = job?.result?.reference_metrics?.pooled;
  return (
    <PageShell active="/analysis" eyebrow="Image properties & evaluation" title="Image analysis" lede="Review metadata returned by the local inspection engine. Quality scores appear only when a valid corresponding reference was supplied and confirmed.">
      {!info ? <div className="empty-state"><FileImage size={29} /><h2>No inspected image selected</h2><p>Upload a source image in the enhancement workspace to inspect its dimensions, bands, data type, validity, and geographic metadata.</p><Link href="/enhance" className="button button--primary">Open workspace <ArrowRight size={16} /></Link></div> : (
        <>
          <div className="analysis-card"><div className="analysis-card__top"><div><span className="eyebrow">Source image</span><h2>{resource.file_name}</h2></div><span className="category-chip">{info.category}</span></div>
            <div className="analysis-grid">
              <AnalysisValue label="Dimensions" value={`${info.width.toLocaleString()} × ${info.height.toLocaleString()} px`} />
              <AnalysisValue label="Format" value={info.format} />
              <AnalysisValue label="Channels" value={`${info.channel_count} · ${info.spectral_bands?.filter(Boolean).join(", ") || "unspecified"}`} />
              <AnalysisValue label="Data type" value={`${info.dtype} · ${info.bit_depth_per_channel?.join("/ ")} bit`} />
              <AnalysisValue label="Valid-pixel coverage" value={`${info.valid_pixel_percent.toFixed(3)}%`} />
              <AnalysisValue label="NoData values" value={info.nodata_values?.filter((n) => n !== null).join(", ") || "Not declared"} />
              <AnalysisValue label="Coordinate reference system" value={info.geographic?.crs ?? "Not present"} />
              <AnalysisValue label="Pixel resolution" value={info.geographic?.resolution?.join(" × ") ?? "Not present"} />
              <AnalysisValue label="Geographic extent" value={info.geographic?.bounds?.map((n) => Number(n).toPrecision(7)).join(", ") ?? "Not present"} wide />
              <AnalysisValue label="Spectral band" value={info.spectral_band ?? "Unverified"} />
              <AnalysisValue label="Affine transform" value={info.geographic?.affine_transform?.map((n) => Number(n).toPrecision(7)).join(", ") ?? "Not present"} wide />
            </div>
          </div>
          <div className="analysis-card metrics-card"><div className="analysis-card__top"><div><span className="eyebrow">Reference metrics</span><h2>{metrics ? "Measured for this job" : "No valid reference supplied"}</h2></div><ShieldCheck size={20} /></div>
            {metrics ? <div className="metric-grid"><AnalysisValue label="PSNR" value={metrics.psnr_db == null ? "Not returned" : `${metrics.psnr_db.toFixed(4)} dB`} /><AnalysisValue label="SSIM" value={metrics.ssim == null ? "Not returned" : metrics.ssim.toFixed(6)} /><AnalysisValue label="MAE" value={metrics.mae == null ? "Not returned" : `${metrics.mae.toFixed(4)} DN`} /></div> : <p className="muted-copy">The backend does not infer quality scores from an input image alone. Provide a corresponding, aligned reference when submitting a job to enable reference metrics.</p>}
          </div>
          {info.metadata && Object.keys(info.metadata).length > 0 && <div className="analysis-card"><div className="analysis-card__top"><div><span className="eyebrow">Spectral tags</span><h2>Source metadata</h2></div><Info size={19} /></div><dl className="metadata-tags">{Object.entries(info.metadata).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl></div>}
          {job?.result && <div className="analysis-card"><div className="analysis-card__top"><div><span className="eyebrow">Latest processing result</span><h2>{job.result.selected_model}</h2></div><span className="category-chip">{job.status}</span></div><div className="analysis-grid"><AnalysisValue label="Output size" value={`${job.result.output_dimensions[0]} × ${job.result.output_dimensions[1]} px`} /><AnalysisValue label="Scale" value={`×${job.result.scaling_factor}`} /><AnalysisValue label="Method" value={job.result.native_ai_scaling ? "Native AI model scale" : "Interpolation / resize"} /><AnalysisValue label="Device" value={job.result.device} /><AnalysisValue label="Processing time" value={formatDuration(job.result.elapsed_seconds)} /></div></div>}
        </>
      )}
    </PageShell>
  );
}

function AnalysisValue({ label, value, wide = false }: { label: string; value: string; wide?: boolean }) {
  return <div className={`analysis-value${wide ? " analysis-value--wide" : ""}`}><span>{label}</span><b>{value || "Not present"}</b></div>;
}

export function ModelsPage() {
  const runtime = useRuntime();
  return (
    <PageShell active="/models" eyebrow="Available processing routes" title="Models & methods" lede="Capabilities and availability are read from the local backend. The catalogue keeps image compatibility and scientific limitations visible.">
      {runtime.error && <div className="alert alert--error"><XCircle size={17} />Backend unavailable. Model availability cannot be confirmed right now.</div>}
      {runtime.models.length === 0 ? <div className="empty-state"><Layers3 size={30} /><h2>Waiting for model catalogue</h2><p>Connect to the local API to see its actual model inventory.</p></div> : <div className="model-list">{runtime.models.map((model) => (
        <article className="model-card" key={model.id}>
          <div className="model-card__icon">{model.id.includes("nir") ? <Activity size={21} /> : model.id.includes("rgb") ? <Globe2 size={21} /> : <Layers3 size={21} />}</div>
          <div className="model-card__body"><div className="model-card__title"><h2>{model.label}</h2><span className={`availability-chip${model.available ? " is-available" : ""}`}>{model.available ? "Available" : "Unavailable"}</span></div><div className="model-card__facts"><span>Input: {model.categories.join(", ")}</span><span>Scales: {model.scales.map((scale) => `×${scale}`).join(" · ")}</span><span>Native AI: {model.native_ai_scales.length ? model.native_ai_scales.map((scale) => `×${scale}`).join(", ") : "none; resizing only"}</span></div>{model.limitations.map((limitation) => <p className="model-limitation" key={limitation}><Info size={14} />{limitation}</p>)}</div>
        </article>
      ))}</div>}
      <div className="model-note"><ShieldCheck size={18} /><p>Automatic routing never classifies a single-channel image as NIR from channel count alone. Learned outputs are estimates, not verified geographic details.</p></div>
    </PageShell>
  );
}

export function HistoryPage() {
  const vault = useSessionVault();
  const [jobs, setJobs] = useState<Array<{ job: Job; resource: (typeof vault.resources)[number] }>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!vault.ready) return;
    if (vault.resources.length === 0) { setJobs([]); return; }
    let active = true;
    setLoading(true);
    setError(null);
    void Promise.all(vault.resources.map(async (resource) => ({
      resource,
      result: await api.history(resource.access_token),
    }))).then((collections) => {
      if (!active) return;
      const merged = collections.flatMap(({ resource, result }) => result.items.map((job) => ({ job, resource })));
      const unique = [...new Map(merged.map((entry) => [entry.job.job_id, entry])).values()];
      unique.sort((a, b) => b.job.created_at.localeCompare(a.job.created_at));
      setJobs(unique);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load authorized history.");
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [vault.ready, vault.resources]);

  const download = async (job: Job, token: string) => {
    try {
      const blob = await api.download(job.job_id, token);
      const url = URL.createObjectURL(blob);
      const ext = blob.type === "image/tiff" ? "tif" : blob.type === "image/png" ? "png" : blob.type === "image/jpeg" ? "jpg" : "bin";
      const link = document.createElement("a"); link.href = url; link.download = `satvision-${job.job_id}.${ext}`; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Download failed."); }
  };
  const remove = async (job: Job, token: string) => {
    if (job.status === "queued" || job.status === "processing") return;
    try {
      await api.deleteJob(job.job_id, token);
      setJobs((items) => items.filter((item) => item.job.job_id !== job.job_id));
      if (vault.selectedJob?.job_id === job.job_id) vault.selectJob(null);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not delete job."); }
  };

  return (
    <PageShell active="/history" eyebrow="Authorized local jobs" title="Processing history" lede="History is scoped to image capability tokens retained for this browser tab. The API has no account system; jobs and source files remain on this local machine.">
      {loading && <div className="alert alert--info"><LoaderCircle className="spin" size={16} />Loading authorized jobs…</div>}
      {error && <div className="alert alert--error"><XCircle size={16} />{error}</div>}
      {jobs.length === 0 && !loading ? <div className="empty-state"><Clock3 size={30} /><h2>No authorized jobs in this tab</h2><p>Upload and process an image to add a job here. Capability tokens are kept only in this tab’s session storage.</p><Link href="/enhance" className="button button--primary">Open workspace</Link></div> : <div className="history-list">{jobs.map(({ job, resource }) => (
        <article className="history-row" key={job.job_id}>
          <div className="history-row__icon"><FileImage size={20} /></div>
          <div className="history-row__main"><div className="history-row__title"><b>{resource.file_name}</b><span className={`job-status job-status--${job.status}`}>{job.status}</span></div><small>{new Date(job.created_at).toLocaleString()} · {String(job.request.model ?? "automatic")} · ×{String(job.request.scale ?? "?")}</small>{job.result && <small>{job.result.selected_model} · {formatDuration(job.result.elapsed_seconds)} · {job.result.device}</small>}{job.error && <small className="error-text">{job.error}</small>}</div>
          <div className="history-row__actions"><Link href="/comparison" className="icon-button" title="Compare" aria-label="Open comparison" onClick={() => { vault.selectImage(resource.image_id); vault.selectJob(job); }}><Layers3 size={17} /></Link>{job.status === "completed" && <button className="icon-button" aria-label="Download original precision output" title="Download output" onClick={() => void download(job, resource.access_token)}><ArrowDownToLine size={17} /></button>}<button className="icon-button icon-button--danger" aria-label="Delete job and generated output" title="Delete job" disabled={job.status === "queued" || job.status === "processing"} onClick={() => void remove(job, resource.access_token)}><Trash2 size={17} /></button></div>
        </article>
      ))}</div>}
      <p className="history-note"><Info size={15} />Deleting a job removes its generated output and preview. Uploaded source files remain in the local API data directory, as provided by the backend.</p>
    </PageShell>
  );
}

export function SystemPage() {
  const runtime = useRuntime(5000);
  const health = runtime.health;
  const connected = health?.status === "ok";
  return (
    <PageShell active="/system" eyebrow="Local runtime diagnostics" title="System status" lede="Values on this page come from the FastAPI `/system` and `/health` endpoints. The backend does not report GPU utilization, CPU utilization, or host RAM use.">
      {runtime.error && <div className="alert alert--error"><XCircle size={17} />{runtime.error}</div>}
      <div className="system-overview"><div className="system-overview__status"><span className={`status-orb${connected ? " is-online" : ""}`}><Activity size={24} /></span><div><span className="eyebrow">Backend</span><h2>{health ? (connected ? "Service online" : "Worker not ready") : "Waiting for local API"}</h2><p>{health ? `${health.queue_depth} jobs waiting · ${health.active_job ? "one job active" : "no active job"}` : "No current system response."}</p></div></div><div className="system-overview__time">{runtime.checkedAt ? `Last check ${runtime.checkedAt.toLocaleTimeString()}` : "Checking…"}<button className="icon-button" aria-label="Refresh status" onClick={() => window.location.reload()}><RefreshCw size={16} /></button></div></div>
      <div className="system-metrics">
        <SystemMetric icon={<Cpu />} label="Default device" value={runtime.system?.device_default?.toUpperCase() ?? "Unavailable"} detail={runtime.system?.cuda_available ? "CUDA reported available by PyTorch" : runtime.system ? "CPU fallback; CUDA unavailable" : "Not returned by API"} />
        <SystemMetric icon={<HardDrive />} label="GPU" value={runtime.system?.gpu_name ?? (runtime.system ? "No CUDA device" : "Unavailable")} detail={runtime.system?.cuda_available ? `Total VRAM ${formatBytes(runtime.system.gpu_vram_bytes)}` : "GPU model not reported"} />
        <SystemMetric icon={<Layers3 />} label="PyTorch / CUDA" value={runtime.system ? runtime.system.pytorch_version : "Unavailable"} detail={runtime.system ? `Python ${runtime.system.python_version} · ${runtime.system.platform} · CUDA ${runtime.system.cuda_available ? "available" : "unavailable"}` : "Not returned by API"} />
        <SystemMetric icon={<Activity />} label="GPU and host utilization" value="Not reported" detail="The API does not expose usage percentages or memory utilization." />
      </div>
      <div className="system-capabilities"><h2><CheckCircle2 size={18} /> Supported inputs and routes</h2><p>PNG, JPEG, TIFF and GeoTIFF are inspected by the backend. Available models and scale support are read from the live model catalogue.</p><Link href="/models" className="text-button">View model catalogue <ArrowRight size={15} /></Link></div>
    </PageShell>
  );
}

function SystemMetric({ icon, label, value, detail }: { icon: ReactNode; label: string; value: string; detail: string }) {
  return <article className="system-metric"><span>{icon}</span><small>{label}</small><strong>{value}</strong><p>{detail}</p></article>;
}

export function AboutPage() {
  return (
    <PageShell active="/about" eyebrow="Project, method and evidence" title="About SatVision AI" lede="A local-first research platform for exploring image reconstruction while keeping scientific data handling and evaluation limitations visible.">
      <div className="about-intro"><div className="about-mark"><Globe2 size={30} /></div><div><h2>Enhancement is an estimate.</h2><p>Super-resolution models can create plausible high-frequency texture. They do not establish that added details are true ground observations. Preserve and inspect source data before using outputs in scientific workflows.</p></div></div>
      <section className="about-section"><div className="section-heading"><div><span className="eyebrow">Task 006 · held-out PROBA-V NIR</span><h2>Single-image baseline comparison</h2></div><span className="protocol-chip">Range 65,535 · 3 held-out scenes</span></div><p className="muted-copy">The RRDBNet checkpoint was evaluated with the same selected observation and masks as the bicubic baseline. This dataset is multi-observation; this comparison uses one selected LR observation. Nominal grid alignment is not proof of image registration.</p><div className="results-table-wrap"><table className="results-table"><thead><tr><th>Method</th><th>PSNR ↑</th><th>SSIM ↑</th><th>MAE ↓</th></tr></thead><tbody><tr><td>Bicubic</td><td>38.875649 dB</td><td>0.954982</td><td>584.079692 DN</td></tr><tr><td>Pretrained RRDBNet</td><td>39.515650 dB</td><td>0.950118</td><td>539.631394 DN</td></tr><tr><td>ESRGAN-inspired</td><td>38.723054 dB</td><td>0.955832</td><td>608.145985 DN</td></tr></tbody></table></div><p className="result-interpretation">RRDBNet increased PSNR and reduced MAE versus bicubic, while SSIM decreased. The adversarial model increased SSIM slightly but regressed in PSNR and MAE. These are mixed results, not universal improvement.</p></section>
      <section className="about-section"><div className="section-heading"><div><span className="eyebrow">Task 006C · RGB display imagery</span><h2>Synthetic x4 degradation check</h2></div><span className="protocol-chip protocol-chip--warning">Not sensor-paired</span></div><p className="muted-copy">The small Landsat/Sentinel-2 sample was downsampled from display images and reconstructed against those same images. It is not a genuine sensor-matched LR/HR benchmark.</p><div className="results-table-wrap"><table className="results-table"><thead><tr><th>Method</th><th>PSNR</th><th>SSIM</th><th>MAE</th></tr></thead><tbody><tr><td>Bicubic x4</td><td>27.690544 dB</td><td>0.760210</td><td>5.432097</td></tr><tr><td>Real-ESRGAN x4</td><td>27.038823 dB</td><td>0.739874</td><td>6.175415</td></tr></tbody></table></div><p className="result-interpretation">Real-ESRGAN regressed on these aggregate synthetic metrics. The generated details are not verified ground truth and should not be used as calibrated reflectance or geographic evidence.</p></section>
      <section className="about-section architecture-card"><span className="eyebrow">Architecture</span><h2>One processing engine, separate clients</h2><p>Next.js handles local UI and browser previews. FastAPI routes inspected imagery to the existing Python processing package. The Python model implementations and checkpoints remain separate from the frontend; scientific output is downloaded directly from the backend.</p><div className="architecture-flow"><span>Browser workspace</span><ArrowRight size={16} /><span>Loopback FastAPI</span><ArrowRight size={16} /><span>SatVision processing engine</span></div></section>
      <section className="about-section credits-section"><h2>Data and visual acknowledgements</h2><ul><li>Earth visualization texture: NASA/GSFC Scientific Visualization Studio, Blue Marble Next Generation; Reto Stockli/NASA Earth Observatory. No NASA endorsement is implied.</li><li>PROBA-V NIR evaluation uses the official ESA/PROBA-V dataset described in the project dataset documentation.</li><li>RGB robustness samples and their sources, licenses, and limitations are listed in the Task 006C report and manifest.</li></ul><p>Full methodology and provenance: <code>docs/methodology.md</code>, <code>docs/task006-esrgan-training.md</code>, and <code>docs/task006c-rgb-robustness-validation.md</code>.</p></section>
    </PageShell>
  );
}
