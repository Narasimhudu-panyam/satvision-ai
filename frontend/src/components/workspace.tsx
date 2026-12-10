"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { Activity, ArrowDownToLine, Check, ChevronDown, CircleHelp, CloudUpload, Columns2, Cpu, Expand, FileImage, FilePlus2, Gauge, Image as ImageIcon, Layers3, LoaderCircle, Maximize2, Minimize2, MousePointer2, Play, RotateCcw, ScanSearch, ShieldCheck, Sparkles, Upload, X } from "lucide-react";
import { api, ApiError, formatDuration, type EnhancePayload, type ImageInspection, type ImageResource, type Job, type ModelCapability } from "@/lib/api";
import { useSessionVault } from "@/lib/session-vault";
import { useRuntime } from "@/components/runtime";
import { SystemCard } from "@/components/system-card";

const menu = [
  { href: "/enhance", label: "Enhance satellite image", icon: ImageIcon },
  { href: "/comparison", label: "Image comparison", icon: Columns2 },
  { href: "/analysis", label: "Image analysis", icon: ScanSearch },
  { href: "/history", label: "Processing history", icon: RotateCcw },
];

export function WorkspaceSidebar({ active = "/enhance" }: { active?: string }) {
  return (
    <aside className="workspace-sidebar">
      <nav className="workspace-menu" aria-label="Workspace navigation">
        {menu.map(({ href, label, icon: Icon }) => (
          <Link key={href} href={href} className={`workspace-menu__link${active === href ? " is-active" : ""}`}><Icon size={18} /><span>{label}</span></Link>
        ))}
      </nav>
      <SystemCard />
      <div className="sidebar-research-note"><ShieldCheck size={16} /><span>Scientific imagery stays in its original format. Browser previews are separate display copies.</span></div>
    </aside>
  );
}

function usePreview(blobRequest: (() => Promise<Blob>) | null, key: string | null) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    let objectUrl: string | null = null;
    setUrl(null);
    setError(null);
    if (!blobRequest || !key) return;
    void blobRequest().then((blob) => {
      objectUrl = URL.createObjectURL(blob);
      if (current) setUrl(objectUrl);
      else URL.revokeObjectURL(objectUrl);
    }).catch((reason: unknown) => {
      if (current) setError(reason instanceof Error ? reason.message : "Preview unavailable.");
    });
    return () => {
      current = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [blobRequest, key]);
  return { url, error };
}

function DropTarget({ busy, onFile }: { busy: boolean; onFile: (file: File) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const receive = (files: FileList | null) => {
    const file = files?.[0];
    if (file) onFile(file);
  };
  return (
    <div className={`upload-target${dragging ? " is-dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); receive(event.dataTransfer.files); }}>
      <input ref={input} id="source-upload" className="visually-hidden" type="file" accept=".png,.jpg,.jpeg,.tif,.tiff,image/png,image/jpeg,image/tiff" aria-label="Upload satellite image" onChange={(event) => receive(event.currentTarget.files)} />
      <span className="upload-target__icon"><CloudUpload size={30} /></span>
      <strong>{busy ? "Inspecting image…" : "Drop an image to begin"}</strong>
      <span>PNG, JPEG, TIFF or GeoTIFF · up to 100 MiB</span>
      <button className="button button--primary button--small" type="button" disabled={busy} onClick={() => input.current?.click()}><Upload size={16} /> Choose image</button>
      <small>Files are processed by the local SatVision API.</small>
    </div>
  );
}

function ImageComparison({ before, after, sourceSize, outputSize }: { before: string; after?: string | null; sourceSize: string; outputSize?: string }) {
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [fullscreen, setFullscreen] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const toggleFullscreen = async () => {
    if (!frame.current) return;
    try {
      if (!document.fullscreenElement) await frame.current.requestFullscreen();
      else await document.exitFullscreen();
    } catch {
      setFullscreen((current) => !current);
    }
  };
  useEffect(() => {
    const sync = () => setFullscreen(document.fullscreenElement === frame.current);
    document.addEventListener("fullscreenchange", sync);
    return () => document.removeEventListener("fullscreenchange", sync);
  }, []);
  return (
    <div className={`compare-frame${fullscreen ? " is-fullscreen" : ""}`} ref={frame}>
      <div className="compare-view" aria-label={after ? "Before and after image comparison" : "Uploaded image preview"}>
        <img className="compare-view__before" src={before} alt="Uploaded source image display preview" style={{ transform: `scale(${zoom})` }} />
        <span className="compare-label compare-label--before"><b>Before</b><small>{sourceSize}</small></span>
        {after ? <>
          <div className="compare-view__after" style={{ clipPath: `inset(0 0 0 ${split}%)` }}><img src={after} alt="Processed image display preview" style={{ transform: `scale(${zoom})` }} /></div>
          <span className="compare-label compare-label--after"><b>After</b><small>{outputSize ?? "Processed preview"}</small></span>
          <div className="compare-divider" style={{ left: `${split}%` }} aria-hidden="true"><span><ChevronDown className="compare-arrow compare-arrow--left" size={15} /><ChevronDown className="compare-arrow compare-arrow--right" size={15} /></span></div>
          <input className="compare-slider" type="range" min="0" max="100" value={split} aria-label="Move before and after comparison divider" onChange={(event) => setSplit(Number(event.currentTarget.value))} />
        </> : <span className="compare-label compare-label--after compare-label--pending"><b>After</b><small>Process to compare</small></span>}
      </div>
      <div className="compare-tools">
        <span><MousePointer2 size={14} /> Drag the divider to compare</span>
        <div>
          <button aria-label="Zoom out" onClick={() => setZoom((value) => Math.max(1, value - 0.15))}>−</button>
          <span>{Math.round(zoom * 100)}%</span>
          <button aria-label="Zoom in" onClick={() => setZoom((value) => Math.min(2.2, value + 0.15))}>+</button>
          <button aria-label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"} onClick={() => void toggleFullscreen()}>{fullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}</button>
        </div>
      </div>
    </div>
  );
}

function MetadataPanel({ info }: { info: ImageInspection }) {
  return (
    <div className="metadata-panel">
      <div className="metadata-grid">
        <MetadataItem label="Dimensions" value={`${info.width.toLocaleString()} × ${info.height.toLocaleString()} px`} />
        <MetadataItem label="Format" value={info.format} />
        <MetadataItem label="Channels" value={`${info.channel_count} · ${info.spectral_bands?.filter(Boolean).join(", ") || info.category}`} />
        <MetadataItem label="Data type / bit depth" value={`${info.dtype} · ${info.bit_depth_per_channel?.join(" / ")} bit`} />
        <MetadataItem label="Valid pixels" value={`${info.valid_pixel_percent.toFixed(2)}%`} />
        <MetadataItem label="NoData" value={info.nodata_values?.filter((value) => value !== null).join(", ") || "Not declared"} />
        <MetadataItem label="CRS" value={info.geographic?.crs ?? "Not available"} />
        <MetadataItem label="Resolution" value={info.geographic?.resolution?.join(" × ") ?? "Not available"} />
        <MetadataItem label="Extent" value={info.geographic?.bounds?.map((v) => Number(v).toPrecision(7)).join(", ") ?? "Not available"} wide />
      </div>
      {info.spectral_band !== "NIR" && info.channel_count === 1 && <p className="inline-note"><CircleHelp size={16} /> One channel alone does not verify NIR. Confirm the band only if you know the source is NIR.</p>}
    </div>
  );
}

function MetadataItem({ label, value, wide = false }: { label: string; value: string; wide?: boolean }) {
  return <div className={`metadata-item${wide ? " metadata-item--wide" : ""}`}><span>{label}</span><b>{value || "Not available"}</b></div>;
}

function ProcessingSettings({
  info,
  models,
  cudaAvailable,
  busy,
  onProcess,
  onReference,
  job,
}: {
  info: ImageInspection | null;
  models: ModelCapability[];
  cudaAvailable: boolean;
  busy: boolean;
  onProcess: (model: string, scale: number, device: "auto" | "cpu" | "cuda", confirmNir: boolean, confirmPair: boolean) => void;
  onReference: (file: File | null) => void;
  job: Job | null;
}) {
  const [mode, setMode] = useState<"ai" | "interpolation">("ai");
  const [model, setModel] = useState("auto");
  const [scale, setScale] = useState(4);
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda">("auto");
  const [confirmNir, setConfirmNir] = useState(false);
  const [confirmPair, setConfirmPair] = useState(false);
  const [referenceName, setReferenceName] = useState("");

  const imageIsRgb8 = info?.category === "rgb" && info.dtype === "uint8" && info.channel_count >= 3;
  const verifiedNir = info?.spectral_band === "NIR" || confirmNir;
  const compatible = useMemo(() => models.filter((item) => {
    if (!item.available) return false;
    if (["auto", "bicubic", "interpolation"].includes(item.id)) return true;
    if (item.id === "realesrgan_rgb") return !info || imageIsRgb8;
    if (["rrdbnet_nir", "esrgan_nir"].includes(item.id)) return !info || (info.channel_count === 1 && verifiedNir);
    return false;
  }), [models, info, imageIsRgb8, verifiedNir]);
  const selected = compatible.find((item) => item.id === model) ?? compatible.find((item) => item.id === "auto");
  const supportedScales = selected?.scales.length ? selected.scales : [2, 3, 4];

  useEffect(() => {
    if (mode === "interpolation") setModel("interpolation");
    else if (model === "interpolation" || model === "bicubic") setModel("auto");
  }, [mode]);
  useEffect(() => {
    if (!supportedScales.includes(scale)) setScale(supportedScales[0] ?? 4);
  }, [supportedScales, scale]);

  return (
    <aside className="processing-settings" aria-label="Processing settings">
      <div className="settings-heading"><ImageIcon size={19} /><h2>Processing settings</h2></div>
      <div className="settings-content">
        <fieldset className="settings-fieldset">
          <legend><Sparkles size={15} /> Processing mode</legend>
          <div className="segmented-control">
            <button className={mode === "ai" ? "is-active" : ""} onClick={() => setMode("ai")} type="button"><Sparkles size={14} /> AI enhancement</button>
            <button className={mode === "interpolation" ? "is-active" : ""} onClick={() => setMode("interpolation")} type="button"><Layers3 size={14} /> Interpolation</button>
          </div>
        </fieldset>
        <label className="settings-select-label"><span><Layers3 size={15} /> Model</span>
          <select value={mode === "interpolation" ? "interpolation" : (selected?.id ?? "auto")} onChange={(event) => setModel(event.target.value)} disabled={mode === "interpolation"}>
            {compatible.filter((item) => mode === "ai" ? !["bicubic", "interpolation"].includes(item.id) : ["bicubic", "interpolation"].includes(item.id)).map((item) => <option key={item.id} value={item.id}>{item.label}{item.available ? "" : " · unavailable"}</option>)}
          </select>
        </label>
        {info?.channel_count === 1 && info.spectral_band !== "NIR" && <label className="check-row"><input type="checkbox" checked={confirmNir} onChange={(event) => setConfirmNir(event.target.checked)} /><span>I confirm this single-band image is NIR</span></label>}
        <fieldset className="settings-fieldset">
          <legend><Gauge size={15} /> Scale factor</legend>
          <div className="scale-select" role="group" aria-label="Scale factor">
            {[2, 3, 4].map((factor) => <button type="button" key={factor} className={scale === factor ? "is-active" : ""} disabled={!supportedScales.includes(factor)} aria-pressed={scale === factor} onClick={() => setScale(factor)}>×{factor}</button>)}
          </div>
        </fieldset>
        <label className="settings-select-label"><span><Cpu size={15} /> Processing device</span>
          <select value={device} onChange={(event) => setDevice(event.target.value as "auto" | "cpu" | "cuda")}>
            <option value="auto">Automatic</option>
            <option value="cpu">CPU</option>
            {cudaAvailable && <option value="cuda">CUDA GPU</option>}
          </select>
        </label>
        <p className="settings-hint"><Layers3 size={15} /> Large images use the engine’s automatic tiled processing where supported.</p>
        <details className="reference-details">
          <summary><FilePlus2 size={15} /> Reference image & metrics <ChevronDown size={14} /></summary>
          <p>Only provide a corresponding, aligned high-resolution reference. Metrics are omitted otherwise.</p>
          <input type="file" aria-label="Optional high-resolution reference image" accept=".png,.jpg,.jpeg,.tif,.tiff" onChange={(event) => { const file = event.currentTarget.files?.[0] ?? null; setReferenceName(file?.name ?? ""); onReference(file); }} />
          {referenceName && <span className="reference-name">{referenceName}</span>}
          <label className="check-row"><input type="checkbox" checked={confirmPair} onChange={(event) => setConfirmPair(event.target.checked)} /><span>I confirm these are corresponding and aligned images</span></label>
        </details>
        <button className="button button--primary process-button" type="button" disabled={!info || busy || (model.includes("nir") && !verifiedNir)} onClick={() => onProcess(mode === "interpolation" ? "interpolation" : (selected?.id ?? "auto"), scale, device, confirmNir, confirmPair)}>
          {busy ? <LoaderCircle className="spin" size={18} /> : <Play size={18} fill="currentColor" />}
          {busy ? (job?.status === "processing" ? "Processing image…" : "Queuing image…") : "Process image"}
        </button>
        <p className="settings-reassurance">Original scientific data and geospatial metadata remain unchanged.</p>
      </div>
    </aside>
  );
}

export function ProcessingWorkspace({ compact = false, active = "/enhance" }: { compact?: boolean; active?: string }) {
  const runtime = useRuntime();
  const vault = useSessionVault();
  const [localResource, setLocalResource] = useState<ImageResource | null>(null);
  const [uploading, setUploading] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [referenceResource, setReferenceResource] = useState<ImageResource | null>(null);
  const [referenceBusy, setReferenceBusy] = useState(false);
  const [metadataOpen, setMetadataOpen] = useState(false);
  const [networkError, setNetworkError] = useState<string | null>(null);
  const restoreAttempted = useRef(false);
  const activeResource = localResource ?? (vault.selectedImageId ? vault.resources.find((item) => item.image_id === vault.selectedImageId) ?? null : null);
  const activeJob = vault.selectedJob?.image_id === activeResource?.image_id ? vault.selectedJob : null;
  const sourceRequest = useCallback(() => activeResource ? api.sourcePreview(activeResource.image_id, activeResource.access_token) : Promise.reject(new Error("No image selected")), [activeResource?.image_id, activeResource?.access_token]);
  const outputRequest = useCallback(() => activeJob && activeResource ? api.outputPreview(activeJob.job_id, activeResource.access_token) : Promise.reject(new Error("No completed output")), [activeJob?.job_id, activeResource?.access_token]);
  const sourcePreview = usePreview(activeResource ? sourceRequest : null, activeResource?.image_id ?? null);
  const outputPreview = usePreview(activeJob?.status === "completed" ? outputRequest : null, activeJob?.status === "completed" ? activeJob.job_id : null);

  const uploadFile = useCallback(async (file: File, asReference = false) => {
    if (asReference) setReferenceBusy(true);
    else { setUploading(true); setMessage(null); setNetworkError(null); }
    try {
      const uploaded = await api.upload(file);
      const resource: ImageResource = { ...uploaded, file_name: file.name, saved_at: Date.now() };
      vault.addResource(resource);
      if (asReference) {
        setReferenceResource(resource);
        if (activeResource) vault.selectImage(activeResource.image_id);
      } else {
        setLocalResource(resource);
        setReferenceResource(null);
        setMessage(`Inspected ${file.name}. Source preview is a separate display derivative.`);
      }
    } catch (reason) {
      const detail = reason instanceof ApiError ? reason.message : "Upload failed. Check the file and local backend.";
      if (!asReference) setNetworkError(detail);
      else setMessage(detail);
    } finally {
      setUploading(false);
      setReferenceBusy(false);
    }
  }, [vault, activeResource]);

  useEffect(() => {
    if (!vault.ready || restoreAttempted.current) return;
    restoreAttempted.current = true;
    const restored = vault.resources.find((item) => item.image_id === vault.selectedImageId) ?? vault.resources.at(-1);
    if (restored) setLocalResource(restored);
  }, [vault.ready, vault.resources, vault.selectedImageId]);

  const runProcessing = async (model: string, scale: number, device: "auto" | "cpu" | "cuda", confirmNir: boolean, confirmPair: boolean) => {
    if (!activeResource) return;
    setProcessing(true);
    setNetworkError(null);
    setMessage("Submitting job to the local processing queue…");
    vault.selectJob(null);
    try {
      const payload: EnhancePayload = {
        image_id: activeResource.image_id,
        model,
        scale,
        device,
        confirm_nir: confirmNir,
        ...(referenceResource ? { reference_image_id: referenceResource.image_id, confirm_reference_pairing: confirmPair } : {}),
      };
      const accepted = await api.enhance(payload, activeResource.access_token, referenceResource?.access_token);
      setMessage(`Job queued · position ${accepted.queue_position}`);
      let finalJob: Job | null = null;
      for (let attempt = 0; attempt < 360; attempt += 1) {
        await new Promise((resolve) => window.setTimeout(resolve, 850));
        finalJob = await api.job(accepted.job_id, activeResource.access_token);
        vault.selectJob(finalJob);
        if (finalJob.status === "completed" || finalJob.status === "failed") break;
        setMessage(finalJob.status === "processing" ? "Enhancement is running…" : `Waiting in queue · ${finalJob.status}`);
      }
      if (!finalJob || (finalJob.status !== "completed" && finalJob.status !== "failed")) {
        setMessage("Still processing. This job remains available in History while the local session is active.");
      } else if (finalJob.status === "completed") {
        setMessage(`Completed in ${formatDuration(finalJob.result?.elapsed_seconds)} · ${finalJob.result?.device ?? "device not reported"}`);
      } else {
        setNetworkError(finalJob.error ?? "Processing failed. Check the input and selected model compatibility.");
      }
    } catch (reason) {
      setNetworkError(reason instanceof ApiError ? reason.message : "Processing request failed.");
    } finally {
      setProcessing(false);
    }
  };

  const downloadOutput = async () => {
    if (!activeJob || !activeResource) return;
    try {
      const blob = await api.download(activeJob.job_id, activeResource.access_token);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      const ext = activeResource.inspection.format.toLowerCase().replace("jpeg", "jpg").replace("geotiff", "tif");
      const blobExt = blob.type === "image/tiff" ? "tif" : blob.type === "image/png" ? "png" : blob.type === "image/jpeg" ? "jpg" : ext;
      anchor.download = `satvision-${activeJob.job_id}.${blobExt}`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      setNetworkError(reason instanceof Error ? reason.message : "Download failed.");
    }
  };

  const error = networkError ?? sourcePreview.error ?? outputPreview.error;
  return (
    <div className={`workspace-grid${compact ? " workspace-grid--compact" : ""}`}>
      {!compact && <WorkspaceSidebar active={active} />}
      <section className="workspace-panel">
        <div className="workspace-panel__header">
          <div><p className="eyebrow">Local processing workspace</p><h1>{compact ? "Satellite image enhancement" : pageTitle(active)}</h1><p>Inspect the source, select a compatible route, and compare the real output.</p></div>
          <div className="workspace-panel__actions">
            <div className="view-tabs" role="tablist" aria-label="Workspace view">
              <button className={!metadataOpen ? "is-active" : ""} role="tab" aria-selected={!metadataOpen} onClick={() => setMetadataOpen(false)}><ImageIcon size={15} /> Workspace</button>
              <button className={metadataOpen ? "is-active" : ""} role="tab" aria-selected={metadataOpen} disabled={!activeResource} onClick={() => setMetadataOpen(true)}><Layers3 size={15} /> Metadata</button>
            </div>
            {activeJob?.status === "completed" && <button className="icon-button download-button" title="Download original-precision result" aria-label="Download processed image" onClick={() => void downloadOutput()}><ArrowDownToLine size={18} /></button>}
          </div>
        </div>

        {error && <div className="alert alert--error" role="alert"><X size={17} />{error}</div>}
        {message && !error && <div className="alert alert--info" role="status"><Check size={16} />{message}</div>}
        {metadataOpen && activeResource ? <MetadataPanel info={activeResource.inspection} /> : (
          <div className="workspace-display">
            {activeResource && sourcePreview.url ? (
              <ImageComparison
                before={sourcePreview.url}
                after={activeJob?.status === "completed" ? outputPreview.url : null}
                sourceSize={`${activeResource.inspection.width} × ${activeResource.inspection.height}`}
                outputSize={activeJob?.result ? `${activeJob.result.output_dimensions[0]} × ${activeJob.result.output_dimensions[1]}` : undefined}
              />
            ) : activeResource && sourcePreview.error ? (
              <div className="preview-unavailable"><FileImage size={28} /><strong>Display preview unavailable</strong><p>The scientific source remains available to the processing engine. Try the local TIFF support or check the API status.</p></div>
            ) : (
              <DropTarget busy={uploading} onFile={(file) => void uploadFile(file)} />
            )}
            {activeResource && <div className="workspace-image-meta"><span><b>{activeResource.file_name}</b><small>{activeResource.inspection.format} · {activeResource.inspection.dtype} · {activeResource.inspection.category}</small></span><button className="text-button" onClick={() => { setLocalResource(null); vault.selectImage(null); vault.selectJob(null); setReferenceResource(null); setMessage(null); }}>Choose another</button></div>}
            {activeResource && activeJob?.status === "completed" && activeJob.result && (
              <div className="result-strip">
                <span><Sparkles size={15} /><b>{activeJob.result.selected_model}</b></span>
                <span>×{activeJob.result.scaling_factor} · {activeJob.result.native_ai_scaling ? "native AI" : "interpolation"}</span>
                <span>{formatDuration(activeJob.result.elapsed_seconds)} · {activeJob.result.device}</span>
                {activeJob.result.reference_metrics?.pooled && <span>PSNR {activeJob.result.reference_metrics.pooled.psnr_db?.toFixed(2)} dB · SSIM {activeJob.result.reference_metrics.pooled.ssim?.toFixed(4)} · MAE {activeJob.result.reference_metrics.pooled.mae?.toFixed(2)}</span>}
              </div>
            )}
            {activeJob?.result?.warnings?.map((warning, index) => <p className="inline-note" key={`${index}-${warning}`}><CircleHelp size={15} />{warning}</p>)}
            {activeResource && <p className="preview-disclaimer"><ShieldCheck size={14} />Display preview only · use Download for the preserved scientific result{activeResource.inspection.geographic?.crs ? ` · ${activeResource.inspection.geographic.crs}` : ""}</p>}
          </div>
        )}
        {!activeResource && <div className="workspace-empty-note"><span>Supported inputs</span> PNG · JPEG · TIFF · GeoTIFF · single and multi-band imagery</div>}
      </section>
      <ProcessingSettings key={`${activeResource?.image_id ?? "empty"}:${referenceResource?.image_id ?? "none"}`} info={activeResource?.inspection ?? null} models={runtime.models} cudaAvailable={Boolean(runtime.system?.cuda_available)} busy={uploading || processing || referenceBusy} job={activeJob} onProcess={(model, scale, device, nir, pair) => void runProcessing(model, scale, device, nir, pair)} onReference={(file) => { if (file) void uploadFile(file, true); else setReferenceResource(null); }} />
    </div>
  );
}

function pageTitle(path: string): string {
  return ({ "/comparison": "Image comparison", "/analysis": "Image analysis", "/history": "Processing history" } as Record<string, string>)[path] ?? "Satellite image enhancement";
}

export function ComparisonPage() {
  const vault = useSessionVault();
  const job = vault.selectedJob;
  const resource = vault.resources.find((item) => item.image_id === job?.image_id);
  const beforeRequest = useCallback(() => resource ? api.sourcePreview(resource.image_id, resource.access_token) : Promise.reject(new Error("Source capability is unavailable")), [resource?.image_id, resource?.access_token]);
  const afterRequest = useCallback(() => job && resource ? api.outputPreview(job.job_id, resource.access_token) : Promise.reject(new Error("No completed job selected")), [job?.job_id, resource?.access_token]);
  const before = usePreview(job && resource ? beforeRequest : null, job?.image_id ?? null);
  const after = usePreview(job?.status === "completed" && resource ? afterRequest : null, job?.status === "completed" ? job.job_id : null);
  return (
    <div className="page-wrap workspace-page">
      <WorkspaceSidebar active="/comparison" />
      <main className="content-panel">
        <p className="eyebrow">Visual inspection</p><h1>Image comparison</h1><p className="page-lede">Compare the uploaded source preview with the processed display preview. The original scientific output is available separately as a download.</p>
        {job?.status === "completed" && resource && before.url ? <ImageComparison before={before.url} after={after.url} sourceSize={`${resource.inspection.width} × ${resource.inspection.height}`} outputSize={job.result ? `${job.result.output_dimensions[0]} × ${job.result.output_dimensions[1]}` : undefined} /> : <div className="empty-state"><Columns2 size={30} /><h2>No completed comparison yet</h2><p>Process an image in the workspace to create a source and output comparison.</p><Link className="button button--primary" href="/enhance">Open enhancement workspace</Link></div>}
        {(before.error || after.error) && <div className="alert alert--error" role="alert">{before.error ?? after.error}</div>}
      </main>
    </div>
  );
}
