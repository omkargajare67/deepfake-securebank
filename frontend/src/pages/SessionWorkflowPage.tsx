import React, { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { apiClient, ApiError, isAbortError } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type {
  BehaviourEventPayload,
  DecisionData,
  LivenessChallengeData,
  MediaAssetItem,
  MediaCapabilities,
  SessionAnalysisSummary,
  SessionHistoryData,
} from "../types/api";
import { ErrorPage } from "./ErrorPage";

function getFileExtension(name: string): string {
  const idx = name.lastIndexOf(".");
  return idx >= 0 ? name.slice(idx + 1).toLowerCase() : "";
}

function getModuleStatus(
  analysis: SessionAnalysisSummary | undefined,
  isBusy: boolean,
  prerequisiteReady: boolean
): string {
  if (isBusy) return "processing";
  if (!analysis) return prerequisiteReady ? "ready" : "pending";
  if (analysis.error_code === "MODEL_NOT_AVAILABLE") return "model_unavailable";
  if ((analysis.predicted_class || "").toUpperCase() === "INCONCLUSIVE") return "inconclusive";
  return analysis.status;
}

export function SessionWorkflowPage() {
  const { sessionId } = useParams<{ sessionId: string }>();

  const [capabilities, setCapabilities] = useState<MediaCapabilities | null>(null);
  const [history, setHistory] = useState<SessionHistoryData | null>(null);
  const [assets, setAssets] = useState<MediaAssetItem[]>([]);
  const [latestDecision, setLatestDecision] = useState<DecisionData | null>(null);

  const [loading, setLoading] = useState(true);
  const [accessDenied, setAccessDenied] = useState(false);
  const [notFound, setNotFound] = useState(false);

  const [mediaType, setMediaType] = useState<"video" | "audio">("video");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [livenessChallenge, setLivenessChallenge] = useState<LivenessChallengeData | null>(null);
  const [behaviourEventsBuffer, setBehaviourEventsBuffer] = useState<BehaviourEventPayload[]>([]);
  const [uploading, setUploading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [stepUpAvailable, setStepUpAvailable] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const loadState = useCallback(async (signal?: AbortSignal) => {
    if (!sessionId || !sessionId.trim()) {
      setNotFound(true);
      setLoading(false);
      return;
    }
    setLoading(true);
    setAccessDenied(false);
    setNotFound(false);
    setError(null);
    try {
      const [caps, hist, media] = await Promise.all([
        apiClient.getMediaCapabilities(signal),
        apiClient.getSessionHistory(sessionId, signal),
        apiClient.getSessionMedia(sessionId, signal),
      ]);
      if (signal?.aborted) return;
      setCapabilities(caps);
      setHistory(hist);
      setAssets(media || []);
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) return;
      if (err instanceof ApiError) {
        if (err.status === 403) setAccessDenied(true);
        else if (err.status === 404) setNotFound(true);
        else setError(err.message);
      } else {
        setError("Failed to load verification session.");
      }
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, [sessionId]);

  useEffect(() => {
    setLatestDecision(null);
    setStatusMessage(null);
    setSelectedFile(null);
    setLivenessChallenge(null);
    const controller = new AbortController();
    loadState(controller.signal);
    return () => {
      controller.abort();
    };
  }, [loadState]);

  useEffect(() => {
    if (!sessionId) return;
    const pushEvent = (action: BehaviourEventPayload["event_action"], outcome: BehaviourEventPayload["outcome"]) => {
      setBehaviourEventsBuffer((prev) => [
        ...prev.slice(-39),
        {
          event_category: "focus_visibility",
          event_action: action,
          outcome,
          timestamp: new Date().toISOString(),
        },
      ]);
    };
    const onVisibility = () => {
      pushEvent(document.hidden ? "tab_hidden" : "tab_visible", document.hidden ? "interrupted" : "success");
    };
    const onBlur = () => pushEvent("window_blur", "interrupted");
    const onFocus = () => pushEvent("window_focus", "success");

    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("blur", onBlur);
    window.addEventListener("focus", onFocus);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("focus", onFocus);
    };
  }, [sessionId]);

  const validateFile = (file: File, type: "video" | "audio"): string | null => {
    if (!capabilities) return "Media capabilities not loaded yet.";
    const ext = getFileExtension(file.name);
    const allowedExts =
      type === "video"
        ? capabilities.supported_formats?.video_extensions ?? []
        : capabilities.supported_formats?.audio_extensions ?? [];
    const maxBytes =
      type === "video"
        ? capabilities.upload_limits?.max_video_upload_size_bytes ?? 0
        : capabilities.upload_limits?.max_audio_upload_size_bytes ?? 0;

    if (!allowedExts.includes(ext)) {
      return `Unsupported ${type} extension '.${ext}'. Allowed: ${allowedExts.join(", ")}.`;
    }
    if (file.size <= 0) {
      return "Selected file is empty.";
    }
    if (file.size > maxBytes) {
      const maxMb = (maxBytes / (1024 * 1024)).toFixed(1);
      return `File exceeds backend ${type} limit of ${maxMb} MiB.`;
    }
    return null;
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sessionId || !selectedFile || uploading) return;

    const validationError = validateFile(selectedFile, mediaType);
    if (validationError) {
      setError(validationError);
      return;
    }

    setUploading(true);
    setError(null);
    setStatusMessage(null);
    try {
      await apiClient.uploadMedia(mediaType, sessionId, selectedFile);
      setSelectedFile(null);
    setLivenessChallenge(null);
      setStatusMessage(`${mediaType.toUpperCase()} uploaded and validated by backend.`);
      await loadState();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Media upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const runAction = async (label: string, fn: () => Promise<unknown>) => {
    if (busyAction) return;
    setBusyAction(label);
    setError(null);
    setStatusMessage(null);
    try {
      await fn();
      setStatusMessage(`${label} completed.`);
      await loadState();
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.code === "MODEL_NOT_AVAILABLE"
            ? `${label} unavailable (${err.code}): ${err.message}`
            : err.message
          : `${label} failed.`;
      await loadState();
      setError(msg);
    } finally {
      setBusyAction(null);
    }
  };

  const handleDecision = async () => {
    if (!sessionId || busyAction) return;
    setBusyAction("Policy Decision");
    setError(null);
    setStatusMessage(null);
    try {
      const dec = await apiClient.evaluateDecision(sessionId, stepUpAvailable);
      setLatestDecision(dec);
      setStatusMessage(`Decision evaluated: ${dec.decision_status}`);
      await loadState();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Decision evaluation failed.";
      await loadState();
      setError(msg);
    } finally {
      setBusyAction(null);
    }
  };

  if (accessDenied) {
    return (
      <ErrorPage
        code={403}
        title="Access Denied"
        message="You do not have permission to access this verification session."
      />
    );
  }

  if (notFound) {
    return (
      <ErrorPage
        code={404}
        title="Session Not Found"
        message="The requested verification session does not exist."
      />
    );
  }

  if (loading) {
    return (
      <div className="card" role="status" aria-live="polite">
        <span className="tech-label">Loading Session Telemetry</span>
        <p className="muted" style={{ margin: "0.35rem 0 0" }}>Loading verification workflow...</p>
        <div className="progress-track">
          <div className="progress-bar-indeterminate" />
        </div>
      </div>
    );
  }

  const videoAsset = assets.find((a) => a.media_type === "video");
  const audioAsset = assets.find((a) => a.media_type === "audio");
  const persistedDecision = history?.decisions?.[0] || null;
  const activeDecision = latestDecision || persistedDecision;

  const latestByType = (type: string): SessionAnalysisSummary | undefined =>
    history?.analyses.find((a) => a.analysis_type === type);

  const videoAnalysis = latestByType("video");
  const audioAnalysis = latestByType("audio");
  const livenessAnalysis = latestByType("liveness");
  const behaviourAnalysis = latestByType("behaviour");
  const fusionAnalysis = latestByType("multimodal");

  const analysisModules = [
    {
      key: "video",
      title: "Video Deepfake Analysis",
      description: "Extracts bounded frames and evaluates synthetic facial manipulation cues.",
      actionLabel: "Run Video",
      busyKey: "Video Analysis",
      disabled: !videoAsset || Boolean(busyAction),
      analysis: videoAnalysis,
      ready: Boolean(videoAsset),
      onRun: () => videoAsset && runAction("Video Analysis", () => apiClient.runVideoAnalysis(videoAsset.id)),
    },
    {
      key: "audio",
      title: "Audio Deepfake Analysis",
      description: "Decodes speech waveforms into LFCC/Log-Mel features for spoof detection.",
      actionLabel: "Run Audio",
      busyKey: "Audio Analysis",
      disabled: !audioAsset || Boolean(busyAction),
      analysis: audioAnalysis,
      ready: Boolean(audioAsset),
      onRun: () => audioAsset && runAction("Audio Analysis", () => apiClient.runAudioAnalysis(audioAsset.id)),
    },
    {
      key: "liveness",
      title: "Facial Liveness",
      description: "Experimental presentation-attack detection across sampled video frames.",
      actionLabel: "Run Liveness",
      busyKey: "Liveness Analysis",
      disabled: !videoAsset || Boolean(busyAction),
      analysis: livenessAnalysis,
      ready: Boolean(videoAsset),
      onRun: () =>
        videoAsset &&
        runAction("Liveness Analysis", async () => {
          const cid = livenessChallenge?.challenge_id;
          setLivenessChallenge(null);
          return apiClient.runLivenessAnalysis(videoAsset.id, cid);
        }),
    },
    {
      key: "behaviour",
      title: "Behavioural Analysis",
      description: "Privacy-minimized session timing and upload burst anomaly signals.",
      actionLabel: "Run Behaviour",
      busyKey: "Behaviour Analysis",
      disabled: !sessionId || Boolean(busyAction),
      analysis: behaviourAnalysis,
      ready: Boolean(sessionId),
      onRun: () =>
        sessionId &&
        runAction("Behaviour Analysis", async () => {
          if (behaviourEventsBuffer.length > 0) {
            const batch = behaviourEventsBuffer.slice(0, 50);
            setBehaviourEventsBuffer([]);
            try {
              await apiClient.recordBehaviourEvents(sessionId, batch);
            } catch {
              // Non-fatal: server still analyzes authoritative backend events
            }
          }
          return apiClient.runBehaviourAnalysis(sessionId);
        }),
    },
    {
      key: "multimodal",
      title: "Multimodal Fusion",
      description: "Combines persisted modality signals into an experimental risk indicator.",
      actionLabel: "Run Fusion",
      busyKey: "Multimodal Fusion",
      disabled: !sessionId || Boolean(busyAction),
      analysis: fusionAnalysis,
      ready: Boolean(sessionId),
      onRun: () => sessionId && runAction("Multimodal Fusion", () => apiClient.runFusionAnalysis(sessionId)),
    },
  ];

  return (
    <div className="page-container">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-label">Verification Workflow</span>
          <h1 className="editorial-title">
            Session {history?.session_reference || sessionId}
          </h1>
          <p className="muted" style={{ margin: "0.35rem 0 0" }}>
            ID: <code>{sessionId}</code> · Type: {history?.verification_type} ·{" "}
            <StatusBadge status={history?.session_status} />
          </p>
        </div>
        <Link className="btn btn-secondary" to={`/sessions/${sessionId}/report`}>
          View Full Report &amp; Audit Log
        </Link>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
      {statusMessage && (
        <div className="alert alert-info" role="status">
          {statusMessage}
        </div>
      )}

      {/* Area 1: Media Submission */}
      <section className="card" aria-labelledby="upload-heading">
        <div className="grid-2" style={{ alignItems: "start" }}>
          <div>
            <span className="tech-label">Step 01 · Biometric Ingestion</span>
            <h2 id="upload-heading" className="section-title" style={{ marginTop: "0.25rem" }}>
              Media Submission
            </h2>
            {capabilities && (
              <p className="muted">
                Video: {(capabilities.supported_formats?.video_extensions ?? []).join(", ")} (max{" "}
                {((capabilities.upload_limits?.max_video_upload_size_bytes ?? 0) / (1024 * 1024)).toFixed(0)} MiB) · Audio:{" "}
                {(capabilities.supported_formats?.audio_extensions ?? []).join(", ")} (max{" "}
                {((capabilities.upload_limits?.max_audio_upload_size_bytes ?? 0) / (1024 * 1024)).toFixed(0)} MiB)
              </p>
            )}
            <form onSubmit={handleUpload}>
              <div className="form-group">
                <label htmlFor="media-type">Media Type</label>
                <select
                  id="media-type"
                  value={mediaType}
                  onChange={(e) => setMediaType(e.target.value as "video" | "audio")}
                >
                  <option value="video">Video</option>
                  <option value="audio">Audio</option>
                </select>
              </div>
              <div className="form-group">
                <label htmlFor="media-file">Select File</label>
                <input
                  id="media-file"
                  type="file"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
              </div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={uploading || !selectedFile}
              >
                {uploading ? "Uploading & Validating..." : "Upload Media"}
              </button>
              {uploading && (
                <div className="progress-track">
                  <div className="progress-bar-indeterminate" />
                </div>
              )}
            </form>
          </div>

          <div>
            <span className="tech-label">Staged Media Assets</span>
            <h3 className="section-title" style={{ marginTop: "0.25rem" }}>
              Uploaded Assets ({assets.length})
            </h3>
            {assets.length === 0 ? (
              <div className="module-meta">
                No biometric media uploaded for this session yet.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                {assets.map((a) => (
                  <div key={a.id} className="module-meta" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
                    <span>
                      <strong>{a.media_type.toUpperCase()}</strong> · {a.mime_type} ·{" "}
                      {(a.file_size_bytes / 1024).toFixed(1)} KiB
                    </span>
                    <StatusBadge status={a.processing_status} />
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Area 2: AI Analysis Modules & Policy Decision */}
      <section aria-labelledby="analysis-heading" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
        <div>
          <span className="tech-label">Step 02 · Multimodal Intelligence</span>
          <h2 id="analysis-heading" className="section-title" style={{ margin: "0.25rem 0 0" }}>
            AI Analysis &amp; Policy Decision
          </h2>
          {busyAction && (
            <div className="alert alert-info" role="status" style={{ marginTop: "0.75rem" }}>
              Processing: {busyAction}...
            </div>
          )}
        </div>

        <div className="grid-modules">
          {analysisModules.map((mod) => {
            const modStatus = getModuleStatus(
              mod.analysis,
              busyAction === mod.busyKey,
              mod.ready
            );
            return (
              <article key={mod.key} className="module-card">
                <div>
                  <div className="module-card-header">
                    <h3 style={{ margin: 0, fontSize: "1rem" }}>{mod.title}</h3>
                    <StatusBadge status={modStatus} />
                  </div>
                  <p className="muted" style={{ margin: "0.45rem 0 0.75rem" }}>
                    {mod.description}
                  </p>
                </div>

                {mod.analysis ? (
                  <div className="module-meta">
                    <div>
                      Model: {mod.analysis.model_loaded === false ? "Not loaded" : mod.analysis.model_loaded === true ? "Loaded" : "N/A"} ·{" "}
                      Preproc: {mod.analysis.preprocessing_succeeded === false ? "Failed" : mod.analysis.preprocessing_succeeded === true ? "OK" : "N/A"} ·{" "}
                      Inference: {mod.analysis.inference_completed === false ? "Not run" : mod.analysis.inference_completed === true ? "Completed" : mod.analysis.status}
                    </div>
                    <div style={{ marginTop: "0.3rem" }}>
                      Predicted: <strong>{mod.analysis.predicted_class || "N/A"}</strong>
                      {typeof mod.analysis.fake_probability === "number" ? (
                        <>
                          {" "}
                          · Fake: <strong>{(mod.analysis.fake_probability * 100).toFixed(1)}%</strong> · Real:{" "}
                          <strong>{((1 - mod.analysis.fake_probability) * 100).toFixed(1)}%</strong>
                        </>
                      ) : typeof mod.analysis.risk_score === "number" ? (
                        <>
                          {" "}
                          · Risk Score: <strong>{mod.analysis.risk_score.toFixed(1)}%</strong>
                        </>
                      ) : null}{" "}
                      ·{" "}
                      {mod.analysis.is_calibrated
                        ? "Calibrated"
                        : "Experimental / Uncalibrated (Not a probability)"}
                    </div>
                    {mod.key === "liveness" && (
                      <div style={{ marginTop: "0.35rem", fontSize: "0.85rem" }}>
                        <div>
                          Liveness:{" "}
                          <strong>
                            {mod.analysis.error_code === "MODEL_NOT_AVAILABLE"
                              ? "MODEL UNAVAILABLE"
                              : mod.analysis.status === "failed"
                                ? "FAILED"
                                : mod.analysis.predicted_class === "SPOOF"
                                  ? "SUSPECTED SPOOF"
                                  : mod.analysis.predicted_class === "LIVE"
                                    ? "LIVE (experimental)"
                                    : mod.analysis.predicted_class || "INCONCLUSIVE"}
                          </strong>{" "}
                          · Face:{" "}
                          {mod.analysis.face_detected === true
                            ? `Detected (${mod.analysis.quality_status || "ok"})`
                            : mod.analysis.face_detected === false
                              ? `Not detected (${mod.analysis.quality_status || "unknown"})`
                              : "N/A"}
                        </div>
                        {mod.analysis.challenge_type && (
                          <div>
                            Challenge ({mod.analysis.challenge_type}):{" "}
                            <strong>
                              {mod.analysis.challenge_completed ? "Completed" : "Incomplete"}
                            </strong>
                          </div>
                        )}
                        {mod.analysis.presentation_attack_suspected && (
                          <div style={{ color: "#fca5a5", marginTop: "0.2rem" }}>
                            Warning: Experimental presentation-attack cues detected.
                          </div>
                        )}
                      </div>
                    )}
                    {mod.key === "behaviour" && (
                      <div style={{ marginTop: "0.35rem", fontSize: "0.85rem" }}>
                        <div>
                          Risk Level:{" "}
                          <strong>{mod.analysis.risk_level || mod.analysis.predicted_class || "INCONCLUSIVE"}</strong>{" "}
                          · Events: {mod.analysis.events_analyzed ?? 0} · Coverage:{" "}
                          {typeof mod.analysis.evidence_coverage === "number"
                            ? `${(mod.analysis.evidence_coverage * 100).toFixed(0)}%`
                            : "N/A"}
                        </div>
                        <div className="muted" style={{ fontSize: "0.78rem" }}>
                          Buffered focus events: {behaviourEventsBuffer.length} · Assessed:{" "}
                          {new Date(mod.analysis.created_at).toLocaleTimeString()}
                        </div>
                      </div>
                    )}
                    {mod.analysis.error_message && (
                      <div style={{ marginTop: "0.35rem", color: "#fca5a5" }}>
                        {mod.analysis.error_code ? `[${mod.analysis.error_code}] ` : ""}
                        {mod.analysis.error_message}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="module-meta">No persisted execution record yet.</div>
                )}

                {mod.key === "liveness" && sessionId && (
                  <div style={{ marginBottom: "0.65rem" }}>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ width: "100%", marginBottom: livenessChallenge ? "0.45rem" : 0 }}
                      disabled={Boolean(busyAction)}
                      onClick={async () => {
                        setError(null);
                        setBusyAction("Liveness Challenge");
                        try {
                          const ch = await apiClient.createLivenessChallenge(sessionId);
                          setLivenessChallenge(ch);
                        } catch (err) {
                          setError(err instanceof Error ? err.message : "Failed to generate liveness challenge.");
                        } finally {
                          setBusyAction(null);
                        }
                      }}
                    >
                      {busyAction === "Liveness Challenge" ? "Generating Challenge..." : "Generate Liveness Challenge"}
                    </button>
                    {livenessChallenge && (
                      <div
                        className="module-meta"
                        style={{
                          padding: "0.45rem 0.6rem",
                          border: "1px solid rgba(139, 92, 246, 0.4)",
                          borderRadius: "4px",
                        }}
                      >
                        <div>
                          <strong>Challenge ({livenessChallenge.challenge_type}):</strong>{" "}
                          {livenessChallenge.instruction}
                        </div>
                        <div className="muted" style={{ fontSize: "0.78rem", marginTop: "0.15rem" }}>
                          Expires: {new Date(livenessChallenge.expires_at).toLocaleTimeString()} · Single-use
                        </div>
                      </div>
                    )}
                  </div>
                )}

                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={mod.disabled}
                  onClick={mod.onRun}
                >
                  {busyAction === mod.busyKey ? `Running ${mod.actionLabel}...` : mod.actionLabel}
                </button>
              </article>
            );
          })}

          {/* 6th Module: Authentication Policy Decision */}
          <article className="module-card" style={{ borderColor: "rgba(91, 61, 245, 0.45)" }}>
            <div>
              <div className="module-card-header">
                <h3 style={{ margin: 0, fontSize: "1rem" }}>Authentication Decision</h3>
                <StatusBadge
                  status={
                    busyAction === "Policy Decision"
                      ? "processing"
                      : activeDecision?.decision_status || "NO_DECISION_AVAILABLE"
                  }
                />
              </div>
              <p className="muted" style={{ margin: "0.45rem 0 0.75rem" }}>
                Evaluates persisted evidence against abstention-first calibration and consensus policy.
              </p>
            </div>

            <div className="form-group" style={{ marginBottom: "0.25rem" }}>
              <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", textTransform: "none", fontFamily: "var(--font-sans)", fontSize: "0.86rem" }}>
                <input
                  type="checkbox"
                  checked={stepUpAvailable}
                  onChange={(e) => setStepUpAvailable(e.target.checked)}
                />
                Independent step-up verification channel available
              </label>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={Boolean(busyAction)}
              onClick={handleDecision}
            >
              {busyAction === "Policy Decision" ? "Evaluating Policy..." : "Evaluate Decision"}
            </button>
          </article>
        </div>
      </section>

      {/* Persisted Decision & History Summary */}
      <section className="card" aria-labelledby="results-heading">
        <span className="tech-label">Step 03 · Persisted Outcome</span>
        <h2 id="results-heading" className="section-title" style={{ marginTop: "0.25rem" }}>
          Persisted Analyses &amp; Decision
        </h2>

        {activeDecision ? (
          <div className="alert alert-warning">
            {(() => {
              const fakeProb =
                typeof activeDecision.ai_fake_probability === "number"
                  ? activeDecision.ai_fake_probability
                  : typeof fusionAnalysis?.risk_score === "number"
                    ? fusionAnalysis.risk_score / 100
                    : null;
              const realProb =
                typeof activeDecision.ai_real_probability === "number"
                  ? activeDecision.ai_real_probability
                  : fakeProb !== null
                    ? 1 - fakeProb
                    : null;
              const realMax = activeDecision.probability_thresholds?.real_max_fake_probability ?? 0.25;
              const fakeMin = activeDecision.probability_thresholds?.fake_min_fake_probability ?? 0.75;
              const verdict =
                activeDecision.ai_suggested_verdict ??
                (fakeProb !== null
                  ? fakeProb <= realMax
                    ? "REAL_PERSON"
                    : fakeProb >= fakeMin
                      ? "FAKE_AI_GENERATED"
                      : "UNCERTAIN_BORDERLINE"
                  : null);
              const verdictLabel =
                verdict === "REAL_PERSON"
                  ? "REAL PERSON (Authentic)"
                  : verdict === "FAKE_AI_GENERATED"
                    ? "FAKE / AI-GENERATED"
                    : verdict === "UNCERTAIN_BORDERLINE"
                      ? "UNCERTAIN (Borderline)"
                      : "Unavailable";
              const verdictBadgeClass =
                verdict === "REAL_PERSON"
                  ? "badge badge-success"
                  : verdict === "FAKE_AI_GENERATED"
                    ? "badge badge-error"
                    : "badge badge-warning";

              return fakeProb !== null && realProb !== null ? (
                <div
                  style={{
                    marginBottom: "0.75rem",
                    padding: "0.75rem 0.9rem",
                    borderRadius: "6px",
                    background: "rgba(17, 17, 22, 0.72)",
                    border: "1px solid rgba(139, 92, 246, 0.35)",
                  }}
                >
                  <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.6rem" }}>
                    <strong>AI Suggested Result:</strong>
                    <span className={verdictBadgeClass}>{verdictLabel}</span>
                    <span>
                      Fake / AI-Generated: <strong>{(fakeProb * 100).toFixed(1)}%</strong> · Real Person:{" "}
                      <strong>{(100 - Number((fakeProb * 100).toFixed(1))).toFixed(1)}%</strong>
                    </span>
                  </div>
                  <div className="muted" style={{ marginTop: "0.35rem", fontSize: "0.85rem" }}>
                    Thresholds: Real Person &le; {(realMax * 100).toFixed(0)}% Fake · Borderline{" "}
                    {(realMax * 100).toFixed(0)}%–{(fakeMin * 100).toFixed(0)}% · Fake / AI-Generated &ge;{" "}
                    {(fakeMin * 100).toFixed(0)}% Fake
                  </div>
                </div>
              ) : null;
            })()}
            <strong>Decision Status:</strong>{" "}
            <StatusBadge status={activeDecision.decision_status} /> ·{" "}
            <strong>Next Action:</strong> {activeDecision.safe_next_action}
            <p style={{ margin: "0.5rem 0 0" }}>
              <strong>Reasons:</strong>{" "}
              {(activeDecision.decision_reasons ?? []).join(" ") || "None"}
            </p>
            <p className="muted" style={{ margin: "0.35rem 0 0" }}>
              Liveness Contribution:{" "}
              {livenessAnalysis
                ? livenessAnalysis.status === "failed"
                  ? "Liveness: FAILED (never treated as LIVE)"
                  : livenessAnalysis.predicted_class === "SPOOF"
                    ? "Liveness: SUSPECTED SPOOF (review required)"
                    : livenessAnalysis.predicted_class === "LIVE"
                      ? "Liveness: LIVE (experimental)"
                      : `Liveness: ${livenessAnalysis.predicted_class || "INCONCLUSIVE"}`
                : "Liveness: MISSING (not treated as LIVE)"}
            </p>
            <p className="muted" style={{ margin: "0.35rem 0 0" }}>
              Behavioural Contribution:{" "}
              {behaviourAnalysis
                ? behaviourAnalysis.status === "failed"
                  ? "Behaviour: FAILED (never treated as NORMAL)"
                  : ["ANOMALOUS", "ELEVATED_RISK", "HIGH_RISK"].includes(
                        (behaviourAnalysis.risk_level || behaviourAnalysis.predicted_class || "").toUpperCase()
                      )
                    ? `Behaviour: ${behaviourAnalysis.risk_level || behaviourAnalysis.predicted_class} (risk indicator raised)`
                    : `Behaviour: ${behaviourAnalysis.risk_level || behaviourAnalysis.predicted_class || "INCONCLUSIVE"} (experimental)`
                : "Behaviour: MISSING (not treated as NORMAL)"}
            </p>
            <p className="muted" style={{ margin: "0.35rem 0 0" }}>
              Experimental: {String(activeDecision.is_experimental)} · Calibrated:{" "}
              {String(activeDecision.is_calibrated)} · Production Approved:{" "}
              {String(activeDecision.is_production_approved)}
            </p>
          </div>
        ) : (
          <div className="alert alert-info">
            <strong>Decision Unavailable:</strong> No authentication decision has been persisted for
            this session yet.
          </div>
        )}
      </section>
    </div>
  );
}
