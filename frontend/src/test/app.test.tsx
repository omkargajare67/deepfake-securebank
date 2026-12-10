import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { ApiError, apiClient, configureApiAuth } from "../api/client";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { StartupSplash } from "../components/StartupSplash";
import { AuthProvider } from "../context/AuthContext";

function renderApp(initialEntries: string[] = ["/"]) {
  return render(
    <MemoryRouter initialEntries={initialEntries}>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </MemoryRouter>
  );
}

function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

describe("DeepFake SecureBank Frontend Integration (Mocked Test Fixtures)", () => {
  it("redirects unauthenticated users to /login and handles login success & failure", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    // 1. Failed login
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: "Invalid email or password." }, 401)
    );

    renderApp(["/"]);
    expect(await screen.findByRole("heading", { name: /operator sign in/i })).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/work email/i), {
      target: { value: "analyst@securebank.local" },
    });
    fireEvent.change(screen.getByLabelText(/password/i), {
      target: { value: "wrongpass123" },
    });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/invalid email or password/i);

    // 2. Successful login + dashboard load
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ access_token: "tok-123", token_type: "bearer", expires_in: 900 })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          id: "u1",
          email: "analyst@securebank.local",
          role: "analyst",
          is_active: true,
          created_at: "2026-12-04T00:00:00Z",
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          id: "u1",
          email: "analyst@securebank.local",
          role: "analyst",
          is_active: true,
          created_at: "2026-12-04T00:00:00Z",
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({ status: "healthy", service: "deepfake-securebank-api", version: "0.5.0", timestamp: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          status: "ready",
          service: "deepfake-securebank-api",
          version: "0.5.0",
          database: "connected",
          capabilities: { decision_engine: "ready", reports_history: "ready", video_model: "no_artifacts_loaded", audio_model: "no_artifacts_loaded", liveness_model: "no_artifacts_loaded", experimental_only: true },
          timestamp: "2026-12-04T00:00:00Z",
        })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: { items: [], total: 0, skip: 0, limit: 5 } }))
      .mockResolvedValueOnce(jsonResponse({ success: true, data: { items: [], total: 0, skip: 0, limit: 5 } }));

    fireEvent.change(screen.getByLabelText(/password/i), {
      target: { value: "CorrectPassword123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByRole("heading", { name: /identity intelligence/i })).toBeInTheDocument();
    expect(await screen.findByText(/experimental \/ not production-approved/i)).toBeInTheDocument();

    // 3. Logout clears client state
    fetchMock.mockResolvedValueOnce(jsonResponse({ message: "Logged out", revoked_at: "2026-12-04T00:00:00Z" }));
    fireEvent.click(screen.getByRole("button", { name: /sign out/i }));
    expect(await screen.findByRole("heading", { name: /operator sign in/i })).toBeInTheDocument();
    expect(window.sessionStorage.getItem("securebank_access_token")).toBeNull();
  });

  it("attaches bearer token and handles 429 Retry-After and 5xx safely", async () => {
    configureApiAuth(() => "bearer-xyz", () => {});
    const fetchMock = vi.spyOn(globalThis, "fetch");

    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: "Rate limit exceeded." }, 429, { "Retry-After": "15" })
    );
    await expect(apiClient.listSessions()).rejects.toMatchObject({
      status: 429,
      retryAfterSeconds: 15,
    });
    const sentHeaders = fetchMock.mock.calls[0][1]?.headers as Headers;
    expect(sentHeaders.get("Authorization")).toBe("Bearer bearer-xyz");

    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: "Traceback: secret" }, 500));
    try {
      await apiClient.listSessions();
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as ApiError).message).not.toContain("Traceback");
    }
  });

  it("validates upload extension/size, handles upload failure, and displays abstention/missing decision", async () => {
    window.sessionStorage.setItem("securebank_access_token", "tok-abc");
    const fetchMock = vi.spyOn(globalThis, "fetch");

    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            media_probing: { available: true },
            ffmpeg: { available: true },
            upload_limits: {
              max_video_upload_size_bytes: 1024,
              max_audio_upload_size_bytes: 1024,
              max_video_duration_seconds: 60,
              max_audio_duration_seconds: 60,
            },
            supported_formats: {
              video_extensions: ["mp4"],
              audio_extensions: ["wav"],
            },
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "s1",
            session_reference: "KYC-TEST-1",
            verification_type: "multimodal_auth",
            session_status: "pending",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
            media_asset_count: 0,
            media_types_present: [],
            evidence_availability: {},
            analyses: [],
            decisions: [],
            audit_events: [],
          },
        })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: [] }));

    renderApp(["/sessions/s1"]);

    expect(await screen.findByText(/decision unavailable/i)).toBeInTheDocument();

    // Disallowed file extension rejected client-side before upload
    const badFile = new File(["hello"], "malware.exe", { type: "application/octet-stream" });
    fireEvent.change(screen.getByLabelText(/select file/i), { target: { files: [badFile] } });
    fireEvent.click(screen.getByRole("button", { name: /upload media/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/unsupported video extension/i);

    // Valid extension but backend upload failure
    const okFile = new File(["1234"], "clip.mp4", { type: "video/mp4" });
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: "Corrupt video container." }, 422));
    fireEvent.change(screen.getByLabelText(/select file/i), { target: { files: [okFile] } });
    fireEvent.click(screen.getByRole("button", { name: /upload media/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/corrupt video container/i);
  });

  it("displays empty decision history, 403 permission denied, and record conflict on report", async () => {
    window.sessionStorage.setItem("securebank_access_token", "tok-abc");
    const fetchMock = vi.spyOn(globalThis, "fetch");

    // 1. Empty decision history
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: { items: [], total: 0, skip: 0, limit: 20 } }));

    renderApp(["/decisions"]);
    expect(await screen.findByText(/no authentication decisions match/i)).toBeInTheDocument();

    // 2. Report with INCONCLUSIVE_RECORD_CONFLICT
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            report_id: "r1",
            generated_at: "2026-12-04T00:00:00Z",
            session_id: "s1",
            session_reference: "KYC-CONFLICT",
            verification_type: "multimodal_auth",
            session_status: "completed",
            report_status: "INCONCLUSIVE_RECORD_CONFLICT",
            safe_next_action: "ROUTE_TO_ANALYST_REVIEW",
            risk_score_100: null,
            reason_codes: ["DECISION_SNAPSHOT_CONFLICT"],
            explanations: ["Integrity warning: snapshot conflict."],
            evidence_by_modality: {},
            media_asset_count: 1,
            analysis_count: 1,
            decision_count: 1,
            audit_event_count: 1,
            is_experimental: true,
            is_calibrated: false,
            is_production_approved: false,
            limitations: ["Conflict detected."],
            disclaimer: "Experimental only.",
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "s1",
            session_reference: "KYC-CONFLICT",
            verification_type: "multimodal_auth",
            session_status: "completed",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
            media_asset_count: 1,
            media_types_present: ["video"],
            evidence_availability: {},
            analyses: [],
            decisions: [],
            audit_events: [],
          },
        })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: { items: [], total: 0, skip: 0, limit: 50 } }));

    renderApp(["/sessions/s1/report"]);
    expect(await screen.findByText(/record conflict detected/i)).toBeInTheDocument();
    expect(screen.getByText(/uncalibrated \/ experimental/i)).toBeInTheDocument();

    // 3. 403 Permission denied
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(jsonResponse({ detail: "Forbidden" }, 403))
      .mockResolvedValueOnce(jsonResponse({ detail: "Forbidden" }, 403))
      .mockResolvedValueOnce(jsonResponse({ detail: "Forbidden" }, 403));

    renderApp(["/sessions/s2/report"]);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /403 — access denied/i })).toBeInTheDocument();
    });
  });

  it("renders /sessions/new, handles creation failure & success, navigates back/forward, and catches errors in ErrorBoundary", async () => {
    window.sessionStorage.setItem("securebank_access_token", "tok-abc");
    const fetchMock = vi.spyOn(globalThis, "fetch");

    // Initial auth/me
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
    );

    renderApp(["/sessions/new"]);
    expect(await screen.findByRole("heading", { name: /new verification session/i })).toBeInTheDocument();

    // Creation failure ends loading state and displays error
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: "Session creation failed." }, 500));
    fireEvent.click(screen.getByRole("button", { name: /create session & continue/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/internal error/i);
    expect(screen.getByRole("button", { name: /create session & continue/i })).not.toBeDisabled();

    // Creation success navigates to /sessions/:sessionId and renders with real nested capabilities
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "sess-new-1",
            session_reference: "KYC-NEW-1",
            verification_type: "multimodal_auth",
            session_status: "pending",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            upload_limits: {
              max_video_upload_size_bytes: 104857600,
              max_audio_upload_size_bytes: 26214400,
              max_video_duration_seconds: 300,
              max_audio_duration_seconds: 180,
            },
            supported_formats: {
              video_extensions: ["mp4", "avi"],
              audio_extensions: ["wav", "mp3"],
            },
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "sess-new-1",
            session_reference: "KYC-NEW-1",
            verification_type: "multimodal_auth",
            session_status: "pending",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
            media_asset_count: 0,
            media_types_present: [],
            evidence_availability: {},
            analyses: [],
            decisions: [],
            audit_events: [],
          },
        })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: [] }));

    fireEvent.click(screen.getByRole("button", { name: /create session & continue/i }));
    expect(await screen.findByRole("heading", { name: /session kyc-new-1/i })).toBeInTheDocument();
    expect(screen.getByText(/mp4, avi/i)).toBeInTheDocument();

    // Failed session detail request ends loading and renders error
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(jsonResponse({ detail: "Not found" }, 404))
      .mockResolvedValueOnce(jsonResponse({ detail: "Not found" }, 404))
      .mockResolvedValueOnce(jsonResponse({ detail: "Not found" }, 404));

    renderApp(["/sessions/missing-id"]);
    expect(await screen.findByRole("heading", { name: /404 — session not found/i })).toBeInTheDocument();

    // ErrorBoundary catches rendering exception and offers Return to Dashboard
    const Boom = () => {
      throw new Error("Simulated render crash");
    };
    const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
    render(
      <MemoryRouter>
        <ErrorBoundary>
          <Boom />
        </ErrorBoundary>
      </MemoryRouter>
    );
    expect(screen.getByRole("heading", { name: /something went wrong/i })).toBeInTheDocument();
    expect(screen.getByText(/simulated render crash/i)).toBeInTheDocument();
    spyErr.mockRestore();
  });

  it("preserves 503 MODEL_NOT_AVAILABLE message and displays failed/experimental modality pipeline states", async () => {
    window.sessionStorage.setItem("securebank_access_token", "tok-abc");
    const fetchMock = vi.spyOn(globalThis, "fetch");

    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            upload_limits: {
              max_video_upload_size_bytes: 104857600,
              max_audio_upload_size_bytes: 26214400,
              max_video_duration_seconds: 300,
              max_audio_duration_seconds: 180,
            },
            supported_formats: {
              video_extensions: ["mp4"],
              audio_extensions: ["wav", "mp3"],
            },
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "sess-pipe-1",
            session_reference: "KYC-PIPE-1",
            verification_type: "multimodal_auth",
            session_status: "active",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
            media_asset_count: 2,
            media_types_present: ["audio", "video"],
            evidence_availability: { audio: "failed_or_pending", liveness: "available" },
            analyses: [
              {
                analysis_id: "a-aud-1",
                analysis_type: "audio",
                status: "failed",
                predicted_class: null,
                is_experimental: true,
                is_calibrated: false,
                error_code: "MODEL_NOT_AVAILABLE",
                error_message: "No trained audio model artifact is available.",
                model_loaded: false,
                preprocessing_succeeded: false,
                inference_completed: false,
                created_at: "2026-12-04T00:00:00Z",
              },
              {
                analysis_id: "a-liv-1",
                analysis_type: "liveness",
                status: "completed",
                predicted_class: "LIVE",
                is_experimental: true,
                is_calibrated: false,
                created_at: "2026-12-04T00:00:00Z",
              },
            ],
            decisions: [],
            audit_events: [],
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: [
            {
              id: "asset-aud-1",
              session_id: "sess-pipe-1",
              media_type: "audio",
              mime_type: "audio/wav",
              file_size_bytes: 2048,
              processing_status: "ready",
              created_at: "2026-12-04T00:00:00Z",
            },
          ],
        })
      );

    renderApp(["/sessions/sess-pipe-1"]);

    expect(await screen.findByText(/model_unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/model: not loaded/i)).toBeInTheDocument();
    expect(screen.getByText(/\[MODEL_NOT_AVAILABLE\] No trained audio model artifact is available\./i)).toBeInTheDocument();
    expect(screen.getAllByText(/experimental \/ uncalibrated \(not a probability\)/i).length).toBeGreaterThanOrEqual(1);

    // Triggering audio analysis when backend returns 503 preserves exact message (not 500 mask)
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse(
          {
            success: false,
            error: {
              code: "MODEL_NOT_AVAILABLE",
              message: "No trained or registered audio deepfake model artifact is available.",
            },
          },
          503
        )
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            upload_limits: { max_video_upload_size_bytes: 104857600, max_audio_upload_size_bytes: 26214400, max_video_duration_seconds: 300, max_audio_duration_seconds: 180 },
            supported_formats: { video_extensions: ["mp4"], audio_extensions: ["wav"] },
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            session_id: "sess-pipe-1",
            session_reference: "KYC-PIPE-1",
            verification_type: "multimodal_auth",
            session_status: "active",
            created_at: "2026-12-04T00:00:00Z",
            updated_at: "2026-12-04T00:00:00Z",
            media_asset_count: 1,
            media_types_present: ["audio"],
            evidence_availability: {},
            analyses: [],
            decisions: [],
            audit_events: [],
          },
        })
      )
      .mockResolvedValueOnce(jsonResponse({ success: true, data: [] }));

    fireEvent.click(screen.getByRole("button", { name: /run audio/i }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/MODEL_NOT_AVAILABLE/i);
    expect(alert).not.toHaveTextContent(/internal error/i);
  });

  it("renders custom DeepFake SecureBank atomic-glow StartupSplash, reveals branding, fades out, and supports Skip Intro", async () => {
    vi.useFakeTimers();
    try {
      const onComplete = vi.fn();
      const { container } = render(<StartupSplash onComplete={onComplete} />);

      const splash = screen.getByTestId("startup-splash");
      expect(splash).toBeInTheDocument();
      expect(container.querySelector("video")).toBeNull();
      expect(container.querySelector("canvas")).toBeTruthy();
      expect(screen.getByText("DeepFake SecureBank")).toBeInTheDocument();
      expect(splash.textContent?.toLowerCase()).not.toContain("aristotle");

      // Reveal phase at ~4100ms
      await act(async () => {
        vi.advanceTimersByTime(4200);
      });
      expect(container.querySelector(".brand-reveal-visible")).toBeTruthy();

      // Fade-out starts at 6300ms and completes 600ms later
      await act(async () => {
        vi.advanceTimersByTime(2200);
      });
      expect(splash.className).toContain("startup-splash-fading");

      await act(async () => {
        vi.advanceTimersByTime(650);
      });
      expect(screen.queryByTestId("startup-splash")).not.toBeInTheDocument();
      expect(onComplete).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }

    // Skip Intro button allows immediate continuation
    render(<StartupSplash />);
    const skipBtn = screen.getByRole("button", { name: /skip intro/i });
    fireEvent.click(skipBtn);
    expect(screen.queryByTestId("startup-splash")).not.toBeInTheDocument();
  });

  it("renders /reports directory with session links", async () => {
    window.sessionStorage.setItem("securebank_access_token", "tok-abc");
    const fetchMock = vi.spyOn(globalThis, "fetch");
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({ id: "u1", email: "a@b.com", role: "analyst", is_active: true, created_at: "2026-12-04T00:00:00Z" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          data: {
            items: [
              {
                session_id: "sess-r1",
                session_reference: "KYC-REP-1",
                verification_type: "multimodal_auth",
                session_status: "completed",
                created_at: "2026-12-04T00:00:00Z",
                updated_at: "2026-12-04T00:00:00Z",
              },
            ],
            total: 1,
            skip: 0,
            limit: 20,
          },
        })
      );

    renderApp(["/reports"]);
    expect(await screen.findByRole("heading", { name: /verification reports/i })).toBeInTheDocument();
    expect(await screen.findByText("KYC-REP-1")).toBeInTheDocument();
  });
});
