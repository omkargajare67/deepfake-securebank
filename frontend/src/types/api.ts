export interface APIEnvelope<T> {
  success: boolean;
  data: T | null;
  message?: string | null;
  request_id?: string | null;
}

export interface UserProfile {
  id: string;
  email: string;
  role: "admin" | "analyst" | "officer" | "auditor";
  is_active: boolean;
  created_at: string;
  last_login_at?: string | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

export interface HealthLiveness {
  status: string;
  service: string;
  version: string;
  timestamp: string;
  request_id?: string;
}

export interface HealthReadiness {
  status: "ready" | "not_ready";
  service: string;
  version: string;
  database: "connected" | "unavailable";
  capabilities?: {
    decision_engine?: string;
    reports_history?: string;
    video_model?: string;
    audio_model?: string;
    liveness_model?: string;
    experimental_only?: boolean;
  };
  message?: string;
  timestamp: string;
  request_id?: string;
}

export interface MediaCapabilities {
  media_probing?: {
    available: boolean;
    version?: string | null;
    timeout_seconds?: number;
  };
  ffmpeg?: {
    available: boolean;
  };
  upload_limits: {
    max_video_upload_size_bytes: number;
    max_video_upload_size_mib?: number;
    max_audio_upload_size_bytes: number;
    max_audio_upload_size_mib?: number;
    max_video_duration_seconds: number;
    max_audio_duration_seconds: number;
  };
  supported_formats: {
    video_extensions: string[];
    audio_extensions: string[];
  };
}

export interface MediaAssetItem {
  id: string;
  session_id: string;
  media_type: "video" | "audio";
  mime_type: string;
  file_size_bytes: number;
  duration_seconds?: number | null;
  processing_status: string;
  created_at: string;
}

export interface VerificationSessionItem {
  session_id: string;
  session_reference: string;
  verification_type: string;
  session_status: string;
  created_at: string;
  updated_at: string;
}

export interface SessionListData {
  items: VerificationSessionItem[];
  total: number;
  skip: number;
  limit: number;
}

export interface DecisionData {
  decision_id: string;
  session_id: string;
  decision_status: string;
  persisted_outcome: string;
  safe_next_action: string;
  evidence_quality: string;
  modality_availability: Record<string, string>;
  reason_codes: string[];
  decision_reasons: string[];
  risk_score_100: number | null;
  ai_fake_probability?: number | null;
  ai_real_probability?: number | null;
  ai_suggested_verdict?: string | null;
  probability_thresholds?: {
    real_max_fake_probability: number;
    fake_min_fake_probability: number;
  } | null;
  policy_version: string;
  is_experimental: boolean;
  is_calibrated: boolean;
  is_production_approved: boolean;
  created_at: string;
  disclaimer: string;
}

export interface DecisionHistoryItem {
  decision_id: string;
  session_id: string;
  session_reference?: string | null;
  decision_status: string;
  persisted_outcome: string;
  safe_next_action: string;
  evidence_quality: string;
  reason_codes: string[];
  policy_version?: string | null;
  risk_score_100: number | null;
  is_experimental: boolean;
  is_calibrated: boolean;
  is_production_approved: boolean;
  created_at: string;
}

export interface DecisionHistoryData {
  items: DecisionHistoryItem[];
  total: number;
  skip: number;
  limit: number;
}

export interface AuditLogItem {
  audit_id: string;
  actor_user_id?: string | null;
  event_type: string;
  resource_type?: string | null;
  resource_reference?: string | null;
  outcome: string;
  timestamp: string;
  correlation_id?: string | null;
  details: Record<string, unknown>;
}

export interface AuditLogListData {
  items: AuditLogItem[];
  total: number;
  skip: number;
  limit: number;
}

export interface SessionAnalysisSummary {
  analysis_id: string;
  analysis_type: string;
  status: string;
  predicted_class?: string | null;
  fake_probability?: number | null;
  confidence?: number | null;
  risk_score?: number | null;
  is_experimental: boolean;
  is_calibrated: boolean;
  error_code?: string | null;
  error_message?: string | null;
  model_loaded?: boolean | null;
  preprocessing_succeeded?: boolean | null;
  inference_completed?: boolean | null;
  face_detected?: boolean | null;
  quality_status?: string | null;
  challenge_type?: string | null;
  challenge_completed?: boolean | null;
  presentation_attack_suspected?: boolean | null;
  risk_level?: string | null;
  evidence_coverage?: number | null;
  events_analyzed?: number | null;
  created_at: string;
}

export interface BehaviourEventPayload {
  event_category: "navigation" | "focus_visibility" | "media_upload" | "analysis";
  event_action:
    | "step_navigate"
    | "tab_hidden"
    | "tab_visible"
    | "window_blur"
    | "window_focus"
    | "inactive_period"
    | "upload_retry"
    | "analysis_retry";
  outcome: "success" | "failure" | "interrupted";
  timestamp: string;
  duration_ms?: number;
}

export interface LivenessChallengeData {
  challenge_id: string;
  session_id: string;
  challenge_type: string;
  instruction: string;
  expires_at: string;
  ttl_seconds: number;
  is_experimental: boolean;
}

export interface SessionHistoryData {
  session_id: string;
  session_reference: string;
  user_id?: string | null;
  verification_type: string;
  session_status: string;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
  media_asset_count: number;
  media_types_present: string[];
  evidence_availability: Record<string, string>;
  analyses: SessionAnalysisSummary[];
  decisions: Array<{
    decision_id: string;
    decision_status: string;
    persisted_outcome: string;
    safe_next_action: string;
    evidence_quality: string;
    reason_codes: string[];
    decision_reasons: string[];
    policy_version?: string | null;
    ai_fake_probability?: number | null;
    ai_real_probability?: number | null;
    ai_suggested_verdict?: string | null;
    probability_thresholds?: {
      real_max_fake_probability: number;
      fake_min_fake_probability: number;
    } | null;
    is_experimental: boolean;
    is_calibrated: boolean;
    is_production_approved: boolean;
    created_at: string;
  }>;
  audit_events: AuditLogItem[];
}

export interface ModalityEvidenceSummary {
  modality: string;
  availability: string;
  analysis_count: number;
  latest_status?: string | null;
  latest_predicted_class?: string | null;
  is_experimental: boolean;
  is_calibrated: boolean;
  notes: string[];
}

export interface AuthenticationReportData {
  report_id: string;
  generated_at: string;
  session_id: string;
  session_reference: string;
  verification_type: string;
  session_status: string;
  report_status: string;
  latest_decision_id?: string | null;
  decision_status?: string | null;
  persisted_outcome?: string | null;
  safe_next_action?: string | null;
  evidence_quality?: string | null;
  policy_version?: string | null;
  risk_score_100: number | null;
  reason_codes: string[];
  explanations: string[];
  evidence_by_modality: Record<string, ModalityEvidenceSummary>;
  media_asset_count: number;
  analysis_count: number;
  decision_count: number;
  audit_event_count: number;
  is_experimental: boolean;
  is_calibrated: boolean;
  is_production_approved: boolean;
  limitations: string[];
  disclaimer: string;
}
