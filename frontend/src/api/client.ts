export interface StatusSnapshot {
  state: string;
  fault_reason: string | null;
  capabilities: {
    can_switch_arm: boolean;
    can_startup: boolean;
    can_stop: boolean;
    can_start_tracking: boolean;
    can_pause_tracking: boolean;
    can_clear_fault: boolean;
    can_select_target: boolean;
  };
  trajectory_progress: number;
  arm: {
    profile_id: string;
    display_name: string;
    transport: string;
    channel: string;
    control_mode: string;
    connected: boolean;
    enabled: boolean;
    gripper_enabled: boolean;
    bus_hz: number;
    feedback_age_ms: number;
    q_rad: number[];
    q_deg: number[];
    q_min_deg: number[];
    q_max_deg: number[];
    tau_nm: number[];
    gripper_q_deg: number;
    camera_xyz_m: number[];
    last_error: string | null;
  };
  camera: {
    device?: string;
    is_mock?: boolean;
    connected?: boolean;
    width?: number;
    height?: number;
    fps?: number;
    measured_fps?: number;
    last_error?: string | null;
  };
  tracker: {
    id: string;
    backend_active: string;
    has_target: boolean;
    ok: boolean;
    bbox_norm: number[] | null;
    confidence: number;
    inference_ms: number;
    vision_fps: number;
    label: string;
  };
  control: {
    params: {
      speed_scale: number;
      distance_keeping: boolean;
      target_anchor: string;
      k_yaw: number;
      k_pitch: number;
      k_scale: number;
      pred_s: number;
      ff_gain: number;
      deadband_deg: number;
      deadband_scale: number;
      cmd_tau_s: number;
      startup_max_vel_rad_s: number;
      stop_max_vel_rad_s: number;
    };
    error_u_deg: number;
    error_v_deg: number;
    error_scale_pct: number;
    warnings: string[];
  };
  events: Array<{
    id: number;
    ts: number;
    level: string;
    message: string;
  }>;
}

export interface ArmProfileItem {
  id: string;
  display_name: string;
  description: string;
  backend: string;
  default_transport: string;
  supported_transports: string[];
  default_channel: string;
  arm_control_mode: string;
  has_gripper: boolean;
}

export interface ArmProfilesPayload {
  active_profile_id: string;
  active_transport: string;
  active_channel: string;
  gripper_enabled: boolean;
  arm_control_mode: string;
  profiles: ArmProfileItem[];
  detected_devices: Array<{
    transport: string;
    channel: string;
    description: string;
  }>;
}

export interface CameraDevicesPayload {
  active: StatusSnapshot["camera"];
  hfov_deg: number;
  devices: Array<{
    device: string;
    name: string;
    is_mock: boolean;
    resolutions: Array<{
      width: number;
      height: number;
      fps_list: number[];
      formats: string[];
    }>;
  }>;
}

export interface TrackerParamSchema {
  key: string;
  label: string;
  type: string;
  default: number | boolean;
  min?: number;
  max?: number;
  step?: number;
}

export interface TrackersPayload {
  active_tracker_id: string;
  active_backend: string;
  active_params: Record<string, number | boolean>;
  trackers: Array<{
    id: string;
    display_name: string;
    description: string;
    backend_tag: string;
    params_schema: TrackerParamSchema[];
  }>;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getStatus: () => apiFetch<StatusSnapshot>("/api/status"),
  getArmProfiles: () => apiFetch<ArmProfilesPayload>("/api/arms/profiles"),
  selectArm: (body: {
    profile_id: string;
    transport?: string;
    channel?: string;
    gripper_enabled?: boolean;
    arm_control_mode?: string;
  }) =>
    apiFetch<StatusSnapshot>("/api/arms/select", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  startupArm: () => apiFetch<StatusSnapshot>("/api/arm/startup", { method: "POST" }),
  stopArm: () => apiFetch<StatusSnapshot>("/api/arm/stop", { method: "POST" }),
  estop: (force_disable = false) =>
    apiFetch<StatusSnapshot>("/api/arm/estop", {
      method: "POST",
      body: JSON.stringify({ force_disable }),
    }),
  clearFault: () => apiFetch<StatusSnapshot>("/api/arm/clear_fault", { method: "POST" }),

  getCameraDevices: () => apiFetch<CameraDevicesPayload>("/api/camera/devices"),
  configureCamera: (body: {
    device?: string;
    width: number;
    height: number;
    fps?: number;
    hfov_deg?: number;
  }) =>
    apiFetch<CameraDevicesPayload>("/api/camera/config", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getTrackers: () => apiFetch<TrackersPayload>("/api/trackers"),
  selectTracker: (tracker_id: string, params?: Record<string, unknown>) =>
    apiFetch<TrackersPayload>("/api/trackers/select", {
      method: "POST",
      body: JSON.stringify({ tracker_id, params }),
    }),
  setTargetBox: (bbox_norm: [number, number, number, number]) =>
    apiFetch<StatusSnapshot>("/api/tracking/target", {
      method: "POST",
      body: JSON.stringify({ bbox_norm }),
    }),
  clearTargetBox: () => apiFetch<StatusSnapshot>("/api/tracking/target", { method: "DELETE" }),
  startTracking: () => apiFetch<StatusSnapshot>("/api/tracking/start", { method: "POST" }),
  pauseTracking: () => apiFetch<StatusSnapshot>("/api/tracking/pause", { method: "POST" }),
  updateControlParams: (patch: Record<string, unknown>) =>
    apiFetch<StatusSnapshot["control"]["params"]>("/api/control/params", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
};

export function connectTelemetryWS(
  onData: (snap: StatusSnapshot) => void,
  onConnChange?: (connected: boolean) => void
): () => void {
  let closed = false;
  let ws: WebSocket | null = null;
  let timer: number | null = null;

  const connect = () => {
    if (closed) return;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${window.location.host}/ws/telemetry`);
    ws.onopen = () => onConnChange?.(true);
    ws.onmessage = (ev) => {
      try {
        onData(JSON.parse(ev.data) as StatusSnapshot);
      } catch {
        // ignore malformed packet
      }
    };
    ws.onclose = () => {
      onConnChange?.(false);
      if (!closed) {
        timer = window.setTimeout(connect, 1000);
      }
    };
    ws.onerror = () => ws?.close();
  };

  connect();
  return () => {
    closed = true;
    if (timer !== null) window.clearTimeout(timer);
    ws?.close();
  };
}
