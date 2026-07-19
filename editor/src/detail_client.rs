//! Model-neutral client for the local AI Detail Pipeline HTTP API.
//!
//! This module deliberately exposes no model, checkpoint, provider, or routing
//! controls. Cube-Bauhaus sends an editor-owned GLB plus intent; the detail
//! service chooses providers and checkpoints behind its own boundary. The one
//! service-published knob the editor may forward is the pipeline id, together
//! with pre-rendered condition images for the render-conditioned pipeline.

use std::{
    collections::BTreeMap,
    error::Error,
    fmt,
    path::Path,
    time::{Duration, Instant},
};

use reqwest::{
    multipart::{Form, Part},
    Client, Response, Url,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

/// Default address of the local detail service started by this workspace.
pub const DEFAULT_DETAIL_SERVICE_URL: &str = "http://127.0.0.1:8092";
pub const DEFAULT_MAX_UPLOAD_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_DOWNLOAD_BYTES: usize = 512 * 1024 * 1024;

/// Explicit operational bounds for a detail-service client.
///
/// The overall polling deadline is intentionally separate from the individual
/// HTTP request timeout: a long-running model may take minutes, while a single
/// local API request should fail promptly if the service disappears.
#[derive(Debug, Clone)]
pub struct DetailClientConfig {
    pub api_url: String,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub poll_interval: Duration,
    pub poll_timeout: Duration,
    pub max_upload_bytes: usize,
    pub max_download_bytes: usize,
}

impl Default for DetailClientConfig {
    fn default() -> Self {
        Self {
            api_url: DEFAULT_DETAIL_SERVICE_URL.to_owned(),
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(120),
            poll_interval: Duration::from_secs(2),
            poll_timeout: Duration::from_secs(20 * 60),
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
            max_download_bytes: DEFAULT_MAX_DOWNLOAD_BYTES,
        }
    }
}

/// A client for the current `/v1` detail-service routes.
#[derive(Clone)]
pub struct DetailServiceClient {
    base_url: Url,
    http: Client,
    config: DetailClientConfig,
}

impl fmt::Debug for DetailServiceClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DetailServiceClient")
            .field("base_url", &self.base_url)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl DetailServiceClient {
    /// Builds a client with the default operational bounds.
    ///
    /// `api_url` is the service root, optionally behind a reverse-proxy path
    /// prefix. A trailing `/v1` is accepted for operator convenience and is
    /// normalized back to that root before route construction.
    pub fn new(api_url: impl AsRef<str>) -> Result<Self, DetailClientError> {
        let config = DetailClientConfig {
            api_url: api_url.as_ref().to_owned(),
            ..DetailClientConfig::default()
        };
        Self::with_config(config)
    }

    /// Builds a client with explicit time and size limits.
    pub fn with_config(config: DetailClientConfig) -> Result<Self, DetailClientError> {
        validate_config(&config)?;
        let base_url = normalize_base_url(&config.api_url)?;
        let http = Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .build()
            .map_err(DetailClientError::Http)?;

        Ok(Self {
            base_url,
            http,
            config,
        })
    }

    /// Returns the normalized service root used to construct `/v1` routes.
    pub fn api_url(&self) -> &Url {
        &self.base_url
    }

    /// Uploads a normalized GLB using the service's required multipart field,
    /// `glb`, and returns the immutable local asset reference.
    pub async fn upload_glb(
        &self,
        filename: &str,
        glb: &[u8],
    ) -> Result<MeshAssetUpload, DetailClientError> {
        validate_glb(glb, self.config.max_upload_bytes)?;
        let part = Part::bytes(glb.to_vec())
            .file_name(safe_filename(filename))
            .mime_str("model/gltf-binary")
            .map_err(DetailClientError::Http)?;
        let form = Form::new().part("glb", part);
        let response = self
            .http
            .post(self.endpoint("v1/assets/mesh")?)
            .multipart(form)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        decode_json(response, "uploading a GLB").await
    }

    /// Uploads one rendered condition-view PNG using the service's required
    /// multipart field, `png`, and returns the immutable artifact id.
    ///
    /// These images are optional conditioning extras for the render-conditioned
    /// pipeline; the service renders its own fallback views when absent.
    pub async fn upload_condition_image(
        &self,
        filename: &str,
        png: &[u8],
    ) -> Result<String, DetailClientError> {
        validate_png(png, self.config.max_upload_bytes)?;
        let part = Part::bytes(png.to_vec())
            .file_name(safe_filename_or(filename, "condition-view.png"))
            .mime_str("image/png")
            .map_err(DetailClientError::Http)?;
        let form = Form::new().part("png", part);
        let response = self
            .http
            .post(self.endpoint("v1/assets/condition-image")?)
            .multipart(form)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        let upload: ConditionImageUpload =
            decode_json(response, "uploading a condition image").await?;
        Ok(upload.asset.id)
    }

    /// Submits editor intent for an uploaded source asset.
    ///
    /// `DetailJobCreate` intentionally has no fields for a provider, checkpoint,
    /// or adapter-specific options.  Those are service configuration, not editor
    /// protocol.  The optional pipeline id and condition images are the only
    /// service-published knobs the editor forwards.
    pub async fn submit_job(
        &self,
        request: &DetailJobCreate,
    ) -> Result<DetailJob, DetailClientError> {
        validate_asset_id(&request.asset_id)?;
        if request.prompt.trim().is_empty() {
            return Err(DetailClientError::InvalidArgument(
                "detail prompt must not be empty".to_owned(),
            ));
        }
        if let Some(condition_images) = &request.condition_images {
            for asset_id in condition_images.values() {
                validate_asset_id(asset_id)?;
            }
        }

        let response = self
            .http
            .post(self.endpoint("v1/detail-jobs")?)
            .json(request)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        decode_json(response, "submitting a detail job").await
    }

    /// Fetches one job record.  This is the primitive used by polling.
    pub async fn get_job(&self, job_id: &str) -> Result<DetailJob, DetailClientError> {
        validate_job_id(job_id)?;
        let response = self
            .http
            .get(self.detail_job_endpoint(job_id)?)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        decode_json(response, "retrieving a detail job").await
    }

    /// Polls until the service reports a terminal status or the configured
    /// overall polling deadline expires.  A deadline does not cancel the server
    /// job implicitly; callers may choose to invoke [`Self::cancel_job`].
    pub async fn poll_until_terminal(&self, job_id: &str) -> Result<DetailJob, DetailClientError> {
        self.poll_until_terminal_with_progress(job_id, |_| {}).await
    }

    /// Polls until completion and exposes each observed server state to a
    /// caller-owned progress callback. The callback is synchronous by design:
    /// UI code can forward a short status through a channel without ever
    /// touching the winit event loop from this async task.
    pub async fn poll_until_terminal_with_progress<F>(
        &self,
        job_id: &str,
        mut on_progress: F,
    ) -> Result<DetailJob, DetailClientError>
    where
        F: FnMut(&DetailJob),
    {
        validate_job_id(job_id)?;
        let started_at = Instant::now();

        loop {
            let remaining = self
                .config
                .poll_timeout
                .saturating_sub(started_at.elapsed());
            if remaining.is_zero() {
                return Err(DetailClientError::PollTimedOut {
                    job_id: job_id.to_owned(),
                    timeout: self.config.poll_timeout,
                });
            }

            // The client-wide HTTP timeout protects individual calls.  This
            // outer timeout also makes the polling deadline a hard bound when
            // a request begins near the end of the allowed window.
            let job = tokio::time::timeout(remaining, self.get_job(job_id))
                .await
                .map_err(|_| DetailClientError::PollTimedOut {
                    job_id: job_id.to_owned(),
                    timeout: self.config.poll_timeout,
                })??;
            on_progress(&job);
            if job.status.is_terminal() {
                return Ok(job);
            }

            let elapsed = started_at.elapsed();
            if elapsed >= self.config.poll_timeout {
                return Err(DetailClientError::PollTimedOut {
                    job_id: job_id.to_owned(),
                    timeout: self.config.poll_timeout,
                });
            }

            let remaining = self.config.poll_timeout.saturating_sub(elapsed);
            tokio::time::sleep(self.config.poll_interval.min(remaining)).await;
        }
    }

    /// Requests cancellation.  The service may return a running job first while
    /// its isolated worker performs its bounded shutdown.
    pub async fn cancel_job(&self, job_id: &str) -> Result<DetailJob, DetailClientError> {
        validate_job_id(job_id)?;
        let response = self
            .http
            .post(self.endpoint(&format!("v1/detail-jobs/{job_id}/cancel"))?)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        decode_json(response, "cancelling a detail job").await
    }

    /// Retrieves the durable event history for a job without opening a streaming
    /// connection.  UI integration can use this for progress text later.
    pub async fn get_job_events(&self, job_id: &str) -> Result<Vec<JobEvent>, DetailClientError> {
        validate_job_id(job_id)?;
        let response = self
            .http
            .get(self.endpoint(&format!("v1/detail-jobs/{job_id}/events"))?)
            .send()
            .await
            .map_err(DetailClientError::Http)?;

        decode_json(response, "retrieving detail-job events").await
    }

    /// Downloads one artifact while enforcing the configured in-memory limit.
    pub async fn download_artifact(&self, artifact_id: &str) -> Result<Vec<u8>, DetailClientError> {
        validate_asset_id(artifact_id)?;
        let response = self
            .http
            .get(self.endpoint(&format!("v1/artifacts/{artifact_id}"))?)
            .send()
            .await
            .map_err(DetailClientError::Http)?;
        let mut response = ensure_success(response).await?;

        if let Some(length) = response.content_length() {
            let length = usize::try_from(length).unwrap_or(usize::MAX);
            if length > self.config.max_download_bytes {
                return Err(DetailClientError::DownloadTooLarge {
                    max_bytes: self.config.max_download_bytes,
                    announced_bytes: Some(length),
                });
            }
        }

        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(DetailClientError::Http)? {
            let new_len =
                body.len()
                    .checked_add(chunk.len())
                    .ok_or(DetailClientError::DownloadTooLarge {
                        max_bytes: self.config.max_download_bytes,
                        announced_bytes: None,
                    })?;
            if new_len > self.config.max_download_bytes {
                return Err(DetailClientError::DownloadTooLarge {
                    max_bytes: self.config.max_download_bytes,
                    announced_bytes: Some(new_len),
                });
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    /// Downloads the generated GLB from a completed job.
    pub async fn download_visual_mesh(
        &self,
        job: &DetailJob,
    ) -> Result<Vec<u8>, DetailClientError> {
        let result = job
            .result
            .as_ref()
            .ok_or_else(|| DetailClientError::MissingVisualMesh {
                job_id: job.id.clone(),
                status: job.status,
            })?;
        self.download_artifact(&result.visual_mesh.id).await
    }

    fn endpoint(&self, relative_path: &str) -> Result<Url, DetailClientError> {
        self.base_url.join(relative_path).map_err(|error| {
            DetailClientError::InvalidConfiguration(format!(
                "could not construct detail-service endpoint: {error}"
            ))
        })
    }

    fn detail_job_endpoint(&self, job_id: &str) -> Result<Url, DetailClientError> {
        self.endpoint(&format!("v1/detail-jobs/{job_id}"))
    }
}

/// Editor-owned request fields sent to `POST /v1/detail-jobs`.
///
/// The service schema also offers provider-option fields, but this editor
/// client intentionally omits them.  The optional `pipeline` field carries a
/// service-published pipeline id verbatim, and `condition_images` maps
/// canonical view names ("front", "right") to previously uploaded
/// condition-image artifact ids.  Both are omitted from the wire payload when
/// unset; the service's default pipeline rejects `condition_images`, so
/// callers only attach it for the render-conditioned pipelines.  The optional
/// `routing` field is the editor's explicit remote-egress opt-in; it is
/// serialized only when set, so local pipelines keep the service's local-only
/// default.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailJobCreate {
    pub asset_id: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition_images: Option<BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing: Option<DetailJobRouting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constraints: Option<DetailConstraints>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placement: Option<PlacementManifest>,
}

/// Editor-requested routing policy for `POST /v1/detail-jobs`.
///
/// This is the request-side counterpart of the service's [`RoutingPolicy`]:
/// it carries only the egress mode the editor explicitly opted into, so the
/// wire shape is exactly `{"mode": "allow_remote"}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailJobRouting {
    pub mode: RoutingMode,
}

impl DetailJobCreate {
    pub fn new(asset_id: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            asset_id: asset_id.into(),
            prompt: prompt.into(),
            seed: None,
            quality_profile: None,
            pipeline: None,
            condition_images: None,
            routing: None,
            constraints: None,
            placement: None,
        }
    }
}

/// Response envelope for `POST /v1/assets/condition-image`.
///
/// Only the artifact id is editor-relevant; the remaining asset fields stay
/// service-owned and are ignored so the service may extend them freely.
#[derive(Debug, Clone, Deserialize)]
pub struct ConditionImageUpload {
    pub asset: ConditionImageAsset,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConditionImageAsset {
    pub id: String,
}

/// Immutable request snapshot returned inside a service job record.
///
/// This is intentionally separate from [`DetailJobCreate`]. The editor may
/// submit only editor-owned intent, while a returned job must retain the
/// service-selected pipeline, routing policy, and opaque provider settings in
/// its durable on-disk record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailJobRequestSnapshot {
    pub asset_id: String,
    pub prompt: String,
    pub seed: Option<i64>,
    #[serde(default = "default_quality_profile")]
    pub quality_profile: String,
    #[serde(default = "default_pipeline_id")]
    pub pipeline: String,
    #[serde(default)]
    pub constraints: DetailConstraints,
    pub placement: Option<PlacementManifest>,
    #[serde(default)]
    pub routing: RoutingPolicy,
    #[serde(default)]
    pub provider_options: BTreeMap<String, BTreeMap<String, Value>>,
}

fn default_quality_profile() -> String {
    "draft".to_owned()
}

fn default_pipeline_id() -> String {
    "default".to_owned()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    UnitBox,
    World,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RoutingMode {
    LocalOnly,
    AllowRemote,
}

impl Default for RoutingMode {
    fn default() -> Self {
        Self::LocalOnly
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingPolicy {
    #[serde(default)]
    pub mode: RoutingMode,
    pub provider_id: Option<String>,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            mode: RoutingMode::LocalOnly,
            provider_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailConstraints {
    pub coordinate_space: CoordinateSpace,
    pub envelope_padding: f64,
    pub max_triangles: u64,
    pub preserve_proxy_mesh: bool,
}

impl Default for DetailConstraints {
    fn default() -> Self {
        Self {
            coordinate_space: CoordinateSpace::UnitBox,
            envelope_padding: 0.05,
            max_triangles: 2_000_000,
            preserve_proxy_mesh: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementManifest {
    pub coordinate_system: String,
    pub world_from_normalized: [f64; 16],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_proxy_asset_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub id: String,
    pub sha256: String,
    pub media_type: String,
    pub size_bytes: u64,
    pub filename: Option<String>,
    pub created_at: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bounds {
    pub minimum: [f64; 3],
    pub maximum: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlbValidation {
    pub valid: bool,
    pub glb_version: Option<u32>,
    pub declared_length: Option<u64>,
    pub bounds: Option<Bounds>,
    pub triangle_count: Option<u64>,
    #[serde(default)]
    pub has_node_transforms: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshAssetUpload {
    pub asset: ArtifactRef,
    pub validation: GlbValidation,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderResult {
    pub mesh_glb: ArtifactRef,
    pub adherence_mode: String,
    pub model_version: String,
    pub actual_device: String,
    #[serde(default)]
    pub timings_ms: BTreeMap<String, i64>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailBundle {
    pub source_mesh: ArtifactRef,
    pub visual_mesh: ArtifactRef,
    pub condition_manifest: ArtifactRef,
    pub validation: GlbValidation,
    pub provider: ProviderResult,
    pub placement: Option<PlacementManifest>,
    #[serde(default)]
    pub provenance: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailJob {
    pub id: String,
    pub status: JobStatus,
    pub request: DetailJobRequestSnapshot,
    pub provider_id: String,
    pub cache_key: String,
    pub created_at: String,
    pub updated_at: String,
    pub cached_from: Option<String>,
    #[serde(default)]
    pub cancellation_requested: bool,
    pub result: Option<DetailBundle>,
    pub error: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEvent {
    pub sequence: u64,
    pub timestamp: String,
    pub kind: String,
    pub message: String,
    #[serde(default)]
    pub details: BTreeMap<String, Value>,
}

#[derive(Debug)]
pub enum DetailClientError {
    InvalidConfiguration(String),
    InvalidArgument(String),
    Http(reqwest::Error),
    ResponseDecode {
        operation: &'static str,
        source: reqwest::Error,
    },
    Service {
        status: u16,
        code: Option<String>,
        message: String,
    },
    PollTimedOut {
        job_id: String,
        timeout: Duration,
    },
    DownloadTooLarge {
        max_bytes: usize,
        announced_bytes: Option<usize>,
    },
    MissingVisualMesh {
        job_id: String,
        status: JobStatus,
    },
}

impl fmt::Display for DetailClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(message) => {
                write!(formatter, "invalid detail-service configuration: {message}")
            }
            Self::InvalidArgument(message) => {
                write!(formatter, "invalid detail-service input: {message}")
            }
            Self::Http(source) => write!(formatter, "detail-service HTTP request failed: {source}"),
            Self::ResponseDecode { operation, source } => {
                write!(
                    formatter,
                    "detail-service returned an invalid response while {operation}: {source}"
                )
            }
            Self::Service {
                status,
                code,
                message,
            } => {
                if let Some(code) = code {
                    write!(
                        formatter,
                        "detail service returned HTTP {status} ({code}): {message}"
                    )
                } else {
                    write!(
                        formatter,
                        "detail service returned HTTP {status}: {message}"
                    )
                }
            }
            Self::PollTimedOut { job_id, timeout } => {
                write!(
                    formatter,
                    "detail job {job_id} did not finish within {timeout:?}"
                )
            }
            Self::DownloadTooLarge {
                max_bytes,
                announced_bytes,
            } => {
                if let Some(announced_bytes) = announced_bytes {
                    write!(
                        formatter,
                        "detail artifact is {announced_bytes} bytes, exceeding the {max_bytes}-byte limit"
                    )
                } else {
                    write!(
                        formatter,
                        "detail artifact exceeded the {max_bytes}-byte limit"
                    )
                }
            }
            Self::MissingVisualMesh { job_id, status } => {
                write!(
                    formatter,
                    "detail job {job_id} is {status:?} and has no visual mesh"
                )
            }
        }
    }
}

impl Error for DetailClientError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Http(source) | Self::ResponseDecode { source, .. } => Some(source),
            _ => None,
        }
    }
}

fn validate_config(config: &DetailClientConfig) -> Result<(), DetailClientError> {
    if config.connect_timeout.is_zero() {
        return Err(DetailClientError::InvalidConfiguration(
            "connect_timeout must be positive".to_owned(),
        ));
    }
    if config.request_timeout.is_zero() {
        return Err(DetailClientError::InvalidConfiguration(
            "request_timeout must be positive".to_owned(),
        ));
    }
    if config.poll_interval.is_zero() {
        return Err(DetailClientError::InvalidConfiguration(
            "poll_interval must be positive".to_owned(),
        ));
    }
    if config.poll_timeout < config.poll_interval {
        return Err(DetailClientError::InvalidConfiguration(
            "poll_timeout must be at least poll_interval".to_owned(),
        ));
    }
    if config.max_upload_bytes == 0 || config.max_download_bytes == 0 {
        return Err(DetailClientError::InvalidConfiguration(
            "upload and download limits must be positive".to_owned(),
        ));
    }
    Ok(())
}

fn normalize_base_url(api_url: &str) -> Result<Url, DetailClientError> {
    let mut url = Url::parse(api_url).map_err(|error| {
        DetailClientError::InvalidConfiguration(format!("invalid API URL '{api_url}': {error}"))
    })?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(DetailClientError::InvalidConfiguration(
            "API URL must use http or https".to_owned(),
        ));
    }
    if url.host().is_none() {
        return Err(DetailClientError::InvalidConfiguration(
            "API URL must include a host".to_owned(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(DetailClientError::InvalidConfiguration(
            "API URL must not include a query string or fragment".to_owned(),
        ));
    }
    let trimmed_path = url.path().trim_end_matches('/');
    let service_root = if trimmed_path.is_empty() || trimmed_path == "/v1" {
        "/".to_owned()
    } else if let Some(prefix) = trimmed_path.strip_suffix("/v1") {
        format!("{prefix}/")
    } else {
        format!("{trimmed_path}/")
    };
    url.set_path(&service_root);
    Ok(url)
}

fn validate_glb(glb: &[u8], max_bytes: usize) -> Result<(), DetailClientError> {
    if glb.len() > max_bytes {
        return Err(DetailClientError::InvalidArgument(format!(
            "GLB upload is {} bytes, exceeding the {max_bytes}-byte client limit",
            glb.len()
        )));
    }
    // Match the inexpensive, deterministic part of the service-side GLB gate
    // before transferring a potentially large file.  Full structural and mesh
    // validation remains authoritative on the service, which owns the contract.
    if glb.len() < 20 {
        return Err(DetailClientError::InvalidArgument(
            "upload is shorter than a GLB header and JSON chunk header".to_owned(),
        ));
    }
    if &glb[..4] != b"glTF" {
        return Err(DetailClientError::InvalidArgument(
            "upload is missing the GLB magic header".to_owned(),
        ));
    }
    let version = u32::from_le_bytes(glb[4..8].try_into().expect("GLB version header length"));
    if version != 2 {
        return Err(DetailClientError::InvalidArgument(format!(
            "upload has unsupported GLB version {version}; expected 2"
        )));
    }
    let declared_length =
        u32::from_le_bytes(glb[8..12].try_into().expect("GLB length header length")) as usize;
    if declared_length != glb.len() {
        return Err(DetailClientError::InvalidArgument(format!(
            "GLB declared length {declared_length} does not match {} uploaded bytes",
            glb.len()
        )));
    }
    Ok(())
}

/// The fixed eight-byte PNG file signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn validate_png(png: &[u8], max_bytes: usize) -> Result<(), DetailClientError> {
    if png.len() > max_bytes {
        return Err(DetailClientError::InvalidArgument(format!(
            "condition-image upload is {} bytes, exceeding the {max_bytes}-byte client limit",
            png.len()
        )));
    }
    // Match the inexpensive, deterministic part of the service-side PNG gate
    // before transferring the file.  Full decoding remains authoritative on the
    // service, which owns the contract.
    if png.len() < PNG_SIGNATURE.len() || png[..PNG_SIGNATURE.len()] != PNG_SIGNATURE {
        return Err(DetailClientError::InvalidArgument(
            "upload is missing the PNG file signature".to_owned(),
        ));
    }
    Ok(())
}

fn validate_asset_id(asset_id: &str) -> Result<(), DetailClientError> {
    if asset_id.len() == 64
        && asset_id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(DetailClientError::InvalidArgument(
            "artifact IDs must be 64 lowercase hexadecimal characters".to_owned(),
        ))
    }
}

fn validate_job_id(job_id: &str) -> Result<(), DetailClientError> {
    if !job_id.is_empty()
        && job_id.len() <= 128
        && job_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        Ok(())
    } else {
        Err(DetailClientError::InvalidArgument(
            "job IDs must be 1-128 ASCII letters, digits, underscores, or hyphens".to_owned(),
        ))
    }
}

fn safe_filename(filename: &str) -> String {
    safe_filename_or(filename, "selection.glb")
}

fn safe_filename_or(filename: &str, fallback: &str) -> String {
    let candidate = Path::new(filename)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && !name.chars().any(char::is_control));
    candidate.unwrap_or(fallback).to_owned()
}

async fn decode_json<T: DeserializeOwned>(
    response: Response,
    operation: &'static str,
) -> Result<T, DetailClientError> {
    ensure_success(response)
        .await?
        .json::<T>()
        .await
        .map_err(|source| DetailClientError::ResponseDecode { operation, source })
}

async fn ensure_success(response: Response) -> Result<Response, DetailClientError> {
    if response.status().is_success() {
        return Ok(response);
    }

    let status = response.status().as_u16();
    let body = response.text().await.unwrap_or_default();
    let (code, message) = describe_service_error(&body);
    Err(DetailClientError::Service {
        status,
        code,
        message,
    })
}

fn describe_service_error(body: &str) -> (Option<String>, String) {
    #[derive(Deserialize)]
    struct ErrorEnvelope {
        detail: Value,
    }

    if let Ok(envelope) = serde_json::from_str::<ErrorEnvelope>(body) {
        match envelope.detail {
            Value::String(message) => return (None, message),
            Value::Object(mut detail) => {
                let code = detail
                    .remove("code")
                    .and_then(|value| value.as_str().map(str::to_owned));
                let message = detail
                    .remove("message")
                    .and_then(|value| value.as_str().map(str::to_owned))
                    .unwrap_or_else(|| Value::Object(detail).to_string());
                return (code, message);
            }
            detail => return (None, detail.to_string()),
        }
    }

    let message: String = body.chars().take(4_096).collect();
    if message.is_empty() {
        (None, "service returned an empty error response".to_owned())
    } else {
        (None, message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_payload_has_no_model_or_provider_controls() {
        let request = DetailJobCreate::new("a".repeat(64), "add weathered stone detail");
        let value = serde_json::to_value(request).expect("request serializes");
        let object = value.as_object().expect("request is an object");

        assert!(!object.contains_key("pipeline"));
        assert!(!object.contains_key("condition_images"));
        assert!(!object.contains_key("routing"));
        assert!(!object.contains_key("provider_options"));
        assert!(!object.contains_key("checkpoint"));
    }

    #[test]
    fn condition_fields_serialize_only_for_the_render_conditioned_payload() {
        let mut request = DetailJobCreate::new("a".repeat(64), "add weathered stone detail");
        request.pipeline = Some("comfyui_local".to_owned());
        request.condition_images = Some(BTreeMap::from([
            ("front".to_owned(), "b".repeat(64)),
            ("right".to_owned(), "c".repeat(64)),
        ]));

        let value = serde_json::to_value(&request).expect("request serializes");
        assert_eq!(value["pipeline"], "comfyui_local");
        assert_eq!(value["condition_images"]["front"], "b".repeat(64));
        assert_eq!(value["condition_images"]["right"], "c".repeat(64));
        assert_eq!(
            value["condition_images"]
                .as_object()
                .expect("condition images serialize as an object")
                .len(),
            2
        );

        // A default-pipeline payload must omit both optional fields entirely,
        // because the service's default pipeline rejects condition images.
        request.pipeline = None;
        request.condition_images = None;
        let value = serde_json::to_value(&request).expect("request serializes");
        let object = value.as_object().expect("request is an object");
        assert!(!object.contains_key("pipeline"));
        assert!(!object.contains_key("condition_images"));
    }

    #[test]
    fn routing_serializes_only_for_the_remote_opt_in_payload() {
        // A cloud (tripo-style) submission carries the explicit remote-egress
        // opt-in with the exact wire shape {"routing": {"mode": "allow_remote"}}.
        let mut request = DetailJobCreate::new("a".repeat(64), "add weathered stone detail");
        request.pipeline = Some("tripo".to_owned());
        request.condition_images = Some(BTreeMap::from([
            ("front".to_owned(), "b".repeat(64)),
            ("right".to_owned(), "c".repeat(64)),
        ]));
        request.routing = Some(DetailJobRouting {
            mode: RoutingMode::AllowRemote,
        });

        let value = serde_json::to_value(&request).expect("request serializes");
        assert_eq!(value["pipeline"], "tripo");
        assert_eq!(value["routing"]["mode"], "allow_remote");
        assert_eq!(
            value["routing"]
                .as_object()
                .expect("routing serializes as an object")
                .len(),
            1
        );

        // Local pipelines never opt in: the field must be absent entirely so
        // the service's local-only default routing applies.
        request.pipeline = Some("comfyui_local".to_owned());
        request.routing = None;
        let value = serde_json::to_value(&request).expect("request serializes");
        let object = value.as_object().expect("request is an object");
        assert!(!object.contains_key("routing"));
    }

    #[test]
    fn condition_image_upload_response_yields_the_artifact_id() {
        let response = serde_json::json!({
            "asset": {
                "id": "d".repeat(64),
                "sha256": "d".repeat(64),
                "media_type": "image/png",
                "size_bytes": 1024,
                "filename": "view-front.png",
                "created_at": "2026-07-18T12:00:00Z",
                "metadata": {"view": "front"}
            }
        });

        let upload: ConditionImageUpload =
            serde_json::from_value(response).expect("condition-image response deserializes");
        assert_eq!(upload.asset.id, "d".repeat(64));
    }

    #[test]
    fn png_upload_gate_checks_signature_and_size() {
        let mut valid = PNG_SIGNATURE.to_vec();
        valid.extend_from_slice(&[0, 0, 0, 13]);
        assert!(validate_png(&valid, 1024).is_ok());

        assert!(matches!(
            validate_png(&valid, 4),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("4-byte")
        ));
        assert!(matches!(
            validate_png(b"JFIF not a png", 1024),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("PNG file signature")
        ));
        assert!(matches!(
            validate_png(&PNG_SIGNATURE[..6], 1024),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("PNG file signature")
        ));
    }

    #[test]
    fn condition_image_endpoint_is_constructed_under_the_service_root() {
        let client =
            DetailServiceClient::new("http://127.0.0.1:8092/v1").expect("client builds locally");
        assert_eq!(
            client
                .endpoint("v1/assets/condition-image")
                .expect("endpoint joins")
                .as_str(),
            "http://127.0.0.1:8092/v1/assets/condition-image"
        );
    }

    #[test]
    fn malformed_condition_image_ids_are_rejected_before_submission() {
        let client =
            DetailServiceClient::new("http://127.0.0.1:8092").expect("client builds locally");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("create Tokio runtime");

        let mut request = DetailJobCreate::new("a".repeat(64), "add weathered stone detail");
        request.pipeline = Some("comfyui_local".to_owned());
        request.condition_images = Some(BTreeMap::from([(
            "front".to_owned(),
            "not-a-sha256".to_owned(),
        )]));

        // Validation fails before any HTTP request is attempted, so this test
        // never touches the network.
        assert!(matches!(
            runtime.block_on(client.submit_job(&request)),
            Err(DetailClientError::InvalidArgument(message))
                if message.contains("64 lowercase hexadecimal")
        ));
    }

    #[test]
    fn base_url_preserves_an_optional_path_prefix() {
        let url = normalize_base_url("https://example.test/detail").expect("valid URL");
        assert_eq!(url.as_str(), "https://example.test/detail/");
        assert_eq!(
            url.join("v1/health").unwrap().as_str(),
            "https://example.test/detail/v1/health"
        );
    }

    #[test]
    fn base_url_accepts_a_terminal_api_version_without_double_prefixing() {
        let url = normalize_base_url("https://example.test/detail/v1/").expect("valid URL");
        assert_eq!(url.as_str(), "https://example.test/detail/");
        assert_eq!(
            url.join("v1/detail-jobs").unwrap().as_str(),
            "https://example.test/detail/v1/detail-jobs"
        );
    }

    #[test]
    fn terminal_job_states_are_identified() {
        assert!(!JobStatus::Queued.is_terminal());
        assert!(!JobStatus::Running.is_terminal());
        assert!(JobStatus::Succeeded.is_terminal());
        assert!(JobStatus::Failed.is_terminal());
        assert!(JobStatus::Cancelled.is_terminal());
    }

    #[test]
    fn job_snapshot_preserves_service_owned_provenance_when_persisted() {
        let asset_id = "a".repeat(64);
        let artifact = serde_json::json!({
            "id": asset_id,
            "sha256": "b".repeat(64),
            "media_type": "model/gltf-binary",
            "size_bytes": 64,
            "filename": "mesh.glb",
            "created_at": "2026-07-18T12:00:00Z",
            "metadata": {}
        });
        let response = serde_json::json!({
            "id": "detail-job-123",
            "status": "succeeded",
            "request": {
                "asset_id": asset_id,
                "prompt": "weathered stone seams",
                "seed": null,
                "quality_profile": "draft",
                "pipeline": "default",
                "constraints": {
                    "coordinate_space": "world",
                    "envelope_padding": 0.05,
                    "max_triangles": 2000000,
                    "preserve_proxy_mesh": true
                },
                "placement": null,
                "routing": {"mode": "local_only", "provider_id": null},
                "provider_options": {"trellis_variant": {"texture_size": 1024}}
            },
            "provider_id": "trellis_variant",
            "cache_key": "cache-key",
            "created_at": "2026-07-18T12:00:00Z",
            "updated_at": "2026-07-18T12:01:00Z",
            "cached_from": null,
            "cancellation_requested": false,
            "result": {
                "source_mesh": artifact.clone(),
                "visual_mesh": artifact.clone(),
                "condition_manifest": artifact.clone(),
                "validation": {
                    "valid": true,
                    "glb_version": 2,
                    "declared_length": 64,
                    "bounds": null,
                    "triangle_count": 1,
                    "has_node_transforms": false,
                    "warnings": []
                },
                "provider": {
                    "mesh_glb": artifact,
                    "adherence_mode": "direct_mesh",
                    "model_version": "TRELLIS@test",
                    "actual_device": "cuda:0",
                    "timings_ms": {},
                    "warnings": [],
                    "metadata": {}
                },
                "placement": null,
                "provenance": {}
            },
            "error": null
        });

        let job: DetailJob =
            serde_json::from_value(response).expect("service response deserializes");
        let persisted = serde_json::to_value(job).expect("job snapshot serializes");

        assert_eq!(persisted["request"]["pipeline"], "default");
        assert_eq!(persisted["request"]["routing"]["mode"], "local_only");
        assert_eq!(
            persisted["request"]["provider_options"]["trellis_variant"]["texture_size"],
            1024
        );
        assert_eq!(
            persisted["result"]["provider"]["mesh_glb"]["id"],
            "a".repeat(64)
        );
    }

    #[test]
    fn invalid_poll_bounds_are_rejected() {
        let config = DetailClientConfig {
            poll_interval: Duration::from_secs(2),
            poll_timeout: Duration::from_secs(1),
            ..DetailClientConfig::default()
        };
        assert!(matches!(
            DetailServiceClient::with_config(config),
            Err(DetailClientError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn glb_upload_gate_matches_the_service_header_contract() {
        let valid = valid_glb_header(20);
        assert!(validate_glb(&valid, 1024).is_ok());

        let mut wrong_version = valid.clone();
        wrong_version[4..8].copy_from_slice(&1_u32.to_le_bytes());
        assert!(matches!(
            validate_glb(&wrong_version, 1024),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("version 1")
        ));

        let mut incorrect_length = valid;
        incorrect_length[8..12].copy_from_slice(&24_u32.to_le_bytes());
        assert!(matches!(
            validate_glb(&incorrect_length, 1024),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("declared length 24")
        ));

        assert!(matches!(
            validate_glb(b"glTF\x02\0\0\0\x0c\0\0\0", 1024),
            Err(DetailClientError::InvalidArgument(message)) if message.contains("shorter")
        ));
    }

    fn valid_glb_header(declared_length: u32) -> Vec<u8> {
        let mut glb = Vec::with_capacity(declared_length as usize);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&declared_length.to_le_bytes());
        glb.extend_from_slice(&0_u32.to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb
    }

    /// This probe is intentionally ignored by default: it sends one tiny source
    /// asset but never submits a detail job, so it cannot start TRELLIS or claim
    /// a GPU lease. Run it explicitly against a running local service with:
    /// `CUBE_DETAIL_SERVICE_URL=http://127.0.0.1:8092 cargo test ... -- --ignored`.
    #[test]
    #[ignore = "requires an explicitly selected local detail-service URL"]
    fn live_upload_uses_the_production_multipart_contract() {
        let service_url = std::env::var("CUBE_DETAIL_SERVICE_URL")
            .expect("set CUBE_DETAIL_SERVICE_URL to run the live upload probe");
        let client = DetailServiceClient::new(service_url).expect("create detail-service client");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("create Tokio runtime");

        let upload = runtime
            .block_on(client.upload_glb("source-selection.glb", &minimal_triangle_glb()))
            .expect("the local detail service accepts the valid GLB multipart upload");

        assert!(upload.validation.valid, "{:?}", upload.validation.warnings);
        assert_eq!(upload.asset.media_type, "model/gltf-binary");
        assert_eq!(
            upload.asset.filename.as_deref(),
            Some("source-selection.glb")
        );
        assert_eq!(upload.validation.triangle_count, Some(1));
    }

    fn minimal_triangle_glb() -> Vec<u8> {
        let mut json = br#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":36}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0,0,0]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "nodes":[{"mesh":0}],
            "scenes":[{"nodes":[0]}],
            "scene":0
        }"#
        .iter()
        .copied()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect::<Vec<_>>();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }

        let binary = vec![0_u8; 36];
        let total_length = 12 + 8 + json.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }
}
