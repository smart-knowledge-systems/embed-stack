use crate::config::Config;
use crate::dto::{EmbedRequest, EmbedResponse};
use crate::errors::OrchestratorError;
use anyhow::{anyhow, Context, Result};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};

pub struct SwiftBackend {
    // Wrapped so we can explicitly kill it on graceful shutdown. `kill_on_drop`
    // only fires on Drop, which a SIGTERM-driven runtime exit never runs — so the
    // child would otherwise orphan (left listening on SWIFT_PORT).
    child: Mutex<Child>,
    client: reqwest::Client,
    base_url: String,
}

impl SwiftBackend {
    pub async fn start(cfg: &Config) -> Result<Self> {
        let base_url = format!("http://127.0.0.1:{}", cfg.swift_port);
        info!(bin = ?cfg.swift_bin, port = cfg.swift_port, "spawning swift backend");

        // Only 0.6B is preloaded so /healthz flips ready quickly; 4B (≈8 GB F16)
        // lazy-loads on its first request to avoid the startup-warmup timeout and
        // pinning ~10 GB resident before any 4B traffic arrives.
        let mut cmd = Command::new(&cfg.swift_bin);
        cmd.env("EMBED_PORT", cfg.swift_port.to_string())
            .env("EMBED_PRELOAD", "0.6B")
            .env("MLX_MODEL_DIR_0_6B", &cfg.swift_model_dir);
        if let Some(dir) = &cfg.swift_model_dir_4b {
            cmd.env("MLX_MODEL_DIR_4B", dir);
        }
        let child = cmd
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to spawn swift binary {:?}", cfg.swift_bin))?;

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;

        // Poll /healthz for up to ~180 s to accommodate MLX warmup of all buckets.
        let deadline = std::time::Instant::now() + Duration::from_secs(180);
        loop {
            if std::time::Instant::now() > deadline {
                return Err(anyhow!("swift backend failed to become healthy within 180s"));
            }
            match client.get(format!("{base_url}/healthz")).send().await {
                Ok(r) if r.status().is_success() => {
                    info!("swift backend ready");
                    break;
                }
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }

        Ok(Self {
            child: Mutex::new(child),
            client,
            base_url,
        })
    }

    /// Kill the Swift child and reap it. Idempotent and safe to call after the
    /// child has already exited.
    pub async fn shutdown(&self) {
        let mut child = self.child.lock().await;
        match child.start_kill() {
            Ok(()) => {
                let _ = child.wait().await;
                info!("swift backend stopped");
            }
            Err(e) => warn!(error=?e, "failed to signal swift backend on shutdown"),
        }
    }

    pub async fn embed(
        &self,
        req: &EmbedRequest,
    ) -> Result<EmbedResponse, OrchestratorError> {
        let resp = self
            .client
            .post(format!("{}/embed", self.base_url))
            .json(req)
            .send()
            .await
            .map_err(|e| OrchestratorError::Swift(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(OrchestratorError::Swift(format!("{status}: {body}")));
        }
        resp.json::<EmbedResponse>()
            .await
            .map_err(|e| OrchestratorError::Swift(e.to_string()))
    }

    pub async fn healthz(&self) -> bool {
        match self.client.get(format!("{}/healthz", self.base_url)).send().await {
            Ok(r) => r.status().is_success(),
            Err(e) => {
                warn!(error=?e, "swift /healthz failed");
                false
            }
        }
    }
}
