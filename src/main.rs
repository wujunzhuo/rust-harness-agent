//! harness-agent entry point.
//!
//! CLI: `harness-agent` / `harness-agent serve` starts the ACP v1 agent server;
//! `harness-agent create-app` inserts a tenant app into the SQLite file
//! named by `config.yaml`. The server exposes `/acp` (WebSocket + HTTP/SSE) and
//! `/health` and the `/api/*` REST endpoints. Apps, sessions and checkpoints
//! live in SQLite (see [`harness_agent::app`] and [`harness_agent::store`]).

use std::error::Error;
use std::path::PathBuf;

use agent_client_protocol_http::{AcpHttpServer, CorsOptions, ServerOptions};
use clap::{Parser, Subcommand};
use uuid::Uuid;

use harness_agent::agent::{ServerCtx, build_agent};
use harness_agent::api;
use harness_agent::config::{DEFAULT_CONFIG_PATH, ServerConfig};
use harness_agent::store::{AppRow, AppStore, SessionPersistence, SessionStore, SqliteStore};

/// Default provider endpoint for new apps.
const DEFAULT_BASE_URL: &str = "https://api.vivgrid.com/v1";

#[derive(Debug, Parser)]
#[command(name = "harness-agent", version, about = "Multi-tenant ACP v1 agent")]
struct Cli {
    /// Path of the server YAML config file (config.yaml by default).
    #[arg(long, global = true, value_name = "PATH", default_value = DEFAULT_CONFIG_PATH)]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the server (the default when no subcommand is given).
    Serve,
    /// Add a tenant app to the configured SQLite database.
    CreateApp(CreateAppArgs),
}

#[derive(Debug, clap::Args)]
struct CreateAppArgs {
    /// Model name passed to the provider.
    #[arg(long, default_value = "viv-fast")]
    model: String,
    /// OpenAI-compatible base URL, without `/chat/completions`.
    #[arg(long, default_value = DEFAULT_BASE_URL)]
    base_url: String,
    /// Bearer token for the provider (optional).
    #[arg(long, default_value = "")]
    llm_api_key: String,
    /// Read the system prompt from a file; otherwise use the built-in prompt.
    #[arg(long)]
    system_prompt_file: Option<PathBuf>,
    /// Model context window in tokens. Omit to discover it from the provider's
    /// `/models` endpoint (falls back to the built-in default).
    #[arg(long)]
    model_window: Option<usize>,
    /// Tokens reserved for the reply.
    #[arg(long, default_value_t = harness_agent::context::DEFAULT_MAX_OUTPUT_TOKENS)]
    max_output_tokens: usize,
    /// Whether this app's sessions should persist: persistent or ephemeral.
    #[arg(long, default_value = "persistent")]
    session_persistence: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "harness_agent=info,agent_client_protocol=warn,agent_client_protocol_http=warn"
                    .into()
            }),
        )
        .init();

    let cli = Cli::parse();
    let config = ServerConfig::load(&cli.config)?;
    match cli.command.unwrap_or(Commands::Serve) {
        Commands::Serve => serve(config).await,
        Commands::CreateApp(args) => create_app(config, args).await,
    }
}

async fn create_app(config: ServerConfig, args: CreateAppArgs) -> Result<(), Box<dyn Error>> {
    if args.model.trim().is_empty() || args.base_url.trim().is_empty() {
        return Err("model and base URL must not be empty".into());
    }
    if args.max_output_tokens == 0 || i32::try_from(args.max_output_tokens).is_err() {
        return Err(format!("max output tokens must be between 1 and {}", i32::MAX).into());
    }
    if let Some(model_window) = args.model_window {
        let reserved = args
            .max_output_tokens
            .saturating_add(harness_agent::context::DEFAULT_SAFETY_MARGIN_TOKENS);
        if reserved >= model_window {
            return Err(format!(
                "model window ({model_window}) must exceed max output tokens + safety margin ({reserved})"
            )
            .into());
        }
    }
    let session_persistence = args
        .session_persistence
        .parse::<SessionPersistence>()
        .map_err(|_| "session persistence must be persistent or ephemeral")?;
    let system_prompt = match args.system_prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };

    if let Some(parent) = config
        .db_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    // Opening the store also creates the schema when the DB is new.
    let store = SqliteStore::open(&config.db_path)?;
    let app_id = Uuid::now_v7().simple().to_string();
    // The auth secret is generated too: the operator only has to save it.
    let api_key = Uuid::now_v7().simple().to_string();
    store
        .insert_app(AppRow {
            id: app_id.clone(),
            api_key: api_key.clone(),
            llm_base_url: args.base_url,
            llm_model: args.model,
            llm_api_key: args.llm_api_key,
            system_prompt,
            context_model_window: args.model_window.map(|window| window as i64),
            context_max_output_tokens: args.max_output_tokens as i64,
            session_persistence,
        })
        .await?;
    store.close().await?;

    println!("created app {app_id}");
    println!("api key: {api_key}");
    Ok(())
}

async fn serve(config: ServerConfig) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = config
        .db_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let server = ServerCtx::open(&config.db_path, config.jwt_secret.clone(), config.jwt_ttl)?;

    // Apps are looked up per request, so the server can start before any app
    // exists and pick up new ones without a restart.
    tracing::info!(
        bind_addr = %config.bind_addr,
        db_path = %config.db_path.display(),
        "harness-agent starting"
    );

    // Session lifetime is not managed here: a real deployment can back the
    // store with Redis and let its own expiry policy reclaim idle sessions.

    // One agent component per connection; all share `server`.
    //
    // CORS is opened to any origin so the standalone browser demo (web/) can
    // connect — browsers always send an Origin header, which the default
    // (disabled) policy rejects. Prototype-only; restrict before production.
    // The SDK installs `GET /health` by default; keep it explicit so the
    // endpoint survives option changes (the 404 in the demo came from the
    // Python static server, not from this router).
    let agent_server = server.clone();
    let acp_router = AcpHttpServer::new(move || build_agent(agent_server.clone()))
        .with_options(
            ServerOptions::default()
                .with_cors(CorsOptions::allow_any_origin())
                .with_health_endpoint(true),
        )
        .into_router();
    // Business REST API lives under /api/. The access-token endpoint is called
    // server-to-server by the tenant's Python process; it never exposes the
    // app API key to browsers.
    let app = acp_router.merge(api::router(api::ApiState {
        store: server.store.clone(),
        jwt_secret: server.jwt_secret.clone(),
        jwt_ttl: server.jwt_ttl,
        http: reqwest::Client::new(),
    }));

    let listener = tokio::net::TcpListener::bind(&config.bind_addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    // Graceful shutdown: the server has stopped accepting work, so drain
    // queued writes before the process exits.
    server.sessions.close().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_parses_default_serve_and_create_app() {
        let cli = Cli::try_parse_from(["harness-agent"]).unwrap();
        assert!(cli.command.is_none());

        let cli = Cli::try_parse_from(["harness-agent", "serve"]).unwrap();
        assert!(matches!(cli.command, Some(Commands::Serve)));

        let cli = Cli::try_parse_from(["harness-agent", "create-app"]).unwrap();
        match cli.command {
            Some(Commands::CreateApp(args)) => {
                assert_eq!(args.model, "viv-fast");
                assert_eq!(args.base_url, DEFAULT_BASE_URL);
                // No stored window: discover it from the provider.
                assert_eq!(args.model_window, None);
                assert_eq!(args.session_persistence, "persistent");
            }
            other => panic!("expected create-app: {other:?}"),
        }

        let cli =
            Cli::try_parse_from(["harness-agent", "create-app", "--model", "other-model"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::CreateApp(args)) if args.model == "other-model"
        ));

        let cli = Cli::try_parse_from(["harness-agent", "create-app", "--model-window", "65536"])
            .unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::CreateApp(args)) if args.model_window == Some(65_536)
        ));

        let cli = Cli::try_parse_from([
            "harness-agent",
            "create-app",
            "--session-persistence",
            "ephemeral",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::CreateApp(args)) if args.session_persistence == "ephemeral"
        ));

        let cli = Cli::try_parse_from(["harness-agent", "serve", "--config", "/tmp/custom.yaml"])
            .unwrap();
        assert_eq!(cli.config, PathBuf::from("/tmp/custom.yaml"));
    }

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }
}
