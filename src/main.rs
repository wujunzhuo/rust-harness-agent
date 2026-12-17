//! harness-agent entry point.
//!
//! CLI: `harness-agent` / `harness-agent serve` starts the AG-UI agent server
//! in standalone demo mode; `harness-agent create-agent` inserts a tenant agent
//! into the SQLite file named by `config.yaml`. Production deployments depend
//! on this crate as a library instead: they supply an [`AgentProfileResolver`](harness_agent::store::AgentProfileResolver)
//! and a token verifier and call [`server::serve`](harness_agent::server::serve).
//! The server exposes `/v1/turn` (AG-UI HTTP + SSE), `/health` and `/api/*`.

use std::error::Error;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use uuid::Uuid;

use harness_agent::agent::ServerCtx;
use harness_agent::agent_profile::{AgentProfile, AgentProfileStore};
use harness_agent::config::{DEFAULT_CONFIG_PATH, ServerConfig};
use harness_agent::store::{SessionStore, SqliteStore};

/// Default provider endpoint for new agents.
const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8080/v1";

#[derive(Debug, Parser)]
#[command(name = "harness-agent", version, about = "Multi-tenant AG-UI agent")]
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
    /// Add a tenant agent to the configured SQLite database.
    CreateAgent(CreateAgentArgs),
}

#[derive(Debug, clap::Args)]
struct CreateAgentArgs {
    /// Model name passed to the provider.
    #[arg(long, default_value = "default-model")]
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
    /// Keep this agent's sessions across disconnects and restarts.
    /// Without it, sessions are ephemeral and die with the connection.
    #[arg(long)]
    persistent_session: bool,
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
        Commands::CreateAgent(args) => create_agent(config, args).await,
    }
}

async fn create_agent(config: ServerConfig, args: CreateAgentArgs) -> Result<(), Box<dyn Error>> {
    if args.model.trim().is_empty() || args.base_url.trim().is_empty() {
        return Err("model and base URL must not be empty".into());
    }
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
    let agent_id = Uuid::now_v7().simple().to_string();
    // The auth secret is generated too: the operator only has to save it.
    let api_key = Uuid::now_v7().simple().to_string();
    store
        .insert_profile(AgentProfile {
            agent_id: agent_id.clone(),
            api_key: api_key.clone(),
            llm_base_url: args.base_url,
            llm_model: Some(args.model),
            llm_api_key: args.llm_api_key,
            system_prompt,
            persistent_session: args.persistent_session,
        })
        .await?;
    store.close().await?;

    println!("created agent {agent_id}");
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
    let server = ServerCtx::open(&config.db_path, config.jwt_secret, config.jwt_ttl)?;

    // Apps are looked up per request, so the server can start before any agent
    // exists and pick up new ones without a restart.
    tracing::info!(
        bind_addr = %config.bind_addr,
        db_path = %config.db_path.display(),
        "harness-agent starting"
    );

    harness_agent::server::serve(server, &config.bind_addr).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_parses_default_serve_and_create_agent() {
        let cli = Cli::try_parse_from(["harness-agent"]).unwrap();
        assert!(cli.command.is_none());

        let cli = Cli::try_parse_from(["harness-agent", "serve"]).unwrap();
        assert!(matches!(cli.command, Some(Commands::Serve)));

        let cli = Cli::try_parse_from(["harness-agent", "create-agent"]).unwrap();
        match cli.command {
            Some(Commands::CreateAgent(args)) => {
                assert_eq!(args.model, "default-model");
                assert_eq!(args.base_url, DEFAULT_BASE_URL);
                assert!(!args.persistent_session);
            }
            other => panic!("expected create-agent: {other:?}"),
        }

        let cli = Cli::try_parse_from(["harness-agent", "create-agent", "--model", "other-model"])
            .unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::CreateAgent(args)) if args.model == "other-model"
        ));

        let cli =
            Cli::try_parse_from(["harness-agent", "create-agent", "--persistent-session"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::CreateAgent(args)) if args.persistent_session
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
