use std::{collections::HashMap, path::PathBuf, time::Duration};

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use rwa_collector::{
    event::{Channel, RawEvent, Venue},
    hyperliquid, kraken,
    manifest::SessionManifest,
    wal::{WalConfig, WriterStats, run_writer},
};
use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
};

const EVENT_CHANNEL_CAPACITY: usize = 4_096;

/// Records public Kraken Futures and Hyperliquid HIP-3 market data into the raw WAL.
#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Underlying symbol to collect; may be specified more than once.
    #[arg(long, value_name = "SYMBOL", default_value = "AAPL")]
    underlying: Vec<String>,

    /// Durable root directory for WAL segments and the session manifest.
    #[arg(long, value_name = "DIR", default_value = "/var/rwa/raw")]
    data_dir: PathBuf,

    /// Maximum uncompressed bytes per WAL segment.
    #[arg(long, value_name = "BYTES", default_value_t = 268_435_456_u64)]
    max_segment_bytes: u64,

    /// Maximum seconds between durable WAL syncs.
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 1_u64,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    sync_interval_seconds: u64,

    /// Stop cleanly after this many seconds instead of waiting for Ctrl-C.
    #[arg(long, value_name = "SECONDS")]
    run_for_seconds: Option<u64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    rustls::crypto::ring::default_provider()
        .install_default()
        .map_err(|_| {
            anyhow!("Rustls CryptoProvider was already installed before collector startup")
        })?;
    let underlyings = normalize_underlyings(args.underlying)?;
    let kraken_products = underlyings
        .iter()
        .map(|symbol| kraken_product(symbol))
        .collect::<Vec<_>>();
    let hyperliquid_coins = underlyings
        .iter()
        .map(|symbol| format!("xyz:{symbol}"))
        .collect::<Vec<_>>();

    tokio::fs::create_dir_all(&args.data_dir)
        .await
        .with_context(|| format!("creating data directory {}", args.data_dir.display()))?;
    let manifest = SessionManifest::start_now().context("starting session manifest")?;

    let mut wal_config = WalConfig::new(args.data_dir.clone());
    wal_config.max_segment_bytes = args.max_segment_bytes;
    wal_config.sync_interval = Duration::from_secs(args.sync_interval_seconds);

    let (shutdown_sender, shutdown) = watch::channel(false);
    let (ingress_sender, ingress_receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
    let (writer_sender, writer_receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);

    // The writer only stops when its input closes, so the dispatcher can drain every
    // event already accepted from the feeds before segments are finalized.
    let (_writer_shutdown_sender, writer_shutdown) = watch::channel(false);
    let mut writer = tokio::spawn(run_writer(wal_config, writer_receiver, writer_shutdown));
    let dispatcher = tokio::spawn(dispatch_events(ingress_receiver, writer_sender, manifest));
    let kraken_feed = tokio::spawn({
        let sender = ingress_sender.clone();
        let shutdown = shutdown.clone();
        async move { kraken::collect(&kraken_products, sender, shutdown).await }
    });
    let hyperliquid_feed = tokio::spawn({
        let sender = ingress_sender.clone();
        let shutdown = shutdown.clone();
        async move { hyperliquid::collect(&hyperliquid_coins, sender, shutdown).await }
    });
    drop(ingress_sender);

    let completed_writer = tokio::select! {
        result = &mut writer => Some(join_writer(result)),
        _ = wait_for_shutdown(args.run_for_seconds) => None,
    };
    let _ = shutdown_sender.send(true);

    let kraken_result = join_collector("Kraken", kraken_feed).await;
    let hyperliquid_result = join_collector("Hyperliquid", hyperliquid_feed).await;
    let dispatcher_result = join_dispatcher(dispatcher).await;
    let writer_result = match completed_writer {
        Some(result) => result,
        None => join_writer(writer.await),
    };

    let DispatchResult {
        mut manifest,
        error: dispatcher_error,
    } = dispatcher_result?;
    if let Err(error) = &kraken_result {
        manifest.add_failure_note(format!("Kraken collector failed: {error:#}"));
    }
    if let Err(error) = &hyperliquid_result {
        manifest.add_failure_note(format!("Hyperliquid collector failed: {error:#}"));
    }
    if let Err(error) = &writer_result {
        manifest.add_failure_note(format!("WAL writer failed: {error:#}"));
    }
    if let Some(error) = &dispatcher_error {
        manifest.add_failure_note(format!("Dispatcher failed: {error:#}"));
    }
    manifest
        .finish_now()
        .context("finishing session manifest")?;
    manifest
        .write_atomically(args.data_dir.join("session-manifest.json"))
        .context("writing session manifest")?;

    writer_result?;
    if let Some(error) = dispatcher_error {
        return Err(error);
    }
    kraken_result?;
    hyperliquid_result?;
    Ok(())
}

fn normalize_underlyings(underlyings: Vec<String>) -> Result<Vec<String>> {
    underlyings
        .into_iter()
        .map(|symbol| {
            let symbol = symbol.trim();
            if symbol.is_empty() {
                bail!("underlying symbols must not be empty");
            }
            Ok(symbol.to_ascii_uppercase())
        })
        .collect()
}
fn kraken_product(underlying: &str) -> String {
    match underlying {
        "EUR" | "GBP" | "CHF" => format!("PF_{underlying}USD"),
        _ => format!("PF_{underlying}XUSD"),
    }
}

async fn wait_for_shutdown(run_for_seconds: Option<u64>) {
    // systemd sends SIGTERM; Ctrl-C is SIGINT. Either must finalize open .partial → .wal.zst.
    async fn interrupt_or_terminate() {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = sigterm.recv() => {},
        }
    }
    match run_for_seconds {
        Some(seconds) => {
            tokio::select! {
                _ = interrupt_or_terminate() => {},
                _ = tokio::time::sleep(Duration::from_secs(seconds)) => {},
            }
        }
        None => {
            interrupt_or_terminate().await;
        }
    }
}

struct DispatchResult {
    manifest: SessionManifest,
    error: Option<anyhow::Error>,
}

async fn dispatch_events(
    mut receiver: mpsc::Receiver<RawEvent>,
    sender: mpsc::Sender<RawEvent>,
    mut manifest: SessionManifest,
) -> DispatchResult {
    let mut kraken_book_sequences = HashMap::new();

    while let Some(event) = receiver.recv().await {
        manifest.record_message(stream_name(&event));
        record_kraken_sequence_gap(&mut manifest, &mut kraken_book_sequences, &event);
        if sender.send(event).await.is_err() {
            return DispatchResult {
                manifest,
                error: Some(anyhow!(
                    "WAL writer stopped before the dispatcher drained ingress"
                )),
            };
        }
    }

    DispatchResult {
        manifest,
        error: None,
    }
}

fn stream_name(event: &RawEvent) -> String {
    format!(
        "{}/{}/{}",
        event.venue.as_str(),
        event.instrument,
        event.channel.as_str()
    )
}

fn record_kraken_sequence_gap(
    manifest: &mut SessionManifest,
    sequences: &mut HashMap<String, u64>,
    event: &RawEvent,
) {
    if event.venue != Venue::KrakenFutures || event.channel != Channel::Book {
        return;
    }
    let Some(sequence) = event.sequence else {
        return;
    };

    if let Some(previous) = sequences.insert(event.instrument.clone(), sequence)
        && sequence != previous.saturating_add(1)
    {
        manifest.record_sequence_gap();
    }
}

fn join_writer(
    result: std::result::Result<Result<WriterStats>, tokio::task::JoinError>,
) -> Result<WriterStats> {
    result.context("WAL writer task failed")?
}

async fn join_collector(name: &'static str, handle: JoinHandle<Result<()>>) -> Result<()> {
    handle
        .await
        .with_context(|| format!("{name} collector task failed"))?
        .with_context(|| format!("{name} collector failed"))
}

async fn join_dispatcher(handle: JoinHandle<DispatchResult>) -> Result<DispatchResult> {
    handle.await.context("dispatcher task failed")
}
