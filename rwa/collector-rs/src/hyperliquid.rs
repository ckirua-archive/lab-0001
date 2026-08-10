//! Hyperliquid public WebSocket market-data collection.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::event::{Channel, RawEvent, Venue};

const WEBSOCKET_URL: &str = "wss://api.hyperliquid.xyz/ws";
const INITIAL_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(30);
const NANOSECONDS_PER_MILLISECOND: u64 = 1_000_000;

/// Collects public Hyperliquid HIP-3 books and trades for `coins` until `shutdown` becomes true.
///
/// The collector subscribes to the fast `l2Book` and `trades` streams for every supplied coin,
/// forwards each WebSocket text frame unchanged in a [`RawEvent`], and reconnects after transient
/// transport failures. `shutdown` is expected to start as `false`; setting it to `true` ends the
/// collector cleanly.
pub async fn collect(
    coins: &[String],
    sender: mpsc::Sender<RawEvent>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    if coins.is_empty() {
        return Ok(());
    }

    let mut reconnect_delay = INITIAL_RECONNECT_DELAY;

    'reconnect: while !is_cancelled(&shutdown) {
        let connection = tokio::select! {
            result = connect_async(WEBSOCKET_URL) => result,
            changed = shutdown.changed() => {
                if changed.is_err() || is_cancelled(&shutdown) {
                    return Ok(());
                }
                continue 'reconnect;
            }
        };

        let (mut websocket, _) = match connection {
            Ok(connection) => connection,
            Err(_) => {
                if wait_for_reconnect(reconnect_delay, &mut shutdown).await {
                    return Ok(());
                }
                reconnect_delay = reconnect_delay.saturating_mul(2).min(MAX_RECONNECT_DELAY);
                continue;
            }
        };

        for coin in coins {
            for subscription in [
                json!({"type": "l2Book", "coin": coin, "fast": true}),
                json!({"type": "trades", "coin": coin}),
            ] {
                let message = Message::Text(
                    json!({"method": "subscribe", "subscription": subscription})
                        .to_string()
                        .into(),
                );
                tokio::select! {
                    result = websocket.send(message) => {
                        if result.is_err() {
                            if wait_for_reconnect(reconnect_delay, &mut shutdown).await {
                                return Ok(());
                            }
                            reconnect_delay = reconnect_delay.saturating_mul(2).min(MAX_RECONNECT_DELAY);
                            continue 'reconnect;
                        }
                    }
                    changed = shutdown.changed() => {
                        if changed.is_err() || is_cancelled(&shutdown) {
                            return Ok(());
                        }
                        continue 'reconnect;
                    }
                }
            }
        }

        reconnect_delay = INITIAL_RECONNECT_DELAY;

        loop {
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || is_cancelled(&shutdown) {
                        return Ok(());
                    }
                    continue 'reconnect;
                }
                frame = websocket.next() => {
                    match frame {
                        Some(Ok(Message::Text(text))) => {
                            let event = event_from_payload(text.as_bytes().to_vec(), received_time_ns());
                            tokio::select! {
                                result = sender.send(event) => {
                                    result.map_err(|_| anyhow!("Hyperliquid event receiver dropped"))?;
                                }
                                changed = shutdown.changed() => {
                                    if changed.is_err() || is_cancelled(&shutdown) {
                                        return Ok(());
                                    }
                                    continue 'reconnect;
                                }
                            }
                        }
                        Some(Ok(Message::Ping(payload))) => {
                            tokio::select! {
                                result = websocket.send(Message::Pong(payload)) => {
                                    if result.is_err() {
                                        break;
                                    }
                                }
                                changed = shutdown.changed() => {
                                    if changed.is_err() || is_cancelled(&shutdown) {
                                        return Ok(());
                                    }
                                    continue 'reconnect;
                                }
                            }
                        }
                        Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                        Some(Ok(_)) => {}
                    }
                }
            }
        }

        if wait_for_reconnect(reconnect_delay, &mut shutdown).await {
            return Ok(());
        }
        reconnect_delay = reconnect_delay.saturating_mul(2).min(MAX_RECONNECT_DELAY);
    }

    Ok(())
}

fn is_cancelled(shutdown: &watch::Receiver<bool>) -> bool {
    *shutdown.borrow()
}

/// Returns true when shutdown wins the race with the reconnect delay.
async fn wait_for_reconnect(delay: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    tokio::select! {
        _ = tokio::time::sleep(delay) => false,
        changed = shutdown.changed() => changed.is_err() || is_cancelled(shutdown),
    }
}

fn event_from_payload(payload: Vec<u8>, received_time_ns: u64) -> RawEvent {
    let (channel, instrument, exchange_time_ns) = metadata(&payload);
    RawEvent::new(
        Venue::Hyperliquid,
        channel,
        instrument,
        exchange_time_ns,
        received_time_ns,
        None,
        payload,
    )
}

fn metadata(payload: &[u8]) -> (Channel, String, u64) {
    let Ok(message) = serde_json::from_slice::<Value>(payload) else {
        return (Channel::Control, "unknown".to_owned(), 0);
    };
    let Some(envelope) = message.as_object() else {
        return (Channel::Control, "unknown".to_owned(), 0);
    };

    let channel = envelope.get("channel").and_then(Value::as_str);
    let data = envelope.get("data");
    match channel {
        Some("l2Book") => (
            Channel::Book,
            coin(data),
            milliseconds_to_nanoseconds(data.and_then(|value| value.get("time"))),
        ),
        Some("trades") => trades_metadata(data),
        _ => (
            Channel::Control,
            coin(data),
            milliseconds_to_nanoseconds(data.and_then(|value| value.get("time"))),
        ),
    }
}

fn trades_metadata(data: Option<&Value>) -> (Channel, String, u64) {
    let Some(trades) = data.and_then(Value::as_array) else {
        return (Channel::Trades, "unknown".to_owned(), 0);
    };

    let instrument = trades
        .iter()
        .filter_map(|trade| trade.get("coin").and_then(Value::as_str))
        .find(|coin| is_safe_instrument(coin))
        .unwrap_or("unknown")
        .to_owned();
    let latest_time_ms = trades
        .iter()
        .filter_map(|trade| trade.get("time").and_then(Value::as_u64))
        .max();

    (
        Channel::Trades,
        instrument,
        latest_time_ms
            .and_then(|time| time.checked_mul(NANOSECONDS_PER_MILLISECOND))
            .unwrap_or(0),
    )
}

fn coin(data: Option<&Value>) -> String {
    data.and_then(|value| value.get("coin"))
        .and_then(Value::as_str)
        .filter(|coin| is_safe_instrument(coin))
        .unwrap_or("unknown")
        .to_owned()
}

fn is_safe_instrument(instrument: &str) -> bool {
    !instrument.trim().is_empty()
        && !matches!(instrument, "." | "..")
        && !instrument.contains(['/', '\\', '\0'])
}

fn milliseconds_to_nanoseconds(milliseconds: Option<&Value>) -> u64 {
    milliseconds
        .and_then(Value::as_u64)
        .and_then(|value| value.checked_mul(NANOSECONDS_PER_MILLISECOND))
        .unwrap_or(0)
}

fn received_time_ns() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    u64::try_from(nanos).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_book_payload_and_metadata() {
        let payload = br#"{"channel":"l2Book","data":{"coin":"xyz:AAPL","time":1234}}"#.to_vec();
        let event = event_from_payload(payload.clone(), 99);

        assert_eq!(event.channel, Channel::Book);
        assert_eq!(event.instrument, "xyz:AAPL");
        assert_eq!(event.exchange_time_ns, 1_234_000_000);
        assert_eq!(event.received_time_ns, 99);
        assert_eq!(event.payload, payload);
    }

    #[test]
    fn uses_latest_trade_time() {
        let payload = br#"{"channel":"trades","data":[{"coin":"xyz:AAPL","time":3},{"coin":"xyz:AAPL","time":7}]}"#;
        let (channel, instrument, exchange_time_ns) = metadata(payload);

        assert_eq!(channel, Channel::Trades);
        assert_eq!(instrument, "xyz:AAPL");
        assert_eq!(exchange_time_ns, 7_000_000);
    }

    #[test]
    fn treats_malformed_and_subscription_messages_as_control() {
        assert_eq!(
            metadata(b"not json"),
            (Channel::Control, "unknown".to_owned(), 0)
        );
        assert_eq!(
            metadata(br#"{"channel":"subscriptionResponse","data":{}}"#),
            (Channel::Control, "unknown".to_owned(), 0)
        );
    }

    #[test]
    fn uses_unknown_for_blank_or_unsafe_coin() {
        assert_eq!(
            metadata(br#"{"channel":"l2Book","data":{"coin":"   "}}"#),
            (Channel::Book, "unknown".to_owned(), 0)
        );
        assert_eq!(
            metadata(br#"{"channel":"trades","data":[{"coin":""}]}"#),
            (Channel::Trades, "unknown".to_owned(), 0)
        );
        assert_eq!(
            metadata(br#"{"channel":"subscriptionResponse","data":{"coin":"../x"}}"#),
            (Channel::Control, "unknown".to_owned(), 0)
        );
    }
}
