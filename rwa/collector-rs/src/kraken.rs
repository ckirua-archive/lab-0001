//! Kraken Futures public market-data collector.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::{
    net::TcpStream,
    sync::{mpsc, watch},
    time::{self, Instant},
};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async, tungstenite::Message};

use crate::event::{Channel, RawEvent, Venue};

const KRAKEN_FUTURES_WS_URL: &str = "wss://futures.kraken.com/ws/v1";
const INITIAL_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const UNKNOWN_INSTRUMENT: &str = "unknown";

const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(30);
const PING_INTERVAL: Duration = Duration::from_secs(15);
const IDLE_TIMEOUT: Duration = Duration::from_secs(45);

/// Collect public Kraken Futures order-book and trade messages for `product_ids`.
///
/// The collector reconnects after disconnects with an exponential backoff capped at
/// 30 seconds. Set `shutdown` to `true` to stop it. Every received WebSocket text
/// frame is forwarded without re-serializing its payload; frames that cannot be
/// decoded as the expected market-data shape become control events.
pub async fn collect(
    product_ids: &[String],
    sender: mpsc::Sender<RawEvent>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    if product_ids.is_empty() {
        anyhow::bail!("at least one Kraken Futures product ID is required");
    }

    let mut reconnect_delay = INITIAL_RECONNECT_DELAY;
    loop {
        if is_shutdown(&shutdown) {
            return Ok(());
        }

        match connect_async(KRAKEN_FUTURES_WS_URL).await {
            Ok((socket, _)) => {
                reconnect_delay = INITIAL_RECONNECT_DELAY;
                match run_connection(socket, product_ids, &sender, &mut shutdown).await {
                    ConnectionEnd::Shutdown | ConnectionEnd::SenderClosed => return Ok(()),
                    ConnectionEnd::Reconnect => {}
                }
            }
            Err(_) => {}
        }

        if wait_for_reconnect(reconnect_delay, &mut shutdown).await {
            return Ok(());
        }
        reconnect_delay = reconnect_delay.saturating_mul(2).min(MAX_RECONNECT_DELAY);
    }
}

enum ConnectionEnd {
    Shutdown,
    SenderClosed,
    Reconnect,
}

async fn run_connection(
    mut socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    product_ids: &[String],
    sender: &mpsc::Sender<RawEvent>,
    shutdown: &mut watch::Receiver<bool>,
) -> ConnectionEnd {
    for feed in ["book", "trade"] {
        let subscription = serde_json::json!({
            "event": "subscribe",
            "feed": feed,
            "product_ids": product_ids,
        });
        if socket
            .send(Message::Text(subscription.to_string().into()))
            .await
            .is_err()
        {
            return ConnectionEnd::Reconnect;
        }
    }

    let mut ping = time::interval_at(Instant::now() + PING_INTERVAL, PING_INTERVAL);
    let idle_timeout = time::sleep(IDLE_TIMEOUT);
    tokio::pin!(idle_timeout);

    loop {
        tokio::select! {
            biased;
            changed = shutdown.changed() => {
                let _ = changed;
                return ConnectionEnd::Shutdown;
            }
            _ = ping.tick() => {
                if socket.send(Message::Ping(Vec::new().into())).await.is_err() {
                    return ConnectionEnd::Reconnect;
                }
            }
            _ = &mut idle_timeout => return ConnectionEnd::Reconnect,
            message = socket.next() => match message {
                Some(Ok(Message::Text(text))) => {
                    idle_timeout.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                    let event = raw_event_from_text(text.as_ref(), now_ns());
                    tokio::select! {
                        result = sender.send(event) => {
                            if result.is_err() {
                                return ConnectionEnd::SenderClosed;
                            }
                        }
                        changed = shutdown.changed() => {
                            let _ = changed;
                            return ConnectionEnd::Shutdown;
                        }
                    }
                }
                Some(Ok(Message::Ping(payload))) => {
                    idle_timeout.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                    if socket.send(Message::Pong(payload)).await.is_err() {
                        return ConnectionEnd::Reconnect;
                    }
                }
                Some(Ok(Message::Pong(_))) => {
                    idle_timeout.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return ConnectionEnd::Reconnect,
                Some(Ok(_)) => {}
            },
        }
    }
}

async fn wait_for_reconnect(delay: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    tokio::select! {
        _ = time::sleep(delay) => false,
        changed = shutdown.changed() => {
            let _ = changed;
            true
        }
    }
}

fn is_shutdown(shutdown: &watch::Receiver<bool>) -> bool {
    *shutdown.borrow()
}

fn raw_event_from_text(text: &str, received_time_ns: u64) -> RawEvent {
    let payload = text.as_bytes().to_vec();
    let parsed = serde_json::from_str::<Value>(text).ok();
    let (channel, instrument, exchange_time_ns, sequence) = parsed
        .as_ref()
        .map(metadata_from_message)
        .unwrap_or((Channel::Control, UNKNOWN_INSTRUMENT.to_owned(), 0, None));

    RawEvent::new(
        Venue::KrakenFutures,
        channel,
        instrument,
        exchange_time_ns,
        received_time_ns,
        sequence,
        payload,
    )
}

fn metadata_from_message(message: &Value) -> (Channel, String, u64, Option<u64>) {
    let object = match message.as_object() {
        Some(object) => object,
        None => return (Channel::Control, UNKNOWN_INSTRUMENT.to_owned(), 0, None),
    };

    // Acknowledgements and errors sometimes echo a requested feed, but are not market data.
    if object.contains_key("event") || object.contains_key("error") {
        return control_metadata(object);
    }

    let instrument = instrument_from_object(object);
    match object.get("feed").and_then(Value::as_str) {
        Some("book") | Some("book_snapshot") => (
            Channel::Book,
            instrument,
            timestamp_to_ns(object.get("timestamp")).unwrap_or_default(),
            value_as_u64(object.get("seq").or_else(|| object.get("sequence"))),
        ),
        Some("trade") | Some("trade_snapshot") => {
            let (trade_time_ns, trade_sequence) = latest_trade_metadata(object.get("trades"));
            (
                Channel::Trades,
                instrument,
                trade_time_ns
                    .or_else(|| timestamp_to_ns(object.get("timestamp")))
                    .unwrap_or_default(),
                value_as_u64(object.get("seq").or_else(|| object.get("sequence")))
                    .or(trade_sequence),
            )
        }
        _ => control_metadata(object),
    }
}

fn control_metadata(
    object: &serde_json::Map<String, Value>,
) -> (Channel, String, u64, Option<u64>) {
    (
        Channel::Control,
        instrument_from_object(object),
        0,
        value_as_u64(object.get("seq").or_else(|| object.get("sequence"))),
    )
}

fn instrument_from_object(object: &serde_json::Map<String, Value>) -> String {
    object
        .get("product_id")
        .and_then(Value::as_str)
        .filter(|product_id| !product_id.is_empty())
        .unwrap_or(UNKNOWN_INSTRUMENT)
        .to_owned()
}

fn latest_trade_metadata(trades: Option<&Value>) -> (Option<u64>, Option<u64>) {
    let mut latest = None;
    let mut latest_sequence = None;

    for trade in trades.and_then(Value::as_array).into_iter().flatten() {
        let (time, sequence) = match trade {
            Value::Array(values) => (
                values.get(2).and_then(|value| timestamp_to_ns(Some(value))),
                values.get(6).and_then(|value| value_as_u64(Some(value))),
            ),
            Value::Object(values) => (
                values
                    .get("time")
                    .or_else(|| values.get("timestamp"))
                    .and_then(|value| timestamp_to_ns(Some(value))),
                values
                    .get("seq")
                    .or_else(|| values.get("sequence"))
                    .and_then(|value| value_as_u64(Some(value))),
            ),
            _ => (None, None),
        };

        if let Some(time) = time
            && latest.map_or(true, |current| time >= current)
        {
            latest = Some(time);
            latest_sequence = sequence;
        }
    }

    (latest, latest_sequence)
}

fn value_as_u64(value: Option<&Value>) -> Option<u64> {
    match value? {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

fn timestamp_to_ns(value: Option<&Value>) -> Option<u64> {
    let text = match value? {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.to_owned(),
        _ => return None,
    };
    milliseconds_to_ns(&text).or_else(|| rfc3339_to_ns(&text))
}

fn milliseconds_to_ns(text: &str) -> Option<u64> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole.is_empty() || !whole.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let whole_ns = whole.parse::<u64>().ok()?.checked_mul(1_000_000)?;
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    let mut fraction_ns = 0_u64;
    for byte in fraction.bytes().take(6) {
        fraction_ns = fraction_ns
            .checked_mul(10)?
            .checked_add(u64::from(byte - b'0'))?;
    }
    for _ in fraction.len().min(6)..6 {
        fraction_ns = fraction_ns.checked_mul(10)?;
    }
    whole_ns.checked_add(fraction_ns)
}

fn rfc3339_to_ns(text: &str) -> Option<u64> {
    let (date, time) = text.split_once('T')?;
    let mut date_parts = date.split('-');
    let year = date_parts.next()?.parse::<i64>().ok()?;
    let month = date_parts.next()?.parse::<u32>().ok()?;
    let day = date_parts.next()?.parse::<u32>().ok()?;
    if date_parts.next().is_some()
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)?
    {
        return None;
    }

    let (clock, offset_seconds) = if let Some(clock) = time.strip_suffix('Z') {
        (clock, 0_i64)
    } else if let Some(position) =
        time.rfind(|character: char| character == '+' || character == '-')
    {
        let (clock, offset) = time.split_at(position);
        let mut offset_parts = offset[1..].split(':');
        let hours = offset_parts.next()?.parse::<i64>().ok()?;
        let minutes = offset_parts.next()?.parse::<i64>().ok()?;
        if offset_parts.next().is_some() || hours > 23 || minutes > 59 {
            return None;
        }
        let seconds = hours
            .checked_mul(3_600)?
            .checked_add(minutes.checked_mul(60)?)?;
        (
            clock,
            if offset.starts_with('+') {
                seconds
            } else {
                -seconds
            },
        )
    } else {
        return None;
    };

    let (clock, fractional) = clock.split_once('.').unwrap_or((clock, ""));
    let mut clock_parts = clock.split(':');
    let hour = clock_parts.next()?.parse::<i64>().ok()?;
    let minute = clock_parts.next()?.parse::<i64>().ok()?;
    let second = clock_parts.next()?.parse::<i64>().ok()?;
    if clock_parts.next().is_some() || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    if !fractional.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let mut nanoseconds = 0_i64;
    for byte in fractional.bytes().take(9) {
        nanoseconds = nanoseconds
            .checked_mul(10)?
            .checked_add(i64::from(byte - b'0'))?;
    }
    for _ in fractional.len().min(9)..9 {
        nanoseconds = nanoseconds.checked_mul(10)?;
    }

    let days = days_since_unix_epoch(year, month, day)?;
    let seconds = days
        .checked_mul(86_400)?
        .checked_add(hour.checked_mul(3_600)?)?
        .checked_add(minute.checked_mul(60)?)?
        .checked_add(second)?
        .checked_sub(offset_seconds)?;
    seconds
        .checked_mul(1_000_000_000)?
        .checked_add(nanoseconds)?
        .try_into()
        .ok()
}

fn days_in_month(year: i64, month: u32) -> Option<u32> {
    Some(match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => return None,
    })
}

fn days_since_unix_epoch(year: i64, month: u32, day: u32) -> Option<i64> {
    // Civil-date conversion from Howard Hinnant's public-domain algorithm.
    let year = year.checked_sub(i64::from(month <= 2))?;
    let era = if year >= 0 {
        year
    } else {
        year.checked_sub(399)?
    }
    .div_euclid(400);
    let yoe = year.checked_sub(era.checked_mul(400)?)?;
    let month = i64::from(month);
    let day = i64::from(day);
    let shifted_month = month.checked_add(if month > 2 { -3 } else { 9 })?;
    let doy = 153_i64
        .checked_mul(shifted_month)?
        .checked_add(2)?
        .checked_div(5)?
        .checked_add(day)?
        .checked_sub(1)?;
    let doe = yoe
        .checked_mul(365)?
        .checked_add(yoe / 4)?
        .checked_sub(yoe / 100)?
        .checked_add(doy)?;
    era.checked_mul(146_097)?
        .checked_add(doe)?
        .checked_sub(719_468)
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos().try_into().unwrap_or(u64::MAX))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_market_data_and_preserves_payload() {
        let payload = r#"{"feed":"book_snapshot","product_id":"PI_XBTUSD","timestamp":1700000000123,"seq":42}"#;
        let event = raw_event_from_text(payload, 99);

        assert_eq!(event.channel, Channel::Book);
        assert_eq!(event.instrument, "PI_XBTUSD");
        assert_eq!(event.exchange_time_ns, 1_700_000_000_123_000_000);
        assert_eq!(event.sequence, Some(42));
        assert_eq!(event.payload, payload.as_bytes());
    }

    #[test]
    fn uses_latest_trade_timestamp_and_treats_ack_as_control() {
        let trade = raw_event_from_text(
            r#"{"feed":"trade","product_id":"PI_XBTUSD","trades":[[1,2,1700000000001],[1,2,1700000000002]],"seq":7}"#,
            0,
        );
        let acknowledgement = raw_event_from_text(
            r#"{"event":"subscribed","feed":"book","product_ids":["PI_XBTUSD"]}"#,
            0,
        );

        assert_eq!(trade.channel, Channel::Trades);
        assert_eq!(trade.exchange_time_ns, 1_700_000_000_002_000_000);
        assert_eq!(trade.sequence, Some(7));
        assert_eq!(acknowledgement.channel, Channel::Control);
        assert_eq!(acknowledgement.instrument, UNKNOWN_INSTRUMENT);
    }

    #[test]
    fn malformed_json_is_a_control_event() {
        let event = raw_event_from_text("{not json", 0);
        assert_eq!(event.channel, Channel::Control);
        assert_eq!(event.payload, b"{not json");
        assert_eq!(event.instrument, UNKNOWN_INSTRUMENT);
    }

    #[test]
    fn uses_unknown_instrument_for_market_data_without_a_product_id() {
        for payload in [
            r#"{"feed":"book","timestamp":1700000000123}"#,
            r#"{"feed":"trade","product_id":"","trades":[]}"#,
        ] {
            assert_eq!(
                raw_event_from_text(payload, 0).instrument,
                UNKNOWN_INSTRUMENT
            );
        }
    }
}
