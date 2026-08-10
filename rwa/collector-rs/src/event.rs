use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u16 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Venue {
    KrakenFutures,
    Hyperliquid,
}

impl Venue {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KrakenFutures => "kraken_futures",
            Self::Hyperliquid => "hyperliquid",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    Book,
    Trades,
    Control,
}

impl Channel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Book => "book",
            Self::Trades => "trades",
            Self::Control => "control",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RawEvent {
    pub schema_version: u16,
    pub venue: Venue,
    pub channel: Channel,
    pub instrument: String,
    pub exchange_time_ns: u64,
    pub received_time_ns: u64,
    pub sequence: Option<u64>,
    pub payload: Vec<u8>,
}

impl RawEvent {
    pub fn new(
        venue: Venue,
        channel: Channel,
        instrument: impl Into<String>,
        exchange_time_ns: u64,
        received_time_ns: u64,
        sequence: Option<u64>,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            venue,
            channel,
            instrument: instrument.into(),
            exchange_time_ns,
            received_time_ns,
            sequence,
            payload,
        }
    }
}
