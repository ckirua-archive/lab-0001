//! Durable, feed-independent session manifest support.
//!
//! A [`SessionManifest`] records collector-wide lifecycle and integrity facts without
//! depending on a particular feed or WAL implementation.  Callers update the manifest
//! as a session progresses, then persist a complete JSON snapshot with
//! [`SessionManifest::write_atomically`].

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

/// A serializable summary of one collector session.
///
/// Timestamps are milliseconds since the Unix epoch. `ended_at_unix_ms` remains absent
/// until the session is explicitly finished. Stream counts are kept in a [`BTreeMap`] so
/// serialized manifests have a stable stream ordering.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct SessionManifest {
    /// Milliseconds since the Unix epoch when this session started.
    pub started_at_unix_ms: u64,
    /// Milliseconds since the Unix epoch when this session ended, if it has ended.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_unix_ms: Option<u64>,
    /// Number of successful reconnects observed during the session.
    pub reconnect_count: u64,
    /// Number of detected sequence gaps observed during the session.
    pub sequence_gap_count: u64,
    /// Number of messages observed for each stream.
    pub stream_message_counts: BTreeMap<String, u64>,
    /// Human-readable notes for failures encountered during the session, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_notes: Option<Vec<String>>,
}

impl SessionManifest {
    /// Creates a manifest with `started_at_unix_ms` set to the current wall-clock time.
    pub fn start_now() -> io::Result<Self> {
        Ok(Self::new(current_unix_ms()?))
    }

    /// Creates an empty manifest with a caller-supplied start timestamp in Unix
    /// milliseconds.
    pub fn new(started_at_unix_ms: u64) -> Self {
        Self {
            started_at_unix_ms,
            ended_at_unix_ms: None,
            reconnect_count: 0,
            sequence_gap_count: 0,
            stream_message_counts: BTreeMap::new(),
            failure_notes: None,
        }
    }

    /// Marks the session as ended at the current wall-clock time.
    pub fn finish_now(&mut self) -> io::Result<()> {
        self.ended_at_unix_ms = Some(current_unix_ms()?);
        Ok(())
    }

    /// Sets the session end time to a caller-supplied Unix-millisecond timestamp.
    pub fn finish_at(&mut self, ended_at_unix_ms: u64) {
        self.ended_at_unix_ms = Some(ended_at_unix_ms);
    }

    /// Records one successful reconnect.
    ///
    /// The count saturates at [`u64::MAX`] rather than wrapping.
    pub fn record_reconnect(&mut self) {
        self.reconnect_count = self.reconnect_count.saturating_add(1);
    }

    /// Records one detected sequence gap.
    ///
    /// The count saturates at [`u64::MAX`] rather than wrapping.
    pub fn record_sequence_gap(&mut self) {
        self.sequence_gap_count = self.sequence_gap_count.saturating_add(1);
    }

    /// Records one message for `stream`.
    ///
    /// The stream count saturates at [`u64::MAX`] rather than wrapping.
    pub fn record_message(&mut self, stream: impl Into<String>) {
        let count = self.stream_message_counts.entry(stream.into()).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Appends a human-readable note describing a failure observed during the session.
    pub fn add_failure_note(&mut self, note: impl Into<String>) {
        self.failure_notes.get_or_insert_default().push(note.into());
    }

    /// Serializes this manifest and replaces `path` atomically.
    ///
    /// The complete JSON is written and synced to a sibling path named by appending
    /// `.partial` to `path`, then that file is renamed to `path`.  The destination is
    /// therefore only replaced after serialization and writing have completed; a failed
    /// write leaves any existing final manifest untouched.
    pub fn write_atomically(&self, path: impl AsRef<Path>) -> Result<(), ManifestWriteError> {
        let path = path.as_ref();
        let encoded = serde_json::to_vec_pretty(self)?;
        let partial_path = partial_path(path);

        let mut partial = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&partial_path)?;
        partial.write_all(&encoded)?;
        partial.write_all(b"\n")?;
        partial.sync_all()?;
        drop(partial);

        fs::rename(partial_path, path)?;
        Ok(())
    }
}

/// Errors produced while serializing or atomically writing a [`SessionManifest`].
#[derive(Debug)]
pub enum ManifestWriteError {
    /// JSON serialization failed.
    Serialize(serde_json::Error),
    /// Creating, writing, syncing, or renaming a manifest file failed.
    Io(io::Error),
}

impl std::fmt::Display for ManifestWriteError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Serialize(error) => {
                write!(formatter, "could not serialize session manifest: {error}")
            }
            Self::Io(error) => write!(formatter, "could not write session manifest: {error}"),
        }
    }
}

impl std::error::Error for ManifestWriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Serialize(error) => Some(error),
            Self::Io(error) => Some(error),
        }
    }
}

impl From<serde_json::Error> for ManifestWriteError {
    fn from(error: serde_json::Error) -> Self {
        Self::Serialize(error)
    }
}

impl From<io::Error> for ManifestWriteError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Returns the current wall-clock timestamp in milliseconds since the Unix epoch.
pub fn current_unix_ms() -> io::Result<u64> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    u64::try_from(elapsed.as_millis())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Unix timestamp exceeds u64"))
}

fn partial_path(path: &Path) -> PathBuf {
    let mut partial = path.as_os_str().to_os_string();
    partial.push(".partial");
    PathBuf::from(partial)
}
