//! Append-only, partitioned write-ahead log storage for raw market events.

use std::{
    collections::HashMap,
    fs::{self, File as StdFile, OpenOptions as StdOpenOptions},
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use crc32fast::Hasher;
#[cfg(target_os = "linux")]
use std::{
    ffi::CString,
    os::{
        raw::{c_char, c_int},
        unix::ffi::OsStrExt,
    },
};
use tokio::{
    fs::{self as tokio_fs, File, OpenOptions},
    io::AsyncWriteExt,
    sync::{mpsc, watch},
    time::{self, MissedTickBehavior},
};

use crate::event::{Channel, RawEvent, SCHEMA_VERSION, Venue};

const MAGIC: [u8; 8] = *b"RWAWAL\0\0";
const HEADER_LEN: usize = MAGIC.len() + 2;
const PREFIX_LEN: usize = 4;
const CRC_LEN: usize = 4;
const MIN_SEGMENT_BYTES: u64 = (HEADER_LEN + PREFIX_LEN + CRC_LEN) as u64;

/// Settings for a [`WalWriter`].
///
/// Partition date and hour use `RawEvent::received_time_ns`, the collector's UTC
/// timestamp which exists even for control messages without an exchange timestamp.
#[derive(Clone, Debug)]
pub struct WalConfig {
    /// Root below which `<venue>/<UTC date>/<instrument>/<channel>` is created.
    pub root: PathBuf,
    /// Maximum uncompressed bytes in a segment, including its file header.
    pub max_segment_bytes: u64,
    /// Maximum interval between durable syncs of currently open segments.
    pub sync_interval: Duration,
}

impl WalConfig {
    /// Creates a configuration with 256 MiB segments and a one-second sync interval.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_segment_bytes: 256 * 1024 * 1024,
            sync_interval: Duration::from_secs(1),
        }
    }

    fn validate(&self) -> Result<()> {
        if self.max_segment_bytes < MIN_SEGMENT_BYTES {
            bail!("max_segment_bytes must be at least {MIN_SEGMENT_BYTES}");
        }
        if self.sync_interval.is_zero() {
            bail!("sync_interval must be non-zero");
        }
        Ok(())
    }
}

impl Default for WalConfig {
    /// Uses `wal` as the storage root with the standard production limits.
    fn default() -> Self {
        Self::new("wal")
    }
}

/// Counters returned after a writer has finalized its open segments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WriterStats {
    /// Events durably appended before shutdown.
    pub events_written: u64,
    /// Uncompressed record bytes appended, excluding segment headers.
    pub record_bytes_written: u64,
    /// Segments successfully compressed and atomically finalized.
    pub segments_finalized: u64,
}

/// Result of scanning an incomplete `.partial` segment.
#[derive(Debug, Eq, PartialEq)]
pub struct RecoveredSegment {
    /// Complete checksum-valid events in original order.
    pub events: Vec<RawEvent>,
    /// Bytes through the final valid record; safe as a truncation boundary.
    pub valid_bytes: u64,
    /// The disposition of data after `valid_bytes`.
    pub tail: RecoveryTail,
}

/// State of bytes after the valid prefix of a recovered segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecoveryTail {
    /// The file ended exactly after a valid record.
    Complete,
    /// The final record was cut off.
    Truncated,
    /// The final record was malformed or had a CRC32 mismatch.
    Corrupt,
}

/// Scans an uncompressed `.partial` file without trusting its final record.
///
/// A valid file header is required. Every returned event has a complete body and a
/// matching standard CRC32 checksum. A corrupt or truncated final record is excluded
/// and reported rather than causing a panic; this function never modifies the file.
pub fn recover_partial_segment(path: impl AsRef<Path>) -> Result<RecoveredSegment> {
    let path = path.as_ref();
    let mut file = StdFile::open(path)
        .with_context(|| format!("opening incomplete WAL segment {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut header = [0; HEADER_LEN];
    if !matches!(
        read_exact_or_eof(&mut file, &mut header)?,
        ReadStatus::Complete
    ) {
        bail!("incomplete WAL header in {}", path.display());
    }
    validate_header(&header)
        .with_context(|| format!("reading WAL header from {}", path.display()))?;

    let mut events = Vec::new();
    let mut valid_bytes = HEADER_LEN as u64;
    loop {
        let mut length = [0; PREFIX_LEN];
        match read_exact_or_eof(&mut file, &mut length)? {
            ReadStatus::Eof => {
                return Ok(RecoveredSegment {
                    events,
                    valid_bytes,
                    tail: RecoveryTail::Complete,
                });
            }
            ReadStatus::Partial => {
                return Ok(RecoveredSegment {
                    events,
                    valid_bytes,
                    tail: RecoveryTail::Truncated,
                });
            }
            ReadStatus::Complete => {}
        }
        let body_len = u32::from_be_bytes(length) as u64;
        let record_len = match body_len.checked_add((PREFIX_LEN + CRC_LEN) as u64) {
            Some(value) => value,
            None => {
                return Ok(RecoveredSegment {
                    events,
                    valid_bytes,
                    tail: RecoveryTail::Corrupt,
                });
            }
        };
        let end = match valid_bytes.checked_add(record_len) {
            Some(value) => value,
            None => {
                return Ok(RecoveredSegment {
                    events,
                    valid_bytes,
                    tail: RecoveryTail::Corrupt,
                });
            }
        };
        if end > file_len {
            return Ok(RecoveredSegment {
                events,
                valid_bytes,
                tail: RecoveryTail::Truncated,
            });
        }
        let body_len = usize::try_from(body_len).map_err(|_| anyhow!("WAL record is too large"))?;
        let mut body = Vec::new();
        body.try_reserve_exact(body_len)
            .map_err(|error| anyhow!("allocating WAL record: {error}"))?;
        body.resize(body_len, 0);
        if !matches!(
            read_exact_or_eof(&mut file, &mut body)?,
            ReadStatus::Complete
        ) {
            return Ok(RecoveredSegment {
                events,
                valid_bytes,
                tail: RecoveryTail::Truncated,
            });
        }
        let mut stored_crc = [0; CRC_LEN];
        if !matches!(
            read_exact_or_eof(&mut file, &mut stored_crc)?,
            ReadStatus::Complete
        ) {
            return Ok(RecoveredSegment {
                events,
                valid_bytes,
                tail: RecoveryTail::Truncated,
            });
        }
        if crc32(&body) != u32::from_be_bytes(stored_crc) {
            return Ok(RecoveredSegment {
                events,
                valid_bytes,
                tail: RecoveryTail::Corrupt,
            });
        }
        match decode_event(&body) {
            Ok(event) => events.push(event),
            Err(_) => {
                return Ok(RecoveredSegment {
                    events,
                    valid_bytes,
                    tail: RecoveryTail::Corrupt,
                });
            }
        }
        valid_bytes = end;
    }
}

/// Runs the single WAL writer until the input channel closes or `shutdown` becomes
/// true. All open segments are flushed, synced, compressed once with Zstandard, and
/// atomically renamed to `.wal.zst` before this function returns.
pub async fn run_writer(
    config: WalConfig,
    receiver: mpsc::Receiver<RawEvent>,
    shutdown: watch::Receiver<bool>,
) -> Result<WriterStats> {
    WalWriter::new(config)?
        .run_until_shutdown(receiver, shutdown)
        .await
}

/// Single-owner WAL writer. Feed tasks send `RawEvent`s to this writer over mpsc.
pub struct WalWriter {
    config: WalConfig,
    segments: HashMap<Partition, ActiveSegment>,
    stats: WriterStats,
}

impl WalWriter {
    /// Creates a writer without opening files.
    pub fn new(config: WalConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            segments: HashMap::new(),
            stats: WriterStats::default(),
        })
    }

    /// Receives until every sender is dropped, then finalizes all open segments.
    pub async fn run(self, receiver: mpsc::Receiver<RawEvent>) -> Result<WriterStats> {
        let (_shutdown_sender, shutdown) = watch::channel(false);
        self.run_until_shutdown(receiver, shutdown).await
    }

    /// Receives until channel closure or a shutdown signal, then finalizes segments.
    pub async fn run_until_shutdown(
        mut self,
        mut receiver: mpsc::Receiver<RawEvent>,
        mut shutdown: watch::Receiver<bool>,
    ) -> Result<WriterStats> {
        let mut ticker = time::interval(self.config.sync_interval);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
        ticker.tick().await;
        let receive_result = if *shutdown.borrow() {
            Ok(())
        } else {
            loop {
                tokio::select! {
                    event = receiver.recv() => match event {
                        Some(event) => if let Err(error) = self.append(event).await { break Err(error); },
                        None => break Ok(()),
                    },
                    changed = shutdown.changed() => match changed {
                        Ok(()) if *shutdown.borrow() => break Ok(()),
                        Ok(()) => {},
                        Err(_) => break Ok(()),
                    },
                    _ = ticker.tick() => if let Err(error) = self.sync_open_segments().await { break Err(error); },
                }
            }
        };
        let close_result = self.close_all().await;
        receive_result.and(close_result)?;
        Ok(self.stats)
    }

    /// Appends one event. [`WalWriter::run`] is preferred for an mpsc pipeline.
    pub async fn append(&mut self, event: RawEvent) -> Result<()> {
        let partition = Partition::from_event(&event)?;
        let (date, hour) = partition_time(event.received_time_ns);
        let record = encode_record(&event)?;
        let record_len =
            u64::try_from(record.len()).map_err(|_| anyhow!("WAL record is too large"))?;
        let rotate = self.segments.get(&partition).is_some_and(|segment| {
            segment.hour != hour
                || (segment.bytes > HEADER_LEN as u64
                    && segment.bytes.saturating_add(record_len) > self.config.max_segment_bytes)
        });
        if rotate {
            let segment = self.segments.remove(&partition).expect("checked above");
            self.finalize_segment(segment).await?;
        }
        if !self.segments.contains_key(&partition) {
            let segment = self.open_segment(&partition, &date, hour).await?;
            self.segments.insert(partition.clone(), segment);
        }
        let segment = self.segments.get_mut(&partition).expect("opened above");
        segment
            .file
            .write_all(&record)
            .await
            .with_context(|| format!("writing WAL segment {}", segment.partial_path.display()))?;
        segment.bytes = segment.bytes.saturating_add(record_len);
        self.stats.events_written = self.stats.events_written.saturating_add(1);
        self.stats.record_bytes_written =
            self.stats.record_bytes_written.saturating_add(record_len);
        Ok(())
    }

    async fn open_segment(
        &self,
        partition: &Partition,
        date: &str,
        hour: u64,
    ) -> Result<ActiveSegment> {
        let directory = self
            .config
            .root
            .join(&partition.venue)
            .join(date)
            .join(&partition.instrument)
            .join(&partition.channel);
        tokio_fs::create_dir_all(&directory)
            .await
            .with_context(|| format!("creating WAL directory {}", directory.display()))?;
        for suffix in 0_u64.. {
            let stem = format!("{hour:020}-{suffix:06}");
            let partial_path = directory.join(format!("{stem}.partial"));
            let final_path = directory.join(format!("{stem}.wal.zst"));
            let temporary_path = final_path.with_extension("zst.tmp");
            if path_exists(&final_path).await? || path_exists(&temporary_path).await? {
                continue;
            }
            let mut file = match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&partial_path)
                .await
            {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("creating WAL segment {}", partial_path.display())
                    });
                }
            };
            file.write_all(&file_header())
                .await
                .with_context(|| format!("writing WAL header {}", partial_path.display()))?;
            return Ok(ActiveSegment {
                hour,
                bytes: HEADER_LEN as u64,
                file,
                partial_path,
                final_path,
            });
        }
        unreachable!("u64 suffixes cannot all be exhausted")
    }

    async fn sync_open_segments(&mut self) -> Result<()> {
        for segment in self.segments.values_mut() {
            segment.file.flush().await.with_context(|| {
                format!("flushing WAL segment {}", segment.partial_path.display())
            })?;
            segment.file.sync_all().await.with_context(|| {
                format!("syncing WAL segment {}", segment.partial_path.display())
            })?;
        }
        Ok(())
    }

    async fn close_all(&mut self) -> Result<()> {
        let segments = std::mem::take(&mut self.segments);
        let mut first_error = None;
        for (_, segment) in segments {
            if let Err(error) = self.finalize_segment(segment).await {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    async fn finalize_segment(&mut self, mut segment: ActiveSegment) -> Result<()> {
        segment
            .file
            .flush()
            .await
            .with_context(|| format!("flushing WAL segment {}", segment.partial_path.display()))?;
        segment
            .file
            .sync_all()
            .await
            .with_context(|| format!("syncing WAL segment {}", segment.partial_path.display()))?;
        drop(segment.file);
        let partial_path = segment.partial_path;
        let final_path = segment.final_path;
        tokio::task::spawn_blocking(move || compress_and_finalize(&partial_path, &final_path))
            .await
            .map_err(|error| anyhow!("WAL compression task failed: {error}"))??;
        self.stats.segments_finalized = self.stats.segments_finalized.saturating_add(1);
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Partition {
    venue: &'static str,
    channel: &'static str,
    instrument: String,
}

impl Partition {
    fn from_event(event: &RawEvent) -> Result<Self> {
        validate_path_component(&event.instrument, "instrument")?;
        Ok(Self {
            venue: event.venue.as_str(),
            channel: event.channel.as_str(),
            instrument: event.instrument.clone(),
        })
    }
}

fn partition_time(received_time_ns: u64) -> (String, u64) {
    let seconds = received_time_ns / 1_000_000_000;
    (utc_date(seconds / 86_400), seconds / 3_600)
}

struct ActiveSegment {
    hour: u64,
    bytes: u64,
    file: File,
    partial_path: PathBuf,
    final_path: PathBuf,
}

fn validate_path_component(value: &str, name: &str) -> Result<()> {
    if value.is_empty() || matches!(value, "." | "..") || value.contains(['/', '\\', '\0']) {
        bail!("{name} must be a non-empty path component");
    }
    Ok(())
}

fn file_header() -> [u8; HEADER_LEN] {
    let mut header = [0; HEADER_LEN];
    header[..MAGIC.len()].copy_from_slice(&MAGIC);
    header[MAGIC.len()..].copy_from_slice(&SCHEMA_VERSION.to_be_bytes());
    header
}

fn validate_header(header: &[u8; HEADER_LEN]) -> Result<()> {
    if header[..MAGIC.len()] != MAGIC {
        bail!("unrecognized WAL magic");
    }
    let version = u16::from_be_bytes([header[MAGIC.len()], header[MAGIC.len() + 1]]);
    if version != SCHEMA_VERSION {
        bail!("unsupported WAL schema version {version}");
    }
    Ok(())
}

fn encode_record(event: &RawEvent) -> Result<Vec<u8>> {
    let instrument = event.instrument.as_bytes();
    let instrument_len =
        u32::try_from(instrument.len()).map_err(|_| anyhow!("instrument is too long"))?;
    let payload_len =
        u32::try_from(event.payload.len()).map_err(|_| anyhow!("payload is too long"))?;
    let sequence_len = if event.sequence.is_some() { 8 } else { 0 };
    let body_len = 2_usize
        .checked_add(1)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_add(4 + instrument.len()))
        .and_then(|n| n.checked_add(8 + 8))
        .and_then(|n| n.checked_add(1 + sequence_len))
        .and_then(|n| n.checked_add(4 + event.payload.len()))
        .ok_or_else(|| anyhow!("WAL record is too large"))?;
    let body_len_u32 = u32::try_from(body_len).map_err(|_| anyhow!("WAL record is too large"))?;
    let mut body = Vec::with_capacity(body_len);
    body.extend_from_slice(&event.schema_version.to_be_bytes());
    body.push(venue_to_byte(event.venue));
    body.push(channel_to_byte(event.channel));
    body.extend_from_slice(&instrument_len.to_be_bytes());
    body.extend_from_slice(instrument);
    body.extend_from_slice(&event.exchange_time_ns.to_be_bytes());
    body.extend_from_slice(&event.received_time_ns.to_be_bytes());
    match event.sequence {
        Some(sequence) => {
            body.push(1);
            body.extend_from_slice(&sequence.to_be_bytes());
        }
        None => body.push(0),
    }
    body.extend_from_slice(&payload_len.to_be_bytes());
    body.extend_from_slice(&event.payload);
    let mut record = Vec::with_capacity(PREFIX_LEN + body.len() + CRC_LEN);
    record.extend_from_slice(&body_len_u32.to_be_bytes());
    record.extend_from_slice(&body);
    record.extend_from_slice(&crc32(&body).to_be_bytes());
    Ok(record)
}

fn decode_event(body: &[u8]) -> Result<RawEvent> {
    let mut cursor = Cursor::new(body);
    let schema_version = cursor.u16()?;
    let venue = byte_to_venue(cursor.u8()?)?;
    let channel = byte_to_channel(cursor.u8()?)?;
    let instrument_len =
        usize::try_from(cursor.u32()?).map_err(|_| anyhow!("invalid instrument length"))?;
    let instrument = std::str::from_utf8(cursor.take(instrument_len)?)?.to_owned();
    let exchange_time_ns = cursor.u64()?;
    let received_time_ns = cursor.u64()?;
    let sequence = match cursor.u8()? {
        0 => None,
        1 => Some(cursor.u64()?),
        _ => bail!("invalid WAL sequence flag"),
    };
    let payload_len =
        usize::try_from(cursor.u32()?).map_err(|_| anyhow!("invalid payload length"))?;
    let payload = cursor.take(payload_len)?.to_vec();
    if !cursor.empty() {
        bail!("trailing bytes in WAL record");
    }
    Ok(RawEvent {
        schema_version,
        venue,
        channel,
        instrument,
        exchange_time_ns,
        received_time_ns,
        sequence,
        payload,
    })
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}
fn venue_to_byte(value: Venue) -> u8 {
    match value {
        Venue::KrakenFutures => 1,
        Venue::Hyperliquid => 2,
    }
}
fn channel_to_byte(value: Channel) -> u8 {
    match value {
        Channel::Book => 1,
        Channel::Trades => 2,
        Channel::Control => 3,
    }
}
fn byte_to_venue(value: u8) -> Result<Venue> {
    match value {
        1 => Ok(Venue::KrakenFutures),
        2 => Ok(Venue::Hyperliquid),
        _ => bail!("invalid WAL venue tag {value}"),
    }
}
fn byte_to_channel(value: u8) -> Result<Channel> {
    match value {
        1 => Ok(Channel::Book),
        2 => Ok(Channel::Trades),
        3 => Ok(Channel::Control),
        _ => bail!("invalid WAL channel tag {value}"),
    }
}

fn compress_and_finalize(partial_path: &Path, final_path: &Path) -> Result<()> {
    let temporary_path = final_path.with_extension("zst.tmp");
    match fs::symlink_metadata(final_path) {
        Ok(_) => bail!(
            "refusing to overwrite finalized WAL segment {}",
            final_path.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error)
                .with_context(|| format!("checking WAL output path {}", final_path.display()));
        }
    }
    let mut source = StdFile::open(partial_path).with_context(|| {
        format!(
            "opening WAL segment {} for compression",
            partial_path.display()
        )
    })?;
    let destination = StdOpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary_path)
        .with_context(|| format!("creating WAL temporary file {}", temporary_path.display()))?;
    let mut encoder =
        zstd::stream::write::Encoder::new(destination, 0).context("creating Zstandard encoder")?;
    io::copy(&mut source, &mut encoder).context("compressing WAL segment")?;
    let destination = encoder
        .finish()
        .context("finishing Zstandard compression")?;
    destination
        .sync_all()
        .with_context(|| format!("syncing WAL temporary file {}", temporary_path.display()))?;
    let directory = final_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    rename_without_overwrite(&temporary_path, final_path)?;
    sync_directory_metadata(directory)?;
    fs::remove_file(partial_path)
        .with_context(|| format!("removing finalized WAL source {}", partial_path.display()))?;
    sync_directory_metadata(directory)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn rename_without_overwrite(temporary_path: &Path, final_path: &Path) -> Result<()> {
    const AT_FDCWD: c_int = -100;
    const RENAME_NOREPLACE: u32 = 1;

    let temporary_path = CString::new(temporary_path.as_os_str().as_bytes())
        .context("converting WAL temporary path for atomic rename")?;
    let final_path = CString::new(final_path.as_os_str().as_bytes())
        .context("converting WAL final path for atomic rename")?;
    let result = unsafe {
        renameat2(
            AT_FDCWD,
            temporary_path.as_ptr(),
            AT_FDCWD,
            final_path.as_ptr(),
            RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        return Ok(());
    }
    Err(io::Error::last_os_error()).context("atomically finalizing WAL segment without overwrite")
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn renameat2(
        olddirfd: c_int,
        oldpath: *const c_char,
        newdirfd: c_int,
        newpath: *const c_char,
        flags: u32,
    ) -> c_int;
}

#[cfg(not(target_os = "linux"))]
fn rename_without_overwrite(temporary_path: &Path, final_path: &Path) -> Result<()> {
    match fs::symlink_metadata(final_path) {
        Ok(_) => bail!(
            "refusing to overwrite finalized WAL segment {}",
            final_path.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error)
                .with_context(|| format!("checking WAL output path {}", final_path.display()));
        }
    }
    fs::rename(temporary_path, final_path)
        .with_context(|| format!("atomically finalizing WAL segment {}", final_path.display()))
}

#[cfg(unix)]
fn sync_directory_metadata(directory: &Path) -> Result<()> {
    StdFile::open(directory)
        .with_context(|| format!("opening WAL directory {}", directory.display()))?
        .sync_all()
        .with_context(|| format!("syncing WAL directory {}", directory.display()))
}

#[cfg(not(unix))]
fn sync_directory_metadata(_directory: &Path) -> Result<()> {
    Ok(())
}

async fn path_exists(path: &Path) -> Result<bool> {
    match tokio_fs::metadata(path).await {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("checking WAL path {}", path.display())),
    }
}

enum ReadStatus {
    Complete,
    Eof,
    Partial,
}
fn read_exact_or_eof(reader: &mut impl Read, buffer: &mut [u8]) -> io::Result<ReadStatus> {
    let mut offset = 0;
    while offset < buffer.len() {
        match reader.read(&mut buffer[offset..]) {
            Ok(0) if offset == 0 => return Ok(ReadStatus::Eof),
            Ok(0) => return Ok(ReadStatus::Partial),
            Ok(read) => offset += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(ReadStatus::Complete)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| anyhow!("truncated WAL record"))?;
        let result = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(result)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
    fn empty(&self) -> bool {
        self.offset == self.bytes.len()
    }
}

fn utc_date(days_since_epoch: u64) -> String {
    let z = i64::try_from(days_since_epoch)
        .unwrap_or(i64::MAX - 719_468)
        .saturating_add(719_468);
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_directory() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let suffix = NEXT.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "rwa-wal-{}-{}-{suffix}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir(&directory).unwrap();
        directory
    }

    #[test]
    fn finalization_removes_partial_after_compressing() {
        let directory = test_directory();
        let partial_path = directory.join("segment.partial");
        let final_path = directory.join("segment.wal.zst");
        let source = b"uncompressed WAL contents";
        fs::write(&partial_path, source).unwrap();

        compress_and_finalize(&partial_path, &final_path).unwrap();

        assert!(!partial_path.exists());
        assert_eq!(
            zstd::stream::decode_all(StdFile::open(&final_path).unwrap()).unwrap(),
            source
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn failed_finalization_preserves_partial_and_existing_output() {
        let directory = test_directory();
        let partial_path = directory.join("segment.partial");
        let final_path = directory.join("segment.wal.zst");
        let source = b"recoverable partial WAL contents";
        let existing_output = b"already finalized";
        fs::write(&partial_path, source).unwrap();
        fs::write(&final_path, existing_output).unwrap();

        assert!(compress_and_finalize(&partial_path, &final_path).is_err());

        assert_eq!(fs::read(&partial_path).unwrap(), source);
        assert_eq!(fs::read(&final_path).unwrap(), existing_output);
        assert!(!final_path.with_extension("zst.tmp").exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn recovery_excludes_a_truncated_record() {
        let path = std::env::temp_dir().join(format!(
            "rwa-wal-{}-{}.partial",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let event = RawEvent::new(
            Venue::KrakenFutures,
            Channel::Book,
            "PI_XBTUSD",
            1,
            2,
            Some(3),
            vec![0, 255],
        );
        let mut bytes = file_header().to_vec();
        let record = encode_record(&event).unwrap();
        bytes.extend_from_slice(&record);
        bytes.extend_from_slice(&record[..record.len() - 1]);
        fs::write(&path, bytes).unwrap();
        let recovered = recover_partial_segment(&path).unwrap();
        assert_eq!(recovered.events, vec![event]);
        assert_eq!(recovered.tail, RecoveryTail::Truncated);
        fs::remove_file(path).unwrap();
    }
}
