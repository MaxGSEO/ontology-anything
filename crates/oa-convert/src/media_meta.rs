//! Metadata embedded in pictures, audio and video, read without decoding a pixel or a
//! sample: EXIF (JPEG APP1, PNG `eXIf`, WebP `EXIF`, TIFF) with its GPS block, PNG
//! `tEXt`/`iTXt`/`zTXt`, ID3v2.2/2.3/2.4 and ID3v1, FLAC and Ogg (Vorbis, Opus) comments,
//! ISO BMFF (MP4, MOV, M4A: `mvhd`, `tkhd`, `udta`, `meta/ilst`, QuickTime `keys`) and
//! WAV `LIST/INFO`.
//!
//! Every value carries the tag it was read from (`exif:IFD0/Model`, `id3:TPE1`,
//! `vorbis:ARTIST`, `mp4:moov/udta/meta/ilst/©alb`), so a fact built from it points at
//! its source. Offsets and lengths are bounds-checked, IFD loops are cut by a visited
//! set, entry counts and string lengths are capped, and a cut or damaged file gives
//! what was read before the damage. Nothing here panics. MakerNote is never read.

use std::collections::HashSet;
use std::io::Read;

use tracing::debug;

/// Longest string value kept, in characters.
const MAX_STR: usize = 1024;
/// Most entries read from one IFD.
const MAX_IFD_ENTRIES: usize = 512;
/// Most boxes, frames, chunks or comments visited in one file.
const MAX_ITEMS: usize = 4096;
/// Deepest ISO BMFF box nesting followed.
const MAX_DEPTH: usize = 8;
/// Largest compressed PNG text chunk inflated.
const MAX_INFLATE: u64 = 1 << 20;
/// Seconds from 1904-01-01 (the ISO BMFF epoch) to 1970-01-01.
const EPOCH_1904: u64 = 2_082_844_800;

/// A value with the tag it was read from and the text the tag held.
#[derive(Debug, Clone, PartialEq)]
pub struct Tagged<T> {
    pub value: T,
    /// Where the value sits: `exif:GPS/GPSLatitude`, `id3:TPE1`, `mp4:moov/mvhd/creation_time`.
    pub at: String,
    /// The tag's own text, for the citation quote.
    pub raw: String,
}

impl<T> Tagged<T> {
    fn new(value: T, at: impl Into<String>, raw: impl Into<String>) -> Self {
        Tagged {
            value,
            at: at.into(),
            raw: raw.into(),
        }
    }
}

/// A position in degrees (WGS 84) and metres above sea level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geo {
    pub latitude: f64,
    pub longitude: f64,
    pub altitude: Option<f64>,
}

/// What a file's embedded metadata says.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaMeta {
    /// `jpeg`, `png`, `webp`, `tiff`, `mp3`, `flac`, `ogg`, `mp4`, `wav`.
    pub container: &'static str,
    pub make: Option<Tagged<String>>,
    pub model: Option<Tagged<String>>,
    pub software: Option<Tagged<String>>,
    /// Creators: EXIF Artist, ID3 TPE1, `©ART`, Vorbis ARTIST, RIFF IART.
    pub artists: Vec<Tagged<String>>,
    /// Album artist: ID3 TPE2, `aART`, Vorbis ALBUMARTIST.
    pub album_artist: Option<Tagged<String>>,
    pub copyright: Option<Tagged<String>>,
    pub title: Option<Tagged<String>>,
    pub description: Option<Tagged<String>>,
    pub album: Option<Tagged<String>>,
    pub genres: Vec<Tagged<String>>,
    /// Release date or year as written (ID3 TYER/TDRC, Vorbis DATE, `©day` of audio).
    pub date: Option<Tagged<String>>,
    /// When the picture or recording was taken, ISO 8601.
    pub captured_at: Option<Tagged<String>>,
    /// When the file was last changed (EXIF DateTime), ISO 8601.
    pub modified_at: Option<Tagged<String>>,
    pub width: Option<Tagged<u64>>,
    pub height: Option<Tagged<u64>>,
    pub duration_ms: Option<Tagged<u64>>,
    /// GPS position (EXIF GPS IFD, `©xyz`, QuickTime ISO 6709 key).
    pub location: Option<Tagged<Geo>>,
    /// A place written as words (Vorbis LOCATION).
    pub place_name: Option<Tagged<String>>,
    /// Tags read, for logs.
    pub tags_read: usize,
    /// What could not be read (a cut file, a compressed frame).
    pub notes: Vec<String>,
}

impl MediaMeta {
    /// True when no fact was read (dimensions and length alone are not facts about
    /// who, when, where or with what).
    pub fn is_empty(&self) -> bool {
        self.make.is_none()
            && self.model.is_none()
            && self.software.is_none()
            && self.artists.is_empty()
            && self.album_artist.is_none()
            && self.copyright.is_none()
            && self.title.is_none()
            && self.description.is_none()
            && self.album.is_none()
            && self.genres.is_empty()
            && self.date.is_none()
            && self.captured_at.is_none()
            && self.modified_at.is_none()
            && self.location.is_none()
            && self.place_name.is_none()
    }

    /// True when the file says where it was made.
    pub fn has_location(&self) -> bool {
        self.location.is_some() || self.place_name.is_some()
    }

    /// Drops every position and place name.
    pub fn strip_location(&mut self) {
        self.location = None;
        self.place_name = None;
    }

    fn set(slot: &mut Option<Tagged<String>>, value: &str, at: impl Into<String>) -> bool {
        let v = clean(value);
        if v.is_empty() || slot.is_some() {
            return false;
        }
        *slot = Some(Tagged::new(v.clone(), at, v));
        true
    }

    fn push(list: &mut Vec<Tagged<String>>, value: &str, at: &str) {
        let v = clean(value);
        if v.is_empty() || list.len() >= 64 || list.iter().any(|t| t.value == v) {
            return;
        }
        list.push(Tagged::new(v.clone(), at, v));
    }

    fn num(slot: &mut Option<Tagged<u64>>, value: u64, at: impl Into<String>) {
        if value > 0 && slot.is_none() {
            *slot = Some(Tagged::new(value, at, value.to_string()));
        }
    }

    fn note(&mut self, msg: impl Into<String>) {
        if self.notes.len() < 16 {
            self.notes.push(msg.into());
        }
    }
}

/// The error of a file this module does not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetaError(pub String);

impl std::fmt::Display for MetaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MetaError {}

/// Reads the embedded metadata of a picture, audio or video file, told apart by its
/// first bytes. `Err` only for a container this module does not know; a damaged file
/// gives what was read before the damage, with a note.
pub fn read(data: &[u8]) -> Result<MediaMeta, MetaError> {
    let mut m = MediaMeta::default();
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        m.container = "jpeg";
        jpeg(data, &mut m);
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        m.container = "png";
        png(data, &mut m);
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        m.container = "webp";
        riff(data, &mut m);
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        m.container = "wav";
        riff(data, &mut m);
    } else if data.starts_with(b"II*\0") || data.starts_with(b"MM\0*") {
        m.container = "tiff";
        tiff(data, "", &mut m, true);
    } else if data.starts_with(b"fLaC") {
        m.container = "flac";
        flac(data, &mut m);
    } else if data.starts_with(b"OggS") {
        m.container = "ogg";
        ogg(data, &mut m);
    } else if data.len() >= 8 && &data[4..8] == b"ftyp" {
        m.container = "mp4";
        bmff(data, &mut m);
    } else if data.starts_with(b"ID3")
        || (data.len() >= 2 && data[0] == 0xFF && data[1] & 0xE0 == 0xE0)
        || id3v1_at(data).is_some()
    {
        m.container = "mp3";
        if data.starts_with(b"ID3") {
            id3v2(data, &mut m);
        }
        id3v1(data, &mut m);
    } else {
        return Err(MetaError(
            "not a picture, audio or video file this reader knows".into(),
        ));
    }
    debug!(
        container = m.container,
        tags = m.tags_read,
        notes = m.notes.len(),
        "media metadata read"
    );
    Ok(m)
}

// ---------------------------------------------------------------------------------------
// Small helpers

fn clean(s: &str) -> String {
    let t = s
        .trim_matches(|c: char| c == '\0' || c.is_whitespace())
        .replace('\0', " ");
    let t = t.trim();
    match t.char_indices().nth(MAX_STR) {
        Some((i, _)) => t[..i].to_string(),
        None => t.to_string(),
    }
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        d.get(at..at.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        d.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn be64(d: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(
        d.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn le32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        d.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn le64(d: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        d.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// Text marked as Latin-1 (ID3 encoding 0, RIFF INFO, PNG tEXt): UTF-8 when it is valid
/// UTF-8, else the most plausible legacy encoding by the engine's one detector
/// ([`oa_charset::decode_legacy`]), so a CP949, Shift_JIS or CP1251 tag reads right.
pub fn decode_legacy(b: &[u8]) -> String {
    oa_charset::decode_legacy(b)
}

fn utf16(b: &[u8], big: bool) -> String {
    let units: Vec<u16> = b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            if big {
                u16::from_be_bytes(c)
            } else {
                u16::from_le_bytes(c)
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
}

/// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn iso_from_unix(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (y, mo, d) = civil(days);
    format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// `2024:05:01 14:30:00` (EXIF) as `2024-05-01T14:30:00`, with `offset` (`+09:00`)
/// appended when it is one. `None` for blank or zeroed stamps.
fn iso_from_exif(s: &str, offset: Option<&str>) -> Option<String> {
    let b = s.trim().trim_end_matches('\0').as_bytes();
    let digits =
        |r: std::ops::Range<usize>| b.get(r).is_some_and(|x| x.iter().all(u8::is_ascii_digit));
    let ok = b.len() >= 19
        && digits(0..4)
        && digits(5..7)
        && digits(8..10)
        && digits(11..13)
        && digits(14..16)
        && digits(17..19)
        && matches!(b[4], b':' | b'-')
        && matches!(b[7], b':' | b'-')
        && matches!(b[10], b' ' | b'T')
        && b[13] == b':'
        && b[16] == b':';
    if !ok || &b[..4] == b"0000" || &b[5..7] == b"00" {
        return None;
    }
    // Every byte read below is ASCII, checked above.
    let part = |r: std::ops::Range<usize>| String::from_utf8_lossy(&b[r]).into_owned();
    let mut out = format!(
        "{}-{}-{}T{}:{}:{}",
        part(0..4),
        part(5..7),
        part(8..10),
        part(11..13),
        part(14..16),
        part(17..19)
    );
    if let Some(o) = offset.map(|o| o.trim().trim_end_matches('\0')) {
        let ob = o.as_bytes();
        if ob.len() == 6
            && matches!(ob[0], b'+' | b'-')
            && ob[1..3].iter().all(u8::is_ascii_digit)
            && ob[3] == b':'
            && ob[4..6].iter().all(u8::is_ascii_digit)
        {
            out.push_str(o);
        }
    }
    Some(out)
}

/// A date-time as written in an audio or video tag (`2024-05-01T14:30:00+0900`,
/// `2024-05-01 14:30`), kept when it starts with a full date.
fn iso_like(s: &str) -> Option<String> {
    let s = s.trim();
    let b = s.as_bytes();
    let ok = b.len() >= 10
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit);
    ok.then(|| s.replacen(' ', "T", 1))
}

/// An ISO 6709 position such as `+37.5665+126.9780+012.3/` (decimal degrees) or
/// `+3733.99+12658.68/` (degrees and minutes).
pub fn parse_iso6709(s: &str) -> Option<Geo> {
    let s = s
        .trim_matches(|c: char| c == '\0' || c.is_whitespace())
        .trim_end_matches('/');
    let mut parts: Vec<&str> = Vec::with_capacity(3);
    let mut start = None;
    for (i, c) in s.char_indices() {
        if c == '+' || c == '-' {
            if let Some(st) = start {
                parts.push(&s[st..i]);
            }
            start = Some(i);
        }
    }
    parts.push(&s[start?..]);
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    let coord = |p: &str, deg_digits: usize| -> Option<f64> {
        let sign = if p.starts_with('-') { -1.0 } else { 1.0 };
        let body = &p[1..];
        let int_len = body.find('.').unwrap_or(body.len());
        if !body.chars().all(|c| c.is_ascii_digit() || c == '.') || int_len == 0 {
            return None;
        }
        let v: f64 = body.parse().ok()?;
        let deg = if int_len <= deg_digits {
            v
        } else if int_len == deg_digits + 2 {
            let d = (v / 100.0).trunc();
            d + (v - d * 100.0) / 60.0
        } else if int_len == deg_digits + 4 {
            let d = (v / 10_000.0).trunc();
            let rest = v - d * 10_000.0;
            let m = (rest / 100.0).trunc();
            d + m / 60.0 + (rest - m * 100.0) / 3600.0
        } else {
            return None;
        };
        Some(sign * deg)
    };
    let latitude = coord(parts[0], 2)?;
    let longitude = coord(parts[1], 3)?;
    if !(-90.0..=90.0).contains(&latitude) || !(-180.0..=180.0).contains(&longitude) {
        return None;
    }
    let altitude = parts
        .get(2)
        .and_then(|p| p.parse::<f64>().ok())
        .filter(|a| a.is_finite());
    Some(Geo {
        latitude,
        longitude,
        altitude,
    })
}

// ---------------------------------------------------------------------------------------
// TIFF / EXIF

#[derive(Clone, Copy)]
struct Tiff<'a> {
    d: &'a [u8],
    le: bool,
}

#[derive(Clone, Copy)]
struct IfdEntry {
    tag: u16,
    typ: u16,
    count: u32,
    /// Offset of the 4-byte value field inside the TIFF block.
    field: usize,
}

impl<'a> Tiff<'a> {
    fn u16(&self, at: usize) -> Option<u16> {
        let b: [u8; 2] = self.d.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if self.le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let b: [u8; 4] = self.d.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if self.le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn type_size(typ: u16) -> Option<usize> {
        Some(match typ {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => return None,
        })
    }

    /// The bytes of an entry's value, inline or at its offset.
    fn bytes(&self, e: &IfdEntry) -> Option<&'a [u8]> {
        let len = Self::type_size(e.typ)?.checked_mul(e.count as usize)?;
        let start = if len <= 4 {
            e.field
        } else {
            self.u32(e.field)? as usize
        };
        self.d.get(start..start.checked_add(len)?)
    }

    fn ascii(&self, e: &IfdEntry) -> Option<String> {
        let b = self.bytes(e)?;
        let b = b.split(|&c| c == 0).next().unwrap_or(b);
        let s = clean(&decode_legacy(b));
        (!s.is_empty()).then_some(s)
    }

    /// Copyright: `photographer\0editor`; the photographer's part.
    fn first_ascii(&self, e: &IfdEntry) -> Option<String> {
        self.ascii(e)
    }

    fn uint(&self, e: &IfdEntry) -> Option<u64> {
        match e.typ {
            1 | 7 => self.bytes(e)?.first().map(|&b| u64::from(b)),
            3 => self.u16(e.field).map(u64::from),
            4 => self.u32(e.field).map(u64::from),
            _ => None,
        }
    }

    fn rationals(&self, e: &IfdEntry) -> Option<Vec<f64>> {
        if e.typ != 5 && e.typ != 10 {
            return None;
        }
        // Bounds of the whole array first; each pair is read from its offset.
        self.bytes(e)?;
        let base = self.u32(e.field)? as usize;
        let mut out = Vec::with_capacity(e.count.min(8) as usize);
        for i in 0..(e.count as usize).min(8) {
            let at = base.checked_add(i * 8)?;
            let (n, d) = (self.u32(at)?, self.u32(at.checked_add(4)?)?);
            if d == 0 {
                return None;
            }
            let v = if e.typ == 10 {
                f64::from(n as i32) / f64::from(d as i32)
            } else {
                f64::from(n) / f64::from(d)
            };
            out.push(v);
        }
        Some(out)
    }

    /// Entries of the IFD at `off`, and the next IFD's offset.
    fn ifd(&self, off: usize) -> Option<(Vec<IfdEntry>, u32)> {
        let n = self.u16(off)? as usize;
        let mut out = Vec::with_capacity(n.min(MAX_IFD_ENTRIES));
        for i in 0..n.min(MAX_IFD_ENTRIES) {
            let at = off.checked_add(2 + i * 12)?;
            let (Some(tag), Some(typ), Some(count)) =
                (self.u16(at), self.u16(at + 2), self.u32(at + 4))
            else {
                break;
            };
            out.push(IfdEntry {
                tag,
                typ,
                count,
                field: at + 8,
            });
        }
        let next = self.u32(off.checked_add(2 + n * 12)?).unwrap_or(0);
        Some((out, next))
    }
}

/// Reads a TIFF block (an EXIF payload or a whole TIFF file). `prefix` names the
/// container in tag locations. `file_dims` takes the picture size from IFD0 (a TIFF
/// file), not only from the Exif block.
fn tiff(d: &[u8], prefix: &str, m: &mut MediaMeta, file_dims: bool) {
    let le = match d.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => {
            m.note("EXIF block has no byte order mark");
            return;
        }
    };
    let t = Tiff { d, le };
    if t.u16(2) != Some(42) {
        m.note("EXIF block is not TIFF");
        return;
    }
    let Some(ifd0) = t.u32(4) else {
        m.note("EXIF block is cut short");
        return;
    };
    let at = |ifd: &str, name: &str| format!("exif:{prefix}{ifd}/{name}");
    let mut visited: HashSet<usize> = HashSet::new();
    let mut exif_off = None;
    let mut gps_off = None;
    let mut modified = None;
    // IFD0 and the chain after it (IFD1 is the thumbnail; its tags are not the picture's).
    let mut off = ifd0 as usize;
    let mut index = 0;
    while off != 0 && visited.insert(off) && index < 2 {
        let Some((entries, next)) = t.ifd(off) else {
            m.note("EXIF IFD is cut short");
            break;
        };
        if index == 0 {
            for e in &entries {
                let hit = match e.tag {
                    0x010F => t
                        .ascii(e)
                        .is_some_and(|v| MediaMeta::set(&mut m.make, &v, at("IFD0", "Make"))),
                    0x0110 => t
                        .ascii(e)
                        .is_some_and(|v| MediaMeta::set(&mut m.model, &v, at("IFD0", "Model"))),
                    0x0131 => t.ascii(e).is_some_and(|v| {
                        MediaMeta::set(&mut m.software, &v, at("IFD0", "Software"))
                    }),
                    0x013B => {
                        let v = t.ascii(e);
                        for a in v.iter().flat_map(|v| v.split(';')) {
                            MediaMeta::push(&mut m.artists, a, &at("IFD0", "Artist"));
                        }
                        v.is_some()
                    }
                    0x8298 => t.first_ascii(e).is_some_and(|v| {
                        MediaMeta::set(&mut m.copyright, &v, at("IFD0", "Copyright"))
                    }),
                    0x010E => t.ascii(e).is_some_and(|v| {
                        MediaMeta::set(&mut m.description, &v, at("IFD0", "ImageDescription"))
                    }),
                    0x0132 => {
                        modified = t.ascii(e);
                        modified.is_some()
                    }
                    0x0100 if file_dims => t
                        .uint(e)
                        .map(|v| MediaMeta::num(&mut m.width, v, at("IFD0", "ImageWidth")))
                        .is_some(),
                    0x0101 if file_dims => t
                        .uint(e)
                        .map(|v| MediaMeta::num(&mut m.height, v, at("IFD0", "ImageLength")))
                        .is_some(),
                    0x8769 => {
                        exif_off = t.u32(e.field);
                        false
                    }
                    0x8825 => {
                        gps_off = t.u32(e.field);
                        false
                    }
                    _ => false,
                };
                m.tags_read += usize::from(hit);
            }
        }
        off = next as usize;
        index += 1;
    }
    // The Exif sub-IFD: capture time and pixel size.
    let (mut original, mut digitized, mut offset) = (None, None, None);
    if let Some(off) = exif_off
        .map(|o| o as usize)
        .filter(|o| *o != 0 && visited.insert(*o))
    {
        match t.ifd(off) {
            Some((entries, _)) => {
                for e in &entries {
                    let hit = match e.tag {
                        0x9003 => {
                            original = t.ascii(e);
                            original.is_some()
                        }
                        0x9004 => {
                            digitized = t.ascii(e);
                            digitized.is_some()
                        }
                        0x9011 => {
                            offset = t.ascii(e);
                            offset.is_some()
                        }
                        0xA002 => t
                            .uint(e)
                            .map(|v| MediaMeta::num(&mut m.width, v, at("Exif", "PixelXDimension")))
                            .is_some(),
                        0xA003 => t
                            .uint(e)
                            .map(|v| {
                                MediaMeta::num(&mut m.height, v, at("Exif", "PixelYDimension"))
                            })
                            .is_some(),
                        // 0x927C MakerNote: vendor binary, never read.
                        _ => false,
                    };
                    m.tags_read += usize::from(hit);
                }
            }
            None => m.note("EXIF sub-IFD is cut short"),
        }
    }
    if let Some(raw) = &original {
        if let Some(iso) = iso_from_exif(raw, offset.as_deref()) {
            m.captured_at = Some(Tagged::new(
                iso,
                at("Exif", "DateTimeOriginal"),
                raw.clone(),
            ));
        }
    }
    if m.captured_at.is_none() {
        if let Some(raw) = &digitized {
            if let Some(iso) = iso_from_exif(raw, None) {
                m.captured_at = Some(Tagged::new(
                    iso,
                    at("Exif", "DateTimeDigitized"),
                    raw.clone(),
                ));
            }
        }
    }
    if let Some(raw) = &modified {
        if let Some(iso) = iso_from_exif(raw, None) {
            m.modified_at = Some(Tagged::new(iso, at("IFD0", "DateTime"), raw.clone()));
        }
    }
    // The GPS IFD.
    if let Some(off) = gps_off
        .map(|o| o as usize)
        .filter(|o| *o != 0 && visited.insert(*o))
    {
        let Some((entries, _)) = t.ifd(off) else {
            m.note("EXIF GPS IFD is cut short");
            return;
        };
        let (mut lat_ref, mut lon_ref, mut alt_ref) = (None, None, 0u64);
        let (mut lat, mut lon, mut alt) = (None, None, None);
        let (mut date, mut time) = (None, None);
        for e in &entries {
            let hit = match e.tag {
                1 => {
                    lat_ref = t.ascii(e);
                    lat_ref.is_some()
                }
                2 => {
                    lat = t.rationals(e);
                    lat.is_some()
                }
                3 => {
                    lon_ref = t.ascii(e);
                    lon_ref.is_some()
                }
                4 => {
                    lon = t.rationals(e);
                    lon.is_some()
                }
                5 => {
                    alt_ref = t.uint(e).unwrap_or(0);
                    true
                }
                6 => {
                    alt = t.rationals(e).and_then(|v| v.first().copied());
                    alt.is_some()
                }
                7 => {
                    time = t.rationals(e);
                    time.is_some()
                }
                0x1D => {
                    date = t.ascii(e);
                    date.is_some()
                }
                _ => false,
            };
            m.tags_read += usize::from(hit);
        }
        let dms = |v: &[f64]| -> Option<f64> {
            let deg =
                v.first()? + v.get(1).unwrap_or(&0.0) / 60.0 + v.get(2).unwrap_or(&0.0) / 3600.0;
            deg.is_finite().then_some(deg)
        };
        if let (Some(la), Some(lo)) = (lat.as_deref().and_then(dms), lon.as_deref().and_then(dms)) {
            let la = if lat_ref
                .as_deref()
                .is_some_and(|r| r.starts_with(['S', 's']))
            {
                -la
            } else {
                la
            };
            let lo = if lon_ref
                .as_deref()
                .is_some_and(|r| r.starts_with(['W', 'w']))
            {
                -lo
            } else {
                lo
            };
            if (-90.0..=90.0).contains(&la)
                && (-180.0..=180.0).contains(&lo)
                && !(la == 0.0 && lo == 0.0)
            {
                let altitude = alt
                    .filter(|a| a.is_finite())
                    .map(|a| if alt_ref == 1 { -a } else { a });
                let raw = format!(
                    "{} {}, {} {}",
                    fmt_rationals(lat.as_deref().unwrap_or_default()),
                    lat_ref.as_deref().unwrap_or(""),
                    fmt_rationals(lon.as_deref().unwrap_or_default()),
                    lon_ref.as_deref().unwrap_or("")
                );
                m.location = Some(Tagged::new(
                    Geo {
                        latitude: la,
                        longitude: lo,
                        altitude,
                    },
                    at("GPS", "GPSLatitude"),
                    raw,
                ));
            }
        }
        // The satellite clock (UTC) dates a picture whose camera clock wrote nothing.
        if m.captured_at.is_none() {
            if let (Some(d), Some(tm)) = (date.as_deref(), time.as_deref()) {
                if tm.len() >= 3 {
                    let stamp = format!(
                        "{} {:02}:{:02}:{:02}",
                        d.trim(),
                        tm[0] as u32,
                        tm[1] as u32,
                        tm[2] as u32
                    );
                    if let Some(iso) = iso_from_exif(&stamp, Some("+00:00")) {
                        m.captured_at = Some(Tagged::new(
                            iso.replace("+00:00", "Z"),
                            at("GPS", "GPSDateStamp"),
                            stamp,
                        ));
                    }
                }
            }
        }
    }
}

fn fmt_rationals(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------------------
// Pictures

fn jpeg(d: &[u8], m: &mut MediaMeta) {
    let mut i = 2usize;
    let mut seen = 0usize;
    while i + 4 <= d.len() && seen < MAX_ITEMS {
        seen += 1;
        if d[i] != 0xFF {
            m.note("JPEG segment marker missing");
            return;
        }
        let marker = d[i + 1];
        if marker == 0xFF {
            i += 1;
            continue;
        }
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            i += 2;
            continue;
        }
        if matches!(marker, 0xD9 | 0xDA) {
            return;
        }
        let Some(len) = be16(d, i + 2).map(usize::from).filter(|l| *l >= 2) else {
            m.note("JPEG segment length is broken");
            return;
        };
        let body_start = i + 4;
        let body_end = i + 2 + len;
        let Some(body) = d.get(body_start..body_end) else {
            m.note("JPEG segment is cut short");
            return;
        };
        match marker {
            0xE1 if body.starts_with(b"Exif\0") => {
                let tiff_start = if body.get(5) == Some(&0) { 6 } else { 5 };
                if let Some(t) = body.get(tiff_start..) {
                    tiff(t, "", m, false);
                }
            }
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                // The frame header is the picture's real size; EXIF's may be stale.
                if let (Some(h), Some(w)) = (be16(body, 1), be16(body, 3)) {
                    if w > 0 && h > 0 {
                        m.width = Some(Tagged::new(u64::from(w), "jpeg:SOF/width", w.to_string()));
                        m.height =
                            Some(Tagged::new(u64::from(h), "jpeg:SOF/height", h.to_string()));
                    }
                }
            }
            _ => {}
        }
        i = body_end;
    }
}

fn png(d: &[u8], m: &mut MediaMeta) {
    let mut i = 8usize;
    let mut seen = 0usize;
    while i + 8 <= d.len() && seen < MAX_ITEMS {
        seen += 1;
        let Some(len) = be32(d, i).map(|l| l as usize) else {
            return;
        };
        let kind = &d[i + 4..i + 8];
        let Some(body) = d.get(i + 8..(i + 8).saturating_add(len)) else {
            m.note("PNG chunk is cut short");
            return;
        };
        match kind {
            b"IHDR" => {
                if let (Some(w), Some(h)) = (be32(body, 0), be32(body, 4)) {
                    MediaMeta::num(&mut m.width, u64::from(w), "png:IHDR/width");
                    MediaMeta::num(&mut m.height, u64::from(h), "png:IHDR/height");
                }
            }
            b"eXIf" => {
                let t = body.strip_prefix(b"Exif\0\0").unwrap_or(body);
                tiff(t, "", m, false);
            }
            b"tEXt" => {
                if let Some(z) = body.iter().position(|&b| b == 0) {
                    let key = String::from_utf8_lossy(&body[..z]).into_owned();
                    png_text(m, "tEXt", &key, &decode_legacy(&body[z + 1..]));
                }
            }
            b"zTXt" => {
                if let Some(z) = body.iter().position(|&b| b == 0) {
                    let key = String::from_utf8_lossy(&body[..z]).into_owned();
                    if let Some(text) = body.get(z + 2..).and_then(inflate) {
                        png_text(m, "zTXt", &key, &decode_legacy(&text));
                    }
                }
            }
            b"iTXt" => png_itxt(body, m),
            b"IEND" => return,
            _ => {}
        }
        i = i.saturating_add(12).saturating_add(len);
    }
}

fn inflate(b: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(b)
        .take(MAX_INFLATE)
        .read_to_end(&mut out)
        .ok()?;
    Some(out)
}

fn png_itxt(body: &[u8], m: &mut MediaMeta) {
    let Some(z) = body.iter().position(|&b| b == 0) else {
        return;
    };
    let key = String::from_utf8_lossy(&body[..z]).into_owned();
    let (Some(&flag), Some(_method)) = (body.get(z + 1), body.get(z + 2)) else {
        return;
    };
    let rest = body.get(z + 3..).unwrap_or_default();
    // Language tag, then the translated keyword, each NUL-ended.
    let Some(l) = rest.iter().position(|&b| b == 0) else {
        return;
    };
    let rest = &rest[l + 1..];
    let Some(k) = rest.iter().position(|&b| b == 0) else {
        return;
    };
    let text = &rest[k + 1..];
    let text = if flag == 1 {
        match inflate(text) {
            Some(t) => t,
            None => return,
        }
    } else {
        text.to_vec()
    };
    png_text(m, "iTXt", &key, &String::from_utf8_lossy(&text));
}

fn png_text(m: &mut MediaMeta, chunk: &str, key: &str, value: &str) {
    let at = format!("png:{chunk}/{key}");
    let hit = match key {
        "Title" => MediaMeta::set(&mut m.title, value, at),
        "Author" | "Artist" => {
            MediaMeta::push(&mut m.artists, value, &at);
            true
        }
        "Description" | "Comment" => MediaMeta::set(&mut m.description, value, at),
        "Copyright" => MediaMeta::set(&mut m.copyright, value, at),
        "Software" => MediaMeta::set(&mut m.software, value, at),
        "Source" => MediaMeta::set(&mut m.model, value, at),
        "Creation Time" => match iso_like(value) {
            Some(iso) if m.captured_at.is_none() => {
                m.captured_at = Some(Tagged::new(iso, at, clean(value)));
                true
            }
            _ => false,
        },
        _ => false,
    };
    m.tags_read += usize::from(hit);
}

/// RIFF chunks: WebP (`VP8X` canvas, `EXIF`) and WAV (`fmt `, `data`, `LIST/INFO`).
fn riff(d: &[u8], m: &mut MediaMeta) {
    let mut i = 12usize;
    let mut seen = 0usize;
    let mut byte_rate = 0u32;
    while i + 8 <= d.len() && seen < MAX_ITEMS {
        seen += 1;
        let kind = &d[i..i + 4];
        let Some(len) = le32(d, i + 4).map(|l| l as usize) else {
            return;
        };
        let body = d.get(i + 8..(i + 8).saturating_add(len));
        match (kind, body) {
            (b"VP8X", Some(b)) if b.len() >= 10 => {
                let w = u64::from(b[4]) | u64::from(b[5]) << 8 | u64::from(b[6]) << 16;
                let h = u64::from(b[7]) | u64::from(b[8]) << 8 | u64::from(b[9]) << 16;
                MediaMeta::num(&mut m.width, w + 1, "webp:VP8X/width");
                MediaMeta::num(&mut m.height, h + 1, "webp:VP8X/height");
            }
            (b"EXIF", Some(b)) => {
                let t = b.strip_prefix(b"Exif\0\0").unwrap_or(b);
                tiff(t, "", m, false);
            }
            (b"fmt ", Some(b)) => byte_rate = le32(b, 8).unwrap_or(0),
            (b"data", _) => {
                if byte_rate > 0 {
                    let ms = len as u64 * 1000 / u64::from(byte_rate);
                    MediaMeta::num(&mut m.duration_ms, ms, "riff:data");
                }
            }
            (b"LIST", Some(b)) if b.starts_with(b"INFO") => riff_info(&b[4..], m),
            (_, None) => {
                if kind != b"data" {
                    m.note("RIFF chunk is cut short");
                }
                return;
            }
            _ => {}
        }
        i = i
            .saturating_add(8)
            .saturating_add(len)
            .saturating_add(len & 1);
    }
}

fn riff_info(d: &[u8], m: &mut MediaMeta) {
    let mut i = 0usize;
    let mut seen = 0usize;
    while i + 8 <= d.len() && seen < MAX_ITEMS {
        seen += 1;
        let id = String::from_utf8_lossy(&d[i..i + 4]).into_owned();
        let Some(len) = le32(d, i + 4).map(|l| l as usize) else {
            return;
        };
        let Some(body) = d.get(i + 8..(i + 8).saturating_add(len)) else {
            m.note("RIFF INFO entry is cut short");
            return;
        };
        let body = body.split(|&b| b == 0).next().unwrap_or(body);
        let v = decode_legacy(body);
        let at = format!("riff:INFO/{id}");
        let hit = match id.as_str() {
            "INAM" => MediaMeta::set(&mut m.title, &v, at),
            "IART" => {
                MediaMeta::push(&mut m.artists, &v, &at);
                true
            }
            "IPRD" => MediaMeta::set(&mut m.album, &v, at),
            "IGNR" => {
                MediaMeta::push(&mut m.genres, &v, &at);
                true
            }
            "ICOP" => MediaMeta::set(&mut m.copyright, &v, at),
            "ICMT" | "ISBJ" => MediaMeta::set(&mut m.description, &v, at),
            "ISFT" => MediaMeta::set(&mut m.software, &v, at),
            "ICRD" => MediaMeta::set(&mut m.date, &v, at),
            _ => false,
        };
        m.tags_read += usize::from(hit);
        i = i
            .saturating_add(8)
            .saturating_add(len)
            .saturating_add(len & 1);
    }
}

// ---------------------------------------------------------------------------------------
// ID3

/// The 80 genres of ID3v1 (and their Winamp extensions are left as numbers).
const GENRES: [&str; 80] = [
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychadelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
];

/// An ID3 genre string: `(17)`, `17`, `(17)Rock` or a name.
fn genre_name(s: &str) -> String {
    let t = s.trim();
    let num = t
        .strip_prefix('(')
        .and_then(|r| r.split_once(')'))
        .map(|(n, rest)| (n, rest.trim()))
        .unwrap_or((t, ""));
    match num.0.parse::<usize>() {
        Ok(n) if num.1.is_empty() => GENRES
            .get(n)
            .map_or_else(|| t.to_string(), |g| g.to_string()),
        Ok(_) => num.1.to_string(),
        Err(_) => t.to_string(),
    }
}

fn syncsafe(b: &[u8]) -> Option<usize> {
    if b.len() < 4 || b.iter().any(|x| x & 0x80 != 0) {
        return None;
    }
    Some(b.iter().fold(0usize, |n, x| (n << 7) | usize::from(*x)))
}

fn unsync(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        out.push(b[i]);
        if b[i] == 0xFF && b.get(i + 1) == Some(&0) {
            i += 1;
        }
        i += 1;
    }
    out
}

/// Text of an ID3 text field: encoding byte, then the string(s), NUL-separated in 2.4.
fn id3_strings(b: &[u8]) -> Vec<String> {
    let Some((&enc, body)) = b.split_first() else {
        return Vec::new();
    };
    let text = match enc {
        0 => decode_legacy(body),
        1 => match body {
            [0xFF, 0xFE, rest @ ..] => utf16(rest, false),
            [0xFE, 0xFF, rest @ ..] => utf16(rest, true),
            _ => utf16(body, false),
        },
        2 => utf16(body, true),
        3 => String::from_utf8_lossy(body).into_owned(),
        _ => return Vec::new(),
    };
    // UTF-16 strings after the first carry their own BOM.
    text.split('\0')
        .map(|s| clean(s.trim_start_matches('\u{FEFF}')))
        .filter(|s| !s.is_empty())
        .take(16)
        .collect()
}

/// COMM: encoding, language, short description, text.
fn id3_comment(b: &[u8]) -> Option<String> {
    let (&enc, rest) = b.split_first()?;
    let rest = rest.get(3..)?;
    let wide = enc == 1 || enc == 2;
    let cut = if wide {
        let mut i = 0;
        loop {
            let pair = rest.get(i..i + 2)?;
            if pair == [0, 0] {
                break i + 2;
            }
            i += 2;
        }
    } else {
        rest.iter().position(|&c| c == 0)? + 1
    };
    let mut field = vec![enc];
    field.extend_from_slice(rest.get(cut..)?);
    id3_strings(&field).into_iter().next()
}

fn id3v2(d: &[u8], m: &mut MediaMeta) {
    let (Some(&major), Some(&flags)) = (d.get(3), d.get(5)) else {
        m.note("ID3 header is cut short");
        return;
    };
    let Some(size) = d.get(6..10).and_then(syncsafe) else {
        m.note("ID3 size is broken");
        return;
    };
    if !(2..=4).contains(&major) {
        m.note(format!("ID3v2.{major} is not read"));
        return;
    }
    let end = (10usize).saturating_add(size).min(d.len());
    if 10 + size > d.len() {
        m.note("ID3 tag is cut short");
    }
    let raw = d.get(10..end).unwrap_or_default();
    // Unsynchronisation of the whole tag (2.2, 2.3); 2.4 marks it on each frame too.
    let body: std::borrow::Cow<[u8]> = if flags & 0x80 != 0 && major < 4 {
        std::borrow::Cow::Owned(unsync(raw))
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    let mut i = 0usize;
    if flags & 0x40 != 0 && major >= 3 {
        let ext = if major == 3 {
            be32(&body, 0).map(|n| n as usize + 4)
        } else {
            body.get(0..4).and_then(syncsafe)
        };
        match ext {
            Some(n) if n <= body.len() => i = n,
            _ => {
                m.note("ID3 extended header is broken");
                return;
            }
        }
    }
    let (id_len, head) = if major == 2 { (3, 6) } else { (4, 10) };
    let mut seen = 0usize;
    while i + head <= body.len() && seen < MAX_ITEMS {
        seen += 1;
        let id_bytes = &body[i..i + id_len];
        if id_bytes[0] == 0 {
            break; // padding
        }
        if !id_bytes
            .iter()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            m.note("ID3 frame id is broken");
            break;
        }
        let id = String::from_utf8_lossy(id_bytes).into_owned();
        let len = match major {
            2 => {
                (usize::from(body[i + 3]) << 16)
                    | (usize::from(body[i + 4]) << 8)
                    | usize::from(body[i + 5])
            }
            3 => be32(&body, i + 4).unwrap_or(0) as usize,
            // Some 2.4 writers use plain sizes; syncsafe when it can be.
            _ => body
                .get(i + 4..i + 8)
                .and_then(syncsafe)
                .unwrap_or_else(|| be32(&body, i + 4).unwrap_or(0) as usize),
        };
        let fflags = if major == 2 {
            0
        } else {
            be16(&body, i + 8).unwrap_or(0)
        };
        let start = i + head;
        let Some(frame) = body.get(start..start.saturating_add(len)) else {
            m.note(format!("ID3 frame {id} is cut short"));
            break;
        };
        i = start + len;
        // Compressed or encrypted frames are skipped; grouping and length bytes dropped.
        let (compressed, encrypted, mut skip) = match major {
            3 => (
                fflags & 0x0080 != 0,
                fflags & 0x0040 != 0,
                if fflags & 0x0020 != 0 { 1 } else { 0 },
            ),
            4 => (
                fflags & 0x0008 != 0,
                fflags & 0x0004 != 0,
                usize::from(fflags & 0x0040 != 0) + if fflags & 0x0001 != 0 { 4 } else { 0 },
            ),
            _ => (false, false, 0),
        };
        if compressed || encrypted {
            m.note(format!(
                "ID3 frame {id} is compressed or encrypted; skipped"
            ));
            continue;
        }
        skip = skip.min(frame.len());
        let frame = &frame[skip..];
        let frame: std::borrow::Cow<[u8]> =
            if major == 4 && (fflags & 0x0002 != 0 || flags & 0x80 != 0) {
                std::borrow::Cow::Owned(unsync(frame))
            } else {
                std::borrow::Cow::Borrowed(frame)
            };
        let at = format!("id3:{id}");
        let hit = match id.as_str() {
            "TIT2" | "TT2" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.title, v, at)),
            "TPE1" | "TP1" => {
                let vs = id3_strings(&frame);
                for v in vs.iter().flat_map(|v| v.split('/')) {
                    MediaMeta::push(&mut m.artists, v, &at);
                }
                !vs.is_empty()
            }
            "TPE2" | "TP2" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.album_artist, v, at)),
            "TALB" | "TAL" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.album, v, at)),
            "TCON" | "TCO" => {
                let vs = id3_strings(&frame);
                for v in &vs {
                    MediaMeta::push(&mut m.genres, &genre_name(v), &at);
                }
                !vs.is_empty()
            }
            "TDRC" | "TYER" | "TYE" | "TDOR" | "TORY" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.date, v, at)),
            "TCOP" | "TCR" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.copyright, v, at)),
            "TSSE" | "TSS" | "TENC" | "TEN" => id3_strings(&frame)
                .first()
                .is_some_and(|v| MediaMeta::set(&mut m.software, v, at)),
            "COMM" | "COM" => {
                id3_comment(&frame).is_some_and(|v| MediaMeta::set(&mut m.description, &v, at))
            }
            // APIC / PIC (cover art) and the rest are not facts this reader keeps.
            _ => false,
        };
        m.tags_read += usize::from(hit);
    }
}

fn id3v1_at(d: &[u8]) -> Option<&[u8]> {
    let t = d.get(d.len().checked_sub(128)?..)?;
    t.starts_with(b"TAG").then_some(t)
}

fn id3v1(d: &[u8], m: &mut MediaMeta) {
    let Some(t) = id3v1_at(d) else { return };
    let field = |r: std::ops::Range<usize>| {
        let b = &t[r];
        let b = b.split(|&c| c == 0).next().unwrap_or(b);
        clean(&decode_legacy(b))
    };
    let mut hit = 0;
    hit += usize::from(MediaMeta::set(&mut m.title, &field(3..33), "id3v1:title"));
    let artist = field(33..63);
    if !artist.is_empty() && m.artists.is_empty() {
        MediaMeta::push(&mut m.artists, &artist, "id3v1:artist");
        hit += 1;
    }
    hit += usize::from(MediaMeta::set(&mut m.album, &field(63..93), "id3v1:album"));
    let year = field(93..97);
    if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) {
        hit += usize::from(MediaMeta::set(&mut m.date, &year, "id3v1:year"));
    }
    hit += usize::from(MediaMeta::set(
        &mut m.description,
        &field(97..127),
        "id3v1:comment",
    ));
    if m.genres.is_empty() {
        if let Some(g) = GENRES.get(usize::from(t[127])) {
            MediaMeta::push(&mut m.genres, g, "id3v1:genre");
            hit += 1;
        }
    }
    m.tags_read += hit;
}

// ---------------------------------------------------------------------------------------
// Vorbis comments (FLAC, Ogg Vorbis, Opus)

fn vorbis_comments(b: &[u8], m: &mut MediaMeta) {
    let Some(vendor) = le32(b, 0).map(|n| n as usize) else {
        m.note("Vorbis comment header is cut short");
        return;
    };
    let mut i = 4usize.saturating_add(vendor);
    let Some(count) = le32(b, i) else {
        m.note("Vorbis comment header is cut short");
        return;
    };
    i += 4;
    for _ in 0..(count as usize).min(MAX_ITEMS) {
        let Some(len) = le32(b, i).map(|n| n as usize) else {
            m.note("Vorbis comment is cut short");
            return;
        };
        let Some(c) = b.get(i + 4..(i + 4).saturating_add(len)) else {
            m.note("Vorbis comment is cut short");
            return;
        };
        i = i + 4 + len;
        let text = String::from_utf8_lossy(c);
        let Some((k, v)) = text.split_once('=') else {
            continue;
        };
        let key = k.to_ascii_uppercase();
        let at = format!("vorbis:{key}");
        let hit = match key.as_str() {
            "TITLE" => MediaMeta::set(&mut m.title, v, at),
            "ARTIST" | "PERFORMER" => {
                MediaMeta::push(&mut m.artists, v, &at);
                true
            }
            "ALBUMARTIST" | "ALBUM ARTIST" => MediaMeta::set(&mut m.album_artist, v, at),
            "ALBUM" => MediaMeta::set(&mut m.album, v, at),
            "GENRE" => {
                MediaMeta::push(&mut m.genres, v, &at);
                true
            }
            "DATE" | "YEAR" => MediaMeta::set(&mut m.date, v, at),
            "COPYRIGHT" => MediaMeta::set(&mut m.copyright, v, at),
            "DESCRIPTION" | "COMMENT" => MediaMeta::set(&mut m.description, v, at),
            "ENCODER" => MediaMeta::set(&mut m.software, v, at),
            "LOCATION" => MediaMeta::set(&mut m.place_name, v, at),
            _ => false,
        };
        m.tags_read += usize::from(hit);
    }
}

fn flac(d: &[u8], m: &mut MediaMeta) {
    let mut i = 4usize;
    let mut seen = 0usize;
    while i + 4 <= d.len() && seen < MAX_ITEMS {
        seen += 1;
        let head = d[i];
        let len =
            (usize::from(d[i + 1]) << 16) | (usize::from(d[i + 2]) << 8) | usize::from(d[i + 3]);
        let Some(body) = d.get(i + 4..i + 4 + len) else {
            m.note("FLAC metadata block is cut short");
            return;
        };
        match head & 0x7F {
            0 if body.len() >= 18 => {
                let rate = (u64::from(body[10]) << 12)
                    | (u64::from(body[11]) << 4)
                    | (u64::from(body[12]) >> 4);
                let samples = (u64::from(body[13] & 0x0F) << 32)
                    | u64::from(u32::from_be_bytes([body[14], body[15], body[16], body[17]]));
                if let Some(ms) = samples.saturating_mul(1000).checked_div(rate) {
                    MediaMeta::num(&mut m.duration_ms, ms, "flac:STREAMINFO");
                }
            }
            4 => vorbis_comments(body, m),
            _ => {}
        }
        if head & 0x80 != 0 {
            return;
        }
        i += 4 + len;
    }
}

/// The first packets of an Ogg file's first logical stream.
fn ogg_packets(d: &[u8], want: usize, m: &mut MediaMeta) -> Vec<Vec<u8>> {
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut serial = None;
    let mut i = 0usize;
    let mut pages = 0usize;
    let mut total = 0usize;
    while i + 27 <= d.len() && packets.len() < want && pages < MAX_ITEMS {
        pages += 1;
        if &d[i..i + 4] != b"OggS" {
            m.note("Ogg page marker missing");
            break;
        }
        let s = le32(d, i + 14);
        let nseg = usize::from(d[i + 26]);
        let Some(table) = d.get(i + 27..i + 27 + nseg) else {
            m.note("Ogg page is cut short");
            break;
        };
        let body_len: usize = table.iter().map(|&x| usize::from(x)).sum();
        let mut at = i + 27 + nseg;
        let mine = serial.is_none() || serial == s;
        serial = serial.or(s);
        if mine {
            for &lace in table {
                let Some(seg) = d.get(at..at + usize::from(lace)) else {
                    m.note("Ogg page is cut short");
                    return packets;
                };
                total += seg.len();
                if total > (16 << 20) {
                    m.note("Ogg header packets are too large");
                    return packets;
                }
                cur.extend_from_slice(seg);
                at += usize::from(lace);
                if lace < 255 {
                    packets.push(std::mem::take(&mut cur));
                    if packets.len() >= want {
                        return packets;
                    }
                }
            }
        }
        i = i + 27 + nseg + body_len;
    }
    packets
}

fn ogg(d: &[u8], m: &mut MediaMeta) {
    let packets = ogg_packets(d, 2, m);
    let mut rate = 0u64;
    let mut pre_skip = 0u64;
    if let Some(p) = packets.first() {
        if p.starts_with(b"\x01vorbis") {
            rate = le32(p, 12).map_or(0, u64::from);
        } else if p.starts_with(b"OpusHead") {
            rate = 48_000;
            pre_skip = be16(
                &[
                    p.get(11).copied().unwrap_or(0),
                    p.get(10).copied().unwrap_or(0),
                ],
                0,
            )
            .map_or(0, u64::from);
        }
    }
    if let Some(p) = packets.get(1) {
        if let Some(c) = p.strip_prefix(b"\x03vorbis") {
            vorbis_comments(c, m);
        } else if let Some(c) = p.strip_prefix(b"OpusTags") {
            vorbis_comments(c, m);
        }
    }
    // Length: the granule position of the last page.
    let tail = d.len().saturating_sub(65_536);
    if let Some(pos) = d[tail..].windows(4).rposition(|w| w == b"OggS") {
        if let Some(g) = le64(d, tail + pos + 6).filter(|g| *g != u64::MAX) {
            if let Some(ms) = g
                .saturating_sub(pre_skip)
                .saturating_mul(1000)
                .checked_div(rate)
            {
                MediaMeta::num(&mut m.duration_ms, ms, "ogg:granule");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// ISO BMFF (MP4, MOV, M4A)

struct BoxRef<'a> {
    kind: [u8; 4],
    body: &'a [u8],
}

/// The boxes directly inside `d`; a cut last box is returned cut, with a note.
fn boxes<'a>(d: &'a [u8], m: &mut MediaMeta, seen: &mut usize) -> Vec<BoxRef<'a>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 8 <= d.len() && *seen < MAX_ITEMS {
        *seen += 1;
        let Some(size32) = be32(d, i) else { break };
        let kind: [u8; 4] = [d[i + 4], d[i + 5], d[i + 6], d[i + 7]];
        let (head, size) = match size32 {
            0 => (8, d.len() - i),
            1 => match be64(d, i + 8) {
                Some(s) => (16, usize::try_from(s).unwrap_or(usize::MAX)),
                None => break,
            },
            n => (8, n as usize),
        };
        if size < head {
            m.note("MP4 box size is broken");
            break;
        }
        let end = i.saturating_add(size);
        let body = if end > d.len() {
            if &kind != b"mdat" {
                m.note("MP4 box is cut short");
            }
            &d[(i + head).min(d.len())..]
        } else {
            &d[i + head..end]
        };
        out.push(BoxRef { kind, body });
        if end > d.len() {
            break;
        }
        i = end;
    }
    out
}

fn box_name(k: &[u8; 4]) -> String {
    k.iter()
        .map(|&b| {
            if b == 0xA9 {
                '©'
            } else if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                '?'
            }
        })
        .collect()
}

fn bmff(d: &[u8], m: &mut MediaMeta) {
    let mut seen = 0usize;
    let top = boxes(d, m, &mut seen);
    for b in &top {
        if &b.kind == b"moov" {
            moov(b.body, "mp4:moov", m, &mut seen, 1);
        }
    }
}

fn moov(d: &[u8], path: &str, m: &mut MediaMeta, seen: &mut usize, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    for b in boxes(d, m, seen) {
        let name = box_name(&b.kind);
        let here = format!("{path}/{name}");
        match &b.kind {
            b"mvhd" => mvhd(b.body, &here, m),
            b"trak" | b"udta" => moov(b.body, &here, m, seen, depth + 1),
            b"tkhd" => tkhd(b.body, &here, m),
            b"meta" => meta(b.body, &here, m, seen, depth + 1),
            k if k[0] == 0xA9 && path.ends_with("/udta") => udta_text(&b.kind, b.body, &here, m),
            _ => {}
        }
    }
}

fn mvhd(b: &[u8], at: &str, m: &mut MediaMeta) {
    let Some(&version) = b.first() else { return };
    let (created, scale, duration) = if version == 1 {
        (be64(b, 4), be32(b, 20).map(u64::from), be64(b, 24))
    } else {
        (
            be32(b, 4).map(u64::from),
            be32(b, 12).map(u64::from),
            be32(b, 16).map(u64::from),
        )
    };
    if let Some(c) = created.filter(|c| *c > EPOCH_1904) {
        if m.captured_at.is_none() {
            m.captured_at = Some(Tagged::new(
                iso_from_unix(c - EPOCH_1904),
                format!("{at}/creation_time"),
                c.to_string(),
            ));
            m.tags_read += 1;
        }
    }
    if let (Some(s), Some(dur)) = (scale.filter(|s| *s > 0), duration) {
        if dur != u64::MAX && dur != u64::from(u32::MAX) {
            MediaMeta::num(
                &mut m.duration_ms,
                dur.saturating_mul(1000) / s,
                format!("{at}/duration"),
            );
        }
    }
}

fn tkhd(b: &[u8], at: &str, m: &mut MediaMeta) {
    let Some(&version) = b.first() else { return };
    let off = if version == 1 { 88 } else { 76 };
    if let (Some(w), Some(h)) = (be32(b, off), be32(b, off + 4)) {
        let (w, h) = (u64::from(w >> 16), u64::from(h >> 16));
        if w > 0 && h > 0 && m.width.is_none() {
            MediaMeta::num(&mut m.width, w, format!("{at}/width"));
            MediaMeta::num(&mut m.height, h, format!("{at}/height"));
        }
    }
}

/// QuickTime user data text (`moov/udta/©xyz`): 16-bit length, 16-bit language, text.
fn udta_text(kind: &[u8; 4], b: &[u8], at: &str, m: &mut MediaMeta) {
    let Some(len) = be16(b, 0).map(usize::from) else {
        return;
    };
    let Some(text) = b.get(4..4 + len) else {
        return;
    };
    let v = String::from_utf8_lossy(text).into_owned();
    item(&kind[..], &v, at, m);
}

/// One metadata item, by its four-character code (or QuickTime key).
fn item(code: &[u8], v: &str, at: &str, m: &mut MediaMeta) {
    let hit = match code {
        b"\xA9nam" | b"com.apple.quicktime.title" => MediaMeta::set(&mut m.title, v, at),
        b"\xA9ART" | b"\xA9aut" | b"com.apple.quicktime.artist" | b"com.apple.quicktime.author" => {
            MediaMeta::push(&mut m.artists, v, at);
            true
        }
        b"aART" => MediaMeta::set(&mut m.album_artist, v, at),
        b"\xA9alb" | b"com.apple.quicktime.album" => MediaMeta::set(&mut m.album, v, at),
        b"\xA9gen" | b"com.apple.quicktime.genre" => {
            MediaMeta::push(&mut m.genres, v, at);
            true
        }
        b"\xA9day" => MediaMeta::set(&mut m.date, v, at),
        b"\xA9too" | b"\xA9swr" | b"com.apple.quicktime.software" => {
            MediaMeta::set(&mut m.software, v, at)
        }
        b"\xA9mak" | b"com.apple.quicktime.make" => MediaMeta::set(&mut m.make, v, at),
        b"\xA9mod" | b"com.apple.quicktime.model" => MediaMeta::set(&mut m.model, v, at),
        b"cprt" | b"\xA9cpy" | b"com.apple.quicktime.copyright" => {
            MediaMeta::set(&mut m.copyright, v, at)
        }
        b"\xA9des"
        | b"desc"
        | b"\xA9cmt"
        | b"com.apple.quicktime.description"
        | b"com.apple.quicktime.comment" => MediaMeta::set(&mut m.description, v, at),
        b"com.apple.quicktime.creationdate" => match iso_like(v) {
            Some(iso) => {
                // The camera's own clock outranks the container's creation time.
                let replace = m
                    .captured_at
                    .as_ref()
                    .is_none_or(|c| c.at.ends_with("/creation_time"));
                if replace {
                    m.captured_at = Some(Tagged::new(iso, at, clean(v)));
                }
                replace
            }
            None => false,
        },
        b"\xA9xyz" | b"com.apple.quicktime.location.ISO6709" => match parse_iso6709(v) {
            Some(g) if m.location.is_none() => {
                m.location = Some(Tagged::new(g, at, clean(v)));
                true
            }
            _ => false,
        },
        _ => false,
    };
    m.tags_read += usize::from(hit);
}

fn meta(d: &[u8], path: &str, m: &mut MediaMeta, seen: &mut usize, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    // ISO `meta` is a full box (4 bytes of version and flags); QuickTime's is not.
    let body = if d.get(4..8) == Some(b"hdlr") {
        d
    } else {
        d.get(4..).unwrap_or_default()
    };
    let children = boxes(body, m, seen);
    let mut keys: Vec<String> = Vec::new();
    for b in &children {
        if &b.kind == b"keys" {
            let n = be32(b.body, 4).unwrap_or(0) as usize;
            let mut i = 8usize;
            for _ in 0..n.min(MAX_ITEMS) {
                let Some(size) = be32(b.body, i).map(|s| s as usize).filter(|s| *s >= 8) else {
                    break;
                };
                let Some(k) = b.body.get(i + 8..i + size) else {
                    break;
                };
                keys.push(String::from_utf8_lossy(k).into_owned());
                i += size;
            }
        }
    }
    for b in &children {
        if &b.kind != b"ilst" {
            continue;
        }
        let ilst_path = format!("{path}/ilst");
        for it in boxes(b.body, m, seen) {
            // Items of a `keys` table are named by their 1-based index.
            let index = u32::from_be_bytes(it.kind) as usize;
            let key = (!keys.is_empty() && index >= 1 && index <= keys.len())
                .then(|| keys[index - 1].clone());
            let (code, at): (Vec<u8>, String) = match &key {
                Some(k) => (k.as_bytes().to_vec(), format!("{path}/keys/{k}")),
                None => (
                    it.kind.to_vec(),
                    format!("{ilst_path}/{}", box_name(&it.kind)),
                ),
            };
            for data in boxes(it.body, m, seen) {
                if &data.kind != b"data" {
                    continue;
                }
                let typ = be32(data.body, 0).unwrap_or(0) & 0x00FF_FFFF;
                let Some(payload) = data.body.get(8..) else {
                    continue;
                };
                let v = match typ {
                    1 => String::from_utf8_lossy(payload).into_owned(),
                    2 => utf16(payload, true),
                    0 if &it.kind == b"gnre" => match be16(payload, 0) {
                        Some(n) if n >= 1 => GENRES
                            .get(usize::from(n - 1))
                            .map(|g| g.to_string())
                            .unwrap_or_default(),
                        _ => String::new(),
                    },
                    _ => continue,
                };
                let code: &[u8] = if &it.kind == b"gnre" {
                    b"\xA9gen"
                } else {
                    &code
                };
                item(code, &v, &at, m);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- byte builders --------------------------------------------------------------

    /// A TIFF block with IFD0 (Make, Model, Artist, Copyright, Software), an Exif IFD
    /// (DateTimeOriginal, OffsetTimeOriginal, pixel size) and a GPS IFD.
    fn exif_block(le: bool) -> Vec<u8> {
        struct W {
            le: bool,
            out: Vec<u8>,
        }
        impl W {
            fn u16(&mut self, v: u16) {
                let b = if self.le {
                    v.to_le_bytes()
                } else {
                    v.to_be_bytes()
                };
                self.out.extend_from_slice(&b);
            }
            fn u32(&mut self, v: u32) {
                let b = if self.le {
                    v.to_le_bytes()
                } else {
                    v.to_be_bytes()
                };
                self.out.extend_from_slice(&b);
            }
        }
        // Each entry: (tag, type, count, data). Data over 4 bytes goes to a data area.
        type Entry = (u16, u16, u32, Vec<u8>);
        fn ifd(w: &mut W, at: u32, entries: &[Entry], data_at: &mut u32, data: &mut Vec<u8>) {
            let _ = at;
            w.u16(entries.len() as u16);
            for (tag, typ, count, bytes) in entries {
                w.u16(*tag);
                w.u16(*typ);
                w.u32(*count);
                if bytes.len() <= 4 {
                    let mut b = bytes.clone();
                    b.resize(4, 0);
                    w.out.extend_from_slice(&b);
                } else {
                    w.u32(*data_at);
                    data.extend_from_slice(bytes);
                    *data_at += bytes.len() as u32;
                }
            }
            w.u32(0);
        }
        let ascii = |s: &str| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b
        };
        let rat = |le: bool, parts: &[(u32, u32)]| {
            let mut b = Vec::new();
            for (n, d) in parts {
                if le {
                    b.extend_from_slice(&n.to_le_bytes());
                    b.extend_from_slice(&d.to_le_bytes());
                } else {
                    b.extend_from_slice(&n.to_be_bytes());
                    b.extend_from_slice(&d.to_be_bytes());
                }
            }
            b
        };
        let short = |le: bool, v: u16| {
            if le {
                v.to_le_bytes().to_vec()
            } else {
                v.to_be_bytes().to_vec()
            }
        };
        let long = |le: bool, v: u32| {
            if le {
                v.to_le_bytes().to_vec()
            } else {
                v.to_be_bytes().to_vec()
            }
        };

        // Layout: header 8, IFD0 at 8 with 7 entries (2+7*12+4 = 90) -> 98,
        // Exif IFD at 98 with 4 entries (2+48+4 = 54) -> 152, GPS IFD at 152 with 7
        // entries (2+84+4 = 90) -> 242, data area from 242.
        let (ifd0, exif, gps, data0) = (8u32, 98u32, 152u32, 242u32);
        let mut w = W {
            le,
            out: Vec::new(),
        };
        w.out.extend_from_slice(if le { b"II" } else { b"MM" });
        w.u16(42);
        w.u32(ifd0);
        let mut data = Vec::new();
        let mut data_at = data0;
        ifd(
            &mut w,
            ifd0,
            &[
                (0x010F, 2, 6, ascii("Canon")),
                (0x0110, 2, 13, ascii("Canon EOS R5")),
                (0x0131, 2, 10, ascii("Lightroom")),
                (0x013B, 2, 9, ascii("Jane Doe")),
                (0x8298, 2, 19, ascii("(c) 2024 Jane Doe")),
                (0x8769, 4, 1, long(le, exif)),
                (0x8825, 4, 1, long(le, gps)),
            ],
            &mut data_at,
            &mut data,
        );
        ifd(
            &mut w,
            exif,
            &[
                (0x9003, 2, 20, ascii("2024:05:01 14:30:00")),
                (0x9011, 2, 7, ascii("+09:00")),
                (0xA002, 3, 1, short(le, 4000)),
                (0xA003, 3, 1, short(le, 3000)),
            ],
            &mut data_at,
            &mut data,
        );
        ifd(
            &mut w,
            gps,
            &[
                (1, 2, 2, ascii("N")),
                (2, 5, 3, rat(le, &[(37, 1), (33, 1), (5940, 100)])),
                (3, 2, 2, ascii("E")),
                (4, 5, 3, rat(le, &[(126, 1), (58, 1), (4080, 100)])),
                (5, 1, 1, vec![0]),
                (6, 5, 1, rat(le, &[(381, 10)])),
                (0x1D, 2, 11, ascii("2024:05:01")),
            ],
            &mut data_at,
            &mut data,
        );
        assert_eq!(w.out.len() as u32, data0);
        w.out.extend_from_slice(&data);
        w.out
    }

    fn jpeg_with(exif: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(exif);
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app1);
        // SOF0 for a 1x1 picture.
        out.extend_from_slice(&[0xFF, 0xC0, 0, 11, 8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xDA, 0, 2, 0xFF, 0xD9]);
        out
    }

    fn png_chunk(kind: &[u8], body: &[u8]) -> Vec<u8> {
        let mut c = (body.len() as u32).to_be_bytes().to_vec();
        c.extend_from_slice(kind);
        c.extend_from_slice(body);
        c.extend_from_slice(&[0, 0, 0, 0]); // CRC is not checked here
        c
    }

    fn bx(kind: &[u8], body: &[u8]) -> Vec<u8> {
        let mut b = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        b.extend_from_slice(kind);
        b.extend_from_slice(body);
        b
    }

    fn ilst_item(kind: &[u8], text: &str) -> Vec<u8> {
        let mut data = vec![0, 0, 0, 1, 0, 0, 0, 0];
        data.extend_from_slice(text.as_bytes());
        bx(kind, &bx(b"data", &data))
    }

    fn mvhd(created_1904: u32, scale: u32, dur: u32) -> Vec<u8> {
        let mut b = vec![0, 0, 0, 0];
        b.extend_from_slice(&created_1904.to_be_bytes());
        b.extend_from_slice(&created_1904.to_be_bytes());
        b.extend_from_slice(&scale.to_be_bytes());
        b.extend_from_slice(&dur.to_be_bytes());
        b.resize(100, 0);
        bx(b"mvhd", &b)
    }

    fn id3_frame_v3(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut f = id.to_vec();
        f.extend_from_slice(&(body.len() as u32).to_be_bytes());
        f.extend_from_slice(&[0, 0]);
        f.extend_from_slice(body);
        f
    }

    fn id3_frame_v4(id: &[u8], body: &[u8]) -> Vec<u8> {
        let n = body.len();
        let mut f = id.to_vec();
        f.extend_from_slice(&[
            (n >> 21) as u8 & 0x7F,
            (n >> 14) as u8 & 0x7F,
            (n >> 7) as u8 & 0x7F,
            n as u8 & 0x7F,
        ]);
        f.extend_from_slice(&[0, 0]);
        f.extend_from_slice(body);
        f
    }

    fn id3_tag(major: u8, frames: &[Vec<u8>]) -> Vec<u8> {
        let body: Vec<u8> = frames.concat();
        let n = body.len();
        let mut t = vec![b'I', b'D', b'3', major, 0, 0];
        t.extend_from_slice(&[
            (n >> 21) as u8 & 0x7F,
            (n >> 14) as u8 & 0x7F,
            (n >> 7) as u8 & 0x7F,
            n as u8 & 0x7F,
        ]);
        t.extend_from_slice(&body);
        // One MPEG frame header after the tag.
        t.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        t
    }

    fn utf16_bom(s: &str) -> Vec<u8> {
        let mut b = vec![1, 0xFF, 0xFE];
        for u in s.encode_utf16() {
            b.extend_from_slice(&u.to_le_bytes());
        }
        b
    }

    // ---- tests ----------------------------------------------------------------------

    fn check_exif(m: &MediaMeta, dims: (u64, u64)) {
        assert_eq!(m.make.as_ref().unwrap().value, "Canon");
        assert_eq!(m.make.as_ref().unwrap().at, "exif:IFD0/Make");
        assert_eq!(m.model.as_ref().unwrap().value, "Canon EOS R5");
        assert_eq!(m.model.as_ref().unwrap().at, "exif:IFD0/Model");
        assert_eq!(m.artists[0].value, "Jane Doe");
        assert_eq!(m.copyright.as_ref().unwrap().value, "(c) 2024 Jane Doe");
        assert_eq!(m.software.as_ref().unwrap().value, "Lightroom");
        let c = m.captured_at.as_ref().unwrap();
        assert_eq!(c.value, "2024-05-01T14:30:00+09:00");
        assert_eq!(c.at, "exif:Exif/DateTimeOriginal");
        assert_eq!(m.width.as_ref().unwrap().value, dims.0);
        assert_eq!(m.height.as_ref().unwrap().value, dims.1);
        let g = m.location.as_ref().unwrap();
        assert_eq!(g.at, "exif:GPS/GPSLatitude");
        assert!(
            (g.value.latitude - 37.5665).abs() < 1e-6,
            "{}",
            g.value.latitude
        );
        assert!(
            (g.value.longitude - 126.978).abs() < 1e-6,
            "{}",
            g.value.longitude
        );
        assert!((g.value.altitude.unwrap() - 38.1).abs() < 1e-9);
    }

    #[test]
    fn media_meta_jpeg_exif_gps_little_and_big_endian() {
        for le in [true, false] {
            let m = read(&jpeg_with(&exif_block(le))).unwrap();
            assert_eq!(m.container, "jpeg");
            check_exif(&m, (1, 1));
            assert_eq!(m.width.as_ref().unwrap().at, "jpeg:SOF/width");
        }
    }

    #[test]
    fn media_meta_png_exif_and_text() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = 1u32.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend(png_chunk(b"IHDR", &ihdr));
        png.extend(png_chunk(b"eXIf", &exif_block(false)));
        png.extend(png_chunk(b"tEXt", b"Title\0Harbor at dawn"));
        png.extend(png_chunk(
            b"iTXt",
            "Description\0\0\0ko\0\0부산 항구".as_bytes(),
        ));
        png.extend(png_chunk(b"IEND", b""));
        let m = read(&png).unwrap();
        check_exif(&m, (1, 1));
        assert_eq!(m.title.as_ref().unwrap().value, "Harbor at dawn");
        assert_eq!(m.title.as_ref().unwrap().at, "png:tEXt/Title");
        assert_eq!(m.description.as_ref().unwrap().value, "부산 항구");
    }

    #[test]
    fn media_meta_webp_exif() {
        let exif = exif_block(true);
        let mut body = b"WEBP".to_vec();
        let mut vp8x = vec![0x08, 0, 0, 0];
        vp8x.extend_from_slice(&[99, 0, 0, 49, 0, 0]);
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
        body.extend_from_slice(&vp8x);
        body.extend_from_slice(b"EXIF");
        body.extend_from_slice(&(exif.len() as u32).to_le_bytes());
        body.extend_from_slice(&exif);
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&(body.len() as u32).to_le_bytes());
        webp.extend_from_slice(&body);
        let m = read(&webp).unwrap();
        assert_eq!(m.container, "webp");
        check_exif(&m, (100, 50));
    }

    #[test]
    fn media_meta_id3v23_utf16() {
        let tag = id3_tag(
            3,
            &[
                id3_frame_v3(b"TIT2", &utf16_bom("서울의 밤")),
                id3_frame_v3(b"TPE1", &utf16_bom("Kim Minji")),
                id3_frame_v3(b"TALB", &utf16_bom("City Lights")),
                id3_frame_v3(b"TCON", b"\x00(13)"),
                id3_frame_v3(b"TYER", b"\x002023"),
                id3_frame_v3(b"APIC", &[0u8; 64]),
            ],
        );
        let m = read(&tag).unwrap();
        assert_eq!(m.container, "mp3");
        assert_eq!(m.title.as_ref().unwrap().value, "서울의 밤");
        assert_eq!(m.title.as_ref().unwrap().at, "id3:TIT2");
        assert_eq!(m.artists[0].value, "Kim Minji");
        assert_eq!(m.artists[0].at, "id3:TPE1");
        assert_eq!(m.album.as_ref().unwrap().value, "City Lights");
        assert_eq!(m.genres[0].value, "Pop");
        assert_eq!(m.date.as_ref().unwrap().value, "2023");
    }

    #[test]
    fn media_meta_id3v24_utf8_and_v1_tail() {
        let mut tag = id3_tag(
            4,
            &[
                id3_frame_v4(b"TIT2", "\x03Морская песня".as_bytes()),
                id3_frame_v4(b"TPE1", b"\x03Ana\x00Ben"),
                id3_frame_v4(b"TDRC", b"\x032024-03-02"),
            ],
        );
        let mut v1 = b"TAG".to_vec();
        for (s, n) in [
            ("Old Title", 30),
            ("Old Artist", 30),
            ("Tail Album", 30),
            ("1999", 4),
            ("", 30),
        ] {
            let mut f = s.as_bytes().to_vec();
            f.resize(n, 0);
            v1.extend(f);
        }
        v1.push(17);
        tag.extend(v1);
        let m = read(&tag).unwrap();
        assert_eq!(m.title.as_ref().unwrap().value, "Морская песня");
        let names: Vec<&str> = m.artists.iter().map(|a| a.value.as_str()).collect();
        assert_eq!(names, ["Ana", "Ben"]);
        assert_eq!(m.date.as_ref().unwrap().value, "2024-03-02");
        // v2 wins; v1 fills what v2 lacks.
        assert_eq!(m.album.as_ref().unwrap().value, "Tail Album");
        assert_eq!(m.album.as_ref().unwrap().at, "id3v1:album");
        assert_eq!(m.genres[0].value, "Rock");
    }

    #[test]
    fn media_meta_id3v1_only() {
        let mut d = vec![0xFF, 0xFB, 0x90, 0x00];
        d.resize(400, 0);
        let mut v1 = b"TAG".to_vec();
        for (s, n) in [("Song", 30), ("Band", 30), ("", 30), ("2001", 4), ("", 30)] {
            let mut f = s.as_bytes().to_vec();
            f.resize(n, 0);
            v1.extend(f);
        }
        v1.push(8);
        d.extend(v1);
        let m = read(&d).unwrap();
        assert_eq!(m.title.as_ref().unwrap().value, "Song");
        assert_eq!(m.artists[0].at, "id3v1:artist");
        assert_eq!(m.genres[0].value, "Jazz");
    }

    #[test]
    fn media_meta_cp949_marked_latin1() {
        let (kr, _, bad) = encoding_rs::EUC_KR.encode("아이유");
        assert!(!bad);
        let (jp, _, bad) = encoding_rs::SHIFT_JIS.encode("宇多田ヒカル");
        assert!(!bad);
        let mut f1 = vec![0u8];
        f1.extend_from_slice(&kr);
        let mut f2 = vec![0u8];
        f2.extend_from_slice(&jp);
        let tag = id3_tag(3, &[id3_frame_v3(b"TPE1", &f1), id3_frame_v3(b"TIT2", &f2)]);
        let m = read(&tag).unwrap();
        assert_eq!(m.artists[0].value, "아이유");
        assert_eq!(m.title.as_ref().unwrap().value, "宇多田ヒカル");
        // Real Latin-1 stays Latin-1.
        assert_eq!(decode_legacy(b"Beyonc\xe9 Knowles"), "Beyoncé Knowles");
    }

    #[test]
    fn media_meta_flac_vorbis() {
        let mut d = b"fLaC".to_vec();
        let mut info = vec![0u8; 34];
        // 44100 Hz (20 bits), 2 channels, 16 bits, 441000 samples -> 10 s.
        let rate: u32 = 44_100;
        info[10] = (rate >> 12) as u8;
        info[11] = (rate >> 4) as u8;
        info[12] = ((rate & 0xF) << 4) as u8 | (1 << 1);
        info[13] = 0xF0;
        info[14..18].copy_from_slice(&441_000u32.to_be_bytes());
        d.push(0);
        d.extend_from_slice(&[0, 0, 34]);
        d.extend_from_slice(&info);
        let mut vc = 6u32.to_le_bytes().to_vec();
        vc.extend_from_slice(b"vendor");
        let comments = [
            "TITLE=Rain",
            "ARTIST=Lee",
            "ALBUM=Seasons",
            "GENRE=Ambient",
            "DATE=2022",
            "LOCATION=Jeju",
        ];
        vc.extend_from_slice(&(comments.len() as u32).to_le_bytes());
        for c in comments {
            vc.extend_from_slice(&(c.len() as u32).to_le_bytes());
            vc.extend_from_slice(c.as_bytes());
        }
        d.push(0x80 | 4);
        d.extend_from_slice(&[
            (vc.len() >> 16) as u8,
            (vc.len() >> 8) as u8,
            vc.len() as u8,
        ]);
        d.extend_from_slice(&vc);
        let m = read(&d).unwrap();
        assert_eq!(m.container, "flac");
        assert_eq!(m.title.as_ref().unwrap().at, "vorbis:TITLE");
        assert_eq!(m.artists[0].value, "Lee");
        assert_eq!(m.album.as_ref().unwrap().value, "Seasons");
        assert_eq!(m.place_name.as_ref().unwrap().value, "Jeju");
        assert_eq!(m.duration_ms.as_ref().unwrap().value, 10_000);
    }

    fn ogg_page(serial: u32, granule: u64, packets: &[&[u8]]) -> Vec<u8> {
        let mut table = Vec::new();
        let mut body = Vec::new();
        for p in packets {
            let mut n = p.len();
            while n >= 255 {
                table.push(255u8);
                n -= 255;
            }
            table.push(n as u8);
            body.extend_from_slice(p);
        }
        let mut page = b"OggS\0\0".to_vec();
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&[0u8; 8]); // sequence and CRC (not checked here)
        page.push(table.len() as u8);
        page.extend_from_slice(&table);
        page.extend_from_slice(&body);
        page
    }

    fn ogg_vorbis() -> Vec<u8> {
        let mut ident = b"\x01vorbis\0\0\0\0\x02".to_vec();
        ident.extend_from_slice(&48_000u32.to_le_bytes());
        ident.resize(30, 0);
        let mut comment = b"\x03vorbis".to_vec();
        comment.extend_from_slice(&3u32.to_le_bytes());
        comment.extend_from_slice(b"oa ");
        let items = ["TITLE=Tide", "ARTIST=Seo", "GENRE=Field Recording"];
        comment.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for c in items {
            comment.extend_from_slice(&(c.len() as u32).to_le_bytes());
            comment.extend_from_slice(c.as_bytes());
        }
        // A long padding comment so the packet spans 255-byte lacing values.
        let pad = format!("DESCRIPTION={}", "x".repeat(600));
        let mut out = ogg_page(7, 0, &[&ident]);
        let mut c2 = comment.clone();
        let n = (items.len() + 1) as u32;
        let count_at = 7 + 4 + 3;
        c2[count_at..count_at + 4].copy_from_slice(&n.to_le_bytes());
        c2.extend_from_slice(&(pad.len() as u32).to_le_bytes());
        c2.extend_from_slice(pad.as_bytes());
        out.extend(ogg_page(7, 0, &[&c2]));
        out.extend(ogg_page(7, 96_000, &[&[0u8; 10]]));
        out
    }

    #[test]
    fn media_meta_ogg_vorbis_comments() {
        let m = read(&ogg_vorbis()).unwrap();
        assert_eq!(m.container, "ogg");
        assert_eq!(m.title.as_ref().unwrap().value, "Tide");
        assert_eq!(m.artists[0].at, "vorbis:ARTIST");
        assert_eq!(m.genres[0].value, "Field Recording");
        assert_eq!(m.description.as_ref().unwrap().value.len(), 600);
        assert_eq!(m.duration_ms.as_ref().unwrap().value, 2000);
    }

    #[test]
    fn media_meta_m4a_ilst() {
        let ilst = [
            ilst_item(b"\xA9nam", "Morning Call"),
            ilst_item(b"\xA9ART", "Park Jisoo"),
            ilst_item(b"aART", "Park Jisoo"),
            ilst_item(b"\xA9alb", "Voice Notes"),
            ilst_item(b"\xA9day", "2024"),
            ilst_item(b"\xA9gen", "Podcast"),
            ilst_item(b"\xA9too", "Lavf60"),
        ]
        .concat();
        let mut meta_body = vec![0, 0, 0, 0];
        meta_body.extend(bx(b"hdlr", &[0u8; 25]));
        meta_body.extend(bx(b"ilst", &ilst));
        let moov = bx(
            b"moov",
            &[
                mvhd(3_800_000_000, 1000, 61_500),
                bx(b"udta", &bx(b"meta", &meta_body)),
            ]
            .concat(),
        );
        let mut d = bx(b"ftyp", b"M4A \0\0\0\0");
        d.extend(moov);
        let m = read(&d).unwrap();
        assert_eq!(m.container, "mp4");
        let alb = m.album.as_ref().unwrap();
        assert_eq!(alb.value, "Voice Notes");
        assert_eq!(alb.at, "mp4:moov/udta/meta/ilst/©alb");
        assert_eq!(m.artists[0].at, "mp4:moov/udta/meta/ilst/©ART");
        assert_eq!(m.album_artist.as_ref().unwrap().value, "Park Jisoo");
        assert_eq!(m.genres[0].value, "Podcast");
        assert_eq!(m.duration_ms.as_ref().unwrap().value, 61_500);
    }

    #[test]
    fn media_meta_mov_xyz_and_mvhd_time() {
        let mut xyz = (19u16).to_be_bytes().to_vec();
        xyz.extend_from_slice(&0x15C7u16.to_be_bytes());
        xyz.extend_from_slice(b"+37.5665+126.9780/");
        xyz.push(0);
        // keys-based QuickTime metadata.
        let key = |k: &str| {
            let mut b = ((k.len() + 8) as u32).to_be_bytes().to_vec();
            b.extend_from_slice(b"mdta");
            b.extend_from_slice(k.as_bytes());
            b
        };
        let mut keys = vec![0, 0, 0, 0, 0, 0, 0, 2];
        keys.extend(key("com.apple.quicktime.make"));
        keys.extend(key("com.apple.quicktime.model"));
        let ilst = [
            ilst_item(&1u32.to_be_bytes(), "Apple"),
            ilst_item(&2u32.to_be_bytes(), "iPhone 15 Pro"),
        ]
        .concat();
        let meta = bx(
            b"meta",
            &[
                bx(b"hdlr", &[0u8; 25]),
                bx(b"keys", &keys),
                bx(b"ilst", &ilst),
            ]
            .concat(),
        );
        // 2024-01-02T03:04:05Z = 1704164645 unix.
        let created = (1_704_164_645u64 + EPOCH_1904) as u32;
        let moov = bx(
            b"moov",
            &[
                mvhd(created, 600, 6000),
                bx(b"udta", &bx(b"\xA9xyz", &xyz)),
                meta,
            ]
            .concat(),
        );
        let mut d = bx(b"ftyp", b"qt  \0\0\0\0");
        d.extend(moov);
        d.extend(bx(b"mdat", &[0u8; 32]));
        let m = read(&d).unwrap();
        let c = m.captured_at.as_ref().unwrap();
        assert_eq!(c.value, "2024-01-02T03:04:05Z");
        assert_eq!(c.at, "mp4:moov/mvhd/creation_time");
        let g = m.location.as_ref().unwrap();
        assert_eq!(g.at, "mp4:moov/udta/©xyz");
        assert!((g.value.latitude - 37.5665).abs() < 1e-9);
        assert!((g.value.longitude - 126.978).abs() < 1e-9);
        assert_eq!(m.make.as_ref().unwrap().value, "Apple");
        assert_eq!(
            m.make.as_ref().unwrap().at,
            "mp4:moov/meta/keys/com.apple.quicktime.make"
        );
        assert_eq!(m.model.as_ref().unwrap().value, "iPhone 15 Pro");
        assert_eq!(m.duration_ms.as_ref().unwrap().value, 10_000);
    }

    #[test]
    fn media_meta_wav_info() {
        let mut info = b"INFO".to_vec();
        for (id, v) in [
            (b"INAM", "Interview"),
            (b"IART", "Choi"),
            (b"ICRD", "2021-07-04"),
        ] {
            let mut b = v.as_bytes().to_vec();
            b.push(0);
            info.extend_from_slice(id);
            info.extend_from_slice(&(b.len() as u32).to_le_bytes());
            info.extend_from_slice(&b);
            if b.len() % 2 == 1 {
                info.push(0);
            }
        }
        let mut fmt = vec![1, 0, 1, 0];
        fmt.extend_from_slice(&16_000u32.to_le_bytes());
        fmt.extend_from_slice(&32_000u32.to_le_bytes());
        fmt.extend_from_slice(&[2, 0, 16, 0]);
        let mut body = b"WAVE".to_vec();
        for (id, b) in [
            (b"fmt ", fmt),
            (b"LIST", info),
            (b"data", vec![0u8; 64_000]),
        ] {
            body.extend_from_slice(id);
            body.extend_from_slice(&(b.len() as u32).to_le_bytes());
            body.extend_from_slice(&b);
        }
        let mut d = b"RIFF".to_vec();
        d.extend_from_slice(&(body.len() as u32).to_le_bytes());
        d.extend_from_slice(&body);
        let m = read(&d).unwrap();
        assert_eq!(m.title.as_ref().unwrap().at, "riff:INFO/INAM");
        assert_eq!(m.artists[0].value, "Choi");
        assert_eq!(m.date.as_ref().unwrap().value, "2021-07-04");
        assert_eq!(m.duration_ms.as_ref().unwrap().value, 2000);
    }

    #[test]
    fn media_meta_iso6709_forms() {
        let g = parse_iso6709("+37.5665+126.9780+012.300/").unwrap();
        assert!((g.altitude.unwrap() - 12.3).abs() < 1e-9);
        let g = parse_iso6709("-3352.50+15112.80/").unwrap();
        assert!((g.latitude + 33.875).abs() < 1e-9);
        assert!((g.longitude - 151.21333333).abs() < 1e-6);
        assert!(parse_iso6709("hello").is_none());
        assert!(parse_iso6709("+95.0+10.0/").is_none());
    }

    #[test]
    fn media_meta_truncated_inputs_never_panic() {
        let samples = vec![
            ogg_vorbis(),
            jpeg_with(&exif_block(true)),
            jpeg_with(&exif_block(false)),
            id3_tag(
                3,
                &[
                    id3_frame_v3(b"TIT2", &utf16_bom("abc")),
                    id3_frame_v3(b"TPE1", b"\x00x"),
                ],
            ),
            id3_tag(4, &[id3_frame_v4(b"TIT2", b"\x03abc")]),
            {
                let mut d = bx(b"ftyp", b"qt  \0\0\0\0");
                d.extend(bx(
                    b"moov",
                    &[
                        mvhd(3_800_000_000, 600, 600),
                        bx(
                            b"udta",
                            &bx(
                                b"meta",
                                &[vec![0, 0, 0, 0], bx(b"ilst", &ilst_item(b"\xA9nam", "x"))]
                                    .concat(),
                            ),
                        ),
                    ]
                    .concat(),
                ));
                d
            },
        ];
        for s in &samples {
            for n in 0..=s.len() {
                let _ = read(&s[..n]);
            }
            // Corrupt every byte in turn too.
            for i in 0..s.len() {
                let mut c = s.clone();
                c[i] ^= 0xFF;
                let _ = read(&c);
            }
        }
    }

    #[test]
    fn media_meta_ifd_cycle_ends() {
        // IFD0 at 8 points its Exif IFD back at itself, and its next-IFD link too.
        let mut t = b"II".to_vec();
        t.extend_from_slice(&42u16.to_le_bytes());
        t.extend_from_slice(&8u32.to_le_bytes());
        t.extend_from_slice(&2u16.to_le_bytes());
        for (tag, v) in [(0x8769u16, 8u32), (0x8825, 8)] {
            t.extend_from_slice(&tag.to_le_bytes());
            t.extend_from_slice(&4u16.to_le_bytes());
            t.extend_from_slice(&1u32.to_le_bytes());
            t.extend_from_slice(&v.to_le_bytes());
        }
        t.extend_from_slice(&8u32.to_le_bytes());
        let start = std::time::Instant::now();
        let m = read(&jpeg_with(&t)).unwrap();
        assert!(m.is_empty());
        assert!(start.elapsed().as_secs() < 2);
    }

    #[test]
    fn media_meta_unknown_container_is_err() {
        assert!(read(b"GIF89a....").is_err());
        assert!(read(b"").is_err());
    }
}
