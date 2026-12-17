//! Units of measure, written for this engine (no outside unit library, so no licence to
//! track): what a schema's `unit` names, what a value writes beside its digits (`3 lb`,
//! `72kg`, `₩1,200`), and how one unit converts to another of the same dimension.
//!
//! * Each unit has a **dimension** (mass, length, area, volume, time, temperature, data
//!   size, speed, ratio, currency) and a factor (and for temperatures an offset) to the
//!   dimension's base unit, so `value_base = value * factor + offset`.
//! * A unit is found by its symbol (`kg`), its English names and plurals (`kilograms`),
//!   its Korean name (`킬로그램`), its UCUM code (`[lb_av]`), its QUDT unit IRI
//!   (`http://qudt.org/vocab/unit/KiloGM`) or local name, and a few UN/CEFACT codes that
//!   schema.org's `unitCode` uses (`KGM`). Single-letter spellings match only as written
//!   (`m` is a metre, `M` is nothing), longer ones in any case (`KG`).
//! * Currencies are units of their own dimension that never convert into each other:
//!   there is no exchange rate here.
//! * Converted values are rounded to 12 significant digits, so `1500 g` is `1.5 kg`, not
//!   `1.5000000000000002`.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// What a unit measures. Two units convert into each other only within one dimension
/// (and, for currencies, only when they are the same currency).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dim {
    Mass,
    Length,
    Area,
    Volume,
    Time,
    Temperature,
    Data,
    Speed,
    Ratio,
    Currency,
}

impl Dim {
    pub fn as_str(self) -> &'static str {
        match self {
            Dim::Mass => "mass",
            Dim::Length => "length",
            Dim::Area => "area",
            Dim::Volume => "volume",
            Dim::Time => "time",
            Dim::Temperature => "temperature",
            Dim::Data => "data size",
            Dim::Speed => "speed",
            Dim::Ratio => "ratio",
            Dim::Currency => "currency",
        }
    }
}

/// One unit of measure.
#[derive(Debug, PartialEq)]
pub struct Unit {
    /// The canonical symbol: `kg`, `°C`, `KiB`, `USD`.
    pub symbol: &'static str,
    pub dim: Dim,
    /// `value_base = value * factor + offset` (base units: kg, m, m², m³, s, K, B, m/s,
    /// a plain ratio; a currency is its own base).
    pub factor: f64,
    pub offset: f64,
    /// UCUM code (empty for a currency).
    pub ucum: &'static str,
    /// QUDT local name under `http://qudt.org/vocab/unit/` (or `.../currency/`).
    pub qudt: &'static str,
    /// Other spellings: names, plurals, Korean, other symbols, UN/CEFACT codes.
    pub names: &'static [&'static str],
}

impl Unit {
    /// True when a value in `self` can be written in `other`.
    pub fn converts_to(&self, other: &Unit) -> bool {
        self.dim == other.dim && (self.dim != Dim::Currency || self.symbol == other.symbol)
    }

    /// `v` in `self` written in `to`, rounded to 12 significant digits; `None` across
    /// dimensions or currencies.
    pub fn convert(&self, v: f64, to: &Unit) -> Option<f64> {
        if !self.converts_to(to) {
            return None;
        }
        if std::ptr::eq(self, to) {
            return Some(v);
        }
        let base = v * self.factor + self.offset;
        Some(round12((base - to.offset) / to.factor))
    }

    /// The unit's QUDT IRI.
    pub fn qudt_iri(&self) -> String {
        let space = if self.dim == Dim::Currency {
            "currency"
        } else {
            "unit"
        };
        format!("http://qudt.org/vocab/{space}/{}", self.qudt)
    }
}

/// `x` rounded to 12 significant digits, which hides binary floating-point noise.
pub fn round12(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    format!("{x:.11e}").parse().unwrap_or(x)
}

const fn u(
    symbol: &'static str,
    dim: Dim,
    factor: f64,
    ucum: &'static str,
    qudt: &'static str,
    names: &'static [&'static str],
) -> Unit {
    Unit {
        symbol,
        dim,
        factor,
        offset: 0.0,
        ucum,
        qudt,
        names,
    }
}

use Dim::*;

/// Every unit this engine knows.
pub static UNITS: &[Unit] = &[
    // Mass (base kg).
    u(
        "mg",
        Mass,
        1e-6,
        "mg",
        "MilliGM",
        &[
            "milligram",
            "milligrams",
            "milligramme",
            "milligrammes",
            "밀리그램",
            "MGM",
        ],
    ),
    u(
        "g",
        Mass,
        1e-3,
        "g",
        "GM",
        &["gram", "grams", "gramme", "grammes", "그램", "GRM"],
    ),
    u(
        "kg",
        Mass,
        1.0,
        "kg",
        "KiloGM",
        &[
            "kilogram",
            "kilograms",
            "kilogramme",
            "kilogrammes",
            "kilo",
            "kilos",
            "kgs",
            "킬로그램",
            "킬로",
            "KGM",
        ],
    ),
    u(
        "t",
        Mass,
        1e3,
        "t",
        "TONNE",
        &["tonne", "tonnes", "metric ton", "metric tons", "톤", "TNE"],
    ),
    u(
        "lb",
        Mass,
        0.453_592_37,
        "[lb_av]",
        "LB",
        &["lbs", "pound", "pounds", "파운드", "LBR"],
    ),
    u(
        "oz",
        Mass,
        0.028_349_523_125,
        "[oz_av]",
        "OZ",
        &["ounce", "ounces", "온스", "ONZ"],
    ),
    // Length (base m).
    u(
        "µm",
        Length,
        1e-6,
        "um",
        "MicroM",
        &[
            "μm",
            "micrometre",
            "micrometres",
            "micrometer",
            "micrometers",
            "micron",
            "microns",
            "마이크로미터",
        ],
    ),
    u(
        "mm",
        Length,
        1e-3,
        "mm",
        "MilliM",
        &[
            "millimetre",
            "millimetres",
            "millimeter",
            "millimeters",
            "밀리미터",
            "MMT",
        ],
    ),
    u(
        "cm",
        Length,
        1e-2,
        "cm",
        "CentiM",
        &[
            "centimetre",
            "centimetres",
            "centimeter",
            "centimeters",
            "센티미터",
            "센티",
            "CMT",
        ],
    ),
    u(
        "m",
        Length,
        1.0,
        "m",
        "M",
        &["metre", "metres", "meter", "meters", "미터", "MTR"],
    ),
    u(
        "km",
        Length,
        1e3,
        "km",
        "KiloM",
        &[
            "kilometre",
            "kilometres",
            "kilometer",
            "kilometers",
            "킬로미터",
            "KMT",
        ],
    ),
    u(
        "in",
        Length,
        0.0254,
        "[in_i]",
        "IN",
        &["inch", "inches", "인치", "INH"],
    ),
    u(
        "ft",
        Length,
        0.3048,
        "[ft_i]",
        "FT",
        &["foot", "feet", "피트", "FOT"],
    ),
    u(
        "yd",
        Length,
        0.9144,
        "[yd_i]",
        "YD",
        &["yard", "yards", "야드", "YRD"],
    ),
    u(
        "mi",
        Length,
        1609.344,
        "[mi_i]",
        "MI",
        &["mile", "miles", "마일", "SMI"],
    ),
    // Area (base m²).
    u(
        "mm²",
        Area,
        1e-6,
        "mm2",
        "MilliM2",
        &[
            "mm2",
            "mm^2",
            "square millimetre",
            "square millimetres",
            "square millimeter",
            "square millimeters",
            "제곱밀리미터",
        ],
    ),
    u(
        "cm²",
        Area,
        1e-4,
        "cm2",
        "CentiM2",
        &[
            "cm2",
            "cm^2",
            "square centimetre",
            "square centimetres",
            "square centimeter",
            "square centimeters",
            "제곱센티미터",
        ],
    ),
    u(
        "m²",
        Area,
        1.0,
        "m2",
        "M2",
        &[
            "m2",
            "m^2",
            "㎡",
            "sqm",
            "sq m",
            "square metre",
            "square metres",
            "square meter",
            "square meters",
            "제곱미터",
            "MTK",
        ],
    ),
    u(
        "km²",
        Area,
        1e6,
        "km2",
        "KiloM2",
        &[
            "km2",
            "km^2",
            "㎢",
            "sq km",
            "square kilometre",
            "square kilometres",
            "square kilometer",
            "square kilometers",
            "제곱킬로미터",
            "KMK",
        ],
    ),
    u(
        "ha",
        Area,
        1e4,
        "har",
        "HA",
        &["hectare", "hectares", "헥타르", "HAR"],
    ),
    u(
        "in²",
        Area,
        0.000_645_16,
        "[sin_i]",
        "IN2",
        &[
            "in2",
            "in^2",
            "sq in",
            "square inch",
            "square inches",
            "INK",
        ],
    ),
    u(
        "ft²",
        Area,
        0.092_903_04,
        "[sft_i]",
        "FT2",
        &[
            "ft2",
            "ft^2",
            "sq ft",
            "sqft",
            "square foot",
            "square feet",
            "FTK",
        ],
    ),
    u(
        "ac",
        Area,
        4_046.856_422_4,
        "[acr_us]",
        "AC",
        &["acre", "acres", "에이커", "ACR"],
    ),
    u("평", Area, 400.0 / 121.0, "", "", &["pyeong", "pyung"]),
    // Volume (base m³).
    u(
        "mL",
        Volume,
        1e-6,
        "mL",
        "MilliL",
        &[
            "ml",
            "millilitre",
            "millilitres",
            "milliliter",
            "milliliters",
            "밀리리터",
            "MLT",
        ],
    ),
    u(
        "cm³",
        Volume,
        1e-6,
        "cm3",
        "CentiM3",
        &[
            "cm3",
            "cm^3",
            "cc",
            "cubic centimetre",
            "cubic centimetres",
            "cubic centimeter",
            "cubic centimeters",
            "CMQ",
        ],
    ),
    u(
        "L",
        Volume,
        1e-3,
        "L",
        "L",
        &[
            "l", "ℓ", "litre", "litres", "liter", "liters", "리터", "LTR",
        ],
    ),
    u(
        "m³",
        Volume,
        1.0,
        "m3",
        "M3",
        &[
            "m3",
            "m^3",
            "cubic metre",
            "cubic metres",
            "cubic meter",
            "cubic meters",
            "세제곱미터",
            "입방미터",
            "MTQ",
        ],
    ),
    u(
        "gal",
        Volume,
        0.003_785_411_784,
        "[gal_us]",
        "GAL_US",
        &[
            "gallon",
            "gallons",
            "US gallon",
            "US gallons",
            "갤런",
            "GLL",
        ],
    ),
    // Time (base s).
    u(
        "ms",
        Time,
        1e-3,
        "ms",
        "MilliSEC",
        &["msec", "millisecond", "milliseconds", "밀리초"],
    ),
    u(
        "s",
        Time,
        1.0,
        "s",
        "SEC",
        &["sec", "secs", "second", "seconds", "초"],
    ),
    u(
        "min",
        Time,
        60.0,
        "min",
        "MIN",
        &["mins", "minute", "minutes", "분"],
    ),
    u(
        "h",
        Time,
        3600.0,
        "h",
        "HR",
        &["hr", "hrs", "hour", "hours", "시간", "HUR"],
    ),
    u("day", Time, 86_400.0, "d", "DAY", &["d", "days", "일"]),
    u("wk", Time, 604_800.0, "wk", "WK", &["week", "weeks", "WEE"]),
    // Temperature (base K).
    Unit {
        symbol: "°C",
        dim: Temperature,
        factor: 1.0,
        offset: 273.15,
        ucum: "Cel",
        qudt: "DEG_C",
        names: &[
            "℃",
            "°c",
            "degC",
            "deg C",
            "degree Celsius",
            "degrees Celsius",
            "celsius",
            "C",
            "섭씨",
            "CEL",
        ],
    },
    Unit {
        symbol: "°F",
        dim: Temperature,
        factor: 5.0 / 9.0,
        offset: 459.67 * 5.0 / 9.0,
        ucum: "[degF]",
        qudt: "DEG_F",
        names: &[
            "℉",
            "°f",
            "degF",
            "deg F",
            "degree Fahrenheit",
            "degrees Fahrenheit",
            "fahrenheit",
            "F",
            "화씨",
            "FAH",
        ],
    },
    u(
        "K",
        Temperature,
        1.0,
        "K",
        "K",
        &["kelvin", "kelvins", "켈빈", "KEL"],
    ),
    // Data size (base byte).
    u("B", Data, 1.0, "By", "BYTE", &["byte", "bytes", "바이트"]),
    u(
        "KB",
        Data,
        1e3,
        "kBy",
        "KiloBYTE",
        &["kB", "kilobyte", "kilobytes", "킬로바이트"],
    ),
    u(
        "MB",
        Data,
        1e6,
        "MBy",
        "MegaBYTE",
        &["megabyte", "megabytes", "메가바이트"],
    ),
    u(
        "GB",
        Data,
        1e9,
        "GBy",
        "GigaBYTE",
        &["gigabyte", "gigabytes", "기가바이트"],
    ),
    u(
        "TB",
        Data,
        1e12,
        "TBy",
        "TeraBYTE",
        &["terabyte", "terabytes", "테라바이트"],
    ),
    u(
        "KiB",
        Data,
        1024.0,
        "KiBy",
        "KibiBYTE",
        &["kibibyte", "kibibytes"],
    ),
    u(
        "MiB",
        Data,
        1_048_576.0,
        "MiBy",
        "MebiBYTE",
        &["mebibyte", "mebibytes"],
    ),
    u(
        "GiB",
        Data,
        1_073_741_824.0,
        "GiBy",
        "GibiBYTE",
        &["gibibyte", "gibibytes"],
    ),
    u(
        "TiB",
        Data,
        1_099_511_627_776.0,
        "TiBy",
        "TebiBYTE",
        &["tebibyte", "tebibytes"],
    ),
    // Speed (base m/s).
    u(
        "m/s",
        Speed,
        1.0,
        "m/s",
        "M-PER-SEC",
        &[
            "mps",
            "metre per second",
            "metres per second",
            "meter per second",
            "meters per second",
            "MTS",
        ],
    ),
    u(
        "km/h",
        Speed,
        1.0 / 3.6,
        "km/h",
        "KiloM-PER-HR",
        &[
            "kph",
            "kmh",
            "km/hr",
            "kilometre per hour",
            "kilometres per hour",
            "kilometer per hour",
            "kilometers per hour",
            "KMH",
        ],
    ),
    u(
        "mph",
        Speed,
        0.447_04,
        "[mi_i]/h",
        "MI-PER-HR",
        &["mi/h", "mile per hour", "miles per hour"],
    ),
    u(
        "kn",
        Speed,
        1852.0 / 3600.0,
        "[kn_i]",
        "KN",
        &["knot", "knots", "노트", "KNT"],
    ),
    // Ratio (base: a plain fraction).
    u(
        "%",
        Ratio,
        1e-2,
        "%",
        "PERCENT",
        &["percent", "per cent", "pct", "퍼센트"],
    ),
    u(
        "‰",
        Ratio,
        1e-3,
        "[ppth]",
        "PERMILLE",
        &["permille", "per mille", "퍼밀"],
    ),
    u("ppm", Ratio, 1e-6, "[ppm]", "PPM", &["parts per million"]),
    // Currencies: never converted into each other.
    u(
        "USD",
        Currency,
        1.0,
        "",
        "USD",
        &["$", "US$", "US dollar", "US dollars", "달러"],
    ),
    u(
        "KRW",
        Currency,
        1.0,
        "",
        "KRW",
        &["₩", "￦", "원", "won", "Korean won"],
    ),
    u(
        "EUR",
        Currency,
        1.0,
        "",
        "EUR",
        &["€", "euro", "euros", "유로"],
    ),
    u(
        "GBP",
        Currency,
        1.0,
        "",
        "GBP",
        &["£", "pound sterling", "파운드 스털링"],
    ),
    u(
        "JPY",
        Currency,
        1.0,
        "",
        "JPY",
        &["¥", "￥", "円", "yen", "엔"],
    ),
    u(
        "CNY",
        Currency,
        1.0,
        "",
        "CNY",
        &["元", "RMB", "yuan", "renminbi", "위안"],
    ),
];

struct Lookup {
    /// Every spelling as written.
    exact: HashMap<&'static str, usize>,
    /// Spellings of two or more characters, lower case; `None` when two units share one.
    folded: HashMap<String, Option<usize>>,
    /// QUDT local names.
    qudt: HashMap<&'static str, usize>,
}

fn table() -> &'static Lookup {
    static T: OnceLock<Lookup> = OnceLock::new();
    T.get_or_init(|| {
        let mut l = Lookup {
            exact: HashMap::new(),
            folded: HashMap::new(),
            qudt: HashMap::new(),
        };
        for (i, unit) in UNITS.iter().enumerate() {
            let spellings = std::iter::once(unit.symbol)
                .chain(unit.names.iter().copied())
                .chain((!unit.ucum.is_empty()).then_some(unit.ucum));
            for s in spellings {
                l.exact.entry(s).or_insert(i);
                if s.chars().count() >= 2 {
                    let f = s.to_lowercase();
                    match l.folded.get(&f) {
                        Some(Some(j)) if *j != i => {
                            l.folded.insert(f, None);
                        }
                        Some(_) => {}
                        None => {
                            l.folded.insert(f, Some(i));
                        }
                    }
                }
            }
            if !unit.qudt.is_empty() {
                l.qudt.insert(unit.qudt, i);
            }
        }
        l
    })
}

/// The unit `text` names: a symbol, a name, a UCUM code, a QUDT IRI (`unit:KiloGM` too)
/// or a QUDT local name of three or more letters. Surrounding brackets, a trailing dot,
/// `^2`/`²` and extra spaces are allowed. `None` for anything else.
pub fn lookup(text: &str) -> Option<&'static Unit> {
    // UCUM writes some codes in brackets (`[lb_av]`).
    if let Some(&i) = table().exact.get(text.trim()) {
        return Some(&UNITS[i]);
    }
    let t = text
        .trim()
        .trim_start_matches(['(', '[', '（'])
        .trim_end_matches([')', ']', '）'])
        .trim();
    let t = t
        .strip_suffix('.')
        .filter(|s| !s.is_empty())
        .unwrap_or(t)
        .trim();
    if t.is_empty() || t.chars().count() > 40 {
        return None;
    }
    let l = table();
    // An IRI or a prefixed name: the local name after the last `/`, `#` or `:`.
    if t.contains("://") || t.starts_with("unit:") || t.starts_with("cur:") {
        let local = t.rsplit(['/', '#', ':']).next().unwrap_or("");
        return l.qudt.get(local).map(|&i| &UNITS[i]);
    }
    let spaced: String;
    let t = if t.contains("  ") {
        spaced = t.split_whitespace().collect::<Vec<_>>().join(" ");
        spaced.as_str()
    } else {
        t
    };
    let i = l
        .exact
        .get(t)
        .copied()
        .or_else(|| {
            let squared = t.replace('²', "2").replace('³', "3");
            l.exact.get(squared.as_str()).copied()
        })
        .or_else(|| {
            (t.chars().count() >= 2)
                .then(|| l.folded.get(&t.to_lowercase()).copied().flatten())
                .flatten()
        })
        .or_else(|| (t.len() >= 3).then(|| l.qudt.get(t).copied()).flatten())?;
    Some(&UNITS[i])
}

/// The unit a header names in brackets: `Weight (g)` -> g, `길이(cm)` -> cm,
/// `Price [USD]` -> USD. The text inside the brackets as written, `None` when the header
/// has none.
pub fn header_unit_text(header: &str) -> Option<&str> {
    let t = header.trim();
    if !t.ends_with([')', ']', '）']) {
        return None;
    }
    let open = t.rfind(['(', '[', '（'])?;
    if open == 0 {
        return None;
    }
    let inner = t[open..]
        .trim_start_matches(['(', '[', '（'])
        .trim_end_matches([')', ']', '）'])
        .trim();
    (!inner.is_empty()).then_some(inner)
}

/// The known unit a header names in brackets (see [`header_unit_text`]).
pub fn header_unit(header: &str) -> Option<&'static Unit> {
    header_unit_text(header).and_then(lookup)
}

/// A number as written with its unit: `3 lb`, `72kg`, `-40 °F`, `₩1,200`, `USD 5`.
#[derive(Debug, Clone, PartialEq)]
pub struct Measure<'a> {
    pub value: f64,
    /// The unit text beside the digits as written (`lb`, `₩`), `None` for a bare number.
    pub unit: Option<&'a str>,
}

/// Reads `s` as a number with at most one unit before or after it. `decimal_comma`
/// settles `1,200` as in [`crate::pipeline::schema_driven::read_number`]. `None` when
/// `s` holds no number at its start or after a unit, or holds two numbers (`5 ft 3 in`
/// reads as `5` with the unit `ft 3 in`, which names no unit).
pub fn read_measure(s: &str, decimal_comma: bool) -> Option<Measure<'_>> {
    let mut t = s.trim();
    let mut negative = false;
    // `(20)` is -20 in accounts.
    if let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        if inner.trim_start().starts_with(|c: char| c.is_ascii_digit()) {
            t = inner.trim();
            negative = true;
        }
    }
    let starts_number = |i: usize| {
        let rest = &t[i..];
        let mut cs = rest.chars();
        match cs.next() {
            Some(c) if c.is_ascii_digit() => true,
            Some('.') => cs.next().is_some_and(|c| c.is_ascii_digit()),
            Some('-' | '+' | '−') => {
                let mut cs2 = cs.clone();
                matches!(cs2.next(), Some(c) if c.is_ascii_digit() || c == '.')
            }
            _ => false,
        }
    };
    let start = t
        .char_indices()
        .map(|(i, _)| i)
        .find(|&i| starts_number(i))?;
    let prefix = t[..start].trim();
    let rest = &t[start..];
    // Sign, digits with grouping marks, then an exponent only when digits follow it.
    let bytes = rest.as_bytes();
    let mut end = 0;
    let mut sign = 1.0;
    if rest.starts_with('−') {
        sign = -1.0;
        end = '−'.len_utf8();
    } else if bytes[0] == b'-' || bytes[0] == b'+' {
        if bytes[0] == b'-' {
            sign = -1.0;
        }
        end = 1;
    }
    let digits_from = end;
    while end < bytes.len() && (bytes[end].is_ascii_digit() || matches!(bytes[end], b'.' | b',')) {
        end += 1;
    }
    // A trailing mark is punctuation, not part of the number (`3 kg.` is read below).
    while end > digits_from && matches!(bytes[end - 1], b'.' | b',') {
        end -= 1;
    }
    if end < bytes.len() && matches!(bytes[end], b'e' | b'E') {
        let mut k = end + 1;
        if k < bytes.len() && matches!(bytes[k], b'+' | b'-') {
            k += 1;
        }
        let d = k;
        while k < bytes.len() && bytes[k].is_ascii_digit() {
            k += 1;
        }
        if k > d {
            end = k;
        }
    }
    let number = &rest[digits_from..end];
    let (n, _) = crate::pipeline::schema_driven::read_number(number, decimal_comma)?;
    let suffix = rest[end..].trim();
    let suffix = suffix.strip_suffix('.').unwrap_or(suffix).trim();
    let unit = match (prefix.is_empty(), suffix.is_empty()) {
        (true, true) => None,
        (false, true) => Some(prefix),
        (true, false) => Some(suffix),
        // A unit on both sides (`US$ 5 USD`, `~3 kg`): written as a whole, it names none.
        (false, false) => Some(s.trim()),
    };
    let value = n * sign * if negative { -1.0 } else { 1.0 };
    Some(Measure { value, unit })
}

/// What [`check`] makes of a value for a property that declares a unit.
#[derive(Debug, Clone, PartialEq)]
pub enum Check {
    /// No unit is written and none is given around the value, or the value holds no
    /// number: the declared type decides, as before.
    Pass,
    /// The value in the declared unit (unchanged when it was written in it).
    Value { value: f64, from: &'static str },
    /// A unit of another dimension or currency, or one this engine does not know: the
    /// value is held, never stored as if it were in the declared unit.
    Mismatch { written: String, unit: String },
}

/// Reads `v` against `declared`. `context` is the unit a header or a table title gives
/// the value when it writes none of its own (`Weight (g)`, `(단위: g)`).
pub fn check(v: &Value, context: Option<&str>, declared: &'static Unit) -> Check {
    let in_unit = |value: f64, unit_text: &str, written: String| -> Check {
        match lookup(unit_text) {
            Some(from) => match from.convert(value, declared) {
                Some(value) => Check::Value {
                    value,
                    from: from.symbol,
                },
                None => Check::Mismatch {
                    written,
                    unit: from.symbol.to_string(),
                },
            },
            None => Check::Mismatch {
                written,
                unit: unit_text.trim().to_string(),
            },
        }
    };
    match v {
        Value::Number(n) => match (n.as_f64(), context) {
            (Some(f), Some(c)) => in_unit(f, c, n.to_string()),
            _ => Check::Pass,
        },
        Value::String(s) => {
            let Some(m) = read_measure(s, false) else {
                return Check::Pass;
            };
            match (m.unit, context) {
                (Some(u), _) => in_unit(m.value, u, s.trim().to_string()),
                (None, Some(c)) => in_unit(m.value, c, s.trim().to_string()),
                (None, None) => Check::Pass,
            }
        }
        _ => Check::Pass,
    }
}

/// Values of one type and property read in one unit, counted: `(type, property, written
/// unit, declared unit, held)`.
pub type Counts = std::collections::BTreeMap<(String, String, String, &'static str, bool), usize>;

/// One English `meta.warnings` line per count, each also logged: `Parcel.weight: 2
/// value(s) converted from lb to kg`, `Parcel.weight: 1 value(s) in m held (declared unit
/// kg)`. Values themselves are never quoted.
pub fn count_lines(counts: Counts) -> Vec<String> {
    counts
        .into_iter()
        .map(|((ty, prop, from, to, held), n)| {
            if held {
                tracing::info!(ty = %ty, property = %prop, unit = %from, declared = to, count = n, "values in another unit held as schema_violation");
                format!("{ty}.{prop}: {n} value(s) in {from} held (declared unit {to})")
            } else {
                tracing::info!(ty = %ty, property = %prop, from = %from, to, count = n, "values converted to the declared unit");
                format!("{ty}.{prop}: {n} value(s) converted from {from} to {to}")
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sym(t: &str) -> Option<&'static str> {
        lookup(t).map(|u| u.symbol)
    }

    #[test]
    fn units_are_found_by_symbol_name_korean_ucum_and_qudt() {
        for (t, want) in [
            ("kg", "kg"),
            ("KG", "kg"),
            ("kilograms", "kg"),
            ("킬로그램", "kg"),
            ("http://qudt.org/vocab/unit/KiloGM", "kg"),
            ("unit:KiloGM", "kg"),
            ("KiloGM", "kg"),
            ("KGM", "kg"),
            ("[lb_av]", "lb"),
            ("lbs", "lb"),
            ("그램", "g"),
            ("톤", "t"),
            ("미터", "m"),
            ("센티미터", "cm"),
            ("리터", "L"),
            ("초", "s"),
            ("분", "min"),
            ("시간", "h"),
            ("m²", "m²"),
            ("m^2", "m²"),
            ("㎡", "m²"),
            ("m3", "m³"),
            ("℃", "°C"),
            ("Cel", "°C"),
            ("[degF]", "°F"),
            ("http://qudt.org/vocab/unit/DEG_F", "°F"),
            ("KiB", "KiB"),
            ("MiBy", "MiB"),
            ("km/h", "km/h"),
            ("%", "%"),
            ("percent", "%"),
            ("₩", "KRW"),
            ("원", "KRW"),
            ("$", "USD"),
            ("http://qudt.org/vocab/unit/USD", "USD"),
            ("http://qudt.org/vocab/currency/USD", "USD"),
            ("(g)", "g"),
        ] {
            assert_eq!(sym(t), Some(want), "{t}");
        }
    }

    #[test]
    fn single_letters_match_only_as_written_and_unknowns_are_none() {
        assert_eq!(sym("m"), Some("m"));
        assert_eq!(sym("M"), None);
        assert_eq!(sym("k"), None);
        assert_eq!(sym("T"), None);
        assert_eq!(
            sym("ton"),
            None,
            "short and long tons differ; never guessed"
        );
        assert_eq!(sym("widgets"), None);
        assert_eq!(sym("천원"), None);
        assert_eq!(sym(""), None);
    }

    #[test]
    fn conversions_round_to_twelve_digits() {
        let (g, kg, lb) = (
            lookup("g").unwrap(),
            lookup("kg").unwrap(),
            lookup("lb").unwrap(),
        );
        assert_eq!(g.convert(1500.0, kg), Some(1.5));
        assert_eq!(lb.convert(3.0, kg), Some(1.36077711));
        assert_eq!(lookup("t").unwrap().convert(1.5, kg), Some(1500.0));
        let (cm, m) = (lookup("cm").unwrap(), lookup("m").unwrap());
        assert_eq!(cm.convert(120.0, m), Some(1.2));
        assert_eq!(lookup("in").unwrap().convert(1.0, cm), Some(2.54));
        assert_eq!(
            lookup("mi").unwrap().convert(1.0, lookup("km").unwrap()),
            Some(1.609344)
        );
        assert_eq!(
            lookup("ft²").unwrap().convert(1.0, lookup("m²").unwrap()),
            Some(0.09290304)
        );
        assert_eq!(
            lookup("gal").unwrap().convert(1.0, lookup("L").unwrap()),
            Some(3.785411784)
        );
        assert_eq!(
            lookup("h").unwrap().convert(1.5, lookup("min").unwrap()),
            Some(90.0)
        );
        assert_eq!(
            lookup("day").unwrap().convert(1.0, lookup("s").unwrap()),
            Some(86400.0)
        );
        assert_eq!(
            lookup("GiB").unwrap().convert(1.0, lookup("MB").unwrap()),
            Some(1073.741824)
        );
        assert_eq!(
            lookup("km/h")
                .unwrap()
                .convert(36.0, lookup("m/s").unwrap()),
            Some(10.0)
        );
        assert_eq!(
            lookup("%").unwrap().convert(50.0, lookup("‰").unwrap()),
            Some(500.0)
        );
        assert_eq!(g.convert(1.0, m), None);
    }

    #[test]
    fn temperatures_convert_with_their_offsets() {
        let (c, f, k) = (
            lookup("°C").unwrap(),
            lookup("°F").unwrap(),
            lookup("K").unwrap(),
        );
        assert_eq!(f.convert(212.0, c), Some(100.0));
        assert_eq!(f.convert(-40.0, c), Some(-40.0));
        assert_eq!(f.convert(98.6, c), Some(37.0));
        assert_eq!(c.convert(0.0, k), Some(273.15));
        assert_eq!(k.convert(0.0, f), Some(-459.67));
    }

    #[test]
    fn currencies_never_convert_into_each_other() {
        let (usd, krw) = (lookup("USD").unwrap(), lookup("KRW").unwrap());
        assert_eq!(usd.convert(5.0, krw), None);
        assert_eq!(lookup("$").unwrap().convert(5.0, usd), Some(5.0));
        assert_eq!(usd.qudt_iri(), "http://qudt.org/vocab/currency/USD");
        assert_eq!(
            lookup("kg").unwrap().qudt_iri(),
            "http://qudt.org/vocab/unit/KiloGM"
        );
    }

    #[test]
    fn measures_read_with_the_unit_on_either_side() {
        let m = |s| read_measure(s, false).map(|m| (m.value, m.unit.map(str::to_string)));
        assert_eq!(m("3 lb"), Some((3.0, Some("lb".into()))));
        assert_eq!(m("72kg"), Some((72.0, Some("kg".into()))));
        assert_eq!(m("1.5 t"), Some((1.5, Some("t".into()))));
        assert_eq!(m("3,200 g"), Some((3200.0, Some("g".into()))));
        assert_eq!(m("-40 °F"), Some((-40.0, Some("°F".into()))));
        assert_eq!(m("₩1,200"), Some((1200.0, Some("₩".into()))));
        assert_eq!(m("USD 5"), Some((5.0, Some("USD".into()))));
        assert_eq!(m("1.5e3 g"), Some((1500.0, Some("g".into()))));
        assert_eq!(m("72 kg."), Some((72.0, Some("kg".into()))));
        assert_eq!(m("1500"), Some((1500.0, None)));
        assert_eq!(m("(20)"), Some((-20.0, None)));
        assert_eq!(m("~3 kg"), Some((3.0, Some("~3 kg".into()))));
        assert_eq!(m("n/a"), None);
    }

    #[test]
    fn check_converts_holds_or_passes() {
        let kg = lookup("kg").unwrap();
        assert_eq!(
            check(&json!("3 lb"), None, kg),
            Check::Value {
                value: 1.36077711,
                from: "lb"
            }
        );
        assert_eq!(
            check(&json!("1500"), Some("g"), kg),
            Check::Value {
                value: 1.5,
                from: "g"
            }
        );
        assert_eq!(
            check(&json!(1500), Some("g"), kg),
            Check::Value {
                value: 1.5,
                from: "g"
            }
        );
        // A unit written in the cell wins over the header's.
        assert_eq!(
            check(&json!("72 kg"), Some("g"), kg),
            Check::Value {
                value: 72.0,
                from: "kg"
            }
        );
        assert_eq!(check(&json!("72"), None, kg), Check::Pass);
        assert_eq!(check(&json!("heavy"), None, kg), Check::Pass);
        assert_eq!(
            check(&json!("2 m"), None, kg),
            Check::Mismatch {
                written: "2 m".into(),
                unit: "m".into()
            }
        );
        assert_eq!(
            check(&json!("3 stone"), None, kg),
            Check::Mismatch {
                written: "3 stone".into(),
                unit: "stone".into()
            }
        );
        let krw = lookup("KRW").unwrap();
        assert_eq!(
            check(&json!("$5"), None, krw),
            Check::Mismatch {
                written: "$5".into(),
                unit: "USD".into()
            }
        );
        assert_eq!(
            check(&json!("1,200,000원"), None, krw),
            Check::Value {
                value: 1_200_000.0,
                from: "KRW"
            }
        );
    }
}
