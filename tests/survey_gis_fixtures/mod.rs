//! Byte builders for dBase, Shapefile, SPSS and Stata test files, written by hand from
//! the published file layouts so no third-party sample (or its license) is needed.
//! Every value a test expects is a literal passed in here.
#![allow(dead_code)]

// ---------------------------------------------------------------------------------------
// dBase
// ---------------------------------------------------------------------------------------

/// A dBase field: name, type, length, decimal count.
pub type Field<'a> = (&'a str, u8, u8, u8);

/// A dBase III table. Each row is `(deleted, cells)`, cells as raw bytes: text is
/// left-justified and numbers right-justified to the field length, an `I` field takes
/// the decimal text of an `i32`. `ldid` is the language driver byte.
pub fn dbf(fields: &[Field<'_>], rows: &[(bool, Vec<Vec<u8>>)], ldid: u8, version: u8) -> Vec<u8> {
    let record_len: usize = 1 + fields.iter().map(|f| f.2 as usize).sum::<usize>();
    let header_len = 32 + 32 * fields.len() + 1;
    let mut out = vec![version, 126, 12, 18];
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(&(record_len as u16).to_le_bytes());
    out.extend_from_slice(&[0u8; 17]);
    out.push(ldid);
    out.extend_from_slice(&[0, 0]);
    for (name, ty, len, dec) in fields {
        let mut n = [0u8; 11];
        n[..name.len()].copy_from_slice(name.as_bytes());
        out.extend_from_slice(&n);
        out.push(*ty);
        out.extend_from_slice(&[0; 4]);
        out.push(*len);
        out.push(*dec);
        out.extend_from_slice(&[0; 14]);
    }
    out.push(0x0D);
    for (deleted, cells) in rows {
        out.push(if *deleted { b'*' } else { b' ' });
        for ((_, ty, len, _), cell) in fields.iter().zip(cells) {
            let len = *len as usize;
            let mut b = match ty {
                b'I' => {
                    let n: i32 = std::str::from_utf8(cell)
                        .unwrap()
                        .trim()
                        .parse()
                        .unwrap_or(0);
                    n.to_le_bytes().to_vec()
                }
                b'N' | b'F' => {
                    let mut v = vec![b' '; len.saturating_sub(cell.len())];
                    v.extend_from_slice(cell);
                    v
                }
                _ => cell.clone(),
            };
            b.resize(len, b' ');
            out.extend_from_slice(&b);
        }
    }
    out.push(0x1A);
    out
}

pub fn t(s: &str) -> Vec<u8> {
    s.as_bytes().to_vec()
}

// ---------------------------------------------------------------------------------------
// Shapefile
// ---------------------------------------------------------------------------------------

pub enum Shape {
    Null,
    Point(f64, f64),
    PointZ(f64, f64, f64, f64),
    MultiPoint(Vec<(f64, f64)>),
    PolyLine(Vec<Vec<(f64, f64)>>),
    Polygon(Vec<Vec<(f64, f64)>>),
}

fn bbox_of(points: &[(f64, f64)]) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for &(x, y) in points {
        b[0] = b[0].min(x);
        b[1] = b[1].min(y);
        b[2] = b[2].max(x);
        b[3] = b[3].max(y);
    }
    b
}

fn content(s: &Shape) -> Vec<u8> {
    let mut c = Vec::new();
    let f = |c: &mut Vec<u8>, v: f64| c.extend_from_slice(&v.to_le_bytes());
    match s {
        Shape::Null => c.extend_from_slice(&0i32.to_le_bytes()),
        Shape::Point(x, y) => {
            c.extend_from_slice(&1i32.to_le_bytes());
            f(&mut c, *x);
            f(&mut c, *y);
        }
        Shape::PointZ(x, y, z, m) => {
            c.extend_from_slice(&11i32.to_le_bytes());
            for v in [x, y, z, m] {
                f(&mut c, *v);
            }
        }
        Shape::MultiPoint(pts) => {
            c.extend_from_slice(&8i32.to_le_bytes());
            for v in bbox_of(pts) {
                f(&mut c, v);
            }
            c.extend_from_slice(&(pts.len() as i32).to_le_bytes());
            for (x, y) in pts {
                f(&mut c, *x);
                f(&mut c, *y);
            }
        }
        Shape::PolyLine(parts) | Shape::Polygon(parts) => {
            let ty = if matches!(s, Shape::PolyLine(_)) {
                3i32
            } else {
                5
            };
            c.extend_from_slice(&ty.to_le_bytes());
            let all: Vec<(f64, f64)> = parts.iter().flatten().copied().collect();
            for v in bbox_of(&all) {
                f(&mut c, v);
            }
            c.extend_from_slice(&(parts.len() as i32).to_le_bytes());
            c.extend_from_slice(&(all.len() as i32).to_le_bytes());
            let mut at = 0i32;
            for p in parts {
                c.extend_from_slice(&at.to_le_bytes());
                at += p.len() as i32;
            }
            for (x, y) in all {
                f(&mut c, x);
                f(&mut c, y);
            }
        }
    }
    c
}

fn shp_header(ty: i32, words: usize) -> Vec<u8> {
    let mut h = Vec::with_capacity(100);
    h.extend_from_slice(&9994i32.to_be_bytes());
    h.extend_from_slice(&[0; 20]);
    h.extend_from_slice(&(words as i32).to_be_bytes());
    h.extend_from_slice(&1000i32.to_le_bytes());
    h.extend_from_slice(&ty.to_le_bytes());
    for _ in 0..8 {
        h.extend_from_slice(&0f64.to_le_bytes());
    }
    h
}

/// A `.shp` and its `.shx` of `shapes`, the layer of shape type `ty`.
pub fn shapefile(ty: i32, shapes: &[Shape]) -> (Vec<u8>, Vec<u8>) {
    let mut body = Vec::new();
    let mut index = Vec::new();
    for (k, s) in shapes.iter().enumerate() {
        let c = content(s);
        let offset = (100 + body.len()) / 2;
        index.extend_from_slice(&(offset as i32).to_be_bytes());
        index.extend_from_slice(&((c.len() / 2) as i32).to_be_bytes());
        body.extend_from_slice(&(k as i32 + 1).to_be_bytes());
        body.extend_from_slice(&((c.len() / 2) as i32).to_be_bytes());
        body.extend_from_slice(&c);
    }
    let mut shp = shp_header(ty, (100 + body.len()) / 2);
    shp.extend_from_slice(&body);
    let mut shx = shp_header(ty, (100 + index.len()) / 2);
    shx.extend_from_slice(&index);
    (shp, shx)
}

pub const WGS84_PRJ: &str = r#"GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]"#;

/// A ZIP of `(name, bytes)` entries, stored.
pub fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, data) in entries {
        w.start_file(*name, opts).unwrap();
        w.write_all(data).unwrap();
    }
    w.finish().unwrap().into_inner()
}

// ---------------------------------------------------------------------------------------
// SPSS
// ---------------------------------------------------------------------------------------

/// Value labels: the indexes of the variables they apply to, then `(code, label)` pairs.
pub type ValueLabels<'a> = (Vec<usize>, Vec<(f64, &'a str)>);

pub struct SavVar<'a> {
    pub name: &'a str,
    /// 0 for a number, else the string width.
    pub width: usize,
    pub label: Option<&'a str>,
    /// Print format: `(type << 16) | (width << 8) | decimals` (5 = F, 20 = DATE).
    pub print: i32,
    /// Discrete user-missing values (numbers only here).
    pub missing: Vec<f64>,
}

pub enum SavVal<'a> {
    N(f64),
    S(&'a str),
    Sysmis,
}

pub const F8_0: i32 = 5 << 16 | 8 << 8;
pub const F8_2: i32 = 5 << 16 | 8 << 8 | 2;
pub const DATE11: i32 = 20 << 16 | 11 << 8;
pub const A8: i32 = 1 << 16 | 8 << 8;

fn slots(v: &SavVar<'_>) -> usize {
    if v.width == 0 {
        1
    } else {
        v.width.div_ceil(8)
    }
}

/// An SPSS system file. `labels` gives value labels as `(variable indexes, [(code,
/// label)])`; `long_names` maps a short name to its long one (record 7.13).
pub fn sav(
    vars: &[SavVar<'_>],
    labels: &[ValueLabels<'_>],
    long_names: &[(&str, &str)],
    cases: &[Vec<SavVal<'_>>],
    compressed: bool,
) -> Vec<u8> {
    let i = |o: &mut Vec<u8>, v: i32| o.extend_from_slice(&v.to_le_bytes());
    let total_slots: usize = vars.iter().map(slots).sum();
    let mut o = Vec::new();
    o.extend_from_slice(b"$FL2");
    let mut prod = b"@(#) SPSS DATA FILE survey_gis test".to_vec();
    prod.resize(60, b' ');
    o.extend_from_slice(&prod);
    i(&mut o, 2);
    i(&mut o, total_slots as i32);
    i(&mut o, compressed as i32);
    i(&mut o, 0);
    i(&mut o, cases.len() as i32);
    o.extend_from_slice(&100f64.to_le_bytes());
    o.extend_from_slice(b"18 Dec 26");
    o.extend_from_slice(b"09:00:00");
    o.extend_from_slice(&[b' '; 64]);
    o.extend_from_slice(&[0; 3]);
    assert_eq!(o.len(), 176);
    let mut slot_of = Vec::new();
    let mut slot = 0usize;
    for v in vars {
        slot_of.push(slot);
        i(&mut o, 2);
        i(&mut o, v.width as i32);
        i(&mut o, v.label.is_some() as i32);
        i(&mut o, v.missing.len() as i32);
        i(&mut o, v.print);
        i(&mut o, v.print);
        let mut n = v.name.as_bytes().to_vec();
        n.resize(8, b' ');
        o.extend_from_slice(&n[..8]);
        if let Some(l) = v.label {
            i(&mut o, l.len() as i32);
            let mut b = l.as_bytes().to_vec();
            b.resize(l.len().div_ceil(4) * 4, b' ');
            o.extend_from_slice(&b);
        }
        for m in &v.missing {
            o.extend_from_slice(&m.to_le_bytes());
        }
        for _ in 1..slots(v) {
            i(&mut o, 2);
            i(&mut o, -1);
            for _ in 0..4 {
                i(&mut o, 0);
            }
            o.extend_from_slice(&[b' '; 8]);
        }
        slot += slots(v);
    }
    for (idx, pairs) in labels {
        i(&mut o, 3);
        i(&mut o, pairs.len() as i32);
        for (code, label) in pairs {
            o.extend_from_slice(&code.to_le_bytes());
            o.push(label.len() as u8);
            let mut b = label.as_bytes().to_vec();
            b.resize((label.len() + 1).div_ceil(8) * 8 - 1, b' ');
            o.extend_from_slice(&b);
        }
        i(&mut o, 4);
        i(&mut o, idx.len() as i32);
        for &k in idx {
            i(&mut o, slot_of[k] as i32 + 1);
        }
    }
    // 7.3: machine integer info, character code 65001 (UTF-8).
    i(&mut o, 7);
    i(&mut o, 3);
    i(&mut o, 4);
    i(&mut o, 8);
    for v in [1, 0, 0, -1, 1, 1, 2, 65001] {
        i(&mut o, v);
    }
    if !long_names.is_empty() {
        let text = long_names
            .iter()
            .map(|(s, l)| format!("{s}={l}"))
            .collect::<Vec<_>>()
            .join("\t");
        i(&mut o, 7);
        i(&mut o, 13);
        i(&mut o, 1);
        i(&mut o, text.len() as i32);
        o.extend_from_slice(text.as_bytes());
    }
    // 7.20: the encoding.
    i(&mut o, 7);
    i(&mut o, 20);
    i(&mut o, 1);
    i(&mut o, 5);
    o.extend_from_slice(b"UTF-8");
    i(&mut o, 999);
    i(&mut o, 0);
    // Cases.
    let mut raw: Vec<Option<[u8; 8]>> = Vec::new(); // None = sysmis
    let mut kinds: Vec<u8> = Vec::new(); // 0 number, 1 string chunk
    for case in cases {
        for (v, val) in vars.iter().zip(case) {
            match (v.width, val) {
                (0, SavVal::N(x)) => {
                    raw.push(Some(x.to_le_bytes()));
                    kinds.push(0);
                }
                (0, _) => {
                    raw.push(None);
                    kinds.push(0);
                }
                (w, val) => {
                    let s = match val {
                        SavVal::S(s) => *s,
                        _ => "",
                    };
                    let mut b = s.as_bytes().to_vec();
                    b.resize(w.div_ceil(8) * 8, b' ');
                    for chunk in b.chunks(8) {
                        raw.push(Some(chunk.try_into().unwrap()));
                        kinds.push(1);
                    }
                }
            }
        }
    }
    if !compressed {
        for r in raw {
            o.extend_from_slice(&r.unwrap_or((-f64::MAX).to_le_bytes()));
        }
        return o;
    }
    o.extend_from_slice(&bytecode(&raw, &kinds, true));
    o
}

const BLANK: [u8; 8] = *b"        ";

/// Bytecode-compressed slots: small integers as codes, sysmis 255, blank strings 254,
/// the rest raw (253) after their block of eight codes; 252 ends the data.
pub fn bytecode(raw: &[Option<[u8; 8]>], kinds: &[u8], end: bool) -> Vec<u8> {
    let mut codes: Vec<u8> = Vec::new();
    let mut data: Vec<[u8; 8]> = Vec::new();
    let mut out = Vec::new();
    let flush = |codes: &mut Vec<u8>, data: &mut Vec<[u8; 8]>, out: &mut Vec<u8>| {
        codes.resize(8, 0);
        out.extend_from_slice(codes);
        for d in data.iter() {
            out.extend_from_slice(d);
        }
        codes.clear();
        data.clear();
    };
    for (r, k) in raw.iter().zip(kinds) {
        let code = match (r, k) {
            (None, _) => 255,
            (Some(BLANK), 1) => 254,
            (Some(b), 0) => {
                let x = f64::from_le_bytes(*b);
                if x.fract() == 0.0 && (-99.0..=151.0).contains(&x) {
                    (x + 100.0) as u8
                } else {
                    data.push(*b);
                    253
                }
            }
            (Some(b), _) => {
                data.push(*b);
                253
            }
        };
        codes.push(code);
        if codes.len() == 8 {
            flush(&mut codes, &mut data, &mut out);
        }
    }
    if end {
        codes.push(252);
    }
    if !codes.is_empty() {
        flush(&mut codes, &mut data, &mut out);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Stata
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum DtaTy {
    Byte,
    Int,
    Long,
    Float,
    Double,
    Str(usize),
}

pub struct DtaVar<'a> {
    pub name: &'a str,
    pub ty: DtaTy,
    pub format: &'a str,
    pub value_label: &'a str,
    pub label: &'a str,
}

pub enum DtaVal<'a> {
    I(i64),
    F(f64),
    S(&'a str),
    /// `.` (0) or `.a` to `.z` (1 to 26).
    Missing(u8),
}

fn fixed(s: &str, w: usize) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    b.resize(w, 0);
    b
}

fn value_bytes(ty: DtaTy, v: &DtaVal<'_>) -> Vec<u8> {
    match (ty, v) {
        (DtaTy::Byte, DtaVal::I(n)) => vec![*n as i8 as u8],
        (DtaTy::Byte, DtaVal::Missing(k)) => vec![101 + k],
        (DtaTy::Int, DtaVal::I(n)) => (*n as i16).to_le_bytes().to_vec(),
        (DtaTy::Int, DtaVal::Missing(k)) => (32_741 + *k as i16).to_le_bytes().to_vec(),
        (DtaTy::Long, DtaVal::I(n)) => (*n as i32).to_le_bytes().to_vec(),
        (DtaTy::Long, DtaVal::Missing(k)) => (2_147_483_621 + *k as i32).to_le_bytes().to_vec(),
        (DtaTy::Float, DtaVal::F(x)) => (*x as f32).to_le_bytes().to_vec(),
        (DtaTy::Float, DtaVal::Missing(k)) => {
            (0x7F00_0000u32 + 0x800 * *k as u32).to_le_bytes().to_vec()
        }
        (DtaTy::Double, DtaVal::F(x)) => x.to_le_bytes().to_vec(),
        (DtaTy::Double, DtaVal::I(n)) => (*n as f64).to_le_bytes().to_vec(),
        (DtaTy::Double, DtaVal::Missing(k)) => (0x7FE0_0000_0000_0000u64
            + 0x10_0000_0000 * *k as u64)
            .to_le_bytes()
            .to_vec(),
        (DtaTy::Str(w), DtaVal::S(s)) => fixed(s, w),
        (DtaTy::Str(w), _) => vec![0; w],
        (t, _) => panic!("value does not fit {:?}", std::mem::discriminant(&t)),
    }
}

/// A value label table: n, text length, offsets, values, texts.
fn label_table(pairs: &[(i32, &str)]) -> Vec<u8> {
    let mut txt = Vec::new();
    let mut offs = Vec::new();
    for (_, l) in pairs {
        offs.push(txt.len() as i32);
        txt.extend_from_slice(l.as_bytes());
        txt.push(0);
    }
    let mut t = Vec::new();
    t.extend_from_slice(&(pairs.len() as i32).to_le_bytes());
    t.extend_from_slice(&(txt.len() as i32).to_le_bytes());
    for o in offs {
        t.extend_from_slice(&o.to_le_bytes());
    }
    for (v, _) in pairs {
        t.extend_from_slice(&v.to_le_bytes());
    }
    t.extend_from_slice(&txt);
    t
}

/// A Stata dataset in `format` (114, 115, 117, 118 or 119), little-endian.
pub fn dta(
    format: u16,
    vars: &[DtaVar<'_>],
    labels: &[(&str, Vec<(i32, &str)>)],
    rows: &[Vec<DtaVal<'_>>],
) -> Vec<u8> {
    let n = vars.len();
    let mut data = Vec::new();
    for r in rows {
        for (v, val) in vars.iter().zip(r) {
            data.extend_from_slice(&value_bytes(v.ty, val));
        }
    }
    let mut o = Vec::new();
    if format <= 115 {
        o.extend_from_slice(&[format as u8, 2, 1, 0]);
        o.extend_from_slice(&(n as u16).to_le_bytes());
        o.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        o.extend_from_slice(&fixed("survey_gis test", 81));
        o.extend_from_slice(&fixed("18 Dec 2026 09:00", 18));
        for v in vars {
            o.push(match v.ty {
                DtaTy::Str(w) => w as u8,
                DtaTy::Byte => 251,
                DtaTy::Int => 252,
                DtaTy::Long => 253,
                DtaTy::Float => 254,
                DtaTy::Double => 255,
            });
        }
        for v in vars {
            o.extend_from_slice(&fixed(v.name, 33));
        }
        o.extend_from_slice(&vec![0; (n + 1) * 2]);
        for v in vars {
            o.extend_from_slice(&fixed(v.format, 49));
        }
        for v in vars {
            o.extend_from_slice(&fixed(v.value_label, 33));
        }
        for v in vars {
            o.extend_from_slice(&fixed(v.label, 81));
        }
        o.push(0);
        o.extend_from_slice(&0i32.to_le_bytes());
        o.extend_from_slice(&data);
        for (name, pairs) in labels {
            let t = label_table(pairs);
            o.extend_from_slice(&(t.len() as i32).to_le_bytes());
            o.extend_from_slice(&fixed(name, 33));
            o.extend_from_slice(&[0; 3]);
            o.extend_from_slice(&t);
        }
        return o;
    }
    let (nw, fw, lw) = if format == 117 {
        (33, 49, 81)
    } else {
        (129, 57, 321)
    };
    o.extend_from_slice(b"<stata_dta><header><release>");
    o.extend_from_slice(format.to_string().as_bytes());
    o.extend_from_slice(b"</release><byteorder>LSF</byteorder><K>");
    if format == 119 {
        o.extend_from_slice(&(n as u32).to_le_bytes());
    } else {
        o.extend_from_slice(&(n as u16).to_le_bytes());
    }
    o.extend_from_slice(b"</K><N>");
    if format == 117 {
        o.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    } else {
        o.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    }
    o.extend_from_slice(b"</N><label>");
    let label = b"survey_gis test";
    if format == 117 {
        o.push(label.len() as u8);
    } else {
        o.extend_from_slice(&(label.len() as u16).to_le_bytes());
    }
    o.extend_from_slice(label);
    o.extend_from_slice(b"</label><timestamp>");
    o.push(17);
    o.extend_from_slice(b"18 Dec 2026 09:00");
    o.extend_from_slice(b"</timestamp></header><map>");
    o.extend_from_slice(&[0; 14 * 8]);
    o.extend_from_slice(b"</map><variable_types>");
    for v in vars {
        let code: u16 = match v.ty {
            DtaTy::Str(w) => w as u16,
            DtaTy::Double => 65526,
            DtaTy::Float => 65527,
            DtaTy::Long => 65528,
            DtaTy::Int => 65529,
            DtaTy::Byte => 65530,
        };
        o.extend_from_slice(&code.to_le_bytes());
    }
    o.extend_from_slice(b"</variable_types><varnames>");
    for v in vars {
        o.extend_from_slice(&fixed(v.name, nw));
    }
    o.extend_from_slice(b"</varnames><sortlist>");
    o.extend_from_slice(&vec![0; (n + 1) * if format == 119 { 4 } else { 2 }]);
    o.extend_from_slice(b"</sortlist><formats>");
    for v in vars {
        o.extend_from_slice(&fixed(v.format, fw));
    }
    o.extend_from_slice(b"</formats><value_label_names>");
    for v in vars {
        o.extend_from_slice(&fixed(v.value_label, nw));
    }
    o.extend_from_slice(b"</value_label_names><variable_labels>");
    for v in vars {
        o.extend_from_slice(&fixed(v.label, lw));
    }
    o.extend_from_slice(b"</variable_labels><characteristics></characteristics><data>");
    o.extend_from_slice(&data);
    o.extend_from_slice(b"</data><strls></strls><value_labels>");
    for (name, pairs) in labels {
        let t = label_table(pairs);
        o.extend_from_slice(b"<lbl>");
        o.extend_from_slice(&(t.len() as i32).to_le_bytes());
        o.extend_from_slice(&fixed(name, nw));
        o.extend_from_slice(&[0; 3]);
        o.extend_from_slice(&t);
        o.extend_from_slice(b"</lbl>");
    }
    o.extend_from_slice(b"</value_labels></stata_dta>");
    o
}
