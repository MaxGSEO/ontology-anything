//! GeoJSON features and GPX waypoints, routes and tracks. Features keep their scalar
//! properties and a geometry summary (point, bounding box, centroid, length); points that
//! fall inside a polygon feature are `LOCATED_IN` it.

use serde_json::{Map, Value};
use tracing::{debug, info};

use crate::graph::Graph;
use crate::structured::Extracted;
use crate::Locator;

/// A closed ring of `(lon, lat)` positions.
type Ring = Vec<(f64, f64)>;

/// Point-in-polygon tests are skipped beyond this many point × polygon pairs.
const MAX_CONTAINMENT_PAIRS: usize = 2_000_000;

pub(crate) fn sniff_geojson(head: &str) -> bool {
    let probe = crate::structured::head_probe(head, 2048);
    head.starts_with('{')
        && (probe.contains("\"FeatureCollection\"") || probe.contains("\"Feature\""))
        && (probe.contains("\"features\"") || probe.contains("\"geometry\""))
}

pub(crate) fn sniff_gpx(head: &str) -> bool {
    let probe = crate::structured::head_probe(head, 1024);
    probe.contains("<gpx")
}

pub(crate) fn sniff_kml(head: &str) -> bool {
    let probe = crate::structured::head_probe(head, 2048);
    let low = probe.to_ascii_lowercase();
    low.contains("<kml") || (low.contains("<placemark") && low.contains("opengis.net/kml"))
}

fn file_stem(file: Option<&str>) -> Option<String> {
    let f = file?.replace('\\', "/");
    let base = f.rsplit('/').next()?.to_string();
    let stem = base.rsplit_once('.').map_or(base.as_str(), |(s, _)| s);
    (!stem.is_empty()).then(|| stem.to_string())
}

/// Great-circle distance in km.
fn haversine(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (lat1, lon1) = (a.0.to_radians(), a.1.to_radians());
    let (lat2, lon2) = (b.0.to_radians(), b.1.to_radians());
    let h = ((lat2 - lat1) / 2.0).sin().powi(2)
        + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2.0).sin().powi(2);
    2.0 * 6371.0 * h.sqrt().asin()
}

fn round(v: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (v * m).round() / m
}

/// Every `[lon, lat]` position in a GeoJSON coordinates array.
fn positions(v: &Value, out: &mut Vec<(f64, f64)>) {
    match v.as_array() {
        Some(a) if a.len() >= 2 && a[0].is_number() && a[1].is_number() => {
            out.push((a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)));
        }
        Some(a) => a.iter().for_each(|x| positions(x, out)),
        None => {}
    }
}

/// Outer rings (lon, lat) of a Polygon or MultiPolygon.
fn rings(geom: &Value) -> Vec<Ring> {
    let ty = geom.get("type").and_then(Value::as_str).unwrap_or("");
    let coords = geom.get("coordinates");
    let ring = |r: &Value| {
        let mut out = Vec::new();
        positions(r, &mut out);
        out
    };
    match (ty, coords.and_then(Value::as_array)) {
        ("Polygon", Some(p)) => p.first().map(ring).into_iter().collect(),
        ("MultiPolygon", Some(mp)) => mp
            .iter()
            .filter_map(|p| p.as_array()?.first().map(ring))
            .collect(),
        _ => Vec::new(),
    }
}

fn inside(pt: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let (x, y) = pt;
    let mut c = false;
    let n = ring.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            c = !c;
        }
        j = i;
    }
    c
}

fn feature_name(props: &Map<String, Value>, feature: &Value, i: usize) -> String {
    for k in ["name", "Name", "NAME", "title", "label", "name_en"] {
        if let Some(s) = props
            .get(k)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            return s.trim().to_string();
        }
    }
    match feature.get("id") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) => format!("Feature {n}"),
        _ => format!("Feature {}", i + 1),
    }
}

pub(crate) fn geojson(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let v: Value = serde_json::from_str(text).map_err(|e| crate::malformed("geojson", e))?;
    let (features, pointer_base): (Vec<&Value>, &str) = match v.get("type").and_then(Value::as_str)
    {
        Some("FeatureCollection") => (
            v.get("features")
                .and_then(Value::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default(),
            "/features/",
        ),
        Some("Feature") => (vec![&v], ""),
        _ => {
            return Err(crate::malformed(
                "geojson",
                "not a Feature or FeatureCollection",
            ))
        }
    };
    let mut g = Graph::default();
    let coll_name = v
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| file_stem(file))
        .unwrap_or_else(|| "GeoJSON".to_string());
    let coll_at = Locator {
        line: Some(1),
        ..Locator::default()
    };
    let ck = g.node(
        format!("dataset:{coll_name}"),
        "Dataset",
        &coll_name,
        &coll_at,
        &coll_name,
    );
    g.prop(&ck, "format", "geojson");
    g.prop(&ck, "features", features.len() as u64);

    let mut points: Vec<(String, (f64, f64), Locator, String)> = Vec::new();
    let mut polys: Vec<(String, Vec<Ring>)> = Vec::new();
    for (i, f) in features.iter().enumerate() {
        let empty = Map::new();
        let props = f
            .get("properties")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let name = feature_name(props, f, i);
        let at = if pointer_base.is_empty() {
            coll_at.clone()
        } else {
            Locator {
                pointer: Some(format!("{pointer_base}{i}")),
                ..Locator::default()
            }
        };
        let quote = serde_json::to_string(props).unwrap_or_default();
        let fk = g.node(format!("feature:{i}"), "Place", &name, &at, &quote);
        for (k, val) in props {
            if matches!(val, Value::String(_) | Value::Number(_) | Value::Bool(_)) {
                g.prop(&fk, k, val.clone());
            }
        }
        let geom = f.get("geometry").filter(|x| !x.is_null());
        if let Some(geom) = geom {
            let ty = geom.get("type").and_then(Value::as_str).unwrap_or("");
            g.prop(&fk, "geometry_type", ty);
            let mut pts = Vec::new();
            if let Some(c) = geom.get("coordinates") {
                positions(c, &mut pts);
            }
            if ty == "Point" && pts.len() == 1 {
                g.prop(&fk, "longitude", pts[0].0);
                g.prop(&fk, "latitude", pts[0].1);
                points.push((fk.clone(), pts[0], at.clone(), quote.clone()));
            } else if !pts.is_empty() {
                let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
                for &(x, y) in &pts {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
                let n = pts.len() as f64;
                let cx = pts.iter().map(|p| p.0).sum::<f64>() / n;
                let cy = pts.iter().map(|p| p.1).sum::<f64>() / n;
                g.prop(
                    &fk,
                    "bbox",
                    vec![round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)],
                );
                g.prop(&fk, "longitude", round(cx, 6));
                g.prop(&fk, "latitude", round(cy, 6));
                g.prop(&fk, "vertices", pts.len() as u64);
                if matches!(ty, "LineString" | "MultiLineString") {
                    let km: f64 = pts
                        .windows(2)
                        .map(|w| haversine((w[0].1, w[0].0), (w[1].1, w[1].0)))
                        .sum();
                    g.prop(&fk, "length_km", round(km, 3));
                }
                let r = rings(geom);
                if !r.is_empty() {
                    polys.push((fk.clone(), r));
                }
            }
        }
        g.edge("CONTAINS", &ck, &fk, &at, &quote);
    }
    if points.len().saturating_mul(polys.len()) <= MAX_CONTAINMENT_PAIRS {
        for (pk, pt, at, quote) in &points {
            for (polyk, rs) in &polys {
                if rs.iter().any(|r| inside(*pt, r)) {
                    g.edge("LOCATED_IN", pk, polyk, at, quote);
                }
            }
        }
    } else {
        debug!(
            points = points.len(),
            polygons = polys.len(),
            "point-in-polygon check skipped: too many pairs"
        );
    }
    info!(
        features = features.len(),
        points = points.len(),
        polygons = polys.len(),
        "geojson read"
    );
    Ok(Extracted {
        graph: g,
        prose: Vec::new(),
        title: Some(coll_name),
    })
}

// ---------------------------------------------------------------------------------------
// GPX
// ---------------------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Pt {
    lat: f64,
    lon: f64,
    ele: Option<f64>,
    time: Option<String>,
    name: Option<String>,
    desc: Option<String>,
    kind: Option<String>,
    line: u32,
}

#[derive(Default)]
struct Path {
    name: Option<String>,
    kind: Option<String>,
    points: Vec<Pt>,
    segments: u32,
    line: u32,
}

pub(crate) fn gpx(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    // Byte offset -> line, computed incrementally (offsets only grow).
    let bytes = text.as_bytes();
    let (mut seen, mut line) = (0usize, 1u32);
    let mut line_at = |pos: usize| {
        let pos = pos.min(bytes.len());
        if pos > seen {
            line += bytes[seen..pos].iter().filter(|&&b| b == b'\n').count() as u32;
            seen = pos;
        }
        line
    };
    let lines: Vec<&str> = text.lines().collect();

    let mut meta_name: Option<String> = None;
    let mut author: Option<(String, u32)> = None;
    let mut wpts: Vec<Pt> = Vec::new();
    let mut routes: Vec<Path> = Vec::new();
    let mut tracks: Vec<Path> = Vec::new();
    let mut stack: Vec<String> = Vec::new();
    let mut cur_pt: Option<Pt> = None;
    let mut cur_path: Option<Path> = None;
    let mut buf = String::new();
    let res = crate::xml::walk_at(text, |ev, pos| match ev {
        crate::xml::Ev::Start { ref name, .. } => {
            let l = line_at(pos);
            match name.as_str() {
                "wpt" | "rtept" | "trkpt" => {
                    let num = |k: &str| ev.attr(k).and_then(|v| v.trim().parse::<f64>().ok());
                    cur_pt = Some(Pt {
                        lat: num("lat").unwrap_or(0.0),
                        lon: num("lon").unwrap_or(0.0),
                        line: l,
                        ..Pt::default()
                    });
                }
                "rte" | "trk" => {
                    cur_path = Some(Path {
                        line: l,
                        ..Path::default()
                    })
                }
                "trkseg" => {
                    if let Some(p) = cur_path.as_mut() {
                        p.segments += 1;
                    }
                }
                _ => {}
            }
            stack.push(name.clone());
            buf.clear();
        }
        crate::xml::Ev::Text(t) => buf.push_str(&t),
        crate::xml::Ev::End { name } => {
            let l = line_at(pos);
            let text = buf.trim().to_string();
            stack.pop();
            let parent = stack.last().map(String::as_str).unwrap_or("");
            match (name.as_str(), parent) {
                ("wpt", _) => wpts.extend(cur_pt.take()),
                ("rtept" | "trkpt", _) => {
                    if let (Some(p), Some(path)) = (cur_pt.take(), cur_path.as_mut()) {
                        path.points.push(p);
                    }
                }
                ("rte", _) => routes.extend(cur_path.take()),
                ("trk", _) => tracks.extend(cur_path.take()),
                ("ele", _) => {
                    if let Some(p) = cur_pt.as_mut() {
                        p.ele = text.parse().ok();
                    }
                }
                ("time", "wpt" | "rtept" | "trkpt") => {
                    if let Some(p) = cur_pt.as_mut() {
                        p.time = Some(text);
                    }
                }
                ("name", "wpt" | "rtept" | "trkpt") => {
                    if let Some(p) = cur_pt.as_mut() {
                        p.name = Some(text);
                    }
                }
                ("desc" | "cmt", "wpt" | "rtept" | "trkpt") => {
                    if let Some(p) = cur_pt.as_mut() {
                        p.desc.get_or_insert(text);
                    }
                }
                ("type", "wpt" | "rtept" | "trkpt") => {
                    if let Some(p) = cur_pt.as_mut() {
                        p.kind = Some(text);
                    }
                }
                ("name", "rte" | "trk") => {
                    if let Some(p) = cur_path.as_mut() {
                        p.name = Some(text);
                    }
                }
                ("type", "rte" | "trk") => {
                    if let Some(p) = cur_path.as_mut() {
                        p.kind = Some(text);
                    }
                }
                ("name", "metadata") => meta_name = Some(text),
                ("name", "author") => author = Some((text, l)),
                _ => {}
            }
            buf.clear();
        }
    });
    if let Err(e) = res {
        if wpts.is_empty() && routes.is_empty() && tracks.is_empty() {
            return Err(crate::malformed("gpx", e));
        }
        tracing::warn!(error = %e, "gpx is damaged; kept what was read before the error");
    }
    let quote = |l: u32| lines.get(l as usize - 1).map_or("", |s| s.trim());
    let at = |l: u32| Locator {
        line: Some(l),
        ..Locator::default()
    };
    let mut g = Graph::default();
    let ds_name = meta_name
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| file_stem(file))
        .unwrap_or_else(|| "GPX".to_string());
    let first_line = 1;
    let dk = g.node(
        format!("dataset:{ds_name}"),
        "Dataset",
        &ds_name,
        &at(first_line),
        quote(first_line),
    );
    g.prop(&dk, "format", "gpx");
    if let Some((a, l)) = &author {
        if !a.is_empty() {
            let pk = g.node(format!("person:{a}"), "Person", a, &at(*l), quote(*l));
            g.edge("AUTHORED", &pk, &dk, &at(*l), quote(*l));
        }
    }
    let mut named: Vec<(String, (f64, f64))> = Vec::new();
    for (i, w) in wpts.iter().enumerate() {
        let name = w
            .name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Waypoint {}", i + 1));
        let k = g.node(
            format!("place:{name}"),
            "Place",
            &name,
            &at(w.line),
            quote(w.line),
        );
        point_props(&mut g, &k, w);
        g.edge("CONTAINS", &dk, &k, &at(w.line), quote(w.line));
        named.push((k, (w.lat, w.lon)));
    }
    for (i, r) in routes.iter().enumerate() {
        let name = r
            .name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Route {}", i + 1));
        let rk = g.node(
            format!("route:{i}"),
            "Route",
            &name,
            &at(r.line),
            quote(r.line),
        );
        path_props(&mut g, &rk, r);
        g.edge("CONTAINS", &dk, &rk, &at(r.line), quote(r.line));
        for (n, p) in r.points.iter().enumerate() {
            let Some(pname) = p.name.clone().filter(|s| !s.is_empty()) else {
                continue;
            };
            let pk = g.node(
                format!("place:{pname}"),
                "Place",
                &pname,
                &at(p.line),
                quote(p.line),
            );
            point_props(&mut g, &pk, p);
            if let Some(e) = g.edge("PASSES_THROUGH", &rk, &pk, &at(p.line), quote(p.line)) {
                g.edge_prop(e, "order", n as u64 + 1);
            }
        }
    }
    for (i, t) in tracks.iter().enumerate() {
        let name = t
            .name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Track {}", i + 1));
        let tk = g.node(
            format!("track:{i}"),
            "Track",
            &name,
            &at(t.line),
            quote(t.line),
        );
        path_props(&mut g, &tk, t);
        g.edge("CONTAINS", &dk, &tk, &at(t.line), quote(t.line));
        // A named waypoint within 200 m of the track's first or last point.
        for (rel, p) in [
            ("STARTS_AT", t.points.first()),
            ("ENDS_AT", t.points.last()),
        ] {
            let Some(p) = p else { continue };
            if let Some((wk, _)) = named
                .iter()
                .map(|(k, c)| (k, haversine(*c, (p.lat, p.lon))))
                .filter(|(_, d)| *d <= 0.2)
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                let wk = wk.clone();
                g.edge(rel, &tk, &wk, &at(p.line), quote(p.line));
            }
        }
    }
    info!(
        waypoints = wpts.len(),
        routes = routes.len(),
        tracks = tracks.len(),
        "gpx read"
    );
    Ok(Extracted {
        graph: g,
        prose: Vec::new(),
        title: Some(ds_name),
    })
}

fn point_props(g: &mut Graph, k: &str, p: &Pt) {
    g.prop(k, "latitude", p.lat);
    g.prop(k, "longitude", p.lon);
    if let Some(e) = p.ele {
        g.prop(k, "elevation_m", e);
    }
    if let Some(t) = &p.time {
        g.prop(k, "time", t.as_str());
    }
    if let Some(d) = &p.desc {
        g.prop(k, "description", crate::graph::clip_chars(d, 300));
    }
    if let Some(t) = &p.kind {
        g.prop(k, "kind", t.as_str());
    }
}

fn path_props(g: &mut Graph, k: &str, p: &Path) {
    g.prop(k, "points", p.points.len() as u64);
    if p.segments > 0 {
        g.prop(k, "segments", u64::from(p.segments));
    }
    if let Some(t) = &p.kind {
        g.prop(k, "kind", t.as_str());
    }
    if p.points.len() >= 2 {
        let km: f64 = p
            .points
            .windows(2)
            .map(|w| haversine((w[0].lat, w[0].lon), (w[1].lat, w[1].lon)))
            .sum();
        g.prop(k, "distance_km", round(km, 3));
    }
    if let Some(t) = p.points.iter().find_map(|x| x.time.clone()) {
        g.prop(k, "start_time", t);
    }
    if let Some(t) = p.points.iter().rev().find_map(|x| x.time.clone()) {
        g.prop(k, "end_time", t);
    }
    let eles: Vec<f64> = p.points.iter().filter_map(|x| x.ele).collect();
    if !eles.is_empty() {
        g.prop(
            k,
            "min_elevation_m",
            eles.iter().copied().fold(f64::MAX, f64::min),
        );
        g.prop(
            k,
            "max_elevation_m",
            eles.iter().copied().fold(f64::MIN, f64::max),
        );
    }
}

/// Parses KML `<coordinates>` whitespace-separated `lon,lat[,alt]` tuples.
fn parse_kml_coords(raw: &str) -> Vec<(f64, f64, Option<f64>)> {
    raw.split_whitespace()
        .filter_map(|tok| {
            let mut it = tok.split(',');
            let lon: f64 = it.next()?.trim().parse().ok()?;
            let lat: f64 = it.next()?.trim().parse().ok()?;
            let alt: Option<f64> = it.next().and_then(|s| s.trim().parse().ok());
            Some((lon, lat, alt))
        })
        .collect()
}

/// KML geographic markup (Google Earth / GIS): extracts `Document` (`Dataset`),
/// `Placemark` (`Place` with point/line/polygon geometry, bbox, centroid, length_km),
/// `CONTAINS` and point-in-polygon `LOCATED_IN` relations with line provenance.
pub(crate) fn kml(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    use crate::xml::{walk, Ev};

    #[derive(Default)]
    struct Placemark {
        name: String,
        desc: String,
        geom_type: String,
        coords: Vec<(f64, f64, Option<f64>)>,
        line: u32,
    }

    let pm_lines: Vec<u32> = text
        .lines()
        .enumerate()
        .filter_map(|(i, l)| l.contains("<Placemark").then_some(i as u32 + 1))
        .collect();

    let mut doc_name = String::new();
    let mut placemarks: Vec<Placemark> = Vec::new();
    let mut in_pm = false;
    let mut cur = Placemark::default();
    let mut cur_geom = String::new();
    let mut buf = String::new();

    let res = walk(text, |ev| match ev {
        Ev::Start { ref name, .. } => {
            buf.clear();
            match name.as_str() {
                "Placemark" => {
                    in_pm = true;
                    cur = Placemark {
                        line: pm_lines.get(placemarks.len()).copied().unwrap_or(1),
                        ..Placemark::default()
                    };
                    cur_geom.clear();
                }
                "Point" | "LineString" | "Polygon" if in_pm => {
                    cur_geom = name.clone();
                    if cur.geom_type.is_empty() {
                        cur.geom_type = name.clone();
                    }
                }
                _ => {}
            }
        }
        Ev::Text(t) => buf.push_str(&t),
        Ev::End { ref name } => {
            let val = buf.trim().to_string();
            match name.as_str() {
                "name" if in_pm && cur.name.is_empty() => cur.name = val,
                "name" if !in_pm && doc_name.is_empty() => doc_name = val,
                "description" if in_pm && cur.desc.is_empty() => cur.desc = val,
                "coordinates" if in_pm && cur.coords.is_empty() => {
                    cur.coords = parse_kml_coords(&val);
                }
                "Placemark" if in_pm => {
                    in_pm = false;
                    if !cur.name.is_empty() || !cur.coords.is_empty() {
                        placemarks.push(std::mem::take(&mut cur));
                    }
                }
                _ => {}
            }
            buf.clear();
        }
    });
    if let Err(e) = res {
        if placemarks.is_empty() {
            return Err(crate::malformed("kml", e));
        }
    }
    if placemarks.is_empty() {
        return Err(crate::Error::Empty("kml"));
    }

    let ds_name = if !doc_name.is_empty() {
        doc_name
    } else {
        file_stem(file).unwrap_or_else(|| "KML".to_string())
    };
    let mut g = Graph::default();
    let ds_loc = Locator {
        line: Some(1),
        ..Locator::default()
    };
    let dk = g.node(
        format!("dataset:{ds_name}"),
        "Dataset",
        &ds_name,
        &ds_loc,
        &ds_name,
    );
    g.prop(&dk, "format", "kml");
    g.prop(&dk, "placemarks", placemarks.len() as u64);

    let mut points: Vec<(String, (f64, f64), Locator, String)> = Vec::new();
    let mut polys: Vec<(String, Ring)> = Vec::new();
    for (i, pm) in placemarks.iter().enumerate() {
        let name = if pm.name.is_empty() {
            format!("Placemark {}", i + 1)
        } else {
            pm.name.clone()
        };
        let at = Locator {
            line: Some(pm.line),
            ..Locator::default()
        };
        let quote = if pm.desc.is_empty() {
            name.clone()
        } else {
            format!("{name}: {}", crate::graph::clip_chars(&pm.desc, 160))
        };
        let pk = g.node(format!("placemark:{i}"), "Place", &name, &at, &quote);
        if !pm.desc.is_empty() {
            g.prop(&pk, "description", crate::graph::clip_chars(&pm.desc, 300));
        }
        if !pm.geom_type.is_empty() {
            g.prop(&pk, "geometry_type", pm.geom_type.as_str());
        }
        if pm.geom_type == "Point" && !pm.coords.is_empty() {
            let (lon, lat, alt) = pm.coords[0];
            g.prop(&pk, "longitude", lon);
            g.prop(&pk, "latitude", lat);
            if let Some(a) = alt {
                g.prop(&pk, "elevation_m", a);
            }
            points.push((pk.clone(), (lon, lat), at.clone(), quote.clone()));
        } else if !pm.coords.is_empty() {
            let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
            for &(x, y, _) in &pm.coords {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
            let n = pm.coords.len() as f64;
            let cx = pm.coords.iter().map(|p| p.0).sum::<f64>() / n;
            let cy = pm.coords.iter().map(|p| p.1).sum::<f64>() / n;
            g.prop(
                &pk,
                "bbox",
                vec![round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)],
            );
            g.prop(&pk, "longitude", round(cx, 6));
            g.prop(&pk, "latitude", round(cy, 6));
            g.prop(&pk, "vertices", pm.coords.len() as u64);
            if pm.geom_type == "LineString" && pm.coords.len() >= 2 {
                let km: f64 = pm
                    .coords
                    .windows(2)
                    .map(|w| haversine((w[0].1, w[0].0), (w[1].1, w[1].0)))
                    .sum();
                g.prop(&pk, "length_km", round(km, 3));
            }
            if pm.geom_type == "Polygon" && pm.coords.len() >= 3 {
                let ring: Ring = pm.coords.iter().map(|&(x, y, _)| (x, y)).collect();
                polys.push((pk.clone(), ring));
            }
        }
        g.edge("CONTAINS", &dk, &pk, &at, &quote);
    }
    if points.len().saturating_mul(polys.len()) <= MAX_CONTAINMENT_PAIRS {
        for (pk, pt, at, quote) in &points {
            for (polyk, ring) in &polys {
                if inside(*pt, ring) {
                    g.edge("LOCATED_IN", pk, polyk, at, quote);
                }
            }
        }
    }
    info!(
        placemarks = placemarks.len(),
        points = points.len(),
        polygons = polys.len(),
        "kml read"
    );
    Ok(Extracted {
        graph: g,
        prose: Vec::new(),
        title: Some(ds_name),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_in_polygon() {
        let sq = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
            (0.0, 0.0),
        ];
        assert!(inside((5.0, 5.0), &sq));
        assert!(!inside((15.0, 5.0), &sq));
        assert!((haversine((37.5665, 126.978), (35.1796, 129.0756)) - 325.0).abs() < 5.0);
    }
}
