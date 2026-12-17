//! LRU of serialized extraction results. Entries are shared `Bytes`, so a hit or an
//! insert never copies the JSON.
use bytes::Bytes;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use crate::schema::{OutputFormat, SchemaMode};

#[derive(Debug)]
struct LruInner {
    capacity: usize,
    map: HashMap<String, Bytes>,
    order: VecDeque<String>,
}

pub struct ContentCache {
    inner: Mutex<LruInner>,
}

impl ContentCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(LruInner {
                capacity,
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    /// `request` holds what else the result depends on: the options' digest, the
    /// upload's name and detected type, and the resolved verifier (see the engine).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_key(
        content_hash: &str,
        schema_hash: &str,
        mode: SchemaMode,
        strategy: &str,
        provider: &str,
        model: &str,
        output_format: OutputFormat,
        request: &str,
    ) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(content_hash.as_bytes());
        hasher.update(b"|");
        hasher.update(schema_hash.as_bytes());
        hasher.update(b"|");
        hasher.update(mode.as_str().as_bytes());
        hasher.update(b"|");
        hasher.update(strategy.as_bytes());
        hasher.update(b"|");
        hasher.update(provider.as_bytes());
        hasher.update(b"|");
        hasher.update(model.as_bytes());
        hasher.update(b"|");
        hasher.update(output_format.as_str().as_bytes());
        hasher.update(b"|");
        hasher.update(request.as_bytes());
        hasher.finalize().to_hex().to_string()
    }

    pub fn hash_bytes(data: &[u8]) -> String {
        blake3::hash(data).to_hex().to_string()
    }

    pub fn get(&self, key: &str) -> Option<Bytes> {
        let mut inner = self.inner.lock().unwrap();
        let val = inner.map.get(key)?.clone();
        if let Some(pos) = inner.order.iter().position(|k| k == key) {
            inner.order.remove(pos);
        }
        inner.order.push_back(key.to_string());
        Some(val)
    }

    /// True when the cache keeps entries (capacity above zero).
    pub fn enabled(&self) -> bool {
        self.inner.lock().unwrap().capacity > 0
    }

    pub fn insert(&self, key: String, value: Bytes) {
        let mut inner = self.inner.lock().unwrap();
        if inner.capacity == 0 {
            return;
        }
        if inner.map.contains_key(&key) {
            if let Some(pos) = inner.order.iter().position(|k| k == &key) {
                inner.order.remove(pos);
            }
        } else if inner.map.len() >= inner.capacity {
            if let Some(oldest) = inner.order.pop_front() {
                inner.map.remove(&oldest);
            }
        }
        inner.order.push_back(key.clone());
        inner.map.insert(key, value);
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
