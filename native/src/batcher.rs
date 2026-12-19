//! BTID shard'lari uzerinde deterministik, on-bellegeli (prefetch) pencere
//! ornekleyici.
//!
//! Tasarim:
//! - Shard'lar `btid::BtokMap` ile memmap edilir (zero-copy token dilimi).
//! - Stream modunda shard secimi pencere sayisiyla agirliklandirilir
//!   (`len - seq_len`), offset uniform secilir. Document modunda BOS..EOS
//!   araliklari bir kez toplanir ve uniform orneklenir.
//! - RNG kendi SplitMix64 tohumlama + PCG-XSH-RR uygulamasidir; ayni seed ayni
//!   batch dizisini verir.
//! - Prefetch: `sync_channel` ile sinirli kuyruk + arka plan thread. `prefetch=0`
//!   ayni kod yolunu satir icinde calistirir, boylece iki mod birebir ayni
//!   diziyi uretir.
//! - Buffer havuzu (`Vec<u16>` geri donusumu) batch'ler tuketilmeden
//!   birakildiginda tahsis tekrarini onler.
//! - `state()` / `restore(state)`: RNG durumu (son TU KETILEN batch sonrasi),
//!   epoch, batches_consumed ve shard agirliklari surumu.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::btid::BtokMap;

/// Varsayilan on-bellege derinligi (batch sayisi).
pub const DEFAULT_PREFETCH: usize = 2;

/// Ornekleme kipi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Sabit uzunlukta kayan pencere (shard agirlikli).
    Stream,
    /// Tek dokuman penceresi (BOS..EOS araliklarindan uniform).
    Document,
}

impl Mode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "stream" => Ok(Self::Stream),
            "document" => Ok(Self::Document),
            other => Err(format!("bilinmeyen mod: {other} ('stream' veya 'document')")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::Document => "document",
        }
    }
}

/// Cikti batch'inde tasinabilen token tipi (u16 cekirdek, i32/i64 numpy icin).
pub trait BatchToken: Copy + Default + Send + 'static {
    fn from_u16(token: u16) -> Self;
}

impl BatchToken for u16 {
    #[inline]
    fn from_u16(token: u16) -> Self {
        token
    }
}

impl BatchToken for i32 {
    #[inline]
    fn from_u16(token: u16) -> Self {
        token as i32
    }
}

impl BatchToken for i64 {
    #[inline]
    fn from_u16(token: u16) -> Self {
        token as i64
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// PCG-XSH-RR 32-bit uretici (kucuk, deterministik, platformdan bagimsiz).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    /// SplitMix64 ile tohumdan durum ve akis (stream) turetir.
    pub fn seed(seed: u64) -> Self {
        let mut mixer = seed;
        let init_state = splitmix64(&mut mixer);
        let stream = splitmix64(&mut mixer);
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(init_state);
        rng.next_u32();
        rng
    }

    pub fn from_state(state: u64, inc: u64) -> Self {
        Self { state, inc }
    }

    /// (state, inc) - `state()`/`restore()` icin seri hale getirilebilir cift.
    pub fn raw_state(&self) -> (u64, u64) {
        (self.state, self.inc)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        ((self.next_u32() as u64) << 32) | self.next_u32() as u64
    }

    /// [0, 1) araliginda 53 bitlik kayan nokta (numpy benzeri cozunurluk).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let hi = (self.next_u32() as u64) >> 5; // 27 bit
        let lo = (self.next_u32() as u64) >> 6; // 26 bit
        ((hi << 26) | lo) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// [0, bound) araliginda yan tutmasiz tamsayi (Lemire + red).
    #[inline]
    pub fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        let mut m = (self.next_u64() as u128) * bound as u128;
        let mut low = m as u64;
        if low < bound {
            let threshold = bound.wrapping_neg() % bound;
            while low < threshold {
                m = (self.next_u64() as u128) * bound as u128;
                low = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Yeniden kullanilabilir buffer havuzu.
pub struct BufferPool<E: BatchToken> {
    free: Vec<Vec<E>>,
    max_free: usize,
}

impl<E: BatchToken> BufferPool<E> {
    pub fn new(max_free: usize) -> Self {
        Self {
            free: Vec::new(),
            max_free,
        }
    }

    fn acquire(&mut self, len: usize) -> Vec<E> {
        match self.free.pop() {
            Some(mut buffer) => {
                buffer.clear();
                buffer.resize(len, E::default());
                buffer
            }
            None => vec![E::default(); len],
        }
    }

    fn release(&mut self, buffer: Vec<E>) {
        if self.free.len() < self.max_free {
            self.free.push(buffer);
        }
    }

    /// Havuzda bekleyen buffer sayisi (test/olcum icin).
    pub fn free_len(&self) -> usize {
        self.free.len()
    }
}

/// (B, T) sekilli tek bir batch; `inputs` ve `targets` ayri sahipli tamponlar.
///
/// `into_parts` cagrilmazsa `Drop` tamponlari havuza geri verir. Python
/// koprusu `into_parts` ile sahipligi numpy'a aktarir (ekstra kopya yok).
pub struct Batch<E: BatchToken> {
    inputs: Vec<E>,
    targets: Vec<E>,
    rows: usize,
    seq_len: usize,
    pool: Arc<Mutex<BufferPool<E>>>,
}

impl<E: BatchToken> Batch<E> {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn inputs(&self) -> &[E] {
        &self.inputs
    }

    pub fn targets(&self) -> &[E] {
        &self.targets
    }

    /// Sahipligi cagirana aktarir; tamponlar havuza donmez.
    pub fn into_parts(mut self) -> (Vec<E>, Vec<E>, usize, usize) {
        let inputs = std::mem::take(&mut self.inputs);
        let targets = std::mem::take(&mut self.targets);
        (inputs, targets, self.rows, self.seq_len)
    }
}

impl<E: BatchToken> Drop for Batch<E> {
    fn drop(&mut self) {
        let mut inputs = std::mem::take(&mut self.inputs);
        let mut targets = std::mem::take(&mut self.targets);
        if inputs.is_empty() && targets.is_empty() {
            return;
        }
        if let Ok(mut pool) = self.pool.lock() {
            if !inputs.is_empty() {
                inputs.clear();
                pool.release(inputs);
            }
            if !targets.is_empty() {
                targets.clear();
                pool.release(targets);
            }
        }
    }
}

/// Batcher yapilandirmasi.
#[derive(Clone, Debug)]
pub struct BatcherConfig {
    pub shard_paths: Vec<PathBuf>,
    pub seq_len: usize,
    pub batch_size: usize,
    pub mode: Mode,
    pub seed: u64,
    /// On-bellege kuyrugu derinligi; 0 = satir ici ornekleme.
    pub prefetch: usize,
}

impl BatcherConfig {
    pub fn new(shard_paths: Vec<PathBuf>, seq_len: usize, batch_size: usize) -> Self {
        Self {
            shard_paths,
            seq_len,
            batch_size,
            mode: Mode::Stream,
            seed: 0,
            prefetch: 0,
        }
    }
}

/// `state()` ciktisi; `restore()` bunu birebir kabul eder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatcherState {
    pub rng_state: u64,
    pub rng_inc: u64,
    pub epoch: u64,
    pub batches_consumed: u64,
    pub weights_version: u64,
}

/// Shard'larin ortak, degismez gorunumu (thread'ler arasi `Arc` ile paylasilir).
struct Shards {
    maps: Vec<BtokMap>,
    lengths: Vec<usize>,
    cumulative: Vec<f64>,
    total_weight: f64,
    document_pool: Vec<(u32, u32, u32)>,
    weights_version: u64,
    /// Bir epoch'taki ornek birimi: stream'de gecerli pencere, document'te dokuman.
    units: u64,
}

impl Shards {
    fn open(paths: &[PathBuf], seq_len: usize, mode: Mode) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("shard listesi bos olamaz".to_string());
        }
        let mut maps = Vec::with_capacity(paths.len());
        for path in paths {
            maps.push(BtokMap::open(path)?);
        }
        let lengths: Vec<usize> = maps.iter().map(|map| map.len()).collect();
        let mut weights = vec![0.0f64; lengths.len()];
        for (weight, &length) in weights.iter_mut().zip(lengths.iter()) {
            if length > seq_len {
                *weight = (length - seq_len) as f64;
            }
        }
        let total_weight: f64 = weights.iter().sum();
        if total_weight <= 0.0 {
            return Err("hicbir shard bir pencereden uzun degil".to_string());
        }
        let mut cumulative = Vec::with_capacity(weights.len());
        let mut running = 0.0;
        for weight in &weights {
            running += *weight;
            cumulative.push(running);
        }
        let mut version_bytes = Vec::with_capacity(16 + lengths.len() * 16);
        version_bytes.extend_from_slice(&(seq_len as u64).to_le_bytes());
        version_bytes.extend_from_slice(&(lengths.len() as u64).to_le_bytes());
        for (&length, &weight) in lengths.iter().zip(weights.iter()) {
            version_bytes.extend_from_slice(&(length as u64).to_le_bytes());
            version_bytes.extend_from_slice(&weight.to_bits().to_le_bytes());
        }
        let weights_version = crate::fnv1a64(&version_bytes);

        let stream_windows: u64 = lengths
            .iter()
            .map(|&length| (length as u64).saturating_sub(seq_len as u64))
            .sum();
        let document_pool = if mode == Mode::Document {
            let mut pool: Vec<(u32, u32, u32)> = Vec::new();
            for (shard_index, map) in maps.iter().enumerate() {
                for (start, end) in map.document_spans()? {
                    if end - start > seq_len {
                        let shard = u32::try_from(shard_index)
                            .map_err(|_| "shard sayisi u32 sinirini asti".to_string())?;
                        let start = u32::try_from(start)
                            .map_err(|_| "token konumu u32 sinirini asti".to_string())?;
                        let end = u32::try_from(end)
                            .map_err(|_| "token konumu u32 sinirini asti".to_string())?;
                        pool.push((shard, start, end));
                    }
                }
            }
            if pool.is_empty() {
                return Err(
                    "hicbir dokuman sequence_length'ten uzun degil".to_string()
                );
            }
            pool
        } else {
            Vec::new()
        };

        let units = if mode == Mode::Document {
            document_pool.len() as u64
        } else {
            stream_windows
        };
        Ok(Self {
            maps,
            lengths,
            cumulative,
            total_weight,
            document_pool,
            weights_version,
            units,
        })
    }
}

struct Sampler<E: BatchToken> {
    shards: Arc<Shards>,
    config: BatcherConfig,
    rng: Pcg32,
    pool: Arc<Mutex<BufferPool<E>>>,
}

impl<E: BatchToken> Sampler<E> {
    fn sample_row(&mut self, row: &mut [E], targets: &mut [E]) {
        let seq_len = self.config.seq_len;
        let (shard_index, offset) = match self.config.mode {
            Mode::Stream => {
                let pick = self.rng.next_f64() * self.shards.total_weight;
                let index = self
                    .shards
                    .cumulative
                    .partition_point(|bound| *bound <= pick)
                    .min(self.shards.maps.len() - 1);
                let span = self.shards.lengths[index] - seq_len; // > 0 (agirlik pozitif)
                let offset = (self.rng.next_f64() * span as f64) as usize;
                (index, offset.min(span - 1))
            }
            Mode::Document => {
                let index = self.rng.below(self.shards.document_pool.len() as u64) as usize;
                let (shard, start, _end) = self.shards.document_pool[index];
                (shard as usize, start as usize)
            }
        };
        let tokens = self.shards.maps[shard_index].tokens();
        let window = &tokens[offset..offset + seq_len + 1];
        for (dst, &src) in row.iter_mut().zip(window[..seq_len].iter()) {
            *dst = E::from_u16(src);
        }
        for (dst, &src) in targets.iter_mut().zip(window[1..].iter()) {
            *dst = E::from_u16(src);
        }
    }

    fn next_batch(&mut self) -> Batch<E> {
        let rows = self.config.batch_size;
        let cols = self.config.seq_len;
        let total = rows * cols;
        let (mut inputs, mut targets) = {
            let mut pool = self
                .pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (pool.acquire(total), pool.acquire(total))
        };
        for row in 0..rows {
            let start = row * cols;
            let (input_row, target_row) = (
                &mut inputs[start..start + cols],
                &mut targets[start..start + cols],
            );
            self.sample_row(input_row, target_row);
        }
        Batch {
            inputs,
            targets,
            rows,
            seq_len: cols,
            pool: Arc::clone(&self.pool),
        }
    }
}

struct Prefetcher<E: BatchToken> {
    // `Receiver` `Sync` degil; pyclass `Sync` gerektirdigi icin Mutex ile sarilir.
    receiver: Mutex<Option<Receiver<(Batch<E>, Pcg32)>>>,
    handle: Option<JoinHandle<()>>,
}

impl<E: BatchToken> Prefetcher<E> {
    fn spawn(mut sampler: Sampler<E>, depth: usize) -> Self {
        let (sender, receiver): (SyncSender<(Batch<E>, Pcg32)>, Receiver<(Batch<E>, Pcg32)>) =
            mpsc::sync_channel(depth.max(1));
        let handle = std::thread::Builder::new()
            .name("bozkurt-batcher".to_string())
            .spawn(move || loop {
                let batch = sampler.next_batch();
                let rng_after = sampler.rng;
                // Alici birakildiysa (restore/drop) donguden cik.
                if sender.send((batch, rng_after)).is_err() {
                    break;
                }
            })
            .expect("prefetch is parcacigi baslatilamadi");
        Self {
            receiver: Mutex::new(Some(receiver)),
            handle: Some(handle),
        }
    }

    fn next(&self) -> Result<(Batch<E>, Pcg32), String> {
        let guard = self
            .receiver
            .lock()
            .map_err(|_| "prefetch kilidi zehirlendi".to_string())?;
        let receiver = guard
            .as_ref()
            .ok_or_else(|| "prefetch kuyrugu kapali".to_string())?;
        receiver
            .recv()
            .map_err(|_| "prefetch is parcacigi durdu".to_string())
    }
}

impl<E: BatchToken> Drop for Prefetcher<E> {
    fn drop(&mut self) {
        // Aliciyi birak: worker'in `send` cagrisi hata alip cikar, sonra join.
        let receiver = self.receiver.lock().ok().and_then(|mut guard| guard.take());
        drop(receiver);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

enum Inner<E: BatchToken> {
    Inline(Sampler<E>),
    Prefetched(Prefetcher<E>),
}

/// Ana giris noktasi: sabit ornekleyici + istege bagli prefetch hattı.
pub struct Batcher<E: BatchToken = u16> {
    inner: Inner<E>,
    shards: Arc<Shards>,
    config: BatcherConfig,
    pool: Arc<Mutex<BufferPool<E>>>,
    /// Son tuketilen batch sonrasi RNG durumu (state() bunu raporlar).
    rng_after: Pcg32,
    batches_consumed: u64,
    batches_per_epoch: u64,
}

impl<E: BatchToken> Batcher<E> {
    pub fn new(config: BatcherConfig) -> Result<Self, String> {
        if config.seq_len < 1 || config.batch_size < 1 {
            return Err("sira/yigin boyutu pozitif olmali".to_string());
        }
        let shards = Arc::new(Shards::open(
            &config.shard_paths,
            config.seq_len,
            config.mode,
        )?);
        let batches_per_epoch = shards
            .units
            .div_ceil(config.batch_size as u64)
            .max(1);
        let pool = Arc::new(Mutex::new(BufferPool::new(
            2 * (config.prefetch + 2),
        )));
        let rng = Pcg32::seed(config.seed);
        let sampler = Sampler {
            shards: Arc::clone(&shards),
            config: config.clone(),
            rng,
            pool: Arc::clone(&pool),
        };
        let inner = if config.prefetch == 0 {
            Inner::Inline(sampler)
        } else {
            Inner::Prefetched(Prefetcher::spawn(sampler, config.prefetch))
        };
        Ok(Self {
            inner,
            shards,
            config,
            pool,
            rng_after: rng,
            batches_consumed: 0,
            batches_per_epoch,
        })
    }

    pub fn next_batch(&mut self) -> Result<Batch<E>, String> {
        let (batch, rng_after) = match &mut self.inner {
            Inner::Inline(sampler) => {
                let batch = sampler.next_batch();
                let rng = sampler.rng;
                (batch, rng)
            }
            Inner::Prefetched(prefetcher) => prefetcher.next()?,
        };
        self.rng_after = rng_after;
        self.batches_consumed += 1;
        Ok(batch)
    }

    pub fn weights_version(&self) -> u64 {
        self.shards.weights_version
    }

    pub fn seq_len(&self) -> usize {
        self.config.seq_len
    }

    pub fn batch_size(&self) -> usize {
        self.config.batch_size
    }

    pub fn mode(&self) -> Mode {
        self.config.mode
    }

    pub fn batches_consumed(&self) -> u64 {
        self.batches_consumed
    }

    pub fn epoch(&self) -> u64 {
        self.batches_consumed / self.batches_per_epoch
    }

    pub fn batches_per_epoch(&self) -> u64 {
        self.batches_per_epoch
    }

    pub fn buffer_pool_free(&self) -> usize {
        self.pool
            .lock()
            .map(|pool| pool.free_len())
            .unwrap_or_default()
    }

    pub fn state(&self) -> BatcherState {
        let (rng_state, rng_inc) = self.rng_after.raw_state();
        BatcherState {
            rng_state,
            rng_inc,
            epoch: self.epoch(),
            batches_consumed: self.batches_consumed,
            weights_version: self.shards.weights_version,
        }
    }

    /// State'i geri yukler: shard agirliklari surumu uyusmali, epoch tutarli
    /// olmali. Prefetch kuyrugu bosaltilir ve yeni RNG konumundan yeniden kurulur.
    pub fn restore(&mut self, state: &BatcherState) -> Result<(), String> {
        if state.weights_version != self.shards.weights_version {
            return Err(format!(
                "shard agirliklari surumu uyusmuyor: state {}, guncel {}",
                state.weights_version, self.shards.weights_version
            ));
        }
        let expected_epoch = state.batches_consumed / self.batches_per_epoch;
        if state.epoch != expected_epoch {
            return Err(format!(
                "epoch batches_consumed ile tutarsiz: state {}, beklenen {}",
                state.epoch, expected_epoch
            ));
        }
        let rng = Pcg32::from_state(state.rng_state, state.rng_inc);
        let sampler = Sampler {
            shards: Arc::clone(&self.shards),
            config: self.config.clone(),
            rng,
            pool: Arc::clone(&self.pool),
        };
        let replacement = if self.config.prefetch == 0 {
            Inner::Inline(sampler)
        } else {
            Inner::Prefetched(Prefetcher::spawn(sampler, self.config.prefetch))
        };
        let old = std::mem::replace(&mut self.inner, replacement);
        drop(old); // prefetch thread'ini durdur ve join et
        self.rng_after = rng;
        self.batches_consumed = state.batches_consumed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bozkurt-batcher-{tag}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn document(seed: u16, len: usize) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(len);
        tokens.push(crate::BOS_ID);
        for i in 0..len.saturating_sub(2) {
            tokens.push((seed.wrapping_mul(7).wrapping_add(i as u16)) % 200);
        }
        tokens.push(crate::EOS_ID);
        tokens
    }

    fn make_shards(dir: &TempDir) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for shard in 0..3u16 {
            let mut tokens = Vec::new();
            for doc in 0..12u16 {
                tokens.extend(document(shard * 100 + doc, 8 + (doc as usize % 7) * 4));
            }
            let path = dir.path().join(format!("shard_{shard:05}.btok"));
            crate::write_btok(&path, &tokens, 1000, 0xABCD).unwrap();
            paths.push(path);
        }
        paths
    }

    fn config(paths: &[PathBuf], mode: Mode, prefetch: usize) -> BatcherConfig {
        BatcherConfig {
            shard_paths: paths.to_vec(),
            seq_len: 16,
            batch_size: 4,
            mode,
            seed: 42,
            prefetch,
        }
    }

    fn collect(batcher: &mut Batcher<u16>, steps: usize) -> Vec<(Vec<u16>, Vec<u16>)> {
        let mut out = Vec::new();
        for _ in 0..steps {
            let batch = batcher.next_batch().unwrap();
            out.push((batch.inputs().to_vec(), batch.targets().to_vec()));
        }
        out
    }

    #[test]
    fn pcg_is_deterministic_and_resumable() {
        let mut a = Pcg32::seed(7);
        let mut b = Pcg32::seed(7);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let saved = a;
        let expected: Vec<u32> = (0..10).map(|_| a.next_u32()).collect();
        let mut restored = saved;
        let actual: Vec<u32> = (0..10).map(|_| restored.next_u32()).collect();
        assert_eq!(expected, actual);
        let mut other = Pcg32::seed(8);
        assert_ne!(other.next_u32(), Pcg32::seed(7).next_u32());
    }

    #[test]
    fn below_is_in_range_and_deterministic() {
        let mut a = Pcg32::seed(1);
        let mut b = Pcg32::seed(1);
        for _ in 0..1000 {
            let x = a.below(17);
            assert!(x < 17);
            assert_eq!(x, b.below(17));
        }
    }

    #[test]
    fn same_seed_same_batches() {
        let dir = TempDir::new("same-seed");
        let paths = make_shards(&dir);
        for mode in [Mode::Stream, Mode::Document] {
            let mut a = Batcher::<u16>::new(config(&paths, mode, 0)).unwrap();
            let mut b = Batcher::<u16>::new(config(&paths, mode, 0)).unwrap();
            assert_eq!(collect(&mut a, 5), collect(&mut b, 5));
        }
    }

    #[test]
    fn prefetch_does_not_change_sequence() {
        let dir = TempDir::new("prefetch");
        let paths = make_shards(&dir);
        for mode in [Mode::Stream, Mode::Document] {
            let mut inline = Batcher::<u16>::new(config(&paths, mode, 0)).unwrap();
            let mut pipelined = Batcher::<u16>::new(config(&paths, mode, 4)).unwrap();
            assert_eq!(collect(&mut inline, 8), collect(&mut pipelined, 8));
        }
    }

    #[test]
    fn restore_continues_exactly() {
        let dir = TempDir::new("restore");
        let paths = make_shards(&dir);
        for prefetch in [0usize, 3] {
            let mut source = Batcher::<u16>::new(config(&paths, Mode::Stream, prefetch)).unwrap();
            let _ = collect(&mut source, 4);
            let state = source.state();
            let expected = collect(&mut source, 6);

            let mut resumed = Batcher::<u16>::new(config(&paths, Mode::Stream, prefetch)).unwrap();
            // Once ilerlet, sonra state'e don.
            let _ = collect(&mut resumed, 9);
            resumed.restore(&state).unwrap();
            assert_eq!(resumed.batches_consumed(), 4);
            assert_eq!(collect(&mut resumed, 6), expected);
        }
    }

    #[test]
    fn restore_rejects_foreign_weights_version() {
        let dir = TempDir::new("restore-version");
        let paths = make_shards(&dir);
        let mut batcher = Batcher::<u16>::new(config(&paths, Mode::Stream, 0)).unwrap();
        let _ = collect(&mut batcher, 2);
        let mut state = batcher.state();
        state.weights_version ^= 1;
        assert!(batcher.restore(&state).is_err());
        state = batcher.state();
        state.epoch += 1;
        assert!(batcher.restore(&state).is_err());
    }

    #[test]
    fn epoch_advances_with_consumed_batches() {
        let dir = TempDir::new("epoch");
        let paths = make_shards(&dir);
        let mut batcher = Batcher::<u16>::new(config(&paths, Mode::Stream, 0)).unwrap();
        let per_epoch = batcher.batches_per_epoch();
        assert!(per_epoch >= 1);
        for _ in 0..per_epoch {
            let _ = batcher.next_batch().unwrap();
        }
        assert_eq!(batcher.epoch(), 1);
        assert_eq!(batcher.state().epoch, 1);
    }

    #[test]
    fn buffer_pool_recycles_dropped_batches() {
        let dir = TempDir::new("pool");
        let paths = make_shards(&dir);
        let mut batcher = Batcher::<u16>::new(config(&paths, Mode::Stream, 0)).unwrap();
        let _ = batcher.next_batch().unwrap();
        let after_drop = batcher.buffer_pool_free();
        assert_eq!(after_drop, 2, "iki tampon havuza donmeli");
        let _ = batcher.next_batch().unwrap();
        assert_eq!(batcher.buffer_pool_free(), 2);
    }

    #[test]
    fn batch_shape_and_targets_are_shifted_inputs() {
        let dir = TempDir::new("shape");
        let paths = make_shards(&dir);
        let mut batcher = Batcher::<u16>::new(config(&paths, Mode::Stream, 0)).unwrap();
        let batch = batcher.next_batch().unwrap();
        assert_eq!((batch.rows(), batch.seq_len()), (4, 16));
        assert_eq!(batch.inputs().len(), 4 * 16);
        assert_eq!(batch.targets().len(), 4 * 16);
        // targets[r, t] == inputs[r, t+1] (pencere komsulugu)
        for row in 0..batch.rows() {
            for col in 0..batch.seq_len() - 1 {
                assert_eq!(
                    batch.targets()[row * batch.seq_len() + col],
                    batch.inputs()[row * batch.seq_len() + col + 1]
                );
            }
        }
    }
}
