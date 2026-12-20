//! V7 BTID shard'lari uzerinde deterministik sequence packing.
//!
//! Tasarim:
//! - Shard'lar dosya sirasiyla acilir (`*.btok` icin onlemli dizin taramasi,
//!   yol sirali); tum shard'lar ayni sozluk boyutu ve parmak izini paylasir.
//!   Tokenlar mmap uzerinden kopyasiz okunur.
//! - Token akisi BOS..EOS dokumanlari halinde paketlenir. Her satir `seq_len`
//!   uzunlugundadir; dokumanlar ardi ardina sigdirilir. Siradaki dokuman
//!   bosluga sigmiyorsa bosluk pad ile doldurulur ve dokuman yeni satirda
//!   baslar. Bir satirdan uzun dokumanlar satirlara bolunur (segment satirlar
//!   arasinda surer).
//! - Her token icin segment kimligi izlenir. Kayip maskesi segment sinirinda,
//!   satir sonunda ve pad konumlarinda 0'dir; hedef her zaman ayni segmentteki
//!   bir sonraki token'dir.
//! - Akis tukenince basa donulur (epoch artar). Durum `(shard, token, epoch)`
//!   imlecidir: ayni imlecten ayni batch dizisi uretilir (deterministik resume).
//!
//! Format sozlesmesi: `docs/btid-format.md` (BTID v2, little-endian u16).

use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

pub const HEADER_SIZE: usize = 20;
pub const MAGIC: &[u8; 4] = b"BTID";
pub const VERSION: u16 = 2;
pub const BOS_ID: u16 = 256;
pub const EOS_ID: u16 = 257;
pub const PAD_ID: u16 = 258;
/// Pad konumlari icin segment isareti.
pub const NO_SEGMENT: u16 = u16::MAX;

/// Tek bir BTID v2 shard'i (mmap, kopyasiz token gorunumu).
pub struct BtidShard {
    path: PathBuf,
    map: Mmap,
    vocab_size: usize,
    fingerprint: u64,
}

impl BtidShard {
    pub fn open(path: &Path) -> Result<Self, String> {
        if !cfg!(target_endian = "little") {
            return Err("BTID okuyucu little-endian platform gerektirir".to_string());
        }
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))?;
        if map.len() < HEADER_SIZE || &map[0..4] != MAGIC {
            return Err(format!("BTID magic gecersiz: {}", path.display()));
        }
        let version = u16::from_le_bytes(map[4..6].try_into().unwrap());
        if version != VERSION {
            return Err(format!(
                "desteklenmeyen BTID surumu {version}: {}",
                path.display()
            ));
        }
        let vocab_size = u32::from_le_bytes(map[8..12].try_into().unwrap()) as usize;
        let fingerprint = u64::from_le_bytes(map[12..20].try_into().unwrap());
        if (map.len() - HEADER_SIZE) % 2 != 0 {
            return Err(format!(
                "BTID token alani tek baytli (kesik): {}",
                path.display()
            ));
        }
        Ok(Self {
            path: path.to_path_buf(),
            map,
            vocab_size,
            fingerprint,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Zero-copy token dilimi (baslik 20 bayt, 2 hizali).
    pub fn tokens(&self) -> &[u16] {
        let bytes = &self.map[HEADER_SIZE..];
        debug_assert_eq!(bytes.as_ptr() as usize % 2, 0);
        // Guvenlik: mmap taban sayfa hizali, 20 cift; len basligin geri kalani / 2.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) }
    }

    pub fn len(&self) -> usize {
        (self.map.len() - HEADER_SIZE) / 2
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// BOS..EOS araliklari: [(baslangic, EOS sonrasi)]. Bozuk sinir hatadir.
    pub fn document_spans(&self) -> Result<Vec<(usize, usize)>, String> {
        let tokens = self.tokens();
        let mut spans = Vec::new();
        let mut start: Option<usize> = None;
        for (index, &token) in tokens.iter().enumerate() {
            match token {
                BOS_ID => {
                    if start.is_some() {
                        return Err(format!(
                            "ic ice BOS (konum {index}): {}",
                            self.path.display()
                        ));
                    }
                    start = Some(index);
                }
                EOS_ID => match start.take() {
                    Some(begin) => spans.push((begin, index + 1)),
                    None => {
                        return Err(format!(
                            "BOS olmadan EOS (konum {index}): {}",
                            self.path.display()
                        ))
                    }
                },
                _ => {}
            }
        }
        if let Some(begin) = start {
            return Err(format!(
                "EOS olmadan BOS (konum {begin}): {}",
                self.path.display()
            ));
        }
        Ok(spans)
    }
}

/// Ayni sozluk parmak izini paylasan shard kumesi.
pub struct ShardSet {
    shards: Vec<BtidShard>,
    fingerprint: u64,
    vocab_size: usize,
}

impl ShardSet {
    pub fn open_paths(paths: Vec<PathBuf>) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("shard listesi bos olamaz".to_string());
        }
        let mut shards = Vec::with_capacity(paths.len());
        for path in &paths {
            shards.push(BtidShard::open(path)?);
        }
        let fingerprint = shards[0].fingerprint();
        let vocab_size = shards[0].vocab_size();
        for shard in &shards[1..] {
            if shard.fingerprint() != fingerprint || shard.vocab_size() != vocab_size {
                return Err(format!(
                    "shard basligi uyusmuyor (sozluk boyutu/parmak izi): {}",
                    shard.path().display()
                ));
            }
        }
        Ok(Self {
            shards,
            fingerprint,
            vocab_size,
        })
    }

    /// Dizin agacindaki tum `.btok` dosyalarini yol sirasiyla acar.
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let mut paths = Vec::new();
        collect_btok(dir, &mut paths)?;
        paths.sort();
        if paths.is_empty() {
            return Err(format!("dizin altinda .btok yok: {}", dir.display()));
        }
        Self::open_paths(paths)
    }

    /// Manifest: satir basina bir shard yolu (`#` yorum, bos satir atlanir).
    /// Goreceli yollar manifest dizinine gore cozulur.
    pub fn open_manifest(manifest: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(manifest)
            .map_err(|e| format!("{}: {e}", manifest.display()))?;
        let base = manifest.parent().unwrap_or_else(|| Path::new("."));
        let mut paths = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let path = Path::new(line);
            paths.push(if path.is_absolute() {
                path.to_path_buf()
            } else {
                base.join(path)
            });
        }
        Self::open_paths(paths)
    }

    pub fn shards(&self) -> &[BtidShard] {
        &self.shards
    }

    pub fn len(&self) -> usize {
        self.shards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }

    pub fn total_tokens(&self) -> usize {
        self.shards.iter().map(BtidShard::len).sum()
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

fn collect_btok(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect_btok(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "btok") {
            out.push(path);
        }
    }
    Ok(())
}

/// Paketleme yapilandirmasi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackingConfig {
    pub seq_len: usize,
    pub batch_size: usize,
    pub pad_token: u16,
}

impl PackingConfig {
    pub fn new(seq_len: usize, batch_size: usize) -> Self {
        Self {
            seq_len,
            batch_size,
            pad_token: PAD_ID,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.seq_len < 2 {
            return Err("seq_len en az 2 olmali (hedef icin bir sonraki token gerekir)".to_string());
        }
        if self.batch_size < 1 {
            return Err("batch_size pozitif olmali".to_string());
        }
        if self.pad_token == BOS_ID || self.pad_token == EOS_ID {
            return Err("pad_token BOS/EOS olamaz".to_string());
        }
        Ok(())
    }
}

/// Tek bir paketlenmis batch: [rows, seq_len] duz diziler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedBatch {
    input_ids: Vec<u16>,
    targets: Vec<u16>,
    loss_mask: Vec<u8>,
    segment_ids: Vec<u16>,
    rows: usize,
    seq_len: usize,
    documents: usize,
    valid_tokens: usize,
}

impl PackedBatch {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// [rows, seq_len] girdi tokenlari (pad dahil).
    pub fn input_ids(&self) -> &[u16] {
        &self.input_ids
    }

    /// [rows, seq_len] hedefler; maskesiz konumlarda pad token.
    pub fn targets(&self) -> &[u16] {
        &self.targets
    }

    /// [rows, seq_len] kayip maskesi: 1 = kayba girer, 0 = yok sayilir.
    pub fn loss_mask(&self) -> &[u8] {
        &self.loss_mask
    }

    /// [rows, seq_len] segment kimligi; pad konumlari [`NO_SEGMENT`].
    pub fn segment_ids(&self) -> &[u16] {
        &self.segment_ids
    }

    /// Bu batch'te baslayan dokuman sayisi.
    pub fn documents_started(&self) -> usize {
        self.documents
    }

    /// Pad olmayan token sayisi.
    pub fn valid_tokens(&self) -> usize {
        self.valid_tokens
    }

    /// Kayba giren hedef sayisi (maske toplami).
    pub fn loss_tokens(&self) -> usize {
        self.loss_mask.iter().map(|&m| m as usize).sum()
    }
}

/// Batcher imleci; resume icin seri hale getirilebilir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackingState {
    pub shard: usize,
    pub token: usize,
    pub epoch: u64,
    pub fingerprint: u64,
    pub rows_emitted: u64,
    pub documents: u64,
    /// Imlecte bekleyen dokuman parcasinin token sayisi (0 = dokuman basinda).
    pub pending: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cursor {
    shard: usize,
    token: usize,
}

/// Deterministik paketleyici: shard sirasi korunur, durum geri yuklenebilir.
pub struct PackingBatcher {
    shards: ShardSet,
    config: PackingConfig,
    cursor: Cursor,
    /// Mevcut dokumanin henuz tuketilmemis tokenlari.
    pending: VecDeque<u16>,
    epoch: u64,
    rows_emitted: u64,
    documents: u64,
}

impl PackingBatcher {
    pub fn new(shards: ShardSet, config: PackingConfig) -> Result<Self, String> {
        config.validate()?;
        if shards.total_tokens() == 0 {
            return Err("shard'larda hic token yok".to_string());
        }
        let mut batcher = Self {
            shards,
            config,
            cursor: Cursor { shard: 0, token: 0 },
            pending: VecDeque::new(),
            epoch: 0,
            rows_emitted: 0,
            documents: 0,
        };
        batcher.normalize_cursor();
        Ok(batcher)
    }

    pub fn config(&self) -> PackingConfig {
        self.config
    }

    pub fn shards(&self) -> &ShardSet {
        &self.shards
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn rows_emitted(&self) -> u64 {
        self.rows_emitted
    }

    pub fn documents_started(&self) -> u64 {
        self.documents
    }

    pub fn state(&self) -> PackingState {
        let mut cursor = self.cursor;
        // Kanonik durum: bos shard'lari atla (pending bos ise).
        if self.pending.is_empty() {
            cursor = self.normalized(cursor);
        }
        PackingState {
            shard: cursor.shard,
            token: cursor.token,
            epoch: self.epoch,
            fingerprint: self.shards.fingerprint(),
            rows_emitted: self.rows_emitted,
            documents: self.documents,
            pending: self.pending.len(),
        }
    }

    /// Durumu geri yukler: parmak izi uyusmali; pending dokuman sonu yeniden
    /// kurulur. Boylece ayni imlecten ayni batch dizisi uretilir.
    pub fn restore(&mut self, state: &PackingState) -> Result<(), String> {
        if state.fingerprint != self.shards.fingerprint() {
            return Err(format!(
                "shard parmak izi uyusmuyor: state {}, guncel {}",
                state.fingerprint,
                self.shards.fingerprint()
            ));
        }
        if state.shard > self.shards.len() {
            return Err(format!("gecersiz shard indeksi: {}", state.shard));
        }
        if state.shard < self.shards.len()
            && state.token > self.shards.shards()[state.shard].len()
        {
            return Err(format!(
                "gecersiz token konumu: shard {} / {}",
                state.shard, state.token
            ));
        }
        self.cursor = Cursor {
            shard: state.shard,
            token: state.token,
        };
        self.normalize_cursor();
        self.pending.clear();
        self.rebuild_pending(state.pending)?;
        self.epoch = state.epoch;
        self.rows_emitted = state.rows_emitted;
        self.documents = state.documents;
        Ok(())
    }

    pub fn next_batch(&mut self) -> Result<PackedBatch, String> {
        let rows = self.config.batch_size;
        let cols = self.config.seq_len;
        let pad = self.config.pad_token;
        let documents_before = self.documents;

        let mut input_ids = vec![pad; rows * cols];
        let mut targets = vec![pad; rows * cols];
        let mut loss_mask = vec![0u8; rows * cols];
        let mut segment_ids = vec![NO_SEGMENT; rows * cols];

        let mut row_tokens = Vec::with_capacity(cols);
        let mut row_segments = Vec::with_capacity(cols);
        for row in 0..rows {
            self.fill_row(&mut row_tokens, &mut row_segments)?;
            let base = row * cols;
            input_ids[base..base + cols].copy_from_slice(&row_tokens);
            segment_ids[base..base + cols].copy_from_slice(&row_segments);
            for col in 0..cols - 1 {
                let index = base + col;
                if row_tokens[col] != pad
                    && row_tokens[col + 1] != pad
                    && row_segments[col] != NO_SEGMENT
                    && row_segments[col] == row_segments[col + 1]
                {
                    targets[index] = row_tokens[col + 1];
                    loss_mask[index] = 1;
                }
            }
        }
        self.rows_emitted += rows as u64;
        let valid_tokens = input_ids.iter().filter(|&&token| token != pad).count();
        Ok(PackedBatch {
            input_ids,
            targets,
            loss_mask,
            segment_ids,
            rows,
            seq_len: cols,
            documents: (self.documents - documents_before) as usize,
            valid_tokens,
        })
    }

    fn fill_row(&mut self, tokens: &mut Vec<u16>, segments: &mut Vec<u16>) -> Result<(), String> {
        tokens.clear();
        segments.clear();
        let seq_len = self.config.seq_len;
        let mut segment = 0u16;
        while tokens.len() < seq_len {
            if self.pending.is_empty() {
                if !self.load_next_document()? {
                    break;
                }
                if !tokens.is_empty() {
                    segment += 1;
                }
            }
            let remaining = seq_len - tokens.len();
            let pending_len = self.pending.len();
            let take = if pending_len <= remaining {
                pending_len
            } else if pending_len > seq_len {
                // Satirdan uzun dokuman: satiri doldur, devami sonraki satirda.
                remaining
            } else {
                // Bosluga sigmayan dokuman: bosluk pad, dokuman yeni satirda.
                0
            };
            if take == 0 {
                break;
            }
            tokens.extend(self.pending.drain(..take));
            segments.extend(std::iter::repeat(segment).take(take));
            self.cursor.token += take;
        }
        while tokens.len() < seq_len {
            tokens.push(self.config.pad_token);
            segments.push(NO_SEGMENT);
        }
        Ok(())
    }

    /// Siradaki dokumani pending'e alir; akis bittiyse basa doner (epoch + 1).
    fn load_next_document(&mut self) -> Result<bool, String> {
        let mut wrapped = false;
        loop {
            if self.cursor.shard >= self.shards.len() {
                if wrapped {
                    return Err("shard'larda gecerli dokuman bulunamadi".to_string());
                }
                self.cursor = Cursor { shard: 0, token: 0 };
                self.epoch += 1;
                wrapped = true;
                continue;
            }
            let shard = &self.shards.shards()[self.cursor.shard];
            let tokens = shard.tokens();
            let position = self.cursor.token;
            if position >= tokens.len() {
                self.cursor.shard += 1;
                self.cursor.token = 0;
                continue;
            }
            if tokens[position] != BOS_ID {
                return Err(format!(
                    "dokuman BOS ile baslamiyor (shard {}, konum {}): {}",
                    self.cursor.shard,
                    position,
                    shard.path().display()
                ));
            }
            let end = tokens[position..]
                .iter()
                .position(|&token| token == EOS_ID)
                .map(|offset| position + offset + 1)
                .ok_or_else(|| {
                    format!(
                        "EOS olmadan biten dokuman (shard {}, konum {}): {}",
                        self.cursor.shard,
                        position,
                        shard.path().display()
                    )
                })?;
            if tokens[position + 1..end].contains(&BOS_ID) {
                return Err(format!(
                    "ic ice BOS (shard {}, konum {}): {}",
                    self.cursor.shard,
                    position,
                    shard.path().display()
                ));
            }
            self.pending.extend(tokens[position..end].iter().copied());
            self.documents += 1;
            return Ok(true);
        }
    }

    fn normalized(&self, mut cursor: Cursor) -> Cursor {
        while cursor.shard < self.shards.len()
            && cursor.token >= self.shards.shards()[cursor.shard].len()
        {
            cursor.shard += 1;
            cursor.token = 0;
        }
        cursor
    }

    fn normalize_cursor(&mut self) {
        self.cursor = self.normalized(self.cursor);
    }

    /// Imlec dokuman ortasindaysa kalan dokumani pending'e geri kurar.
    ///
    /// `pending_len`, checkpoint anindaki bekleyen token sayisidir; 0 ise imlec
    /// dokuman basindadir. Aksi halde imlecten EOS'a kadar olan dilim birebir o
    /// uzunlukta olmalidir (deterministik resume dogrulamasi).
    fn rebuild_pending(&mut self, pending_len: usize) -> Result<(), String> {
        if pending_len == 0 {
            return Ok(());
        }
        if self.cursor.shard >= self.shards.len() {
            return Err("bekleyen dokuman var ama shard bitti".to_string());
        }
        let shard = &self.shards.shards()[self.cursor.shard];
        let tokens = shard.tokens();
        let position = self.cursor.token;
        if position >= tokens.len() {
            return Err(format!(
                "bekleyen dokuman konumu gecersiz (shard {}, konum {})",
                self.cursor.shard, position
            ));
        }
        let end = tokens[position..]
            .iter()
            .position(|&token| token == EOS_ID)
            .map(|offset| position + offset + 1)
            .ok_or_else(|| {
                format!(
                    "EOS olmadan biten dokuman (shard {}, konum {}): {}",
                    self.cursor.shard,
                    position,
                    shard.path().display()
                )
            })?;
        let available = end - position;
        if available != pending_len {
            return Err(format!(
                "bekleyen dokuman uzunlugu uyusmuyor: state {pending_len}, veri {available}"
            ));
        }
        self.pending.extend(tokens[position..end].iter().copied());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;

    fn write_shard(path: &Path, tokens: &[u16], fingerprint: u64) {
        write_shard_with_vocab(path, tokens, 1000, fingerprint);
    }

    fn write_shard_with_vocab(path: &Path, tokens: &[u16], vocab_size: u32, fingerprint: u64) {
        let mut bytes = Vec::with_capacity(HEADER_SIZE + tokens.len() * 2);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&vocab_size.to_le_bytes());
        bytes.extend_from_slice(&fingerprint.to_le_bytes());
        for token in tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// BOS + govde + EOS; govde tokenlari 260..860 arasinda (ozel kimlik yok).
    fn document(seed: u16, body: usize) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(body + 2);
        tokens.push(BOS_ID);
        for index in 0..body {
            tokens.push(260 + ((seed as usize * 37 + index) % 600) as u16);
        }
        tokens.push(EOS_ID);
        tokens
    }

    fn make_shards(dir: &TempDir, shard_count: usize, docs_per_shard: usize) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for shard in 0..shard_count {
            let mut tokens = Vec::new();
            for doc in 0..docs_per_shard {
                tokens.extend(document((shard * 100 + doc) as u16, 3 + (doc % 5) * 2));
            }
            let path = dir.path().join(format!("shard_{shard:05}.btok"));
            write_shard(&path, &tokens, 0xABCD);
            paths.push(path);
        }
        paths
    }

    fn config(seq_len: usize, batch_size: usize) -> PackingConfig {
        PackingConfig::new(seq_len, batch_size)
    }

    fn collect(batcher: &mut PackingBatcher, batches: usize) -> Vec<PackedBatch> {
        (0..batches)
            .map(|_| batcher.next_batch().unwrap())
            .collect()
    }

    /// Her satir icin yapisal degismezler: pad yalniz sonda, segmentler bitisik
    /// artan, maske yalnizca ayni segmentteki gercek bir sonraki token'da.
    fn assert_batch_invariants(batch: &PackedBatch) {
        let cols = batch.seq_len();
        for row in 0..batch.rows() {
            let base = row * cols;
            let mut padding = false;
            for col in 0..cols {
                let index = base + col;
                let token = batch.input_ids()[index];
                let segment = batch.segment_ids()[index];
                if token == PAD_ID {
                    padding = true;
                    assert_eq!(segment, NO_SEGMENT);
                    assert_eq!(batch.loss_mask()[index], 0);
                    assert_eq!(batch.targets()[index], PAD_ID);
                    continue;
                }
                assert!(!padding, "pad yalniz satir sonunda olmali");
                assert_ne!(segment, NO_SEGMENT);
                if col > 0 && batch.segment_ids()[index - 1] != segment {
                    assert_eq!(
                        batch.segment_ids()[index - 1] + 1,
                        segment,
                        "segment yalniz birer artar"
                    );
                    assert_eq!(token, BOS_ID, "yeni segment BOS ile baslar");
                }
                if batch.loss_mask()[index] == 1 {
                    assert_eq!(batch.targets()[index], batch.input_ids()[index + 1]);
                    assert_eq!(segment, batch.segment_ids()[index + 1]);
                } else {
                    assert_eq!(batch.targets()[index], PAD_ID);
                }
            }
        }
    }

    #[test]
    fn packing_fills_gaps_and_tracks_segments() {
        let dir = TempDir::new("pack-gaps");
        // Iki tur: dokuman uzunluklari 7, 7, 10, 5 (BOS+govde+EOS).
        let mut tokens = Vec::new();
        for _ in 0..2 {
            for body in [5usize, 5, 8, 3] {
                tokens.extend(document(1, body));
            }
        }
        let path = dir.path().join("shard.btok");
        write_shard(&path, &tokens, 42);
        let shards = ShardSet::open_paths(vec![path]).unwrap();
        let mut batcher = PackingBatcher::new(shards, config(16, 3)).unwrap();

        let batch = batcher.next_batch().unwrap();
        assert_batch_invariants(&batch);
        // Satir 0: 7 + 7 = 14 dolu, 10'luk dokuman 2'lik bosluga sigmaz -> 2 pad.
        assert_eq!(batch.input_ids()[..14], tokens[..14]);
        assert_eq!(batch.input_ids()[14..16], [PAD_ID, PAD_ID]);
        assert_eq!(
            &batch.segment_ids()[0..16],
            &[
                0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, NO_SEGMENT, NO_SEGMENT
            ]
        );
        // Satir 1: 10 + 5 = 15 dolu, 1 pad.
        assert_eq!(batch.input_ids()[16..31], tokens[14..29]);
        assert_eq!(batch.input_ids()[31], PAD_ID);
        // Satir 2: 7 + 7 = 14 dolu, 2 pad.
        assert_eq!(batch.input_ids()[32..46], tokens[29..43]);
        assert_eq!(batch.input_ids()[46..48], [PAD_ID, PAD_ID]);
        // Maske: her segmentin son tokeni maskeli -> 12 + 13 + 12 hedef.
        assert_eq!(batch.loss_tokens(), 12 + 13 + 12);
        assert_eq!(batch.valid_tokens(), 14 + 15 + 14);
        assert_eq!(batch.documents_started(), 7);
    }

    #[test]
    fn shard_order_is_preserved() {
        let dir = TempDir::new("pack-order");
        let paths = make_shards(&dir, 3, 4);
        let shards = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(shards.len(), 3);
        let mut batcher = PackingBatcher::new(shards, config(32, 2)).unwrap();
        let batch = batcher.next_batch().unwrap();

        // Beklenen akis: shard yolu sirasi, shard icinde dokuman sirasi.
        let mut expected = Vec::new();
        for path in &paths {
            let shard = BtidShard::open(path).unwrap();
            expected.extend_from_slice(shard.tokens());
        }
        let actual: Vec<u16> = batch
            .input_ids()
            .iter()
            .copied()
            .filter(|&token| token != PAD_ID)
            .collect();
        assert_eq!(actual, expected[..actual.len()]);
        assert_batch_invariants(&batch);
    }

    #[test]
    fn long_document_is_split_across_rows() {
        let dir = TempDir::new("pack-long");
        let long = document(9, 38); // 40 token
        let path = dir.path().join("shard.btok");
        write_shard(&path, &long, 7);
        let shards = ShardSet::open_paths(vec![path]).unwrap();
        let mut batcher = PackingBatcher::new(shards, config(16, 3)).unwrap();
        let batch = batcher.next_batch().unwrap();
        assert_batch_invariants(&batch);

        let reconstructed: Vec<u16> = batch
            .input_ids()
            .iter()
            .copied()
            .filter(|&token| token != PAD_ID)
            .collect();
        assert_eq!(&reconstructed[..long.len()], long.as_slice());
        // Veri tukendi: satir 2'nin 8. konumunda yeni epoch'un dokumani BOS ile baslar.
        assert_eq!(reconstructed[long.len()], BOS_ID);
        assert!(batcher.epoch() >= 1);
        // Satir 0 ve 1 tamamen dokuman; satir sonu maskesi 0 (hedef satirda yok).
        for row in 0..2 {
            let last = row * 16 + 15;
            assert_eq!(batch.loss_mask()[last], 0);
            assert_eq!(batch.targets()[last], PAD_ID);
        }
        // Satir 1 dokuman ortasinda baslar: BOS degil.
        assert_ne!(batch.input_ids()[16], BOS_ID);
    }

    #[test]
    fn stream_wraps_with_epoch() {
        let dir = TempDir::new("pack-wrap");
        let path = dir.path().join("shard.btok");
        write_shard(&path, &document(3, 3), 5); // 5 token
        let shards = ShardSet::open_paths(vec![path]).unwrap();
        let mut batcher = PackingBatcher::new(shards, config(8, 2)).unwrap();
        assert_eq!(batcher.epoch(), 0);
        let batch = batcher.next_batch().unwrap();
        assert!(batcher.epoch() >= 1, "kisa veri ayni batch icinde donmeli");
        assert_batch_invariants(&batch);
        // Ikinci satir yeni epoch'un dokumaniyla dolar.
        assert_eq!(batch.valid_tokens(), 5 + 5);
    }

    #[test]
    fn state_restore_continues_exactly() {
        let dir = TempDir::new("pack-resume");
        make_shards(&dir, 3, 12);
        let open = || {
            PackingBatcher::new(ShardSet::open_dir(dir.path()).unwrap(), config(32, 2)).unwrap()
        };

        let mut source = open();
        let _ = collect(&mut source, 3);
        let state = source.state();
        let expected = collect(&mut source, 3);

        let mut resumed = open();
        let _ = collect(&mut resumed, 7); // ilerlet, sonra geri don
        resumed.restore(&state).unwrap();
        assert_eq!(resumed.state(), state);
        assert_eq!(collect(&mut resumed, 3), expected);
    }

    #[test]
    fn restore_rejects_foreign_data() {
        let dir = TempDir::new("pack-foreign");
        make_shards(&dir, 2, 4);
        let mut batcher =
            PackingBatcher::new(ShardSet::open_dir(dir.path()).unwrap(), config(16, 1)).unwrap();
        let _ = batcher.next_batch().unwrap();
        let mut state = batcher.state();
        state.fingerprint ^= 1;
        assert!(batcher.restore(&state).is_err());
        state = batcher.state();
        state.token = usize::MAX;
        assert!(batcher.restore(&state).is_err());
    }

    #[test]
    fn manifest_matches_directory_input() {
        let dir = TempDir::new("pack-manifest");
        let paths = make_shards(&dir, 2, 5);
        let manifest = dir.path().join("shards.txt");
        let text = paths
            .iter()
            .map(|path| {
                format!(
                    "# test manifesti\n{}\n",
                    path.file_name().unwrap().to_string_lossy()
                )
            })
            .collect::<String>();
        std::fs::write(&manifest, text).unwrap();

        let mut from_dir =
            PackingBatcher::new(ShardSet::open_dir(dir.path()).unwrap(), config(24, 2)).unwrap();
        let mut from_manifest =
            PackingBatcher::new(ShardSet::open_manifest(&manifest).unwrap(), config(24, 2))
                .unwrap();
        assert_eq!(from_dir.next_batch().unwrap(), from_manifest.next_batch().unwrap());
    }

    #[test]
    fn malformed_shards_are_rejected() {
        let dir = TempDir::new("pack-malformed");

        let bad_magic = dir.path().join("bad_magic.btok");
        std::fs::write(&bad_magic, b"NOPE").unwrap();
        assert!(BtidShard::open(&bad_magic).is_err());

        let odd = dir.path().join("odd.btok");
        write_shard(&odd, &[BOS_ID, 300], 1);
        let mut bytes = std::fs::read(&odd).unwrap();
        bytes.push(0);
        std::fs::write(&odd, bytes).unwrap();
        assert!(BtidShard::open(&odd).is_err());

        let no_eos = dir.path().join("no_eos.btok");
        write_shard(&no_eos, &[BOS_ID, 300, 301], 1);
        let shards = ShardSet::open_paths(vec![no_eos]).unwrap();
        let mut batcher = PackingBatcher::new(shards, config(8, 1)).unwrap();
        assert!(batcher.next_batch().is_err());

        let not_bos = dir.path().join("not_bos.btok");
        write_shard(&not_bos, &[300, 301, EOS_ID], 1);
        let shards = ShardSet::open_paths(vec![not_bos]).unwrap();
        let mut batcher = PackingBatcher::new(shards, config(8, 1)).unwrap();
        assert!(batcher.next_batch().is_err());
    }

    #[test]
    fn mismatched_shard_headers_are_rejected() {
        let dir = TempDir::new("pack-headers");
        let a = dir.path().join("a.btok");
        let b = dir.path().join("b.btok");
        write_shard_with_vocab(&a, &document(1, 3), 1000, 1);
        write_shard_with_vocab(&b, &document(2, 3), 1000, 2);
        assert!(ShardSet::open_paths(vec![a.clone(), b.clone()]).is_err());
        let c = dir.path().join("c.btok");
        write_shard_with_vocab(&c, &document(3, 3), 2000, 1);
        assert!(ShardSet::open_paths(vec![a, c]).is_err());
    }

    /// Gercek V7 verisi varsa acilir: shard sayisi ve ilk batch dogrulanir.
    #[test]
    fn real_v7_data_opens_when_present() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/tokenized_v7");
        if !dir.is_dir() {
            return; // veri yok: duman testi atlanir
        }
        let shards = ShardSet::open_dir(&dir).unwrap();
        assert!(!shards.is_empty());
        eprintln!(
            "V7: {} shard, {} token, vocab {}",
            shards.len(),
            shards.total_tokens(),
            shards.vocab_size()
        );
        let mut batcher = PackingBatcher::new(shards, config(64, 2)).unwrap();
        let batch = batcher.next_batch().unwrap();
        assert_batch_invariants(&batch);
        assert!(batch.valid_tokens() > 0);
    }
}
