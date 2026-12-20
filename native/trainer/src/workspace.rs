//! Yeniden kullanilabilir aktivasyon workspace'i: omur tabanli yerlesim.
//!
//! Egitim dongusunde her adim ayni sekildeki gecici tamponlari ister. Tek bir
//! buyuk tamponu yeniden kullanmak, her adimda ayri tahsis yapmaktan hem hizli
//! hem de ongorulebilir bellek demektir. Bu modul iki parcadan olusur:
//!
//! - [`WorkspaceLayout`]: isteklerin (ad, bayt, ilk adim, son adim) omur
//!   cizelgesinden deterministik bir yerlesim hesaplar. Omurleri cakismayan
//!   istekler ayni ofseti paylasir; her ofset `DEFAULT_ALIGNMENT` (256B)
//!   hizalidir. Tepe bellek en yuksek su isaretidir.
//! - [`Workspace`]: yerlesimi tek bir `Vec<u8>` uzerinde somutlastirir ve
//!   isimle dilim erisimi verir.
//!
//! Yerlesim saf aritmetiktir; GPU ya da is parcacigi gerektirmez.

/// Varsayilan hizalama (bayt): tensor cekirdekleri 256B hizali erisim bekler.
pub const DEFAULT_ALIGNMENT: usize = 256;

/// `value` degerini `align` sinirina yukari yuvarlar (align 2'nin kuvveti).
#[inline]
pub fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

/// Tek bir workspace tampon istegi.
///
/// `first_step`/`last_step` yurutme cizelgesindeki kullanim araligidir
/// (kapali aralik): tampon bu aralikta canli sayilir.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub name: String,
    pub bytes: usize,
    pub first_step: u32,
    pub last_step: u32,
}

impl Request {
    pub fn new(name: impl Into<String>, bytes: usize, first_step: u32, last_step: u32) -> Self {
        Self {
            name: name.into(),
            bytes,
            first_step,
            last_step,
        }
    }
}

/// Yerlesimdeki tek bir tampon dilimi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub name: String,
    /// Tampon basina gore bayt ofseti; `align` katidir.
    pub offset: usize,
    /// Istenen boyut (bayt).
    pub bytes: usize,
    /// Hizalanmis, dolayisiyla rezerve edilen boyut (bayt).
    pub reserved: usize,
    pub first_step: u32,
    pub last_step: u32,
}

/// Deterministik omur tabanli yerlesim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceLayout {
    align: usize,
    slots: Vec<Slot>,
    peak_bytes: usize,
    reused_slots: usize,
}

impl WorkspaceLayout {
    /// Isteklerden yerlesim kurar (ilk uyan en iyi uyum + yuksek-su isareti).
    pub fn build(requests: &[Request], align: usize) -> Result<Self, String> {
        if align == 0 || !align.is_power_of_two() {
            return Err(format!("hizalama 2'nin kuvveti olmali: {align}"));
        }
        let mut seen = std::collections::HashSet::new();
        for request in requests {
            if request.bytes == 0 {
                return Err(format!("'{}': boyut sifir olamaz", request.name));
            }
            if request.first_step > request.last_step {
                return Err(format!(
                    "'{}': ilk adim ({}) son adimdan ({}) buyuk",
                    request.name, request.first_step, request.last_step
                ));
            }
            if !seen.insert(request.name.as_str()) {
                return Err(format!("yinelenen istek adi: {}", request.name));
            }
        }

        // Ayni adimda baslayanlar kucuk omur once (deterministik sira ada gore).
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by(|&a, &b| {
            let (ra, rb) = (&requests[a], &requests[b]);
            (ra.first_step, ra.last_step, ra.name.as_str()).cmp(&(
                rb.first_step,
                rb.last_step,
                rb.name.as_str(),
            ))
        });

        let mut slots: Vec<Option<Slot>> = vec![None; requests.len()];
        // Canli dilimler: (son adim, ofset, rezerve).
        let mut live: Vec<(u32, usize, usize)> = Vec::new();
        // Serbest bloklar: (ofset, boyut), ofsete gore sirali.
        let mut free: Vec<(usize, usize)> = Vec::new();
        let mut bump = 0usize;
        let mut reused = 0usize;

        for &index in &order {
            let request = &requests[index];
            // Omru bu adimda baslamadan biten dilimleri serbest birak.
            let mut position = 0;
            while position < live.len() {
                if live[position].0 < request.first_step {
                    let (_, offset, size) = live.swap_remove(position);
                    free.push((offset, size));
                } else {
                    position += 1;
                }
            }
            coalesce(&mut free);

            let reserved = align_up(request.bytes, align);
            let mut best: Option<usize> = None;
            for (candidate, &(_, size)) in free.iter().enumerate() {
                if size >= reserved
                    && best.is_none_or(|current: usize| free[current].1 > size)
                {
                    best = Some(candidate);
                }
            }
            let offset = match best {
                Some(candidate) => {
                    let (offset, size) = free[candidate];
                    if size == reserved {
                        free.remove(candidate);
                    } else {
                        free[candidate] = (offset + reserved, size - reserved);
                    }
                    reused += 1;
                    offset
                }
                None => {
                    let offset = bump;
                    bump += reserved;
                    offset
                }
            };

            slots[index] = Some(Slot {
                name: request.name.clone(),
                offset,
                bytes: request.bytes,
                reserved,
                first_step: request.first_step,
                last_step: request.last_step,
            });
            live.push((request.last_step, offset, reserved));
        }

        Ok(Self {
            align,
            slots: slots
                .into_iter()
                .map(|slot| slot.expect("her istek icin dilim atanir"))
                .collect(),
            peak_bytes: bump,
            reused_slots: reused,
        })
    }

    pub fn align(&self) -> usize {
        self.align
    }

    /// Tepe bellek: rezerve edilen en yuksek bayt ofseti.
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Baska bir istegin boslugunu devralan dilim sayisi.
    pub fn reused_slots(&self) -> usize {
        self.reused_slots
    }

    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    pub fn slot(&self, name: &str) -> Option<&Slot> {
        self.slots.iter().find(|slot| slot.name == name)
    }

    pub fn offset(&self, name: &str) -> Option<usize> {
        self.slot(name).map(|slot| slot.offset)
    }

    /// Ayni anda canli olmayan dilimlerin bayt araliklari cakismamali.
    /// (Yerlesimin dogruluk kontrolu; testlerde ve hata ayiklamada kullanilir.)
    pub fn verify_no_overlap(&self) -> Result<(), String> {
        for (a_index, a) in self.slots.iter().enumerate() {
            for b in &self.slots[a_index + 1..] {
                let bytes_overlap =
                    a.offset < b.offset + b.reserved && b.offset < a.offset + a.reserved;
                if !bytes_overlap {
                    continue;
                }
                let lives_overlap =
                    a.first_step <= b.last_step && b.first_step <= a.last_step;
                if lives_overlap {
                    return Err(format!(
                        "{} ve {} ayni ofseti canli omurlerde paylasiyor (ofset {})",
                        a.name, b.name, a.offset
                    ));
                }
            }
        }
        Ok(())
    }
}

fn coalesce(blocks: &mut Vec<(usize, usize)>) {
    blocks.sort_by_key(|block| block.0);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
    for &(offset, size) in blocks.iter() {
        match merged.last_mut() {
            Some(last) if last.0 + last.1 == offset => last.1 += size,
            _ => merged.push((offset, size)),
        }
    }
    *blocks = merged;
}

/// Yerlesimin somut tamponu: tek tahsis, isimle erisilen dilimler.
#[derive(Clone, Debug)]
pub struct Workspace {
    layout: WorkspaceLayout,
    buffer: Vec<u8>,
}

impl Workspace {
    /// Tepe bellek kadar tek bir sifir tampon ayirir.
    pub fn new(layout: WorkspaceLayout) -> Self {
        let buffer = vec![0u8; layout.peak_bytes()];
        Self { layout, buffer }
    }

    pub fn layout(&self) -> &WorkspaceLayout {
        &self.layout
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buffer
    }

    pub fn slot(&self, name: &str) -> Option<&[u8]> {
        let slot = self.layout.slot(name)?;
        Some(&self.buffer[slot.offset..slot.offset + slot.bytes])
    }

    pub fn slot_mut(&mut self, name: &str) -> Option<&mut [u8]> {
        let slot = self.layout.slot(name)?;
        Some(&mut self.buffer[slot.offset..slot.offset + slot.bytes])
    }

    /// f32 gorunumu: ofsetler 256B hizali oldugundan 4 bayt hizalama garantidir;
    /// dilim boyutu 4'un kati degilse `None`.
    pub fn f32_slot_mut(&mut self, name: &str) -> Option<&mut [f32]> {
        let slot = self.layout.slot(name)?;
        if slot.bytes % 4 != 0 {
            return None;
        }
        let bytes = &mut self.buffer[slot.offset..slot.offset + slot.bytes];
        let pointer = bytes.as_mut_ptr();
        debug_assert_eq!(pointer as usize % 4, 0, "256B hizalama 4B hizalamayi kapsar");
        // Guvenlik: pointer 4 bayt hizali (256B hizali ofset), uzunluk 4'un kati,
        // tampon sahipligi `&mut self` ile tekellesir.
        Some(unsafe { std::slice::from_raw_parts_mut(pointer.cast::<f32>(), bytes.len() / 4) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(name: &str, bytes: usize, first: u32, last: u32) -> Request {
        Request::new(name, bytes, first, last)
    }

    #[test]
    fn align_up_rounds_to_boundary() {
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(255, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
        assert_eq!(align_up(100, 8), 104);
    }

    #[test]
    fn disjoint_lifetimes_reuse_one_region() {
        let layout = WorkspaceLayout::build(
            &[
                request("forward", 100, 0, 1),
                request("backward", 100, 2, 3),
            ],
            DEFAULT_ALIGNMENT,
        )
        .unwrap();
        assert_eq!(layout.peak_bytes(), 256);
        assert_eq!(layout.offset("forward"), Some(0));
        assert_eq!(layout.offset("backward"), Some(0));
        assert_eq!(layout.reused_slots(), 1);
        layout.verify_no_overlap().unwrap();
    }

    #[test]
    fn overlapping_lifetimes_get_distinct_regions() {
        let layout = WorkspaceLayout::build(
            &[
                request("a", 100, 0, 2),
                request("b", 100, 1, 3),
            ],
            DEFAULT_ALIGNMENT,
        )
        .unwrap();
        assert_eq!(layout.peak_bytes(), 512);
        assert_ne!(layout.offset("a"), layout.offset("b"));
        assert_eq!(layout.reused_slots(), 0);
        layout.verify_no_overlap().unwrap();
    }

    #[test]
    fn freed_blocks_coalesce_for_larger_reuse() {
        // A [0,1] ve C [1,2] canliyken B [3,4] gelir: A ve C serbest kalinca
        // bitisik iki 256B blok birlesir ve B ofset 0'i devralir.
        let layout = WorkspaceLayout::build(
            &[
                request("A", 100, 0, 1),
                request("C", 100, 1, 2),
                request("B", 300, 3, 4),
            ],
            DEFAULT_ALIGNMENT,
        )
        .unwrap();
        assert_eq!(layout.peak_bytes(), 512);
        assert_eq!(layout.offset("A"), Some(0));
        assert_eq!(layout.offset("C"), Some(256));
        assert_eq!(layout.offset("B"), Some(0));
        assert_eq!(layout.reused_slots(), 1);
        layout.verify_no_overlap().unwrap();
    }

    #[test]
    fn offsets_are_aligned_and_sizes_rounded() {
        let layout = WorkspaceLayout::build(
            &[
                request("a", 1, 0, 0),
                request("b", 257, 1, 1),
                request("c", 513, 2, 2),
            ],
            DEFAULT_ALIGNMENT,
        )
        .unwrap();
        for slot in layout.slots() {
            assert_eq!(slot.offset % DEFAULT_ALIGNMENT, 0);
            assert_eq!(slot.reserved % DEFAULT_ALIGNMENT, 0);
            assert!(slot.reserved >= slot.bytes);
        }
        // Omurler cakismadigi icin hepsi ayni bolgeyi paylasir: tepe tek istek.
        assert_eq!(layout.peak_bytes(), 768);
    }

    #[test]
    fn invalid_requests_are_rejected() {
        assert!(WorkspaceLayout::build(&[request("a", 0, 0, 1)], 256).is_err());
        assert!(WorkspaceLayout::build(&[request("a", 1, 2, 1)], 256).is_err());
        assert!(WorkspaceLayout::build(
            &[request("a", 1, 0, 1), request("a", 2, 2, 3)],
            256
        )
        .is_err());
        assert!(WorkspaceLayout::build(&[request("a", 1, 0, 1)], 3).is_err());
    }

    #[test]
    fn workspace_exposes_named_views() {
        let layout = WorkspaceLayout::build(
            &[
                request("activations", 64, 0, 1),
                request("scratch", 32, 2, 3),
            ],
            DEFAULT_ALIGNMENT,
        )
        .unwrap();
        let mut workspace = Workspace::new(layout);
        assert_eq!(workspace.bytes().len(), 256);
        workspace.slot_mut("activations").unwrap().fill(7);
        assert_eq!(workspace.slot("activations").unwrap(), &[7u8; 64]);
        let floats = workspace.f32_slot_mut("activations").unwrap();
        assert_eq!(floats.len(), 16);
        floats[0] = 1.5;
        // Omurler cakismaz: scratch ayni bolgeyi devralir (yeniden kullanim).
        let layout = workspace.layout();
        assert_eq!(layout.offset("activations"), layout.offset("scratch"));
        workspace.slot_mut("scratch").unwrap().fill(9);
        assert_eq!(workspace.slot("activations").unwrap()[0], 9);
        assert!(workspace.slot("yok").is_none());
        assert!(workspace.slot_mut("yok").is_none());
    }

    #[test]
    fn f32_view_rejects_unaligned_length() {
        let layout =
            WorkspaceLayout::build(&[request("odd", 6, 0, 0)], DEFAULT_ALIGNMENT).unwrap();
        let mut workspace = Workspace::new(layout);
        assert!(workspace.f32_slot_mut("odd").is_none());
    }
}
