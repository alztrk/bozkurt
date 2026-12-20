"""RG-LRU skaler ozyinelemesi icin tarama (scan) algoritmalari.

Kanal basina bagimsiz ozyineleme::

    h_t = a_t * h_{t-1} + b_t,        y_t = h_t

``a`` bir decay carpanidir (RG-LRU'da ``a_t = sigmoid(...)``, yani ``[0, 1]``);
``b`` drive terimidir (RG-LRU'da ``sqrt(1 - a^2) * i * x``). Durum
``h in (B, H, D)`` tasinir; ``a`` skaler, ``(B, T, H)`` (baslik basina ortak) ya
da ``(B, T, H, D)`` olabilir.

Associative operator
--------------------
Ozyineleme, ``h_t = A h_0 + B`` ozeti tutan ``(A, B)`` cifti uzerinde
birlestirilebilir (associative)::

    (A1, B1) o (A2, B2) = (A1 * A2, B2 + A2 * B1)

Log uzayinda ``A = exp(l)``, ``l = cumsum(log a)`` ile klasik form::

    h_t = exp(l_t) * (h_0 + sum_{m<=t} b_m exp(-l_m))

Bu form dogrudan uygulanirsa ``exp(-l_m)`` tasar: ``a < 1`` icin ``l`` monoton
azalir ve uzun dizide ``-l_m`` yuzlerce olur (fp32'de ``exp(89)`` tasar). Bu
modul bolme yapmaz; ``(A, B)`` ciftini dogrudan tarar. ``A <= 1`` oldugundan
birlestirmedeki ``exp(l2) = A2 <= 1`` kalir: tasma olmaz, yalnizca zararsiz
alt-tasma (cok eski katkilarin sifira yuvarlanmasi) olur.

Algoritmalar
------------
- ``sequential_scan``: duz dongu; sayisal referans.
- ``parallel_scan`` / ``associative_scan``: ``(A, B)`` cifti uzerinde
  Hillis-Steele inclusive taramasi (dizi boyunca tam vektorize, ``O(T log T)``
  is, ``O(log T)`` derinlik). Blelloch up-sweep/down-sweep'in vektorize
  esdegeri.
- ``chunked_scan``: egitimde kullanilacak ana yol. Diziyi ``chunk_size``
  parcalara boler; parca icinde paralel tarama, parcalar arasi durum aktarimi
  ikinci seviye bir taramayla yapilir (``O(T log C + (T/C) log(T/C))`` is).

Segment / belge siniri
----------------------
``reset_indexes`` ile state sifirlanabilir (sequence packing, belge sinirlari,
bosluk dolgusu): bir bool maske ``(T,)``/``(B, T)`` (True = yeni segmentin ilk
tokeni, ``h_{t-1}`` yok sayilir) ya da konum indeksleri ``(K,)``/``(B, K)``.
Sifirlama, ``a_t = 0`` ile ayni semantiktir: ``h_t = b_t``.

Tum fonksiyonlar saf PyTorch'tur (autograd uyumlu, CPU referansi); bu modul
CUDA cagrisi yapmaz.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

__all__ = [
    "sequential_scan",
    "parallel_scan",
    "associative_scan",
    "chunked_scan",
]


# --- Yardimcilar -----------------------------------------------------------------


def _acc_dtype(*dtypes: torch.dtype) -> torch.dtype:
    """Hesap dtype'i: bf16/fp16 -> fp32, aksi halde promosyon sonucu."""
    dtype = dtypes[0]
    for other in dtypes[1:]:
        dtype = torch.promote_types(dtype, other)
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _expand_a(a: Tensor | float, b: Tensor) -> Tensor:
    """``a``'yi ``b.shape``'a yay.

    Desteklenen bicimler: skaler ``()``, zaman-basina ``(T,)``, baslik-basina
    ``(B, T, H)`` ve ``(B, T, H, D)``'ye yayilabilen herhangi bir bicim
    (ornegin ``(B, T, 1, 1)``).
    """
    if not torch.is_tensor(a):
        a = torch.as_tensor(a, dtype=b.dtype, device=b.device)
    a = a.to(device=b.device)
    if a.ndim == 0:
        return a.expand(b.shape)
    if a.ndim == 1 and a.shape[0] == b.shape[1]:
        return a.view(1, -1, 1, 1).expand(b.shape)
    if a.shape == b.shape[:-1]:
        return a.unsqueeze(-1).expand(b.shape)
    return torch.broadcast_to(a, b.shape)


def _reset_mask(
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> Tensor:
    """``reset_indexes``'i ``(B, T)`` bool maskeye cevir (True = state sifirla)."""
    if reset_indexes is None:
        return torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    if isinstance(reset_indexes, (list, tuple)) and len(reset_indexes) == 0:
        return torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    idx = torch.as_tensor(reset_indexes, device=device)
    if idx.dtype == torch.bool:
        if idx.ndim == 1:
            idx = idx.unsqueeze(0)
        if idx.ndim != 2:
            raise ValueError("bool reset maskesi (T,) veya (B, T) olmali")
        if idx.shape[1] != seq_len or idx.shape[0] not in (1, batch):
            raise ValueError(
                f"bool reset maskesi (T,) veya (B={batch}, T={seq_len}) boyutunda olmali,"
                f" alindi {tuple(idx.shape)}"
            )
        return idx.expand(batch, seq_len)
    if idx.is_floating_point():
        raise ValueError("reset_indexes bool maske veya tamsayi konum olmali")
    idx = idx.to(torch.int64)
    if seq_len == 0:
        return torch.zeros(batch, 0, dtype=torch.bool, device=device)
    mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    if idx.ndim == 1:
        valid = (idx >= 0) & (idx < seq_len)
        mask[:, idx[valid]] = True
        return mask
    if idx.ndim == 2:
        if idx.shape[0] != batch:
            raise ValueError("(B, K) reset indekslerinde ilk boyut batch olmali")
        valid = (idx >= 0) & (idx < seq_len)
        mask.scatter_(1, idx.clamp(0, seq_len - 1), valid)
        return mask
    raise ValueError("reset_indexes en fazla 2 boyutlu olmali")


def _prepare(
    a: Tensor | float,
    b: Tensor,
    h0: Tensor | None,
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Girdileri dogrula, hesap dtype'ina tasi ve normalize et.

    Dondurur: ``(a, b, h0, reset)``; ``a`` [0, 1]'e kirpilmistir (RG-LRU
    invariant'i; negatif decay sifir gibi davranir), ``h0`` ``(B, H, D)``,
    ``reset`` ``(B, T)`` bool.
    """
    if not torch.is_tensor(b):
        b = torch.as_tensor(b)
    if b.ndim != 4:
        raise ValueError("b (B, T, H, D) biciminde olmali")
    if not b.is_floating_point():
        raise ValueError("b kayan nokta tensoru olmali")
    batch, seq_len, heads, head_dim = b.shape
    a_t = _expand_a(a, b)
    acc = _acc_dtype(b.dtype, a_t.dtype, h0.dtype if torch.is_tensor(h0) else b.dtype)
    a_t = a_t.to(acc)
    b = b.to(acc)
    # RG-LRU invariant: 0 <= a <= 1. a = 0 tam sifirlamadir (h_t = b_t).
    a_t = a_t.clamp(0.0, 1.0)
    if h0 is None:
        state = torch.zeros(batch, heads, head_dim, dtype=acc, device=b.device)
    else:
        state = torch.as_tensor(h0, dtype=acc, device=b.device)
        state = torch.broadcast_to(state, (batch, heads, head_dim))
    reset = _reset_mask(reset_indexes, batch, seq_len, b.device)
    return a_t, b, state, reset


def _shift_right(x: Tensor, step: int, dim: int, fill: float) -> Tensor:
    """``dim`` boyunca saga kaydir; basta kalan yerlere ``fill`` yaz."""
    n = x.size(dim)
    if step <= 0:
        return x
    if step >= n:
        return torch.full_like(x, fill)
    head = torch.full_like(x.narrow(dim, 0, step), fill)
    tail = x.narrow(dim, 0, n - step)
    return torch.cat((head, tail), dim=dim)


def _pair_scan(a: Tensor, b: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    """``(A, B)`` ciftinde inclusive Hillis-Steele taramasi.

    Birlestirme: ``(A1, B1) o (A2, B2) = (A1 * A2, B2 + A2 * B1)``.
    ``A2 <= 1`` oldugundan sayisal olarak kararlidir.
    """
    n = a.size(dim)
    step = 1
    while step < n:
        a_prev = _shift_right(a, step, dim, 1.0)
        b_prev = _shift_right(b, step, dim, 0.0)
        b = b + a * b_prev
        a = a * a_prev
        step <<= 1
    return a, b


def _pad_time(x: Tensor, pad: int, value: float | bool) -> Tensor:
    """Zaman ekseninde (dim=1) sona ``pad`` eleman ekle."""
    if pad == 0:
        return x
    tail = x.new_full((x.size(0), pad) + tuple(x.shape[2:]), value)
    return torch.cat((x, tail), dim=1)


# --- Algoritmalar ----------------------------------------------------------------


def sequential_scan(
    a: Tensor | float,
    b: Tensor,
    h0: Tensor | None = None,
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None = None,
) -> tuple[Tensor, Tensor]:
    """Duz dongu referansi: ``h_t = a_t * h_{t-1} + b_t``.

    Dondurur: ``(y [B,T,H,D], h_son [B,H,D])``. ``reset_indexes[t]`` True ise
    ``t`` yeni segmentin ilk tokenidir (``h_{t-1}`` yok sayilir).
    """
    a, b, state, reset = _prepare(a, b, h0, reset_indexes)
    batch, seq_len, heads, head_dim = b.shape
    outputs: list[Tensor] = []
    zero = state.new_zeros(())
    for t in range(seq_len):
        state = torch.where(reset[:, t].view(batch, 1, 1), zero, state)
        state = a[:, t] * state + b[:, t]
        outputs.append(state)
    if seq_len == 0:
        return b.new_empty(batch, 0, heads, head_dim), state
    return torch.stack(outputs, dim=1), state


def parallel_scan(
    a: Tensor | float,
    b: Tensor,
    h0: Tensor | None = None,
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None = None,
) -> tuple[Tensor, Tensor]:
    """``(A, B)`` associative taramasi ile tam vektorize (paralel) scan.

    ``A`` = decay carpanlari (reset konumlarinda 0), ``B`` = drive; Hillis-Steele
    inclusive taramasi ``O(T log T)`` is yapar. ``sequential_scan`` ile ayni
    semantik; sayisal olarak kararlidir (bolme yok).
    """
    a, b, state, reset = _prepare(a, b, h0, reset_indexes)
    batch, seq_len, heads, head_dim = b.shape
    decay = torch.where(
        reset.unsqueeze(-1).unsqueeze(-1), a.new_zeros(()), a
    )
    decay, drive = _pair_scan(decay, b, dim=1)
    if seq_len == 0:
        return b.new_empty(batch, 0, heads, head_dim), state
    y = drive + decay * state.unsqueeze(1)
    return y, y[:, -1]


def associative_scan(
    a: Tensor | float,
    b: Tensor,
    h0: Tensor | None = None,
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None = None,
) -> tuple[Tensor, Tensor]:
    """``parallel_scan`` esanlamlisi (associative scan adiyla)."""
    return parallel_scan(a, b, h0=h0, reset_indexes=reset_indexes)


def chunked_scan(
    a: Tensor | float,
    b: Tensor,
    h0: Tensor | None = None,
    reset_indexes: Tensor | Sequence[int] | Sequence[bool] | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Parcali tarama: parca icinde paralel, parcalar arasi durum aktarimi.

    Egitimde kullanilacak ana yol. Adimlar:

    1. Dizi ``chunk_size``'lik parcalara bolunur (son parca 1 ve 0 ile doldurulur).
    2. Her parca icinde ``(A, B)`` taramasi paralel calisir; parca ozeti
       ``(A_ozet, B_ozet)`` = parca sonundaki durum katsayilari.
    3. Parca ozetleri ikinci seviye bir taramayla birlestirilip her parcanin
       giris durumu ``h_in`` elde edilir.
    4. ``y = B_yerel + A_yerel * h_in``; ``A_yerel`` reset'ten sonra tam 0
       oldugundan (kumulatif carpim sifiri icerir) ek maske gerekmez.

    Karmasiklik ``O(T log C + (T/C) log(T/C))`` is, ``O(log C + log(T/C))``
    derinlik; durum yalnizca ``(B, H, D)`` boyutundadir.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size pozitif olmali")
    a, b, state, reset = _prepare(a, b, h0, reset_indexes)
    batch, seq_len, heads, head_dim = b.shape
    if seq_len == 0:
        return b.new_empty(batch, 0, heads, head_dim), state
    pad = (-seq_len) % chunk_size
    a = _pad_time(a, pad, 1.0)
    b = _pad_time(b, pad, 0.0)
    reset = _pad_time(reset, pad, False)
    chunks = (seq_len + pad) // chunk_size
    a = a.reshape(batch, chunks, chunk_size, heads, head_dim)
    b = b.reshape(batch, chunks, chunk_size, heads, head_dim)
    reset = reset.reshape(batch, chunks, chunk_size)

    decay = torch.where(
        reset.unsqueeze(-1).unsqueeze(-1), a.new_zeros(()), a
    )
    a_local, b_local = _pair_scan(decay, b, dim=2)

    # Parca ozetleri ve ikinci seviye tarama (parcalar arasi durum).
    a_summary = a_local[:, :, -1]
    b_summary = b_local[:, :, -1]
    a_prefix, b_prefix = _pair_scan(a_summary, b_summary, dim=1)
    h_in = b_prefix.new_empty(batch, chunks, heads, head_dim)
    if chunks > 1:
        h_in[:, 0] = state
        h_in[:, 1:] = b_prefix[:, :-1] + a_prefix[:, :-1] * state.unsqueeze(1)
    else:
        h_in[:, 0] = state

    # h_in katkisi: a_local reset'ten sonra tam 0'dir (kumulatif carpim sifiri
    # icerir), bu yuzden ek maske gerekmez.
    y = b_local + a_local * h_in.unsqueeze(2)
    y = y.reshape(batch, seq_len + pad, heads, head_dim)[:, :seq_len]
    h_last = b_prefix[:, -1] + a_prefix[:, -1] * state
    return y, h_last
