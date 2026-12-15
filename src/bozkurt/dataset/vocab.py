"""Sozluk (BVOC bicimi) ve Python tarafi greedy kodlama.

Rust tokenizer ile ayni bicimi okur/yazar gibi davranir:
BVOC magic + u32 girdi sayisi + (u8 uzunluk + baytlar) girdiler.
Kimlikler: 0-255 bayt, 256 BOS, 257 EOS, 258 PAD, 259 UNK, 260+ ogrenilmis.
"""

from pathlib import Path

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
UNK_ID = 259
FIRST_LEARNED_ID = 260


def fnv1a64(data: bytes) -> int:
    result = 14695981039346656037
    for byte in data:
        result ^= byte
        result = (result * 1099511628211) % (1 << 64)
    return result


class Vocab:
    def __init__(self, entries: list[bytes]) -> None:
        if any(len(e) == 0 for e in entries):
            raise ValueError("sozlukte bos girdi var")
        if len(set(entries)) != len(entries):
            raise ValueError("sozlukte yinelenen girdi var")
        if FIRST_LEARNED_ID + len(entries) > 65536:
            raise ValueError("sozluk u16 token sinirini asiyor")
        self.entries = entries
        self._index = {
            entry: FIRST_LEARNED_ID + offset for offset, entry in enumerate(entries)
        }
        self._max_len = max((len(e) for e in entries), default=0)

    @property
    def total_size(self) -> int:
        return FIRST_LEARNED_ID + len(self.entries)

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        data = Path(path).read_bytes()
        if len(data) < 8 or data[:4] != b"BVOC":
            raise ValueError("sozluk bicimi gecersiz (magic BVOC bekleniyor)")
        count = int.from_bytes(data[4:8], "little")
        entries: list[bytes] = []
        pos = 8
        for _ in range(count):
            if pos >= len(data):
                raise ValueError("sozluk kesik: girdi yok")
            length = data[pos]
            pos += 1
            if pos + length > len(data):
                raise ValueError("sozluk kesik: girdi tasti")
            entries.append(data[pos : pos + length])
            pos += length
        if any(len(e) == 0 for e in entries):
            raise ValueError("sozlukte bos girdi var")
        if len(set(entries)) != len(entries):
            raise ValueError("sozlukte yinelenen girdi var")
        if pos != len(data):
            raise ValueError("sozluk sonunda fazladan bayt var")
        return cls(entries)

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        tokens: list[int] = []
        pos = 0
        while pos < len(data):
            found = None
            for length in range(min(self._max_len, len(data) - pos), 1, -1):
                token = self._index.get(data[pos : pos + length])
                if token is not None:
                    found = (token, length)
                    break
            if found is not None:
                tokens.append(found[0])
                pos += found[1]
            else:
                tokens.append(data[pos])
                pos += 1
        return tokens

    def encode_document(self, text: str) -> list[int]:
        return [BOS_ID, *self.encode(text), EOS_ID]

    def decode_bytes(self, tokens: list[int] | object) -> bytes:
        out = bytearray()
        for token in tokens:
            token = int(token)
            if token < 256:
                out.append(token)
            elif token == BOS_ID or token == PAD_ID:
                continue
            elif token == EOS_ID:
                out.extend(b"\n\n")
            elif token == UNK_ID:
                out.append(0x3F)
            else:
                index = token - FIRST_LEARNED_ID
                if not (0 <= index < len(self.entries)):
                    raise ValueError(f"gecersiz token kimligi: {token}")
                out.extend(self.entries[index])
        return bytes(out)
