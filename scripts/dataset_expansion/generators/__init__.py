"""Programatik üreteç paketi: çekirdek aileler + ek aileler.

`core` temel üreteçleri ve yardımcıları tanımlar; `extra` bunları genişletir.
Ek aileler, `core.GENERATORS` listesine burada eklenir; böylece
`from dataset_expansion.generators import GENERATORS, generate_one`
çağrıları tüm aileleri görür (döngüsel import yok).
"""

from dataset_expansion.generators import core as _core
from dataset_expansion.generators.extra import EXTRA_GENERATORS

# Eski tek-modul ad alaniyla uyum: core'un tum adlari (ozel yardimcilar dahil)
# burada da gorunur.
globals().update({name: value for name, value in vars(_core).items()
                  if not name.startswith("__")})

GENERATORS.extend(EXTRA_GENERATORS)
