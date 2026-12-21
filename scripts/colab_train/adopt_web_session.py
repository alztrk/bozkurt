"""Web'den acilmis bir Colab oturumunu CLI'nin yerel defterine kaydeder.

CLI, oturumlari yalnizca kendi actiginda kayit defterine yazar; web arayuzunden
acilan oturum `colab sessions` cikisinda `[?]` olarak gorunur ve
`colab exec -s <endpoint>` ile bulunamaz. Bu script assignment listesindeki
baglanti bilgilerini (token + url) alip oturumu yerel deftere ekler; sonra
normal `colab exec/upload` komutlari o isimle calisir.

Kullanim (WSL'de, colab CLI'nin python'u ile):
  /home/agnes/.local/share/uv/tools/google-colab-cli/bin/python \
      scripts/colab_train/adopt_web_session.py [isim] [endpoint-parcasi]

Ornek:
  ... adopt_web_session.py a100-web gpu-a100-hm
  colab exec -s a100-web --timeout 120 -f kod.py

Not: birden fazla aktif oturum varsa ikinci arguman endpoint filtresidir.
"""
import sys

from colab_cli.common import state
from colab_cli.state import SessionState

name = sys.argv[1] if len(sys.argv) > 1 else "web-session"
filter_ = sys.argv[2] if len(sys.argv) > 2 else None

assignments = list(state.client.list_assignments())
if filter_:
    assignments = [a for a in assignments if filter_ in a.endpoint]
if not assignments:
    raise SystemExit("aktif assignment yok (filtre: %r)" % filter_)

a = assignments[0]
val = lambda x: getattr(x, "value", x)
st = SessionState(
    name=name,
    token=a.runtime_proxy_info.token,
    url=a.runtime_proxy_info.url,
    endpoint=a.endpoint,
    variant=str(val(a.variant)),
    accelerator=str(val(a.accelerator)),
    machine_shape=str(val(a.machine_shape)),
)
state.store.add(st)
print(f"kaydedildi: {name} -> {a.endpoint} "
      f"({val(a.accelerator)}, {val(a.machine_shape)})")
