"""Bozkurt vLLM benchmark v2 gorev setleri.

v1'e gore farklar:
- Coktan-secmeli (MC) her kategoride daha fazla madde ve TR/EN dengesi.
- Dogru cevabin secenek sirasindaki konumu ``balance_answer_positions`` ile
  round-robin dagitilir (her blokta esit sayida 0/1/2/3). NLL tabanli secim
  siralamaya duyarsiz olsa da bu, ileride uretim tabanli MC icin ve insan
  gozden gecirme icin onemlidir.
- Dil modelleme metinleri 8 TR + 8 EN, kategori etiketli.
- Baglam testi: coklu igne (3 igne), bas/orta/son konumlari ve 512/1024/2048
  toplam istem uzunlugu karsilastirmasi icin sabitler.
- Gramer ciftleri kendi icinde: TR ve EN dengeli, alt kategori etiketli.

Tum veri elle yazilmis ve sabittir; her kosuda ayni madde seti kullanilir.
"""

from __future__ import annotations

# --- yardimcilar ------------------------------------------------------------


def rotate_choices(choices: list[str], answer: int, target: int) -> tuple[list[str], int]:
    """Secenekleri dondurerek dogru cevabi ``target`` indeksine tasir."""
    n = len(choices)
    shift = (answer - target) % n
    return choices[shift:] + choices[:shift], target


def balance_answer_positions(items: list[dict]) -> list[dict]:
    """Her maddede dogru cevap konumunu round-robin (0,1,2,3,0,...) yapar.

    Girdi maddelerinde ``answer`` dogru secenegin indeksidir; secenekler buna
    gore dondurulur. Boylece her kategori icin konum dagilimi tam dengelidir
    (madde sayisi secenek sayisinin kati oldugunda birebir esit).
    """
    out = []
    for index, item in enumerate(items):
        choices = list(item["choices"])
        target = index % len(choices)
        rotated, answer = rotate_choices(choices, int(item["answer"]), target)
        out.append({**item, "choices": rotated, "answer": answer})
    return out


# --- Dil modelleme: bits-per-byte metinleri ----------------------------------
# Kendi yazdigimiz metinler; her belge kategori etiketlidir ve BPB kategori
# kiriliminda kullanilir. v1'de 4 TR + 4 EN vardi; v2'de 8 + 8.

BPB_TEXTS = [
    {
        "id": "tr-story-1", "lang": "tr", "cat": "story",
        "text": (
            "Sabah erken saatlerde şehir henüz uyanmamışken sahile indim. Deniz "
            "sakindi, uzakta birkaç balıkçı teknesi kıyıya dönüyordu. Rüzgârın "
            "getirdiği tuz kokusu, çocukluğumda yaz tatillerinde hissettiğim o "
            "tanıdık huzuru geri getirdi. Bir banka oturup defterimi çıkardım; "
            "uzun zamandır yazmayı ertelediğim öykünün ilk satırlarını karaladım. "
            "Sonra vapur düdüğü duyuldu ve iskele tarafından kalabalık bir grup "
            "yaklaşmaya başladı. Günün ilk satıcıları tezgâhlarını açarken ben de "
            "kalkıp sokağın içlerine doğru yürüdüm."
        ),
    },
    {
        "id": "tr-essay-1", "lang": "tr", "cat": "essay",
        "text": (
            "İyi bir program, en zekice algoritmayı kullanan değil; başka birinin "
            "okuyabildiği, değiştirebildiği ve güvenebildiği programdır. Zekice kod "
            "varsayımlarını tek bir yoğun satırda saklar; sıkıcı kod ise bu "
            "varsayımları açıkça yazar. Gece yarısı bir hata çıktığında sıkıcı "
            "sürüm ne beklediğini ve nerede kırıldığını söyler. Zeki sürüm ise "
            "senden altı iç içe ifadeden yazarın ruh halini yeniden kurmanı ister. "
            "Bu yüzden deneyimli mühendisler küçük fonksiyonları, dürüst isimleri "
            "ve davranışı anlatan testleri kutlar. Hız önemlidir; ama ancak program "
            "doğru ve anlaşılır olduktan sonra."
        ),
    },
    {
        "id": "tr-tech-1", "lang": "tr", "cat": "tech",
        "text": (
            "Bir vLLM sunucusu, gelen istemleri sürekli harmanlama (continuous "
            "batching) ile aynı anda işler. Her istek önce ön-doldurma (prefill) "
            "aşamasında tüm istem tokenlarını işler; ardından üretim (decode) "
            "aşamasında her adımda tek bir token üretir. KV önbelleği, dikkat "
            "katmanlarının önceki tokenlar için hesapladığı anahtar ve değer "
            "vektörlerini tutar; böylece üretim adımlarında istem yeniden "
            "hesaplanmaz. Bellek yetmezse istekler kuyruğa alınır ya da önceden "
            "doldurulmuş bloklar geri yazılır. Bu benchmark istemci tarafında her "
            "isteğin kullanım sayaçlarını toplayarak gerçek throughput'u (token/s) "
            "raporlar."
        ),
    },
    {
        "id": "tr-dialogue-1", "lang": "tr", "cat": "dialogue",
        "text": (
            "“Bu saati tamir edebilir misiniz?” diye sordu yaşlı adam, tezgâha "
            "kurmalı bir saat bırakarak. “Elbette; ama önce neden durduğuna "
            "bakmam gerek,” dedi saatçi ve büyüteci gözüne yerleştirdi. “Yayı "
            "yorulmuş olabilir, ya da dişlilerden biri sıkışmıştır.” Adam başını "
            "salladı: “Dedemden kaldı; otuz yıldır çalışıyordu.” Saatçi kapağı "
            "açtı, içeri baktı ve gülümsedi. “İyi haber: sadece temizlik ve bir "
            "damla yağ gerekiyor. Yarın sabah alabilirsiniz.”"
        ),
    },
    {
        "id": "tr-news-1", "lang": "tr", "cat": "news",
        "text": (
            "Kent meclisi dün yaptığı toplantıda, eski liman bölgesinin yaya "
            "yoluna dönüştürülmesi önerisini oy çokluğuyla kabul etti. Öneriye "
            "göre bölgedeki depoların bir kısmı kütüphane ve atölye olarak "
            "yeniden düzenlenecek; sahil şeridine bisiklet yolu eklenecek. "
            "Meclis üyelerinden bir kısmı maliyetin yüksek olduğunu belirterek "
            "çekimser kaldı. Projenin ilk etabının önümüzdeki baharda "
            "başlaması, iki yıl içinde tamamlanması bekleniyor. Bölge esnafı "
            "çalışmalar süresince erişim yollarının açık tutulmasını istiyor."
        ),
    },
    {
        "id": "tr-instruction-1", "lang": "tr", "cat": "instruction",
        "text": (
            "Mercimek çorbası için önce bir su bardağı kırmızı mercimeği yıka ve "
            "süz. Bir tencerede ince doğranmış soğanı yağda pembeleşene kadar "
            "kavur; üzerine bir kaşık domates salçası ekleyip bir dakika daha "
            "çevir. Mercimeği, altı bardak suyu ve tuzu ekle. Kaynadıktan sonra "
            "kısık ateşte yirmi dakika pişir. Ocaktan almadan önce bir kaşık "
            "limon suyu ekle. İstersen blenderdan geçirip servis yaparken "
            "üzerine nane ya da pul biber serpebilirsin."
        ),
    },
    {
        "id": "tr-science-1", "lang": "tr", "cat": "science",
        "text": (
            "Gökyüzü neden mavidir? Güneş ışığı atmosfere girdiğinde hava "
            "molekülleriyle karşılaşır ve kısa dalga boylu ışık, uzun dalga "
            "boylu ışığa göre daha güçlü saçılır. Bu olaya Rayleigh saçılması "
            "denir. Mavi ışığın dalga boyu kırmızıya göre kısadır; bu yüzden mavi "
            "ışık gökyüzünün her tarafından bize ulaşır. Gün batımında Güneş "
            "ufka yaklaşır ve ışığı atmosferde daha uzun bir yol kat eder; bu "
            "sırada mavi ışığın çoğu saçılıp dağılır, geriye kırmızı ve turuncu "
            "tonlar kalır."
        ),
    },
    {
        "id": "tr-culture-1", "lang": "tr", "cat": "culture",
        "text": (
            "Eski şehirde her sokağın bir adı, her adın bir hikâyesi vardı. "
            "Bakkallar sokağı, bir zamanlar üç dükkânın sabaha kadar açık "
            "kaldığı anlatıldığı için bu adı almıştı; Davulcular çıkmazı ise "
            "ramazanlarda davul sesinin en net duyulduğu köşe olduğu için. "
            "Yerel derneğin gönüllüleri geçen yıl bu hikâyeleri toplayıp küçük "
            "bir kitapçık hazırladı. Artık sokak tabelalarının altında küçük bir "
            "plaka var: kısa bir açıklama ve bir kare kod. Turistler kadar "
            "çocuklar da bu plakaların peşinden koşuyor; büyükler ise anılarını "
            "yeniden bulmanın keyfini sürüyor."
        ),
    },
    {
        "id": "en-story-1", "lang": "en", "cat": "story",
        "text": (
            "The old lighthouse stood at the edge of the harbor, its white paint "
            "peeling after decades of salt and wind. Every evening the keeper "
            "climbed the spiral stairs, checked the lamp, and wrote a short entry "
            "in a leather notebook. Few ships passed that way anymore, but he "
            "kept the light burning anyway. One stormy night a small fishing "
            "boat appeared out of the fog, rocking dangerously close to the "
            "rocks. The keeper turned the beam toward the channel and waited. "
            "Hours later the boat slipped safely into port, and its captain "
            "waved from the deck. The keeper simply nodded and returned to his "
            "notebook, where he wrote: 'Light kept. All well.'"
        ),
    },
    {
        "id": "en-essay-1", "lang": "en", "cat": "essay",
        "text": (
            "A good program is not the one with the cleverest algorithm; it is "
            "the one another person can read, change, and trust. Clever code "
            "often hides assumptions in a single dense line, while boring code "
            "writes those assumptions down. When a bug appears at midnight, the "
            "boring version tells you what it expected and where it failed. The "
            "clever version makes you reconstruct the author's mood from six "
            "nested expressions. This is why experienced engineers celebrate "
            "small functions, honest names, and tests that describe behavior "
            "rather than implementation. Speed matters, but only after the "
            "program is correct and understandable."
        ),
    },
    {
        "id": "en-tech-1", "lang": "en", "cat": "tech",
        "text": (
            "A vLLM server processes incoming requests together using continuous "
            "batching. Each request first goes through prefill, where all prompt "
            "tokens are processed, and then through decode, where one token is "
            "produced per step. The KV cache stores the key and value vectors "
            "that attention layers computed for earlier tokens, so the prompt is "
            "not recomputed during decode. When memory runs short, requests wait "
            "in a queue or previously filled blocks are evicted and later "
            "recomputed. This benchmark collects the usage counters reported for "
            "every request on the client side and reports the real throughput "
            "in tokens per second."
        ),
    },
    {
        "id": "en-dialogue-1", "lang": "en", "cat": "dialogue",
        "text": (
            "\"Can you repair this watch?\" asked the old man, placing a "
            "mechanical watch on the counter. \"Of course, but first I need to "
            "see why it stopped,\" said the watchmaker, fitting the magnifier to "
            "his eye. \"The spring may be tired, or one of the gears may be "
            "jammed.\" The man nodded: \"It came from my grandfather; it ran for "
            "thirty years.\" The watchmaker opened the case, looked inside, and "
            "smiled. \"Good news: it only needs a cleaning and a drop of oil. "
            "You can pick it up tomorrow morning.\""
        ),
    },
    {
        "id": "en-news-1", "lang": "en", "cat": "news",
        "text": (
            "The city council voted yesterday to approve a proposal turning the "
            "old harbor district into a pedestrian zone. Under the plan, some "
            "of the warehouses will be converted into a library and workshops, "
            "and a bicycle lane will be added along the waterfront. Several "
            "council members abstained, saying the cost was too high. The first "
            "phase of the project is expected to begin next spring and to be "
            "completed within two years. Local shop owners ask that access "
            "roads remain open during construction."
        ),
    },
    {
        "id": "en-instruction-1", "lang": "en", "cat": "instruction",
        "text": (
            "To make lentil soup, first rinse and drain a cup of red lentils. In "
            "a pot, sauté a finely chopped onion in oil until golden; add a "
            "spoon of tomato paste and stir for another minute. Add the lentils, "
            "six cups of water, and salt. Once it boils, simmer on low heat for "
            "twenty minutes. Before removing it from the stove, add a spoon of "
            "lemon juice. If you like, blend it smooth and sprinkle dried mint "
            "or chili flakes on top when serving."
        ),
    },
    {
        "id": "en-science-1", "lang": "en", "cat": "science",
        "text": (
            "Why is the sky blue? When sunlight enters the atmosphere it meets "
            "molecules of air, and light with a short wavelength scatters more "
            "strongly than light with a long wavelength. This is called "
            "Rayleigh scattering. Blue light has a shorter wavelength than red "
            "light, so blue light reaches us from every direction of the sky. At "
            "sunset the Sun is low and its light travels a longer path through "
            "the atmosphere; most of the blue light is scattered away, leaving "
            "the red and orange tones we see."
        ),
    },
    {
        "id": "en-culture-1", "lang": "en", "cat": "culture",
        "text": (
            "In the old town every street had a name, and every name had a "
            "story. Grocers' Lane was said to be named after three shops that "
            "once stayed open until morning; Drummers' Court was the corner "
            "where the Ramadan drum was heard most clearly. Last year "
            "volunteers from the local association collected these stories and "
            "printed a small booklet. Now a little plaque sits under each street "
            "sign: a short explanation and a square code. Tourists and children "
            "alike follow the plaques, while older residents enjoy finding their "
            "memories again."
        ),
    },
]

# --- Bilgi sorulari (4 secenek) ----------------------------------------------
# Yazar kolayligi icin dogru cevap basta yazilir; modul yuklenirken konumlar
# dengelenir. Alt kategori ``cat`` alaninda, dil ``lang`` alaninda.

_KNOWLEDGE = [
    # TR (24)
    {"id": "tr-capital-tr", "lang": "tr", "cat": "cografya",
     "question": "Türkiye'nin başkenti neresidir?",
     "choices": ["Ankara", "İstanbul", "İzmir", "Bursa"], "answer": 0},
    {"id": "tr-water", "lang": "tr", "cat": "bilim",
     "question": "Suyun kimyasal formülü nedir?",
     "choices": ["H2O", "CO2", "O2", "NaCl"], "answer": 0},
    {"id": "tr-largest-ocean", "lang": "tr", "cat": "cografya",
     "question": "Dünyanın en büyük okyanusu hangisidir?",
     "choices": ["Pasifik", "Atlantik", "Hint", "Arktik"], "answer": 0},
    {"id": "tr-author", "lang": "tr", "cat": "kultur",
     "question": "Kürk Mantolu Madonna'nın yazarı kimdir?",
     "choices": ["Sabahattin Ali", "Yakup Kadri", "Halide Edip", "Orhan Pamuk"], "answer": 0},
    {"id": "tr-continent-tr", "lang": "tr", "cat": "cografya",
     "question": "Türkiye hangi iki kıtada yer alır?",
     "choices": ["Asya ve Avrupa", "Avrupa ve Afrika", "Asya ve Afrika",
                 "Avrupa ve Amerika"], "answer": 0},
    {"id": "tr-moon", "lang": "tr", "cat": "bilim",
     "question": "Dünya'nın uydusu nedir?",
     "choices": ["Ay", "Mars", "Venüs", "Güneş"], "answer": 0},
    {"id": "tr-year-republic", "lang": "tr", "cat": "tarih",
     "question": "Türkiye Cumhuriyeti hangi yıl kuruldu?",
     "choices": ["1923", "1919", "1938", "1908"], "answer": 0},
    {"id": "tr-biggest-planet", "lang": "tr", "cat": "bilim",
     "question": "Güneş sistemindeki en büyük gezegen hangisidir?",
     "choices": ["Jüpiter", "Satürn", "Dünya", "Neptün"], "answer": 0},
    {"id": "tr-human-bones", "lang": "tr", "cat": "bilim",
     "question": "Yetişkin bir insanda kaç kemik vardır?",
     "choices": ["206", "186", "226", "300"], "answer": 0},
    {"id": "tr-istanbul-strait", "lang": "tr", "cat": "cografya",
     "question": "İstanbul Boğazı hangi iki denizi birleştirir?",
     "choices": ["Karadeniz ve Marmara", "Ege ve Akdeniz", "Marmara ve Ege",
                 "Karadeniz ve Hazar"], "answer": 0},
    {"id": "tr-chess", "lang": "tr", "cat": "kultur",
     "question": "Satrançta kaç taş vardır?",
     "choices": ["32", "24", "36", "40"], "answer": 0},
    {"id": "tr-population-largest", "lang": "tr", "cat": "cografya",
     "question": "Dünyanın en kalabalık ülkesi hangisidir?",
     "choices": ["Hindistan", "Çin", "ABD", "Endonezya"], "answer": 0},
    {"id": "tr-largest-lake", "lang": "tr", "cat": "cografya",
     "question": "Türkiye'nin yüzölçümü en büyük gölü hangisidir?",
     "choices": ["Van Gölü", "Tuz Gölü", "Beyşehir Gölü", "Eğirdir Gölü"], "answer": 0},
    {"id": "tr-iron-symbol", "lang": "tr", "cat": "bilim",
     "question": "Periyodik tabloda demirin sembolü nedir?",
     "choices": ["Fe", "Ir", "In", "F"], "answer": 0},
    {"id": "tr-anthem-author", "lang": "tr", "cat": "kultur",
     "question": "İstiklal Marşı'nın yazarı kimdir?",
     "choices": ["Mehmet Akif Ersoy", "Yahya Kemal Beyatlı", "Necip Fazıl Kısakürek",
                 "Nazım Hikmet"], "answer": 0},
    {"id": "tr-weeks-year", "lang": "tr", "cat": "bilim",
     "question": "Bir yılda yaklaşık kaç hafta vardır?",
     "choices": ["52", "48", "56", "60"], "answer": 0},
    {"id": "tr-largest-organ", "lang": "tr", "cat": "bilim",
     "question": "İnsan vücudundaki en büyük organ hangisidir?",
     "choices": ["Deri", "Karaciğer", "Akciğer", "Kalp"], "answer": 0},
    {"id": "tr-currency", "lang": "tr", "cat": "kultur",
     "question": "Türkiye'nin para birimi nedir?",
     "choices": ["Türk lirası", "Euro", "Dinar", "Dram"], "answer": 0},
    {"id": "tr-speed-light", "lang": "tr", "cat": "bilim",
     "question": "Işık boşlukta yaklaşık hangi hızla yol alır?",
     "choices": ["300.000 km/s", "30.000 km/s", "3.000 km/s", "300 km/s"], "answer": 0},
    {"id": "tr-anitkabir", "lang": "tr", "cat": "tarih",
     "question": "Anıtkabir hangi şehirdedir?",
     "choices": ["Ankara", "İstanbul", "İzmir", "Samsun"], "answer": 0},
    {"id": "tr-triangle", "lang": "tr", "cat": "bilim",
     "question": "Bir üçgenin iç açıları toplamı kaç derecedir?",
     "choices": ["180", "90", "360", "270"], "answer": 0},
    {"id": "tr-ottoman-founder", "lang": "tr", "cat": "tarih",
     "question": "Osmanlı Devleti'nin kurucusu kimdir?",
     "choices": ["Osman Bey", "Orhan Bey", "Fatih Sultan Mehmet",
                 "Yavuz Sultan Selim"], "answer": 0},
    {"id": "tr-alphabet", "lang": "tr", "cat": "dil",
     "question": "Türk alfabesinde kaç harf vardır?",
     "choices": ["29", "26", "32", "27"], "answer": 0},
    {"id": "tr-highest-mountain", "lang": "tr", "cat": "cografya",
     "question": "Dünyanın deniz seviyesinden en yüksek dağı hangisidir?",
     "choices": ["Everest", "K2", "Ağrı Dağı", "Kilimanjaro"], "answer": 0},
    # EN (24)
    {"id": "en-capital-fr", "lang": "en", "cat": "geography",
     "question": "What is the capital of France?",
     "choices": ["Paris", "Lyon", "Marseille", "Nice"], "answer": 0},
    {"id": "en-capital-jp", "lang": "en", "cat": "geography",
     "question": "What is the capital of Japan?",
     "choices": ["Tokyo", "Kyoto", "Osaka", "Nagoya"], "answer": 0},
    {"id": "en-planet-red", "lang": "en", "cat": "science",
     "question": "Which planet is known as the red planet?",
     "choices": ["Mars", "Venus", "Jupiter", "Mercury"], "answer": 0},
    {"id": "en-days", "lang": "en", "cat": "science",
     "question": "How many days are in a leap year?",
     "choices": ["366", "365", "364", "367"], "answer": 0},
    {"id": "en-gold", "lang": "en", "cat": "science",
     "question": "What is the chemical symbol for gold?",
     "choices": ["Au", "Ag", "Gd", "Go"], "answer": 0},
    {"id": "en-largest-animal", "lang": "en", "cat": "science",
     "question": "What is the largest animal on Earth?",
     "choices": ["Blue whale", "Elephant", "Giraffe", "Great white shark"], "answer": 0},
    {"id": "en-language-brazil", "lang": "en", "cat": "geography",
     "question": "What language is spoken in Brazil?",
     "choices": ["Portuguese", "Spanish", "English", "French"], "answer": 0},
    {"id": "en-binary", "lang": "en", "cat": "tech",
     "question": "What is 10 in binary?",
     "choices": ["1010", "1100", "1001", "1110"], "answer": 0},
    {"id": "en-freezing", "lang": "en", "cat": "science",
     "question": "At what temperature does water freeze in Celsius?",
     "choices": ["0", "100", "32", "-10"], "answer": 0},
    {"id": "en-python-list", "lang": "en", "cat": "tech",
     "question": "Which Python type is created by square brackets []?",
     "choices": ["list", "tuple", "dict", "set"], "answer": 0},
    {"id": "en-html", "lang": "en", "cat": "tech",
     "question": "What does HTML stand for?",
     "choices": ["HyperText Markup Language", "High Tech Modern Language",
                 "Hyper Transfer Machine Language", "Home Tool Markup Language"],
     "answer": 0},
    {"id": "en-capital-de", "lang": "en", "cat": "geography",
     "question": "What is the capital of Germany?",
     "choices": ["Berlin", "Munich", "Hamburg", "Cologne"], "answer": 0},
    {"id": "en-speed-light", "lang": "en", "cat": "science",
     "question": "What is the speed of light approximately?",
     "choices": ["300,000 km/s", "30,000 km/s", "3,000 km/s", "300 km/s"], "answer": 0},
    {"id": "en-smallest-prime", "lang": "en", "cat": "science",
     "question": "What is the smallest prime number?",
     "choices": ["2", "1", "3", "0"], "answer": 0},
    {"id": "en-hamlet", "lang": "en", "cat": "culture",
     "question": "Who wrote the play Hamlet?",
     "choices": ["William Shakespeare", "Christopher Marlowe", "Charles Dickens",
                 "Jane Austen"], "answer": 0},
    {"id": "en-continents", "lang": "en", "cat": "geography",
     "question": "How many continents are there on Earth?",
     "choices": ["7", "6", "5", "8"], "answer": 0},
    {"id": "en-sodium", "lang": "en", "cat": "science",
     "question": "What is the chemical symbol for sodium?",
     "choices": ["Na", "So", "N", "Nd"], "answer": 0},
    {"id": "en-first-planet", "lang": "en", "cat": "science",
     "question": "Which planet is closest to the Sun?",
     "choices": ["Mercury", "Venus", "Earth", "Mars"], "answer": 0},
    {"id": "en-binary-search", "lang": "en", "cat": "tech",
     "question": "Binary search requires the input data to be:",
     "choices": ["sorted", "unsorted", "stored in a hash table",
                 "a linked list"], "answer": 0},
    {"id": "en-http-404", "lang": "en", "cat": "tech",
     "question": "What does HTTP status code 404 mean?",
     "choices": ["Not Found", "OK", "Internal Server Error", "Forbidden"], "answer": 0},
    {"id": "en-great-wall", "lang": "en", "cat": "geography",
     "question": "In which country is the Great Wall located?",
     "choices": ["China", "Japan", "India", "Mongolia"], "answer": 0},
    {"id": "en-bits-byte", "lang": "en", "cat": "tech",
     "question": "How many bits are in a byte?",
     "choices": ["8", "4", "16", "32"], "answer": 0},
    {"id": "en-capital-it", "lang": "en", "cat": "geography",
     "question": "What is the capital of Italy?",
     "choices": ["Rome", "Milan", "Naples", "Turin"], "answer": 0},
    {"id": "en-mona-lisa", "lang": "en", "cat": "culture",
     "question": "Who painted the Mona Lisa?",
     "choices": ["Leonardo da Vinci", "Michelangelo", "Raphael", "Donatello"],
     "answer": 0},
]

KNOWLEDGE = balance_answer_positions(_KNOWLEDGE)

# --- Matematik probu (4 secenek) ---------------------------------------------

MATH = balance_answer_positions([
    {"id": "m1", "lang": "tr", "cat": "aritmetik", "question": "3 + 5 =",
     "choices": ["8", "7", "9", "6"], "answer": 0},
    {"id": "m2", "lang": "tr", "cat": "aritmetik", "question": "12 - 4 =",
     "choices": ["8", "7", "9", "16"], "answer": 0},
    {"id": "m3", "lang": "tr", "cat": "aritmetik", "question": "6 × 7 =",
     "choices": ["42", "36", "48", "40"], "answer": 0},
    {"id": "m4", "lang": "tr", "cat": "aritmetik", "question": "24 ÷ 6 =",
     "choices": ["4", "6", "3", "5"], "answer": 0},
    {"id": "m5", "lang": "tr", "cat": "aritmetik", "question": "9 + 7 =",
     "choices": ["16", "15", "17", "18"], "answer": 0},
    {"id": "m6", "lang": "tr", "cat": "aritmetik", "question": "15 - 8 =",
     "choices": ["7", "8", "6", "9"], "answer": 0},
    {"id": "m7", "lang": "tr", "cat": "sozel",
     "question": "Bir elmada 3 dilim varsa, 4 elmada kaç dilim vardır?",
     "choices": ["12", "9", "15", "7"], "answer": 0},
    {"id": "m8", "lang": "tr", "cat": "sozel",
     "question": "Ali'nin 10 misketi vardı, 3 tanesini kaybetti. Kaç misketi kaldı?",
     "choices": ["7", "6", "13", "8"], "answer": 0},
    {"id": "m9", "lang": "tr", "cat": "aritmetik", "question": "100 - 45 =",
     "choices": ["55", "65", "45", "54"], "answer": 0},
    {"id": "m10", "lang": "tr", "cat": "aritmetik", "question": "8 × 8 =",
     "choices": ["64", "56", "72", "68"], "answer": 0},
    {"id": "m11", "lang": "tr", "cat": "islem-onceligi", "question": "2 + 2 × 3 =",
     "choices": ["8", "12", "10", "6"], "answer": 0},
    {"id": "m12", "lang": "tr", "cat": "sozel", "question": "Bir haftada kaç gün vardır?",
     "choices": ["7", "5", "10", "12"], "answer": 0},
    {"id": "m13", "lang": "tr", "cat": "aritmetik", "question": "36 ÷ 4 =",
     "choices": ["9", "8", "7", "6"], "answer": 0},
    {"id": "m14", "lang": "tr", "cat": "aritmetik", "question": "17 + 6 =",
     "choices": ["23", "22", "24", "21"], "answer": 0},
    {"id": "m15", "lang": "tr", "cat": "sozel", "question": "Bir düzine kaç tanedir?",
     "choices": ["12", "10", "6", "20"], "answer": 0},
    {"id": "m16", "lang": "tr", "cat": "islem-onceligi", "question": "5 × 6 - 10 =",
     "choices": ["20", "30", "25", "15"], "answer": 0},
    {"id": "m17", "lang": "tr", "cat": "aritmetik", "question": "90 ÷ 9 =",
     "choices": ["10", "9", "8", "11"], "answer": 0},
    {"id": "m18", "lang": "tr", "cat": "sozel",
     "question": "İki sayının toplamı 10, biri 4 ise diğeri kaçtır?",
     "choices": ["6", "5", "14", "7"], "answer": 0},
    {"id": "m19", "lang": "tr", "cat": "us", "question": "3³ =",
     "choices": ["27", "9", "18", "81"], "answer": 0},
    {"id": "m20", "lang": "tr", "cat": "sozel",
     "question": "50'nin yarısının 5 fazlası kaçtır?",
     "choices": ["30", "25", "35", "20"], "answer": 0},
    {"id": "m21", "lang": "en", "cat": "arithmetic", "question": "7 + 8 + 9 =",
     "choices": ["24", "23", "25", "22"], "answer": 0},
    {"id": "m22", "lang": "en", "cat": "arithmetic", "question": "144 ÷ 12 =",
     "choices": ["12", "11", "13", "14"], "answer": 0},
    {"id": "m23", "lang": "en", "cat": "percent", "question": "What is 10% of 250?",
     "choices": ["25", "2.5", "50", "20"], "answer": 0},
    {"id": "m24", "lang": "en", "cat": "fraction", "question": "1/2 + 1/4 =",
     "choices": ["3/4", "2/6", "1/6", "1/3"], "answer": 0},
    {"id": "m25", "lang": "en", "cat": "combinatorics", "question": "5! =",
     "choices": ["120", "25", "60", "100"], "answer": 0},
    {"id": "m26", "lang": "en", "cat": "word",
     "question": "What is three quarters of an hour in minutes?",
     "choices": ["45", "30", "40", "50"], "answer": 0},
    {"id": "m27", "lang": "en", "cat": "exponent", "question": "2⁵ =",
     "choices": ["32", "25", "16", "64"], "answer": 0},
    {"id": "m28", "lang": "en", "cat": "precedence", "question": "9 × 9 - 9 =",
     "choices": ["72", "81", "63", "90"], "answer": 0},
    {"id": "m29", "lang": "en", "cat": "arithmetic", "question": "1000 - 999 =",
     "choices": ["1", "0", "9", "11"], "answer": 0},
    {"id": "m30", "lang": "en", "cat": "word", "question": "45 minutes + 30 minutes =",
     "choices": ["75 minutes", "65 minutes", "70 minutes", "85 minutes"], "answer": 0},
    {"id": "m31", "lang": "en", "cat": "word",
     "question": "A farm has 5 chickens and 3 cows. How many legs in total?",
     "choices": ["22", "16", "20", "24"], "answer": 0},
    {"id": "m32", "lang": "en", "cat": "units", "question": "3 kilograms 500 grams =",
     "choices": ["3500 g", "3050 g", "350 g", "3005 g"], "answer": 0},
    {"id": "m33", "lang": "en", "cat": "decimal", "question": "0.5 × 8 =",
     "choices": ["4", "2", "8", "0.4"], "answer": 0},
    {"id": "m34", "lang": "en", "cat": "units", "question": "How many centimeters are in a meter?",
     "choices": ["100", "10", "1000", "50"], "answer": 0},
    {"id": "m35", "lang": "en", "cat": "word", "question": "2 hours 15 minutes = how many minutes?",
     "choices": ["135", "125", "215", "150"], "answer": 0},
    {"id": "m36", "lang": "en", "cat": "exponent", "question": "What is 7 squared?",
     "choices": ["49", "14", "77", "42"], "answer": 0},
    {"id": "m37", "lang": "en", "cat": "series",
     "question": "What is the sum of the numbers from 1 to 10?",
     "choices": ["55", "50", "45", "60"], "answer": 0},
    {"id": "m38", "lang": "en", "cat": "word",
     "question": "What is 4 less than three times 8?",
     "choices": ["20", "28", "24", "16"], "answer": 0},
    {"id": "m39", "lang": "en", "cat": "word",
     "question": "A box holds 24 pencils. How many pencils are in 5 boxes?",
     "choices": ["120", "100", "96", "144"], "answer": 0},
    {"id": "m40", "lang": "en", "cat": "fraction", "question": "What is one fifth of 60?",
     "choices": ["12", "10", "15", "6"], "answer": 0},
])

# --- Mantik probu (4 secenek) ------------------------------------------------

LOGIC = balance_answer_positions([
    {"id": "l1", "lang": "tr", "cat": "dizi",
     "question": "2, 4, 6, 8, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["10", "9", "12", "11"], "answer": 0},
    {"id": "l2", "lang": "tr", "cat": "dizi",
     "question": "1, 3, 5, 7, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["9", "8", "10", "11"], "answer": 0},
    {"id": "l3", "lang": "tr", "cat": "siralama",
     "question": "Ali, Veli'den uzundur. Veli, Can'dan uzundur. En kısa kimdir?",
     "choices": ["Can", "Ali", "Veli", "Bilgi yetersiz"], "answer": 0},
    {"id": "l4", "lang": "tr", "cat": "kiyas",
     "question": "Bütün kuşlar uçar. Penguen bir kuştur. O halde?",
     "choices": ["Penguen uçar (varsayıma göre)", "Penguen uçamaz",
                 "Penguen kuş değildir", "Sonuç çıkmaz"], "answer": 0},
    {"id": "l5", "lang": "tr", "cat": "siralama",
     "question": "A, B'den büyüktür; B, C'den büyüktür. En büyük kimdir?",
     "choices": ["A", "B", "C", "Eşit"], "answer": 0},
    {"id": "l6", "lang": "tr", "cat": "dizi",
     "question": "3, 6, 12, 24, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["48", "36", "30", "42"], "answer": 0},
    {"id": "l7", "lang": "tr", "cat": "olasilik",
     "question": "Bir sepette 3 kırmızı ve 2 mavi top var. Rastgele çekilen topun kırmızı olma olasılığı?",
     "choices": ["3/5", "2/5", "1/2", "3/2"], "answer": 0},
    {"id": "l8", "lang": "tr", "cat": "takvim",
     "question": "Bugün salı ise 3 gün sonra hangi gündür?",
     "choices": ["Cuma", "Perşembe", "Cumartesi", "Pazartesi"], "answer": 0},
    {"id": "l9", "lang": "tr", "cat": "dizi",
     "question": "5, 10, 20, 40, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["80", "60", "70", "50"], "answer": 0},
    {"id": "l10", "lang": "tr", "cat": "kiyas",
     "question": "Hiçbir kedi uçmaz. Mırmır bir kedidir. O halde?",
     "choices": ["Mırmır uçmaz", "Mırmır uçar", "Mırmır kedi değildir",
                 "Sonuç çıkmaz"], "answer": 0},
    {"id": "l11", "lang": "tr", "cat": "dizi",
     "question": "1, 4, 9, 16, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["25", "20", "24", "36"], "answer": 0},
    {"id": "l12", "lang": "tr", "cat": "siralama",
     "question": "Ayşe, Mehmet'ten küçüktür. Mehmet, Zeynep'ten küçüktür. En büyük kimdir?",
     "choices": ["Zeynep", "Ayşe", "Mehmet", "Eşit"], "answer": 0},
    {"id": "l13", "lang": "tr", "cat": "kiyas",
     "question": "“Bazı çiçekler sarıdır.” Buna göre kesin olarak doğru olan?",
     "choices": ["En az bir çiçek sarıdır", "Bütün çiçekler sarıdır",
                 "Hiçbir çiçek sarı değildir", "Sarı olan çiçek değildir"], "answer": 0},
    {"id": "l14", "lang": "tr", "cat": "takvim",
     "question": "Haftanın günleri 1'den 7'ye numaralanırsa (Pazartesi=1), 9. gün hangisi olur?",
     "choices": ["Salı", "Çarşamba", "Pazartesi", "Perşembe"], "answer": 0},
    {"id": "l15", "lang": "tr", "cat": "mantik",
     "question": "A ≠ B ve B = C ise aşağıdakilerden hangisi kesinlikle doğrudur?",
     "choices": ["A ≠ C", "A = C", "A = B", "B ≠ C"], "answer": 0},
    {"id": "l16", "lang": "tr", "cat": "dizi",
     "question": "2, 3, 5, 7, 11, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["13", "12", "14", "15"], "answer": 0},
    {"id": "l17", "lang": "en", "cat": "sequence",
     "question": "1, 1, 2, 3, 5, 8, ? - what comes next?",
     "choices": ["13", "11", "12", "15"], "answer": 0},
    {"id": "l18", "lang": "en", "cat": "syllogism",
     "question": "If it rains, the ground gets wet. The ground is not wet. Therefore:",
     "choices": ["it did not rain", "it rained", "the ground is dry regardless",
                 "nothing follows"], "answer": 0},
    {"id": "l19", "lang": "en", "cat": "syllogism",
     "question": "All roses are flowers. Some flowers fade quickly. Therefore:",
     "choices": ["we cannot conclude that roses fade quickly",
                 "all roses fade quickly", "no rose fades quickly",
                 "roses are not flowers"], "answer": 0},
    {"id": "l20", "lang": "en", "cat": "sequence",
     "question": "10, 9, 7, 4, ? - what comes next?",
     "choices": ["0", "1", "2", "3"], "answer": 0},
    {"id": "l21", "lang": "en", "cat": "word",
     "question": "A train travels at 60 km/h for 2 hours. How far does it go?",
     "choices": ["120 km", "60 km", "90 km", "150 km"], "answer": 0},
    {"id": "l22", "lang": "en", "cat": "probability",
     "question": "A fair coin is flipped twice. What is P(two heads)?",
     "choices": ["1/4", "1/2", "1/3", "3/4"], "answer": 0},
    {"id": "l23", "lang": "en", "cat": "combinatorics",
     "question": "Four people shake hands with each other once. How many handshakes?",
     "choices": ["6", "4", "8", "12"], "answer": 0},
    {"id": "l24", "lang": "en", "cat": "syllogism",
     "question": "All students read books. Ayşe is a student. Therefore:",
     "choices": ["Ayşe reads books", "Ayşe may not read books",
                 "only some students read", "nothing follows"], "answer": 0},
    {"id": "l25", "lang": "en", "cat": "syllogism",
     "question": "Some cats are black. Tom is a cat. Therefore:",
     "choices": ["we cannot be sure Tom is black", "Tom is black",
                 "Tom is not black", "all cats are black"], "answer": 0},
    {"id": "l26", "lang": "en", "cat": "sequence",
     "question": "3, 9, 27, ? - what comes next?",
     "choices": ["81", "54", "36", "72"], "answer": 0},
    {"id": "l27", "lang": "en", "cat": "sequence",
     "question": "100, 50, 25, ? - what comes next?",
     "choices": ["12.5", "10", "20", "5"], "answer": 0},
    {"id": "l28", "lang": "en", "cat": "calendar",
     "question": "If today is Sunday, what day is it 10 days later?",
     "choices": ["Wednesday", "Tuesday", "Thursday", "Monday"], "answer": 0},
    {"id": "l29", "lang": "en", "cat": "syllogism",
     "question": "No fish flies. I saw a flying fish. Therefore:",
     "choices": ["the premise and observation contradict",
                 "fish can fly", "the observation must be wrong about it being a fish",
                 "nothing follows"], "answer": 0},
    {"id": "l30", "lang": "en", "cat": "sequence",
     "question": "1, 2, 6, 24, ? - what comes next?",
     "choices": ["120", "48", "60", "96"], "answer": 0},
    {"id": "l31", "lang": "en", "cat": "sequence",
     "question": "2, 6, 12, 20, 30, ? - what comes next?",
     "choices": ["42", "40", "36", "44"], "answer": 0},
    {"id": "l32", "lang": "en", "cat": "probability",
     "question": "A box has 4 white and 6 black balls. What is P(black)?",
     "choices": ["3/5", "2/5", "4/10", "1/2"], "answer": 0},
])

# --- Kod tamamlama ----------------------------------------------------------
# Her maddede beklenen devam ve celiktici (distractor) devamlar vardir.
# ``choices`` modul yuklenirken dengelenmis MC listesine cevrilir.

_CODE_RAW = [
    {"id": "c1", "prompt": "def add(a, b):\n    return ", "expected": "a + b",
     "distractors": ["a - b", "a * b", "a / b"]},
    {"id": "c2", "prompt": "def square(x):\n    return ", "expected": "x * x",
     "distractors": ["x + x", "x ** 3", "x / 2"]},
    {"id": "c3", "prompt": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * ",
     "expected": "factorial(n - 1)",
     "distractors": ["factorial(n + 1)", "n - 1", "factorial(n)"]},
    {"id": "c4", "prompt": "for i in range(10):\n    print(", "expected": "i)",
     "distractors": ["10)", "range)", "i"]},
    {"id": "c5", "prompt": "numbers = [3, 1, 2]\nnumbers.sort()\nprint(", "expected": "numbers)",
     "distractors": ["3)", "sorted)", "numbers[0])"]},
    {"id": "c6", "prompt": "def is_even(n):\n    return ", "expected": "n % 2 == 0",
     "distractors": ["n % 2 == 1", "n / 2", "n * 2"]},
    {"id": "c7", "prompt": "text = \"hello\"\nprint(text.", "expected": "upper())",
     "distractors": ["lower(", "len()", "reverse())"]},
    {"id": "c8", "prompt": "def max_of(a, b):\n    if a > b:\n        return a\n    return ",
     "expected": "b", "distractors": ["a", "max_of(a, b)", "None"]},
    {"id": "c9", "prompt": "with open(\"file.txt\", \"r\") as f:\n    data = ",
     "expected": "f.read()", "distractors": ["f.write()", "open()", "f.close()"]},
    {"id": "c10", "prompt": "import math\nprint(math.", "expected": "sqrt(16))",
     "distractors": ["pi", "add(1, 2)", "sum(16))"]},
    {"id": "c11", "prompt": "def count_items(items):\n    total = 0\n    for item in items:\n        total += ",
     "expected": "1", "distractors": ["item", "total", "0"]},
    {"id": "c12", "prompt": "d = {\"a\": 1, \"b\": 2}\nprint(d[", "expected": "\"a\"])",
     "distractors": ["a])", "1])", "d])"]},
    {"id": "c13", "prompt": "nums = [10, 20, 30]\nprint(len(", "expected": "nums))",
     "distractors": ["nums]", "10)", "len)"], },
    {"id": "c14", "prompt": "def first(lst):\n    return ", "expected": "lst[0]",
     "distractors": ["lst[-1]", "lst", "lst[1:]"]},
    {"id": "c15", "prompt": "if __name__ == \"__main__\":\n    ",
     "expected": "main()", "distractors": ["return", "import main", "exit"]},
    {"id": "c16", "prompt": "try:\n    value = int(text)\nexcept ",
     "expected": "ValueError:", "distractors": ["Error:", "ValueError", "Exception"]},
    {"id": "c17", "prompt": "i = 0\nwhile i < 10:\n    i += ", "expected": "1",
     "distractors": ["i", "10", "0"]},
    {"id": "c18", "prompt": "nums = [1, 2, 3]\nsquares = ",
     "expected": "[x * x for x in nums]",
     "distractors": ["[x for x in nums]", "x * x", "for x in nums: x * x"]},
    {"id": "c19", "prompt": "name = \"Ada\"\nprint(f\"Merhaba {", "expected": "name}!\")",
     "distractors": ["name}\")", "name!", "Ada}\")"]},
    {"id": "c20", "prompt": "config = {\"lr\": 0.001}\nvalue = config.get(\"lr\", ",
     "expected": "0)", "distractors": ["0.001)", "\"lr\")", "None"]},
    {"id": "c21", "prompt": "items = [3, 1, 2]\nprint(sorted(items, ",
     "expected": "reverse=True))", "distractors": ["reverse))", "True))", "key=True))"]},
    {"id": "c22", "prompt": "for i in range(0, 10, ", "expected": "2):",
     "distractors": ["1):", "10):", "i):"]},
    {"id": "c23", "prompt": "def is_positive(n):\n    return ", "expected": "n > 0",
     "distractors": ["n < 0", "n == 0", "n >= -1"]},
    {"id": "c24", "prompt": "import json\ndata = ", "expected": "json.loads(text)",
     "distractors": ["json.dumps(text)", "loads(text)", "json.load(text)"]},
]

CODE = []
for _index, _raw in enumerate(_CODE_RAW):
    _choices = [_raw["expected"], *_raw["distractors"]]
    _target = _index % len(_choices)
    _rotated, _answer = rotate_choices(_choices, 0, _target)
    CODE.append({
        "id": _raw["id"],
        "question": _raw["prompt"],
        "prompt": _raw["prompt"],
        "expected": _raw["expected"],
        "choices": _rotated,
        "answer": _answer,
    })

# --- Uretim kalitesi istemleri ------------------------------------------------

GENERATION_PROMPTS = [
    {"id": "g-tr-1", "lang": "tr", "prompt": "Gece yarısı sokakta yürürken birdenbire"},
    {"id": "g-tr-2", "lang": "tr", "prompt": "Küçük bir kasabada herkes birbirini tanırdı; ama"},
    {"id": "g-tr-3", "lang": "tr", "prompt": "Öğretmen öğrencilerine şunu sordu:"},
    {"id": "g-tr-4", "lang": "tr", "prompt": "Bir zamanlar çok yüksek bir dağın tepesinde"},
    {"id": "g-tr-5", "lang": "tr", "prompt": "Yemek tarifi: domates çorbası için önce"},
    {"id": "g-tr-6", "lang": "tr", "prompt": "Sabah gazeteyi açtığımda başlığı görünce"},
    {"id": "g-tr-7", "lang": "tr", "prompt": "Bilgisayar mühendisi kodu inceledi ve fark etti ki"},
    {"id": "g-tr-8", "lang": "tr", "prompt": "Dedem her akşam aynı hikâyeyi anlatırdı:"},
    {"id": "g-tr-9", "lang": "tr", "prompt": "Şehirdeki eski köprü onarıldıktan sonra"},
    {"id": "g-tr-10", "lang": "tr", "prompt": "Sorunun cevabını düşünürken aklıma"},
    {"id": "g-en-1", "lang": "en", "prompt": "The old man opened the letter and"},
    {"id": "g-en-2", "lang": "en", "prompt": "In a small laboratory at the edge of town,"},
    {"id": "g-en-3", "lang": "en", "prompt": "She looked at the map and realized that"},
    {"id": "g-en-4", "lang": "en", "prompt": "Once upon a time there was a dragon who"},
    {"id": "g-en-5", "lang": "en", "prompt": "Recipe for a simple bread: first mix"},
    {"id": "g-en-6", "lang": "en", "prompt": "When the train finally arrived, the platform"},
    {"id": "g-en-7", "lang": "en", "prompt": "The engineer reviewed the code and noticed that"},
    {"id": "g-en-8", "lang": "en", "prompt": "My grandfather told the same story every evening:"},
    {"id": "g-en-9", "lang": "en", "prompt": "After the old bridge in the city was repaired,"},
    {"id": "g-en-10", "lang": "en", "prompt": "While thinking about the answer, I remembered"},
]

# --- Gramer: dogru/bozuk minimal ciftleri -----------------------------------
# Her cift: good (dogru cumle), bad (bozuk), lang (tr/en), cat (alt kategori).

GRAMMAR_PAIRS = [
    # TR (40)
    {"id": "gtr-01", "lang": "tr", "cat": "agreement", "good": "Ben dün okula gittim.", "bad": "Ben dün okula gitti."},
    {"id": "gtr-02", "lang": "tr", "cat": "agreement", "good": "Biz yarın sinemaya gideceğiz.", "bad": "Biz yarın sinemaya gideceksiniz."},
    {"id": "gtr-03", "lang": "tr", "cat": "agreement", "good": "Çocuklar parkta oynuyor.", "bad": "Çocuklar parkta oynuyorsun."},
    {"id": "gtr-04", "lang": "tr", "cat": "agreement", "good": "Kitaplarımı dün satın aldım.", "bad": "Kitaplarımı dün satın aldın."},
    {"id": "gtr-05", "lang": "tr", "cat": "suffix", "good": "Eve erken gidiyorum.", "bad": "Eve erken gidiyirum."},
    {"id": "gtr-06", "lang": "tr", "cat": "suffix", "good": "Okula otobüsle gittik.", "bad": "Okula otobüsla gittik."},
    {"id": "gtr-07", "lang": "tr", "cat": "spelling", "good": "Onun kitabını çok beğendim.", "bad": "Onun kitabıni çok beğendim."},
    {"id": "gtr-08", "lang": "tr", "cat": "case", "good": "Kitabı masanın üstüne koydum.", "bad": "Kitabı masanın üstünde koydum."},
    {"id": "gtr-09", "lang": "tr", "cat": "spelling", "good": "Yarın erken kalkacağım.", "bad": "Yarın erken kalkacağim."},
    {"id": "gtr-10", "lang": "tr", "cat": "agreement", "good": "Sen buraya neden geldin?", "bad": "Sen buraya neden geldi?"},
    {"id": "gtr-11", "lang": "tr", "cat": "agreement", "good": "Dün hava çok güzeldi.", "bad": "Dün hava çok güzeldin."},
    {"id": "gtr-12", "lang": "tr", "cat": "spelling", "good": "Kitapları rafa dizdi.", "bad": "Kitabları rafa dizdi."},
    {"id": "gtr-13", "lang": "tr", "cat": "agreement", "good": "Onlar bu filmi daha önce izlemişler.", "bad": "Onlar bu filmi daha önce izlemişim."},
    {"id": "gtr-14", "lang": "tr", "cat": "agreement", "good": "Biz yemekten sonra biraz yürüyüş yaptık.", "bad": "Biz yemekten sonra biraz yürüyüş yaptılar."},
    {"id": "gtr-15", "lang": "tr", "cat": "agreement", "good": "Bu soruyu kimse çözemedi.", "bad": "Bu soruyu kimse çözemedik."},
    {"id": "gtr-16", "lang": "tr", "cat": "spelling", "good": "Geldin mi, gelmedin mi?", "bad": "Geldinmi, gelmedinmi?"},
    {"id": "gtr-17", "lang": "tr", "cat": "case", "good": "Arabayı garaja park ettim.", "bad": "Arabayı garajı park ettim."},
    {"id": "gtr-18", "lang": "tr", "cat": "agreement", "good": "Öğretmen öğrencilere ödev verdi.", "bad": "Öğretmen öğrencilere ödev verdin."},
    {"id": "gtr-19", "lang": "tr", "cat": "agreement", "good": "Annem her akşam bize masal anlatır.", "bad": "Annem her akşam bize masal anlatırsın."},
    {"id": "gtr-20", "lang": "tr", "cat": "agreement", "good": "Benim arabam kırmızıdır.", "bad": "Benim arabam kırmızısiniz."},
    {"id": "gtr-21", "lang": "tr", "cat": "agreement", "good": "Onun arabası kırmızıdır.", "bad": "Onun arabası kırmızısin."},
    {"id": "gtr-22", "lang": "tr", "cat": "agreement", "good": "Sabah kahvaltıda çay içtim.", "bad": "Sabah kahvaltıda çay içtin."},
    {"id": "gtr-23", "lang": "tr", "cat": "suffix", "good": "Çocuk evde uyuyor.", "bad": "Çocuk evda uyuyor."},
    {"id": "gtr-24", "lang": "tr", "cat": "suffix", "good": "Kitap masada duruyor.", "bad": "Kitap masade duruyor."},
    {"id": "gtr-25", "lang": "tr", "cat": "suffix", "good": "Okuldan erken çıktım.", "bad": "Okulden erken çıktım."},
    {"id": "gtr-26", "lang": "tr", "cat": "suffix", "good": "Bahçeden eve girdim.", "bad": "Bahçdan eve girdim."},
    {"id": "gtr-27", "lang": "tr", "cat": "suffix", "good": "Evler çok güzeldi.", "bad": "Evlar çok güzeldi."},
    {"id": "gtr-28", "lang": "tr", "cat": "suffix", "good": "Arabalar yolda kaldı.", "bad": "Arabaler yolda kaldı."},
    {"id": "gtr-29", "lang": "tr", "cat": "spelling", "good": "Kitabımı dün kaybettim.", "bad": "Kitabimi dün kaybettim."},
    {"id": "gtr-30", "lang": "tr", "cat": "spelling", "good": "Gözlüğümü masada unuttum.", "bad": "Gözlüğümi masada unuttum."},
    {"id": "gtr-31", "lang": "tr", "cat": "case", "good": "Akşam eve döneceğim.", "bad": "Akşam evi döneceğim."},
    {"id": "gtr-32", "lang": "tr", "cat": "case", "good": "Kitabı kutunun içine koydum.", "bad": "Kitabı kutunun içinde koydum."},
    {"id": "gtr-33", "lang": "tr", "cat": "agreement", "good": "Ben bir öğretmenim.", "bad": "Ben bir öğretmensin."},
    {"id": "gtr-34", "lang": "tr", "cat": "agreement", "good": "Sen bir öğretmensin.", "bad": "Sen bir öğretmenim."},
    {"id": "gtr-35", "lang": "tr", "cat": "agreement", "good": "Biz öğrenciyiz.", "bad": "Biz öğrencisiniz."},
    {"id": "gtr-36", "lang": "tr", "cat": "suffix", "good": "Yarın geliyor musun?", "bad": "Yarın geliyor misin?"},
    {"id": "gtr-37", "lang": "tr", "cat": "spelling", "good": "Kitabı okudun mu?", "bad": "Kitabı okudunmu?"},
    {"id": "gtr-38", "lang": "tr", "cat": "suffix", "good": "Her gün bir mektup yazarım.", "bad": "Her gün bir mektup yazirim."},
    {"id": "gtr-39", "lang": "tr", "cat": "agreement", "good": "Sizin arabanız çok hızlı.", "bad": "Sizin arabamız çok hızlı."},
    {"id": "gtr-40", "lang": "tr", "cat": "suffix", "good": "Mektubu kalemle yazdım.", "bad": "Mektubu kalemla yazdım."},
    # EN (40)
    {"id": "gen-01", "lang": "en", "cat": "agreement", "good": "She goes to school every day.", "bad": "She go to school every day."},
    {"id": "gen-02", "lang": "en", "cat": "agreement", "good": "The cats are sleeping.", "bad": "The cats is sleeping."},
    {"id": "gen-03", "lang": "en", "cat": "agreement", "good": "He doesn't like coffee.", "bad": "He don't like coffee."},
    {"id": "gen-04", "lang": "en", "cat": "tense", "good": "I have seen that movie.", "bad": "I has seen that movie."},
    {"id": "gen-05", "lang": "en", "cat": "agreement", "good": "They were late yesterday.", "bad": "They was late yesterday."},
    {"id": "gen-06", "lang": "en", "cat": "agreement", "good": "The book is on the table.", "bad": "The book are on the table."},
    {"id": "gen-07", "lang": "en", "cat": "article", "good": "An apple a day keeps the doctor away.", "bad": "A apple a day keeps the doctor away."},
    {"id": "gen-08", "lang": "en", "cat": "tense", "good": "I went to the store.", "bad": "I goed to the store."},
    {"id": "gen-09", "lang": "en", "cat": "comparison", "good": "She is taller than her brother.", "bad": "She is more tall than her brother."},
    {"id": "gen-10", "lang": "en", "cat": "tense", "good": "If it rains, we will stay home.", "bad": "If it will rain, we stay home."},
    {"id": "gen-11", "lang": "en", "cat": "plural", "good": "The children played in the park.", "bad": "The childrens played in the park."},
    {"id": "gen-12", "lang": "en", "cat": "comparison", "good": "He runs faster than I do.", "bad": "He runs faster than me do."},
    {"id": "gen-13", "lang": "en", "cat": "gerund", "good": "I am looking forward to seeing you.", "bad": "I am looking forward to see you."},
    {"id": "gen-14", "lang": "en", "cat": "agreement", "good": "Each of the students has a book.", "bad": "Each of the students have a book."},
    {"id": "gen-15", "lang": "en", "cat": "agreement", "good": "The information was useful.", "bad": "The information were useful."},
    {"id": "gen-16", "lang": "en", "cat": "preposition", "good": "She has been working here since 2020.", "bad": "She has been working here for 2020."},
    {"id": "gen-17", "lang": "en", "cat": "relative", "good": "This is the house that Jack built.", "bad": "This is the house what Jack built."},
    {"id": "gen-18", "lang": "en", "cat": "tense", "good": "I would have gone if I had known.", "bad": "I would have went if I had known."},
    {"id": "gen-19", "lang": "en", "cat": "agreement", "good": "The less you eat, the better you feel.", "bad": "The less you eat, the better you feels."},
    {"id": "gen-20", "lang": "en", "cat": "agreement", "good": "There are many reasons to be careful.", "bad": "There is many reasons to be careful."},
    {"id": "gen-21", "lang": "en", "cat": "subjunctive", "good": "He suggested that we leave early.", "bad": "He suggested that we left early."},
    {"id": "gen-22", "lang": "en", "cat": "possessive", "good": "My friend's car is red.", "bad": "My friends car is red."},
    {"id": "gen-23", "lang": "en", "cat": "spelling", "good": "It's raining outside.", "bad": "Its raining outside."},
    {"id": "gen-24", "lang": "en", "cat": "homophone", "good": "Their house is bigger than ours.", "bad": "There house is bigger than ours."},
    {"id": "gen-25", "lang": "en", "cat": "question", "good": "Who did you talk to?", "bad": "Who did you talked to?"},
    {"id": "gen-26", "lang": "en", "cat": "relative", "good": "The movie, which was long, was boring.", "bad": "The movie, that was long, was boring."},
    {"id": "gen-27", "lang": "en", "cat": "modal", "good": "She can swim very well.", "bad": "She can swims very well."},
    {"id": "gen-28", "lang": "en", "cat": "gerund", "good": "I enjoy reading books.", "bad": "I enjoy to read books."},
    {"id": "gen-29", "lang": "en", "cat": "gerund", "good": "He is used to waking up early.", "bad": "He is used to wake up early."},
    {"id": "gen-30", "lang": "en", "cat": "preposition", "good": "Despite the rain, we went out.", "bad": "Despite of the rain, we went out."},
    {"id": "gen-31", "lang": "en", "cat": "agreement", "good": "The news is surprising.", "bad": "The news are surprising."},
    {"id": "gen-32", "lang": "en", "cat": "quantifier", "good": "Fewer people came than expected.", "bad": "Less people came than expected."},
    {"id": "gen-33", "lang": "en", "cat": "verb-form", "good": "He lay down on the sofa.", "bad": "He laid down on the sofa."},
    {"id": "gen-34", "lang": "en", "cat": "pronoun", "good": "Between you and me, this is a secret.", "bad": "Between you and I, this is a secret."},
    {"id": "gen-35", "lang": "en", "cat": "agreement", "good": "She doesn't have any money.", "bad": "She don't have any money."},
    {"id": "gen-36", "lang": "en", "cat": "verb-form", "good": "I could have done better.", "bad": "I could of done better."},
    {"id": "gen-37", "lang": "en", "cat": "preposition", "good": "We arrived at the airport on time.", "bad": "We arrived to the airport on time."},
    {"id": "gen-38", "lang": "en", "cat": "word-order", "good": "He explained the situation to us.", "bad": "He explained us the situation."},
    {"id": "gen-39", "lang": "en", "cat": "conjunction", "good": "Hardly had I arrived when it started raining.", "bad": "Hardly had I arrived than it started raining."},
    {"id": "gen-40", "lang": "en", "cat": "preposition", "good": "She was born in 1990.", "bad": "She was born on 1990."},
]

# --- Talimat / bicim takibi -------------------------------------------------
# ``check``: uretilen metnin tamaminda aranan regex (re.search).

INSTRUCTION = [
    {"id": "i1", "lang": "tr", "prompt": "Soru: 2 + 2 kaç?\nCevap:",
     "check": r"^\s*-?\d+(?:[.,]\d+)?\s*$", "desc": "yalnizca sayi"},
    {"id": "i2", "lang": "tr", "prompt": "Liste:\n- elma\n- armut\n-",
     "check": r"^\s*\S+", "desc": "liste maddesi devami"},
    {"id": "i3", "lang": "tr", "prompt": "JSON: {\"ad\": \"",
     "check": r"^[^\"\\]{1,24}\"\s*\}", "desc": "JSON dizesini kapat"},
    {"id": "i4", "lang": "tr", "prompt": "Kod:\ndef topla(a, b):\n    return",
     "check": r"^\s{2,}\S", "desc": "girintili kod devami"},
    {"id": "i5", "lang": "tr", "prompt": "Başlık: İSTANBUL\nMetin:",
     "check": r"^\s*\S+", "desc": "baslik sonrasi metin"},
    {"id": "i6", "lang": "tr", "prompt": "1. birinci\n2. ikinci\n3.",
     "check": r"^\s*\S+", "desc": "numarali liste devami"},
    {"id": "i7", "lang": "tr", "prompt": "Alıntı: “",
     "check": r"^[^”]{1,40}”", "desc": "tirnagi kapat"},
    {"id": "i8", "lang": "tr",
     "prompt": "Cevap yalnızca EVET veya HAYIR olsun.\nSoru: Gökyüzü mavi midir?\nCevap:",
     "check": r"^\s*(EVET|HAYIR|Evet|Hayır|evet|hayır)\b", "desc": "EVET/HAYIR bicimi"},
    {"id": "i9", "lang": "en", "prompt": "Question: What is 5 + 7?\nAnswer:",
     "check": r"^\s*-?\d+(?:[.,]\d+)?\s*$", "desc": "number only"},
    {"id": "i10", "lang": "en", "prompt": "JSON: {\"name\": \"",
     "check": r"^[^\"\\]{1,24}\"\s*\}", "desc": "close JSON string"},
    {"id": "i11", "lang": "en", "prompt": "Code:\ndef add(a, b):\n    return",
     "check": r"^\s{2,}\S", "desc": "indented code continuation"},
    {"id": "i12", "lang": "en", "prompt": "1. first\n2. second\n3.",
     "check": r"^\s*\S+", "desc": "numbered list continuation"},
    {"id": "i13", "lang": "en", "prompt": "Quote: “",
     "check": r"^[^”]{1,40}”", "desc": "close the quote"},
    {"id": "i14", "lang": "en",
     "prompt": "Answer only YES or NO.\nQuestion: Is the sky blue?\nAnswer:",
     "check": r"^\s*(YES|NO|Yes|No|yes|no)\b", "desc": "YES/NO format"},
    {"id": "i15", "lang": "en", "prompt": "Title: LONDON\nText:",
     "check": r"^\s*\S+", "desc": "text after title"},
    {"id": "i16", "lang": "en", "prompt": "List:\n- apple\n- pear\n-",
     "check": r"^\s*\S+", "desc": "list item continuation"},
]

# --- Baglam kullanimi: coklu igne -------------------------------------------
# Dolgu paragraflari sabittir; igneler farkli kod/sehir ciftleridir. Test
# kurucusu bu havuzdan istenen uzunluga kadar donguyle dolgu uretir.

CONTEXT_FILLER_PARAGRAPHS = [
    (
        "Bahçenin kuzey köşesinde eski bir seramik saksı duruyordu. İçinde yıllardır "
        "aynı fesleğen büyüyor, her ilkbaharda küçük pembe çiçekler açıyordu. "
        "Komşular saksının nereden geldiğini bilmiyordu; kimse de sormamıştı. "
        "Öğleden sonraları güneş tam üzerine düşer, seramik ısınır ve toprak hafifçe "
        "kokardı. Bir gün çocuklardan biri saksının dibinde paslı bir anahtar buldu."
    ),
    (
        "Fırın sabahın dördünde yanmaya başlardı. Un, su, tuz ve maya metal tezgâhta "
        "beklerken hamurcu büyük kapta çalışırdı. İlk ekmekler gün doğmadan çıkar, "
        "kokusu sokak boyunca yayılırdı. Kasaplar dükkânlarını açarken fırının önünde "
        "kısa bir kuyruk olurdu. Hamurcu her müşteriye aynı cümleyi söylerdi: "
        "“Sıcakken al, gün boyu tazeliğini korur.”"
    ),
    (
        "Tramvay Gümrük Meydanı'ndan hareket ettiğinde vagon neredeyse boştu. İki durak "
        "sonra öğrenciler bindi; bir kısmı ayakta kitap okuyordu. Kondüktör yaşlı bir "
        "adama yardım ederken tramvay yavaşladı, rayların üzerinde bir kedi uyuyordu. "
        "Şoför kısa bir zil çaldı, kedi istifini bile bozmadan kenara yuvarlandı. "
        "Yolcular gülüştü; tramvay yeniden hareket etti."
    ),
    (
        "Gökyüzünde akşamüstü ince bulutlar toplanıyordu. Hava çok soğuk değildi ama "
        "nemliydi; denizden gelen rüzgâr insanın yakasını kaldırıyordu. Ufukta birkaç "
        "martı alçaktan uçtu, sonra aniden yükseldi. Balıkçılar ağlarını kontrol ederken "
        "limandaki bayraklar hışırdadı. Yarım saat sonra ince bir yağmur başladı ve "
        "taş sokaklar koyulaşarak parladı."
    ),
    (
        "Kütüphanenin ikinci katındaki okuma salonu akşamüstü neredeyse boştu. Masanın "
        "üzerinde eski bir atlas açılı duruyor, sayfalarında solmuş haritalar ve el "
        "yazısı notlar görünüyordu. Kitabın kenarındaki notlardan biri dikkatimi çekti: "
        "“Bu nehir iki şehri birbirinden ayırır ama insanları değil.” Kimin yazdığını "
        "bilmiyordum; yine de satırı birkaç kez okudum. Pencereden gün batımı görünüyordu."
    ),
    (
        "Tamirci tezgâhın arkasında eski bir radyoyu söküyordu. Dükkânda lehim kokusu "
        "ve hafif bir müzik vardı; müzik, tezgâhın üstündeki başka bir radyodan geliyordu. "
        "Raflarda etiketli kutular duruyordu: “direnç”, “kondansatör”, “kablo”. Gelen "
        "müşteriye her zaman aynı soruyu sorardı: “Cihaz hiç açılmıyor mu, yoksa açılıp "
        "kapanıyor mu?” Bu iki durum, dediğine göre, tamamen farklı hikâyelerdi."
    ),
]

CONTEXT_NEEDLES = [
    {"code": "4718", "city": "Kars"},
    {"code": "2361", "city": "Bodrum"},
    {"code": "8094", "city": "Sinop"},
    {"code": "1527", "city": "Kayseri"},
    {"code": "6043", "city": "Rize"},
    {"code": "9138", "city": "Edirne"},
]

CONTEXT_NEEDLE_TEMPLATE = "Gizli kod: {code}. Gizli şehir: {city}."

# Toplam istem uzunlugu (BOS + baglam + soru + secenek) hedefleri. Modelin
# baglam sinirini (2048) asmamak icin kurucu toplamdan soru/secenek payini duser.
CONTEXT_LENGTHS = [512, 1024, 2048]

# Tek igne testinde ignenin baglama gore konumu (fraksiyon -> etiket).
CONTEXT_SINGLE_POSITIONS = [("bas", 0.05), ("orta", 0.5), ("son", 0.9)]

# Coklu igne testinde ignelerin baglama yerlestirildigi fraksiyonlar.
CONTEXT_MULTI_POSITIONS = [0.1, 0.5, 0.9]

CONTEXT_MULTI_COUNT = 3
