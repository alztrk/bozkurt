"""Bozkurt vLLM benchmark gorev setleri.

Tum gorevler elle yazilmis, sabit ve deterministiktir; her kosuda ayni veri
kullanilir. Coktan-secmeli (MC) gorevlerde secenekler ayri ayri puanlanir ve
en dusuk ortalama NLL'e sahip secenek isaretlenir (sans = 1/secenek sayisi).

Kategoriler:
- BPB_TEXTS: dil modelleme (bits-per-byte) icin TR/EN metinleri
- KNOWLEDGE / MATH / LOGIC: coktan secmeli bilgi, matematik, mantik probu
- CODE: kod tamamlama probu (beklenen devam + celiktici devamlar)
- GENERATION_PROMPTS: uretim kalitesi (tekrar/cesitlilik) istemleri
- CONTEXT_*: baglam kullanimi (igne testi) sabitleri
- INSTRUCTION: talimat/bicim takibi (yumusak, heuristik kontrol)
"""

# --- Dil modelleme: bits-per-byte metinleri ---------------------------------
# Kendi yazdigimiz metinler; egitim verisiyle catisma olasiligi dusuk tutuldu.
BPB_TEXTS = {
    "tr": [
        "Sabah erken saatlerde şehir henüz uyanmamışken sahile indim. Deniz "
        "sakindi, uzakta birkaç balıkçı teknesi kıyıya dönüyordu. Rüzgârın "
        "getirdiği tuz kokusu, çocukluğumda yaz tatillerinde hissettiğim o "
        "tanıdık huzuru geri getirdi. Bir banka oturup defterimi çıkardım; "
        "uzun zamandır yazmayı ertelediğim öykünün ilk satırlarını karaladım. "
        "Sonra vapur düdüğü duyuldu ve iskele tarafından kalabalık bir grup "
        "yaklaşmaya başladı. Günün ilk satıcıları tezgâhlarını açarken ben de "
        "kalkıp sokağın içlerine doğru yürüdüm.",
        "Öğretmen sınıfa girdiğinde tahtada karmaşık bir denklem duruyordu. "
        "Öğrenciler sessizce yerlerine oturdu; kimse ilk soruyu sormaya "
        "cesaret edemiyordu. Öğretmen tebeşiri eline aldı ve denklemi adım "
        "adım sadeleştirmeye başladı. Her adımda bir öğrenciye neden bu işlemi "
        "yaptığımızı sordu. Bir süre sonra sınıfın havası değişti: sayılar "
        "artık korkutucu görünmüyordu. Dersin sonunda en arka sıradan bir "
        "öğrenci elini kaldırdı ve kendi çözümünü tahtaya yazdı. Öğretmen "
        "gülümsedi; çünkü bazen en iyi cevap beklenmeyen yerden gelir.",
        "Kütüphanenin ikinci katındaki okuma salonu akşamüstü neredeyse "
        "boştu. Masanın üzerinde eski bir atlas açılı duruyor, sayfalarında "
        "solmuş haritalar ve el yazısı notlar görünüyordu. Kitabın kenarındaki "
        "notlardan biri dikkatimi çekti: 'Bu nehir iki şehri birbirinden ayırır "
        "ama insanları değil.' Kimin yazdığını bilmiyordum; yine de satırı "
        "birkaç kez okudum. Pencereden gün batımı görünüyordu. Atları "
        "toplayıp raftaki yerine koydum ve karanlık sokaklara çıktım.",
        "Yazılımcı ekibi sabah toplantısında yeni sürümün geciktiğini fark "
        "etti. Testlerin bir kısmı rastgele zamanlarda başarısız oluyordu; "
        "sorunun kaynağını bulmak kolay değildi. Öğleden sonra bir geliştirici "
        "aynı hatayı kendi makinesinde yeniden üretmeyi başardı. Meğer bir "
        "fonksiyon, dosya adlarını büyük-küçük harf duyarsız sanıp öyle "
        "karşılaştırıyormuş. Düzeltme küçüktü ama etkisi büyüktü: bütün "
        "testler yeşile döndü. Ekip ertesi gün sürümü yayınladı ve kullanıcı "
        "geri bildirimleri ilk kez bu kadar olumlu geldi.",
    ],
    "en": [
        "The old lighthouse stood at the edge of the harbor, its white paint "
        "peeling after decades of salt and wind. Every evening the keeper "
        "climbed the spiral stairs, checked the lamp, and wrote a short entry "
        "in a leather notebook. Few ships passed that way anymore, but he "
        "kept the light burning anyway. One stormy night a small fishing "
        "boat appeared out of the fog, rocking dangerously close to the "
        "rocks. The keeper turned the beam toward the channel and waited. "
        "Hours later the boat slipped safely into port, and its captain "
        "waved from the deck. The keeper simply nodded and returned to his "
        "notebook, where he wrote: 'Light kept. All well.'",
        "In the middle of the city there is a small park that almost nobody "
        "notices. It has three benches, a dry fountain, and a tree that is "
        "older than the buildings around it. Office workers cross it on "
        "their way to lunch, usually looking at their phones. But on warm "
        "afternoons a group of retired musicians gathers under the tree "
        "with a guitar and a scratched violin. They play old songs badly "
        "and happily, and sometimes a stranger stops to listen. The park "
        "does not appear on most maps, yet for a few hours every week it is "
        "the liveliest place in the neighborhood.",
        "A good program is not the one with the cleverest algorithm; it is "
        "the one another person can read, change, and trust. Clever code "
        "often hides assumptions in a single dense line, while boring code "
        "writes those assumptions down. When a bug appears at midnight, the "
        "boring version tells you what it expected and where it failed. The "
        "clever version makes you reconstruct the author's mood from six "
        "nested expressions. This is why experienced engineers celebrate "
        "small functions, honest names, and tests that describe behavior "
        "rather than implementation. Speed matters, but only after the "
        "program is correct and understandable.",
        "The market opened before sunrise. Farmers arranged tomatoes, "
        "cheese, and bundles of parsley while the smell of fresh bread "
        "drifted from a small oven in the corner. A woman bargained "
        "patiently for a kilo of olives; a boy carried crates twice his "
        "size. No one seemed in a hurry, and yet by eight o'clock most of "
        "the stalls were half empty. I bought a warm loaf, a piece of "
        "white cheese, and a handful of dark cherries. On the way home I "
        "realized I had forgotten the one thing I came for, but the paper "
        "bag in my arms felt like enough.",
    ],
}

# --- Bilgi sorulari (4 secenek, sans %25) ------------------------------------
KNOWLEDGE = [
    {"id": "tr-capital-tr", "lang": "tr", "question": "Türkiye'nin başkenti neresidir?",
     "choices": ["Ankara", "İstanbul", "İzmir", "Bursa"], "answer": 0},
    {"id": "en-capital-fr", "lang": "en", "question": "What is the capital of France?",
     "choices": ["Paris", "Lyon", "Marseille", "Nice"], "answer": 0},
    {"id": "en-capital-jp", "lang": "en", "question": "What is the capital of Japan?",
     "choices": ["Tokyo", "Kyoto", "Osaka", "Nagoya"], "answer": 0},
    {"id": "tr-capital-de", "lang": "tr", "question": "Almanya'nın başkenti neresidir?",
     "choices": ["Berlin", "Münih", "Hamburg", "Köln"], "answer": 0},
    {"id": "tr-water", "lang": "tr", "question": "Suyun kimyasal formülü nedir?",
     "choices": ["H2O", "CO2", "O2", "NaCl"], "answer": 0},
    {"id": "en-planet-red", "lang": "en", "question": "Which planet is known as the red planet?",
     "choices": ["Mars", "Venus", "Jupiter", "Mercury"], "answer": 0},
    {"id": "tr-largest-ocean", "lang": "tr", "question": "Dünyanın en büyük okyanusu hangisidir?",
     "choices": ["Pasifik", "Atlantik", "Hint", "Arktik"], "answer": 0},
    {"id": "en-days", "lang": "en", "question": "How many days are in a leap year?",
     "choices": ["366", "365", "364", "367"], "answer": 0},
    {"id": "tr-author", "lang": "tr", "question": "Kürk Mantolu Madonna'nın yazarı kimdir?",
     "choices": ["Sabahattin Ali", "Yakup Kadri", "Halide Edip", "Orhan Pamuk"], "answer": 0},
    {"id": "en-gold", "lang": "en", "question": "What is the chemical symbol for gold?",
     "choices": ["Au", "Ag", "Gd", "Go"], "answer": 0},
    {"id": "tr-continent-tr", "lang": "tr", "question": "Türkiye hangi iki kıtada yer alır?",
     "choices": ["Asya ve Avrupa", "Avrupa ve Afrika", "Asya ve Afrika", "Avrupa ve Amerika"],
     "answer": 0},
    {"id": "en-largest-animal", "lang": "en", "question": "What is the largest animal on Earth?",
     "choices": ["Blue whale", "Elephant", "Giraffe", "Great white shark"], "answer": 0},
    {"id": "tr-moon", "lang": "tr", "question": "Dünya'nın uydusu nedir?",
     "choices": ["Ay", "Mars", "Venüs", "Güneş"], "answer": 0},
    {"id": "en-language-brazil", "lang": "en", "question": "What language is spoken in Brazil?",
     "choices": ["Portuguese", "Spanish", "English", "French"], "answer": 0},
    {"id": "tr-year-republic", "lang": "tr", "question": "Türkiye Cumhuriyeti hangi yıl kuruldu?",
     "choices": ["1923", "1919", "1938", "1908"], "answer": 0},
    {"id": "en-binary", "lang": "en", "question": "What is 10 in binary?",
     "choices": ["1010", "1100", "1001", "1110"], "answer": 0},
    {"id": "tr-biggest-planet", "lang": "tr", "question": "Güneş sistemindeki en büyük gezegen hangisidir?",
     "choices": ["Jüpiter", "Satürn", "Dünya", "Neptün"], "answer": 0},
    {"id": "en-freezing", "lang": "en", "question": "At what temperature does water freeze in Celsius?",
     "choices": ["0", "100", "32", "-10"], "answer": 0},
    {"id": "tr-human-bones", "lang": "tr", "question": "Yetişkin bir insanda kaç kemik vardır?",
     "choices": ["206", "186", "226", "300"], "answer": 0},
    {"id": "en-python-list", "lang": "en", "question": "Which Python type is created by square brackets []?",
     "choices": ["list", "tuple", "dict", "set"], "answer": 0},
    {"id": "tr-istanbul-strait", "lang": "tr", "question": "İstanbul Boğazı hangi iki denizi birleştirir?",
     "choices": ["Karadeniz ve Marmara", "Ege ve Akdeniz", "Marmara ve Ege", "Karadeniz ve Hazar"],
     "answer": 0},
    {"id": "en-speed-light", "lang": "en", "question": "What is the speed of light approximately?",
     "choices": ["300,000 km/s", "30,000 km/s", "3,000 km/s", "300 km/s"], "answer": 0},
    {"id": "tr-chess", "lang": "tr", "question": "Satrançta kaç taş vardır?",
     "choices": ["32", "24", "36", "40"], "answer": 0},
    {"id": "en-html", "lang": "en", "question": "What does HTML stand for?",
     "choices": ["HyperText Markup Language", "High Tech Modern Language",
                 "Hyper Transfer Machine Language", "Home Tool Markup Language"], "answer": 0},
    {"id": "tr-population-largest", "lang": "tr", "question": "Dünyanın en kalabalık ülkesi hangisidir?",
     "choices": ["Hindistan", "Çin", "ABD", "Endonezya"], "answer": 0},
]

# --- Matematik probu (4 secenek, sans %25) ----------------------------------
MATH = [
    {"id": "m1", "question": "3 + 5 =", "choices": ["8", "7", "9", "6"], "answer": 0},
    {"id": "m2", "question": "12 - 4 =", "choices": ["8", "7", "9", "16"], "answer": 0},
    {"id": "m3", "question": "6 × 7 =", "choices": ["42", "36", "48", "40"], "answer": 0},
    {"id": "m4", "question": "24 ÷ 6 =", "choices": ["4", "6", "3", "5"], "answer": 0},
    {"id": "m5", "question": "9 + 7 =", "choices": ["16", "15", "17", "18"], "answer": 0},
    {"id": "m6", "question": "15 - 8 =", "choices": ["7", "8", "6", "9"], "answer": 0},
    {"id": "m7", "question": "Bir elmada 3 dilim varsa, 4 elmada kaç dilim vardır?",
     "choices": ["12", "9", "15", "7"], "answer": 0},
    {"id": "m8", "question": "Ali'nin 10 misketi vardı, 3 tanesini kaybetti. Kaç misketi kaldı?",
     "choices": ["7", "6", "13", "8"], "answer": 0},
    {"id": "m9", "question": "100 - 45 =", "choices": ["55", "65", "45", "54"], "answer": 0},
    {"id": "m10", "question": "8 × 8 =", "choices": ["64", "56", "72", "68"], "answer": 0},
    {"id": "m11", "question": "2 + 2 × 3 =", "choices": ["8", "12", "10", "6"], "answer": 0},
    {"id": "m12", "question": "Bir haftada kaç gün vardır?", "choices": ["7", "5", "10", "12"], "answer": 0},
    {"id": "m13", "question": "36 ÷ 4 =", "choices": ["9", "8", "7", "6"], "answer": 0},
    {"id": "m14", "question": "17 + 6 =", "choices": ["23", "22", "24", "21"], "answer": 0},
    {"id": "m15", "question": "Bir düzine kaç tanedir?", "choices": ["12", "10", "6", "20"], "answer": 0},
    {"id": "m16", "question": "5 × 6 - 10 =", "choices": ["20", "30", "25", "15"], "answer": 0},
    {"id": "m17", "question": "90 ÷ 9 =", "choices": ["10", "9", "8", "11"], "answer": 0},
    {"id": "m18", "question": "İki sayının toplamı 10, biri 4 ise diğeri kaçtır?",
     "choices": ["6", "5", "14", "7"], "answer": 0},
    {"id": "m19", "question": "3³ =", "choices": ["27", "9", "18", "81"], "answer": 0},
    {"id": "m20", "question": "50'nin yarısının 5 fazlası kaçtır?", "choices": ["30", "25", "35", "20"], "answer": 0},
]

# --- Mantik probu (4 secenek, sans %25) -------------------------------------
LOGIC = [
    {"id": "l1", "question": "2, 4, 6, 8, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["10", "9", "12", "11"], "answer": 0},
    {"id": "l2", "question": "1, 3, 5, 7, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["9", "8", "10", "11"], "answer": 0},
    {"id": "l3", "question": "Ali, Veli'den uzundur. Veli, Can'dan uzundur. En kısa kimdir?",
     "choices": ["Can", "Ali", "Veli", "Bilgi yetersiz"], "answer": 0},
    {"id": "l4", "question": "Bütün kuşlar uçar. Penguen bir kuştur. O halde?",
     "choices": ["Penguen uçar (varsayıma göre)", "Penguen uçamaz", "Penguen kuş değildir", "Sonuç çıkmaz"],
     "answer": 0},
    {"id": "l5", "question": "A, B'den büyüktür; B, C'den büyüktür. En büyük kimdir?",
     "choices": ["A", "B", "C", "Eşit"], "answer": 0},
    {"id": "l6", "question": "3, 6, 12, 24, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["48", "36", "30", "42"], "answer": 0},
    {"id": "l7", "question": "Bir sepette 3 kırmızı ve 2 mavi top var. Rastgele çekilen topun kırmızı olma olasılığı?",
     "choices": ["3/5", "2/5", "1/2", "3/2"], "answer": 0},
    {"id": "l8", "question": "Bugün salı ise 3 gün sonra hangi gündür?",
     "choices": ["Cuma", "Perşembe", "Cumartesi", "Pazartesi"], "answer": 0},
    {"id": "l9", "question": "5, 10, 20, 40, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["80", "60", "70", "50"], "answer": 0},
    {"id": "l10", "question": "Hiçbir kedi uçmaz. Mırmır bir kedidir. O halde?",
     "choices": ["Mırmır uçmaz", "Mırmır uçar", "Mırmır kedi değildir", "Sonuç çıkmaz"], "answer": 0},
    {"id": "l11", "question": "1, 4, 9, 16, ? dizisinde soru işareti yerine ne gelir?",
     "choices": ["25", "20", "24", "36"], "answer": 0},
    {"id": "l12", "question": "Ayşe, Mehmet'ten küçüktür. Mehmet, Zeynep'ten küçüktür. En büyük kimdir?",
     "choices": ["Zeynep", "Ayşe", "Mehmet", "Eşit"], "answer": 0},
    {"id": "l13", "question": "“Bazı çiçekler sarıdır.” Buna göre kesin olarak doğru olan?",
     "choices": ["En az bir çiçek sarıdır", "Bütün çiçekler sarıdır", "Hiçbir çiçek sarı değildir",
                 "Sarı olan çiçek değildir"], "answer": 0},
    {"id": "l14", "question": "Haftanın günleri 1'den 7'ye numaralanırsa (Pazartesi=1), 9. gün hangisi olur?",
     "choices": ["Salı", "Çarşamba", "Pazartesi", "Perşembe"], "answer": 0},
    {"id": "l15", "question": "A ≠ B ve B = C ise aşağıdakilerden hangisi kesinlikle doğrudur?",
     "choices": ["A ≠ C", "A = C", "A = B", "B ≠ C"], "answer": 0},
]

# --- Kod tamamlama (beklenen devam + celikticiler, MC) ---------------------
CODE = [
    {"id": "c1", "prompt": "def add(a, b):\n    return ",
     "expected": "a + b", "distractors": ["a - b", "a * b", "a / b"]},
    {"id": "c2", "prompt": "def square(x):\n    return ",
     "expected": "x * x", "distractors": ["x + x", "x ** 3", "x / 2"]},
    {"id": "c3", "prompt": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * ",
     "expected": "factorial(n - 1)", "distractors": ["factorial(n + 1)", "n - 1", "factorial(n)"]},
    {"id": "c4", "prompt": "for i in range(10):\n    print(",
     "expected": "i)", "distractors": ["10)", "range)", "i"]},
    {"id": "c5", "prompt": "numbers = [3, 1, 2]\nnumbers.sort()\nprint(",
     "expected": "numbers)", "distractors": ["3)", "sorted)", "numbers[0])"]},
    {"id": "c6", "prompt": "def is_even(n):\n    return ",
     "expected": "n % 2 == 0", "distractors": ["n % 2 == 1", "n / 2", "n * 2"]},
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
]

# --- Uretim kalitesi istemleri ----------------------------------------------
GENERATION_PROMPTS = [
    {"lang": "tr", "prompt": "Gece yarısı sokakta yürürken birdenbire"},
    {"lang": "tr", "prompt": "Küçük bir kasabada herkes birbirini tanırdı; ama"},
    {"lang": "tr", "prompt": "Öğretmen öğrencilerine şunu sordu:"},
    {"lang": "tr", "prompt": "Bir zamanlar çok yüksek bir dağın tepesinde"},
    {"lang": "tr", "prompt": "Yemek tarifi: domates çorbası için önce"},
    {"lang": "en", "prompt": "The old man opened the letter and"},
    {"lang": "en", "prompt": "In a small laboratory at the edge of town,"},
    {"lang": "en", "prompt": "She looked at the map and realized that"},
    {"lang": "en", "prompt": "Once upon a time there was a dragon who"},
    {"lang": "en", "prompt": "Recipe for a simple bread: first mix"},
]

# --- Baglam kullanimi (igne testi) ------------------------------------------
CONTEXT_FILLER = (
    "Bahçenin kuzey köşesinde eski bir seramik saksı duruyordu. İçinde yıllardır "
    "aynı fesleğen büyüyor, her ilkbaharda küçük pembe çiçekler açıyordu. "
    "Komşular saksının nereden geldiğini bilmiyordu; kimse de sormamıştı. "
    "Öğleden sonraları güneş tam üzerine düşer, seramik ısınır ve toprak hafifçe "
    "kokardı. Bir gün çocuklardan biri saksının dibinde paslı bir anahtar buldu. "
    "Anahtar hiçbir kapıya uymadı ama çocuk onu yıllarca cebinde taşıdı. "
    "Yetişkin olduğunda anahtarı yeni bir eve taşınırken kaybetti ve o gün "
    "bahçeyi ilk kez özlediğini fark etti. "
)
CONTEXT_NEEDLE = "Gizli kod: {code}. Gizli şehir: {city}."
CONTEXT_QUESTION = "Gizli kod nedir?"
CONTEXT_CODES = ["4718", "2361", "8094", "1527"]
CONTEXT_CITIES = ["Kars", "Bodrum", "Sinop", "Kayseri"]
CONTEXT_LENGTHS = {"short": 128, "long": 1400}
CONTEXT_POSITIONS = ["bas", "orta", "son"]

# --- Talimat / bicim takibi (yumusak) ---------------------------------------
# `check`: uretilen metnin ilk 8 tokeninda aranan desen (regex, ilk eslesme).
INSTRUCTION = [
    {"id": "i1", "prompt": "Soru: 2 + 2 kaç?\nCevap:", "check": r"^\s*\d",
     "desc": "sayi ile baslama"},
    {"id": "i2", "prompt": "Liste:\n- elma\n- armut\n-", "check": r"^\s*\S",
     "desc": "liste maddesi devami"},
    {"id": "i3", "prompt": "JSON: {\"ad\": \"", "check": r"^[^\"]{1,20}$",
     "desc": "JSON dize devami"},
    {"id": "i4", "prompt": "Kod:\ndef topla(a, b):\n    return", "check": r"^\s+\S",
     "desc": "girintili kod devami"},
    {"id": "i5", "prompt": "Başlık: İSTANBUL\nMetin:", "check": r"^\s*\S",
     "desc": "baslik sonrasi metin"},
    {"id": "i6", "prompt": "1. birinci\n2. ikinci\n3.", "check": r"^\s*\S",
     "desc": "numarali liste devami"},
    {"id": "i7", "prompt": "Alıntı: “", "check": r"^[^”]{1,40}”?",
     "desc": "tirnakli alinti"},
    {"id": "i8", "prompt": "Cevap yalnızca EVET veya HAYIR olsun.\nSoru: Gökyüzü mavi midir?\nCevap:",
     "check": r"^\s*(EVET|HAYIR|Evet|Hayır|evet|hayır)", "desc": "EVET/HAYIR bicimi"},
]
