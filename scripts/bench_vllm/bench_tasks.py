"""Bozkurt vLLM benchmark gorev setleri.

Tum gorevler elle yazilmis, sabit ve deterministiktir; her kosuda ayni veri
kullanilir. Coktan-secmeli (MC) gorevlerde secenekler ayri ayri puanlanir ve
en dusuk ortalama NLL'e sahip secenek isaretlenir (sans = 1/secenek sayisi).
Dogru yanitin konumu maddeler arasinda rotasyonla degisir: modelin "hep ilk
secenegi sec" gibi konum yanliligiyla puan kazanmasi engellenir.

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
        "Şehrin kenar mahallesinde küçük bir tamirhane vardı; vitrininde "
        "tozlanmış radyolar, dikiş makineleri ve kimsenin hatırlamadığı marka "
        "birkaç saat sıralanırdı. Ustası yaşlı bir adamdı, konuşmaktan çok "
        "dinlemeyi severdi. Müşteriler konuşurken o yalnızca aletlerini "
        "temizler, ara sıra başını kaldırıp gülümserdi. Bir gün elinde kırık "
        "bir kutuyla genç bir kız geldi: içinde babasından kalan eski bir "
        "daktilo vardı. Adam daktiloyu saatlerce inceledi ve 'bu tamir değil, "
        "hatıra' dedi. Yine de açtı, temizledi, takılan tuşu geri taktı. Kız "
        "kutuyu alıp giderken adam uzun süre kapıya baktı ve bir sonraki "
        "işine, sustuğu yerden devam etti.",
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
        "Every winter the ferry crossing took on the same ritual. The crew "
        "tied the ropes with red, chapped hands while passengers crowded "
        "near the cabin hoping for a seat by the window. An old woman sold "
        "tea from a battered thermos and refused payment from students. "
        "Fog erased the far shore, so the boat seemed to move through "
        "nothing at all, guided only by the slow throb of the engine. "
        "Halfway across, someone spotted a seal lifting its head above "
        "the water, and for a moment everyone leaned toward the rail - "
        "commuters, fishermen, the tea seller - united by the same quiet "
        "surprise. Then the shore appeared, the spell broke, and everyone "
        "gathered their bags as if nothing had happened.",
    ],
}


# --- Coktan secmeli yardimci ------------------------------------------------
def _items(prefix: str, entries: list[tuple], lang: str | None = None) -> list[dict]:
    """(soru, dogru, [yanlislar]) -> MC maddeleri.

    Dogru yanitin konumu madde sirasina gore dondurulur (0,1,2,3,...):
    konum yanliligi puan uretemez.
    """
    items = []
    for index, (question, correct, wrongs) in enumerate(entries):
        position = index % (len(wrongs) + 1)
        choices = list(wrongs)
        choices.insert(position, correct)
        item = {"id": f"{prefix}-{index:02d}", "question": question,
                "choices": choices, "answer": position}
        if lang is not None:
            item["lang"] = lang
        items.append(item)
    return items


# --- Bilgi sorulari (4 secenek, sans %25) ------------------------------------
KNOWLEDGE = _items("tr-k", [
    ("Türkiye'nin başkenti neresidir?", "Ankara", ["İstanbul", "İzmir", "Bursa"]),
    ("Almanya'nın başkenti neresidir?", "Berlin", ["Münih", "Hamburg", "Köln"]),
    ("Suyun kimyasal formülü nedir?", "H2O", ["CO2", "O2", "NaCl"]),
    ("Dünyanın en büyük okyanusu hangisidir?", "Pasifik", ["Atlantik", "Hint", "Arktik"]),
    ("Kürk Mantolu Madonna'nın yazarı kimdir?", "Sabahattin Ali", ["Yakup Kadri", "Halide Edip", "Orhan Pamuk"]),
    ("Türkiye hangi iki kıtada yer alır?", "Asya ve Avrupa", ["Avrupa ve Afrika", "Asya ve Afrika", "Avrupa ve Amerika"]),
    ("Dünya'nın uydusu nedir?", "Ay", ["Mars", "Venüs", "Güneş"]),
    ("Türkiye Cumhuriyeti hangi yıl kuruldu?", "1923", ["1919", "1938", "1908"]),
    ("Güneş sistemindeki en büyük gezegen hangisidir?", "Jüpiter", ["Satürn", "Dünya", "Neptün"]),
    ("Yetişkin bir insanda kaç kemik vardır?", "206", ["186", "226", "300"]),
    ("İstanbul Boğazı hangi iki denizi birleştirir?", "Karadeniz ve Marmara", ["Ege ve Akdeniz", "Marmara ve Ege", "Karadeniz ve Hazar"]),
    ("Satrançta kaç taş vardır?", "32", ["24", "36", "40"]),
    ("Dünyanın en kalabalık ülkesi hangisidir?", "Hindistan", ["Çin", "ABD", "Endonezya"]),
    ("İstanbul hangi yılda fethedildi?", "1453", ["1071", "1492", "1923"]),
    ("Periyodik tabloda Fe hangi elementtir?", "Demir", ["Bakır", "Altın", "Gümüş"]),
    ("Türkiye'nin en uzun nehri hangisidir?", "Kızılırmak", ["Sakarya", "Fırat", "Yeşilırmak"]),
    ("Bir yılda kaç hafta vardır?", "52", ["48", "50", "54"]),
    ("Türkiye'nin en büyük gölü hangisidir?", "Van Gölü", ["Tuz Gölü", "Beyşehir Gölü", "Eğirdir Gölü"]),
    ("İstiklal Marşı'nı kim yazmıştır?", "Mehmet Akif Ersoy", ["Yahya Kemal", "Tevfik Fikret", "Ziya Gökalp"]),
    ("Türkiye Cumhuriyeti'nin ilk cumhurbaşkanı kimdir?", "Mustafa Kemal Atatürk", ["İsmet İnönü", "Celal Bayar", "Fevzi Çakmak"]),
    ("Azotun kimyasal sembolü nedir?", "N", ["Na", "Ni", "Az"]),
    ("Yetişkin bir insanın kaç dişi vardır?", "32", ["28", "36", "24"]),
    ("Yüzölçümü en büyük ülke hangisidir?", "Rusya", ["Kanada", "Çin", "ABD"]),
    ("Mona Lisa tablosunu kim yapmıştır?", "Leonardo da Vinci", ["Michelangelo", "Picasso", "Van Gogh"]),
    ("Güneş'e en yakın gezegen hangisidir?", "Merkür", ["Venüs", "Dünya", "Mars"]),
    ("Deniz seviyesinde su 100 °C'de ne olur?", "Kaynar", ["Donar", "Katılaşır", "Hiçbir şey"]),
    ("İkinci Dünya Savaşı hangi yılda bitmiştir?", "1945", ["1918", "1939", "1950"]),
    ("Türkiye'nin para birimi nedir?", "Türk lirası", ["Euro", "Dinar", "Drahmi"]),
    ("Osmanlı İmparatorluğu'nun son başkenti neresiydi?", "İstanbul", ["Bursa", "Edirne", "Ankara"]),
    ("Bir üçgenin iç açıları toplamı kaç derecedir?", "180", ["90", "270", "360"]),
    ("İnsan vücudunda kanı pompalayan organ hangisidir?", "Kalp", ["Karaciğer", "Akciğer", "Böbrek"]),
    ("Türk alfabesinde kaç harf vardır?", "29", ["26", "28", "32"]),
    ("Bir asır kaç yıldır?", "100", ["10", "50", "1000"]),
    ("Karadeniz'i Marmara'ya bağlayan boğaz hangisidir?", "İstanbul Boğazı", ["Çanakkale Boğazı", "Süveyş Kanalı", "Cebelitarık Boğazı"]),
    ("En sert doğal madde hangisidir?", "Elmas", ["Altın", "Çelik", "Cam"]),
    ("Türkiye'nin en kalabalık şehri hangisidir?", "İstanbul", ["Ankara", "İzmir", "Bursa"]),
    ("Bir yılda kaç ay vardır?", "12", ["10", "11", "13"]),
    ("Fotosentez için hangi gaz gereklidir?", "Karbondioksit", ["Oksijen", "Azot", "Hidrojen"]),
    ("İnsanın kaç ana duyusu vardır?", "5", ["4", "6", "7"]),
    ("Yerçekimi yasasını formüle eden bilim insanı kimdir?", "Newton", ["Einstein", "Galileo", "Tesla"]),
], "tr") + _items("en-k", [
    ("What is the capital of France?", "Paris", ["Lyon", "Marseille", "Nice"]),
    ("What is the capital of Japan?", "Tokyo", ["Kyoto", "Osaka", "Nagoya"]),
    ("Which planet is known as the red planet?", "Mars", ["Venus", "Jupiter", "Mercury"]),
    ("How many days are in a leap year?", "366", ["365", "364", "367"]),
    ("What is the chemical symbol for gold?", "Au", ["Ag", "Gd", "Go"]),
    ("What is the largest animal on Earth?", "Blue whale", ["Elephant", "Giraffe", "Great white shark"]),
    ("What language is spoken in Brazil?", "Portuguese", ["Spanish", "English", "French"]),
    ("What is 10 in binary?", "1010", ["1100", "1001", "1110"]),
    ("At what temperature does water freeze in Celsius?", "0", ["100", "32", "-10"]),
    ("Which Python type is created by square brackets []?", "list", ["tuple", "dict", "set"]),
    ("What is the speed of light approximately?", "300,000 km/s", ["30,000 km/s", "3,000 km/s", "300 km/s"]),
    ("What does HTML stand for?", "HyperText Markup Language", ["High Tech Modern Language", "Hyper Transfer Machine Language", "Home Tool Markup Language"]),
    ("What is the capital of Italy?", "Rome", ["Milan", "Naples", "Turin"]),
    ("Which planet is closest to the Sun?", "Mercury", ["Venus", "Earth", "Mars"]),
    ("What is the largest ocean on Earth?", "Pacific", ["Atlantic", "Indian", "Arctic"]),
    ("Who wrote 'Romeo and Juliet'?", "William Shakespeare", ["Charles Dickens", "Jane Austen", "Mark Twain"]),
    ("Which gas do plants absorb for photosynthesis?", "Carbon dioxide", ["Oxygen", "Nitrogen", "Hydrogen"]),
    ("How many continents are there?", "7", ["5", "6", "8"]),
    ("What is the boiling point of water in Celsius at sea level?", "100", ["90", "212", "50"]),
    ("Which country is the largest by area?", "Russia", ["Canada", "China", "USA"]),
    ("What is the tallest mountain above sea level?", "Mount Everest", ["K2", "Kilimanjaro", "Mont Blanc"]),
    ("How many players from one soccer team are on the field?", "11", ["10", "12", "9"]),
    ("What does CPU stand for?", "Central Processing Unit", ["Computer Power Unit", "Central Program Utility", "Core Processing Unit"]),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ["Michelangelo", "Van Gogh", "Picasso"]),
    ("What force keeps planets in orbit around the Sun?", "Gravity", ["Magnetism", "Friction", "Inertia"]),
    ("In which year did World War II end?", "1945", ["1918", "1939", "1950"]),
    ("What is the freezing point of water in Fahrenheit?", "32", ["0", "100", "212"]),
    ("Which language has the most native speakers?", "Mandarin Chinese", ["English", "Spanish", "Hindi"]),
    ("What is the hardest natural substance?", "Diamond", ["Gold", "Iron", "Quartz"]),
    ("Which organ pumps blood through the human body?", "Heart", ["Liver", "Lungs", "Kidney"]),
    ("How many degrees are in a right angle?", "90", ["45", "180", "360"]),
    ("What is the currency of Japan?", "Yen", ["Won", "Yuan", "Ringgit"]),
    ("Which is the smallest prime number?", "2", ["0", "1", "3"]),
    ("What does GPU stand for?", "Graphics Processing Unit", ["General Purpose Unit", "Graphics Program Utility", "Grid Processing Unit"]),
    ("Which gas makes up most of Earth's atmosphere?", "Nitrogen", ["Oxygen", "Carbon dioxide", "Argon"]),
    ("How many sides does a hexagon have?", "6", ["5", "7", "8"]),
    ("Who developed the theory of general relativity?", "Albert Einstein", ["Isaac Newton", "Niels Bohr", "Max Planck"]),
    ("At what temperature does water boil in Fahrenheit at sea level?", "212", ["100", "180", "32"]),
    ("Which vitamin does sunlight help skin produce?", "Vitamin D", ["Vitamin A", "Vitamin B12", "Vitamin C"]),
    ("How many minutes are in a full day?", "1440", ["720", "960", "1200"]),
], "en")


# --- Matematik probu (4 secenek, sans %25) ----------------------------------
MATH = _items("m", [
    ("3 + 5 =", "8", ["7", "9", "6"]),
    ("12 - 4 =", "8", ["7", "9", "16"]),
    ("6 × 7 =", "42", ["36", "48", "40"]),
    ("24 ÷ 6 =", "4", ["6", "3", "5"]),
    ("9 + 7 =", "16", ["15", "17", "18"]),
    ("15 - 8 =", "7", ["8", "6", "9"]),
    ("Bir elmada 3 dilim varsa, 4 elmada kaç dilim vardır?", "12", ["9", "15", "7"]),
    ("Ali'nin 10 misketi vardı, 3 tanesini kaybetti. Kaç misketi kaldı?", "7", ["6", "13", "8"]),
    ("100 - 45 =", "55", ["65", "45", "54"]),
    ("8 × 8 =", "64", ["56", "72", "68"]),
    ("2 + 2 × 3 =", "8", ["12", "10", "6"]),
    ("Bir haftada kaç gün vardır?", "7", ["5", "10", "12"]),
    ("36 ÷ 4 =", "9", ["8", "7", "6"]),
    ("17 + 6 =", "23", ["22", "24", "21"]),
    ("Bir düzine kaç tanedir?", "12", ["10", "6", "20"]),
    ("5 × 6 - 10 =", "20", ["30", "25", "15"]),
    ("90 ÷ 9 =", "10", ["9", "8", "11"]),
    ("İki sayının toplamı 10, biri 4 ise diğeri kaçtır?", "6", ["5", "14", "7"]),
    ("3³ =", "27", ["9", "18", "81"]),
    ("50'nin yarısının 5 fazlası kaçtır?", "30", ["25", "35", "20"]),
    ("7 × 9 =", "63", ["54", "72", "64"]),
    ("144 ÷ 12 =", "12", ["11", "13", "14"]),
    ("80'in %25'i kaçtır?", "20", ["25", "40", "16"]),
    ("Yarısı 18 olan sayı kaçtır?", "36", ["9", "27", "32"]),
    ("2⁵ =", "32", ["25", "10", "16"]),
    ("1000 - 258 =", "742", ["758", "752", "648"]),
    ("13 × 4 =", "52", ["48", "56", "42"]),
    ("1 kilometre kaç metredir?", "1000", ["100", "10000", "500"]),
    ("1 saat kaç saniyedir?", "3600", ["60", "600", "7200"]),
    ("Tabanı 10, yüksekliği 6 olan üçgenin alanı kaçtır?", "30", ["60", "16", "15"]),
    ("(4 + 8 + 12) ÷ 3 =", "8", ["6", "12", "24"]),
    ("15'in %20'si kaçtır?", "3", ["5", "1.5", "30"]),
    ("7² =", "49", ["14", "47", "56"]),
    ("Bir düzine ile bir destenin toplamı kaçtır?", "22", ["20", "24", "112"]),
    ("200 ÷ 8 =", "25", ["20", "24", "32"]),
    ("Kenarları 4 ve 6 olan dikdörtgenin çevresi kaçtır?", "20", ["24", "10", "16"]),
    ("500'ün %10'u kaçtır?", "50", ["5", "100", "10"]),
    ("3 + 4 × 2 =", "11", ["14", "10", "9"]),
    ("90 dakika kaç saattir?", "1,5", ["1", "2", "0,9"]),
    ("Ardışık üç sayının toplamı 12 ise ortadaki sayı kaçtır?", "4", ["3", "5", "6"]),
    ("7 × 8 =", "56", ["54", "48", "64"]),
    ("64 ÷ 8 =", "8", ["7", "9", "6"]),
    ("50'nin %20'si kaçtır?", "10", ["5", "15", "20"]),
    ("2³ =", "8", ["6", "9", "16"]),
    ("15 + 27 =", "42", ["41", "43", "32"]),
    ("100 - 37 =", "63", ["73", "67", "53"]),
    ("9 × 11 =", "99", ["90", "101", "88"]),
    ("72 ÷ 6 =", "12", ["11", "13", "14"]),
    ("Ortalama: (2 + 4 + 6) ÷ 3 =", "4", ["2", "3", "6"]),
    ("90'ın yarısı kaçtır?", "45", ["40", "90", "35"]),
    ("Kenarları 5 ve 3 olan dikdörtgenin alanı kaçtır?", "15", ["8", "16", "30"]),
    ("10² =", "100", ["20", "1000", "50"]),
    ("250 × 2 =", "500", ["520", "450", "250"]),
    ("3/4 + 1/4 =", "1", ["1/2", "3/8", "2"]),
    ("1 saat kaç saniyedir?", "3600", ["60", "600", "360"]),
    ("36 ÷ 4 =", "9", ["8", "6", "7"]),
    ("5! (5 faktöriyel) =", "120", ["25", "20", "60"]),
    ("17 ÷ 5 işleminde kalan kaçtır?", "2", ["3", "1", "4"]),
    ("2 kilogram kaç gramdır?", "2000", ["200", "20000", "500"]),
    ("8'in küpü kaçtır?", "512", ["64", "24", "256"]),
])


# --- Mantik probu (4 secenek, sans %25) -------------------------------------
LOGIC = _items("l", [
    ("2, 4, 6, 8, ? dizisinde soru işareti yerine ne gelir?", "10", ["9", "12", "11"]),
    ("1, 3, 5, 7, ? dizisinde soru işareti yerine ne gelir?", "9", ["8", "10", "11"]),
    ("Ali, Veli'den uzundur. Veli, Can'dan uzundur. En kısa kimdir?", "Can", ["Ali", "Veli", "Bilgi yetersiz"]),
    ("Bütün kuşlar uçar. Penguen bir kuştur. O halde?", "Penguen uçar (varsayıma göre)", ["Penguen uçamaz", "Penguen kuş değildir", "Sonuç çıkmaz"]),
    ("A, B'den büyüktür; B, C'den büyüktür. En büyük kimdir?", "A", ["B", "C", "Eşit"]),
    ("3, 6, 12, 24, ? dizisinde soru işareti yerine ne gelir?", "48", ["36", "30", "42"]),
    ("Bir sepette 3 kırmızı ve 2 mavi top var. Rastgele çekilen topun kırmızı olma olasılığı?", "3/5", ["2/5", "1/2", "3/2"]),
    ("Bugün salı ise 3 gün sonra hangi gündür?", "Cuma", ["Perşembe", "Cumartesi", "Pazartesi"]),
    ("5, 10, 20, 40, ? dizisinde soru işareti yerine ne gelir?", "80", ["60", "70", "50"]),
    ("Hiçbir kedi uçmaz. Mırmır bir kedidir. O halde?", "Mırmır uçmaz", ["Mırmır uçar", "Mırmır kedi değildir", "Sonuç çıkmaz"]),
    ("1, 4, 9, 16, ? dizisinde soru işareti yerine ne gelir?", "25", ["20", "24", "36"]),
    ("Ayşe, Mehmet'ten küçüktür. Mehmet, Zeynep'ten küçüktür. En büyük kimdir?", "Zeynep", ["Ayşe", "Mehmet", "Eşit"]),
    ("“Bazı çiçekler sarıdır.” Buna göre kesin olarak doğru olan?", "En az bir çiçek sarıdır", ["Bütün çiçekler sarıdır", "Hiçbir çiçek sarı değildir", "Sarı olan çiçek değildir"]),
    ("Haftanın günleri 1'den 7'ye numaralanırsa (Pazartesi=1), 9. gün hangisi olur?", "Salı", ["Çarşamba", "Pazartesi", "Perşembe"]),
    ("A ≠ B ve B = C ise aşağıdakilerden hangisi kesinlikle doğrudur?", "A ≠ C", ["A = C", "A = B", "B ≠ C"]),
    ("1, 2, 4, 8, 16, ? dizisinde soru işareti yerine ne gelir?", "32", ["24", "30", "64"]),
    ("2, 3, 5, 7, 11, ? dizisinde soru işareti yerine ne gelir?", "13", ["12", "14", "15"]),
    ("1, 1, 2, 3, 5, 8, ? dizisinde soru işareti yerine ne gelir?", "13", ["11", "12", "21"]),
    ("100, 50, 25, ? dizisinde soru işareti yerine ne gelir?", "12,5", ["20", "10", "5"]),
    ("5 makine 5 parçayı 5 dakikada yapıyorsa, 100 makine 100 parçayı kaç dakikada yapar?", "5", ["100", "20", "50"]),
    ("Yarışta ikinci sıradaki kişiyi geçersen kaçıncı olursun?", "İkinci", ["Birinci", "Üçüncü", "Dördüncü"]),
    ("Bir çiftlikte tavuk ve koyun var; toplam 10 kafa, 28 bacak. Kaç koyun var?", "4", ["6", "5", "3"]),
    ("4 kişi birbiriyle birer kez tokalaşırsa kaç tokalaşma olur?", "6", ["8", "12", "4"]),
    ("Saat tam 3:00'te akrep ile yelkovan arasındaki açı kaç derecedir?", "90", ["0", "45", "180"]),
    ("30 günde gölü kaplayan zambak her gün iki katına çıkıyorsa, gölün yarısını kaç günde kaplar?", "29", ["15", "28", "30"]),
    ("Mavi kutu kırmızıdan büyük, yeşil mavi den büyük. En büyük hangisidir?", "Yeşil", ["Mavi", "Kırmızı", "Eşit"]),
    ("A + B = 10 ve A - B = 2 ise A kaçtır?", "6", ["4", "5", "8"]),
    ("81, 27, 9, 3, ? dizisinde soru işareti yerine ne gelir?", "1", ["0", "2", "6"]),
    ("4, 9, 19, 39, ? dizisinde soru işareti yerine ne gelir?", "79", ["59", "78", "69"]),
    ("Üç zarın da 6 gelme olasılığı?", "1/216", ["1/36", "1/6", "3/216"]),
    ("3, 9, 27, ? dizisinde soru işareti yerine ne gelir?", "81", ["54", "36", "72"]),
    ("8, 6, 4, 2, ? dizisinde soru işareti yerine ne gelir?", "0", ["1", "-2", "3"]),
    ("2, 6, 12, 20, ? dizisinde soru işareti yerine ne gelir?", "30", ["24", "28", "32"]),
    ("All Zorks are blue. Blip is a Zork. Then?", "Blip is blue", ["Blip is green", "Blip is not a Zork", "Nothing follows"]),
    ("Odd one out: apple, banana, carrot, cherry", "carrot", ["banana", "apple", "cherry"]),
    ("If A > B and C > A, which is the largest?", "C", ["A", "B", "All equal"]),
    ("Which is heavier: 1 kg of feathers or 1 kg of iron?", "They weigh the same", ["Feathers", "Iron", "Depends on volume"]),
    ("How many months have 28 days?", "12", ["1", "2", "None"]),
    ("A clock shows 6:00. What is the angle between the hands?", "180°", ["90°", "0°", "270°"]),
    ("If a car drives 120 km in 2 hours, its speed is?", "60 km/h", ["120 km/h", "240 km/h", "80 km/h"]),
    ("10 people shake hands with everyone once. How many handshakes?", "45", ["90", "55", "100"]),
    ("Probability of getting heads 3 times in a row?", "1/8", ["1/6", "1/3", "3/8"]),
    ("What comes next: 1, 4, 9, 16, 25, ?", "36", ["30", "35", "49"]),
    ("A bat and a ball cost $1.10. The bat costs $1 more than the ball. The ball costs?", "$0.05", ["$0.10", "$0.55", "$0.15"]),
    ("A farmer has 17 sheep; all but 9 run away. How many are left?", "9", ["8", "17", "0"]),
])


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
    {"id": "c13", "prompt": "\"abc\".upper() == ", "expected": "\"ABC\"",
     "distractors": ["\"abc\"", "\"Abc\"", "\"aBC\""]},
    {"id": "c14", "prompt": "[x * 2 for x in range(3)] == ", "expected": "[0, 2, 4]",
     "distractors": ["[0, 1, 2]", "[2, 4, 6]", "[0, 2, 4, 6]"]},
    {"id": "c15", "prompt": "sum(range(5)) == ", "expected": "10",
     "distractors": ["15", "5", "9"]},
    {"id": "c16", "prompt": "len(\"hello\") == ", "expected": "5",
     "distractors": ["4", "6", "25"]},
    {"id": "c17", "prompt": "sorted([3, 1, 2]) == ", "expected": "[1, 2, 3]",
     "distractors": ["[3, 2, 1]", "[1, 3, 2]", "[2, 1, 3]"]},
    {"id": "c18", "prompt": "def double(x):\n    return ", "expected": "x * 2",
     "distractors": ["x + 2", "x ** 2", "x / 2"]},
    {"id": "c19", "prompt": "if n % 2 == 0:\n    print(\"even\")\nelse:\n    print(",
     "expected": "\"odd\")", "distractors": ["\"even\")", "n)", "\"odd\""]},
    {"id": "c20", "prompt": "d = {\"x\": 1}\nd[", "expected": "\"x\"]",
     "distractors": ["x]", "1]", "d]"]},
    {"id": "c21", "prompt": "for i in range(3):\n    print(i)\n# cikti:",
     "expected": "0\n1\n2", "distractors": ["1\n2\n3", "0\n1\n2\n3", "3"]},
    {"id": "c22", "prompt": "def first(items):\n    return ", "expected": "items[0]",
     "distractors": ["items[-1]", "items[1]", "len(items)]"]},
    {"id": "c23", "prompt": "\"a,b,c\".split(\",\") == ", "expected": "[\"a\", \"b\", \"c\"]",
     "distractors": ["[\"a,b,c\"]", "[\"abc\"]", "(\"a\", \"b\", \"c\")"]},
    {"id": "c24", "prompt": "int(\"42\") + 1 == ", "expected": "43",
     "distractors": ["\"421\"", "42", "44"]},
    {"id": "c25", "prompt": "def is_positive(n):\n    return ", "expected": "n > 0",
     "distractors": ["n < 0", "n >= 0", "n == 0"]},
    {"id": "c26", "prompt": "max([4, 9, 2]) == ", "expected": "9",
     "distractors": ["4", "2", "15"]},
    {"id": "c27", "prompt": "list(range(3)) == ", "expected": "[0, 1, 2]",
     "distractors": ["[1, 2, 3]", "[0, 1, 2, 3]", "[3]"]},
    {"id": "c28", "prompt": "\"hello\"[::-1] == ", "expected": "\"olleh\"",
     "distractors": ["\"hello\"", "\"h\"", "\"olle\""]},
    {"id": "c29", "prompt": "x = [1, 2]\nx.append(3)\nlen(x) == ", "expected": "3",
     "distractors": ["2", "4", "6"]},
    {"id": "c30", "prompt": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return ",
     "expected": "a / b", "distractors": ["b / a", "a * b", "a - b"]},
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
    {"lang": "tr", "prompt": "Vitrinde eski bir radyo gördüm ve"},
    {"lang": "tr", "prompt": "Fırının önünde sıra beklerken kokular"},
    {"lang": "tr", "prompt": "Kasabaya vardığımızda yağmur"},
    {"lang": "tr", "prompt": "Bilgisayar ekranında garip bir hata mesajı"},
    {"lang": "tr", "prompt": "Dedem her akşam aynı sandalyede"},
    {"lang": "en", "prompt": "The train was late again, so"},
    {"lang": "en", "prompt": "At the bottom of the garden there was"},
    {"lang": "en", "prompt": "The programmer stared at the bug for hours and"},
    {"lang": "en", "prompt": "When the first snow fell, the village"},
    {"lang": "en", "prompt": "The recipe needed only three ingredients:"},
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
    {"id": "i9", "prompt": "Soru: 5 + 3 kaç?\nCevap:", "check": r"^\s*\d",
     "desc": "sayi ile baslama (2)"},
    {"id": "i10", "prompt": "Liste:\n* bir\n* iki\n*", "check": r"^\s*\S",
     "desc": "yildizli liste devami"},
    {"id": "i11", "prompt": "Ad: Mehmet\nSoyad:", "check": r"^\s*\S",
     "desc": "etiket sonrasi deger"},
    {"id": "i12", "prompt": "Cevap yalnızca sayı olsun.\nSoru: 7 × 6?\nCevap:", "check": r"^\s*\d+",
     "desc": "yalniz sayi bicimi"},
    {"id": "i13", "prompt": "Tarih biçimi YYYY-AA-GG.\nTarih: 2026-", "check": r"^\s*\d",
     "desc": "tarih bicimi devami"},
    {"id": "i14", "prompt": "Cevap büyük harfle başlasın.\nSoru: En büyük gezegen?\nCevap:",
     "check": r"^\s*[A-ZÇĞİÖŞÜ]", "desc": "buyuk harf baslangic"},
    {"id": "i15", "prompt": "E-posta adresi yaz.\nE-posta:", "check": r"^\s*[^\s@]+@?",
     "desc": "e-posta bicimi"},
    {"id": "i16", "prompt": "Madde 1: giriş\nMadde 2:", "check": r"^\s*\S",
     "desc": "numarali madde devami (2)"},
]


def validate() -> list[str]:
    """Gorev setlerinin tutarliligini denetler; sorun listesi doner (bos = saglam)."""
    problems = []
    for name, items in [("KNOWLEDGE", KNOWLEDGE), ("MATH", MATH),
                        ("LOGIC", LOGIC)]:
        ids = [item["id"] for item in items]
        if len(set(ids)) != len(ids):
            problems.append(f"{name}: yinelenen id")
        for item in items:
            if not 0 <= item["answer"] < len(item["choices"]):
                problems.append(f"{name}/{item['id']}: answer aralik disi")
            lowered = [c.strip().lower() for c in item["choices"]]
            if len(set(lowered)) != len(lowered):
                problems.append(f"{name}/{item['id']}: yinelenen secenek")
            if any(not c.strip() for c in item["choices"]):
                problems.append(f"{name}/{item['id']}: bos secenek")
    code_ids = [item["id"] for item in CODE]
    if len(set(code_ids)) != len(code_ids):
        problems.append("CODE: yinelenen id")
    for item in CODE:
        choices = [item["expected"], *item["distractors"]]
        if len(set(choices)) != len(choices):
            problems.append(f"CODE/{item['id']}: yinelenen secenek")
    import re
    for item in INSTRUCTION:
        try:
            re.compile(item["check"])
        except re.error as exc:
            problems.append(f"INSTRUCTION/{item['id']}: gecersiz regex: {exc}")
    return problems
