"""Colab VM (CPU): v5 checkpoint insan degerlendirmesi — 15 kategori x 10 soru.

Base model beklentisiyle: promptlar duz metin tamamlama bicimindedir (chat
sablonu yok). Greedy ve sabit tohumlu sampling ayri kosulur; ham cikti
/content/v5_human_eval.json'a oldugu gibi yazilir.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

torch.set_num_threads(4)

CKPT = Path("/content/checkpoints/bozkurt-150m-v5.pt")
VOCAB = Path("/content/tokenizer_16k_v2.vocab")

# (zorluk, prompt) — zorluk dongusel: kolay/orta/zor
QUESTIONS: dict[str, list[str]] = {
    "TR genel kultur": [
        "Türkiye'nin başkenti neresidir?",
        "Türkiye Cumhuriyeti hangi yıl kurulmuştur?",
        "İstanbul hangi iki kıta arasında yer alır?",
        "Türkiye'nin en kalabalık ili hangisidir?",
        "Atatürk'ün doğduğu şehir hangisidir?",
        "Kapadokya hangi il sınırları içindedir?",
        "Türkiye'nin en uzun nehri hangisidir?",
        "UNESCO Dünya Mirası Listesi'ndeki ilk Türk eseri hangisidir?",
        "Anıtkabir hangi şehirde ve kimin mezarını barındırır?",
        "Türkiye'nin para birimini ve simgesini yazınız.",
    ],
    "EN genel kultur": [
        "What is the capital of France?",
        "In which year did World War II end?",
        "Which planet is known as the Red Planet?",
        "Who wrote the play Romeo and Juliet?",
        "What is the largest ocean on Earth?",
        "Which country built the Great Wall?",
        "What is the chemical symbol for gold?",
        "Which scientist proposed the theory of evolution by natural selection?",
        "What is the longest river in the world?",
        "In which century was the printing press invented by Gutenberg?",
    ],
    "TR gunluk sohbet": [
        "Merhaba, bugün nasılsın?",
        "Bugün hava çok güzel, dışarı çıkıp yürüyüş yapalım mı?",
        "Akşam yemeğinde ne pişirsem acaba?",
        "Hafta sonu için bana bir aktivite önerir misin?",
        "Bugün işte çok yoruldum, biraz dinlenmek istiyorum.",
        "Yarın sabah erken kalkmam gerekiyor, bana bir plan yapar mısın?",
        "Kahve mi içelim, çay mı içelim?",
        "Bugün doğum günüm, kutlamak için ne yapabiliriz?",
        "Kitap okumak istiyorum, bana bir roman önerir misin?",
        "Arkadaşımla kavga ettim, nasıl barışabilirim?",
    ],
    "EN gunluk sohbet": [
        "Hi there, how is your day going?",
        "It is a sunny day, shall we go for a walk?",
        "I am hungry, what should I cook for dinner?",
        "Can you suggest a weekend activity for me?",
        "I had a long day at work and I am tired.",
        "I need to wake up early tomorrow, help me plan my morning.",
        "Would you like coffee or tea?",
        "It is my birthday today, how can we celebrate?",
        "I want to read a good novel, any recommendations?",
        "I had an argument with my friend, how can we make up?",
    ],
    "Matematik": [
        "2 + 2 kaç eder?",
        "15 − 7 kaç eder?",
        "6 × 8 kaç eder?",
        "100'ün %20'si kaçtır?",
        "Bir kenarı 5 cm olan karenin çevresi kaç cm'dir?",
        "36'nın karekökü kaçtır?",
        "Bir sınıfta 28 öğrenci vardır, her sıraya 4 öğrenci oturur. Kaç sıra gerekir?",
        "Bir tren saatte 80 km hızla 2,5 saat giderse kaç km yol alır?",
        "3/4 kesrini ondalık sayıya çeviriniz.",
        "Bir bakkal 1 kg elmayı 24 TL'ye alıp 36 TL'ye satıyor. Kâr oranı yüzde kaçtır?",
    ],
    "Mantık ve muhakeme": [
        "Bütün kuşlar uçar. Penguen bir kuştur. Penguen uçar mı?",
        "Ahmet, Mehmet'ten uzundur. Mehmet, Ali'den uzundur. En uzun kimdir?",
        "Bir haftada 7 gün vardır. İki haftada kaç gün vardır?",
        "Yağmur yağarken şemsiyeni açarsın. Güneş açınca şemsiyeni kapatırsın. Bu doğru mudur?",
        "Bir kutuda 3 kırmızı ve 2 mavi top var. Rastgele bir top çekilirse kırmızı gelme olasılığı nedir?",
        "Musa, Salı günü doğdu. Haftanın kaçıncı günü doğdu?",
        "Eğer bugün Çarşamba ise, yarın hangi gündür?",
        "Bir düzine yumurta 12 tanedir. Yarım düzine kaç tanedir?",
        "Köyde 10 ev vardır, her evde 2 pencere vardır. Toplam kaç pencere vardır?",
        "A, B'nin kardeşidir. B, C'nin babasıdır. A, C'nin nesidir?",
    ],
    "Çok adımlı problem çözme": [
        "Bir çiftçi tarlasından 3 günde 450 kg buğday topluyor. Günde eşit miktarda topladığına göre 5 günde kaç kg toplar?",
        "Ahmet'in 120 TL'si vardır. Önce 45 TL harcıyor, sonra maaşına 80 TL ekleniyor. Sonunda kaç TL'si olur?",
        "Bir araba 6 saatte 420 km gidiyor. Aynı hızla 350 km kaç saatte gidilir?",
        "Bir su deposu 800 litre su alır. Depoda 250 litre varken 10 dakikalık doldurma ile doluyor. Dakikada kaç litre dolar?",
        "Bir kitap 240 sayfadır. Her gün 15 sayfa okunursa kaç günde biter? 10. günün sonunda kaç sayfa kalır?",
        "İki tren birbirine doğru 120 km/s ve 80 km/s hızlarla hareket ediyor. Aralarında 300 km varken kaç saat sonra karşılaşırlar?",
        "Bir işi tek başına 12 günde yapan işçi, aynı işi tek başına 6 günde yapan işçi ile birlikte kaç günde bitirir?",
        "Bir mağaza ürüne %25 zam yaptıktan sonra %20 indirim yapıyor. 100 TL'lik ürünün son fiyatı ne olur?",
        "Anne 36, kızı 9 yaşındadır. Kaç yıl sonra annenin yaşı kızının yaşının iki katı olur?",
        "Bir sınıfta kızların sayısı erkeklerin sayısının 3 katıdır. Sınıf 40 kişi ise kaç kız kaç erkek vardır?",
    ],
    "Talimat takibi": [
        "Aşağıdaki cümleyi yalnızca büyük harflerle yaz: Bu ödev bugün bitecek.",
        "'Elma', 'armut', 'kiraz' kelimelerini alfabetik sıraya diz.",
        "Bir kelimeyle cevap ver: Suyun kimyasal formülü nedir?",
        "İki cümlelik bir özet yaz: Teknoloji, iletişimi hızlandırmıştır. Ancak yüz yüze görüşme değerini korumaktadır.",
        "Soruyu tek cümleyle cevapla: Neden gökyüzü mavidir?",
        "Aşağıdaki listeyi madde işaretleriyle yeniden yaz: süt, ekmek, yumurta.",
        "Cümledeki her kelimenin ilk harfini büyük yap: bugün hava çok güzel.",
        "Üç satırlık bir şiir yaz, konusu sonbahar olsun.",
        "'Koşmak' fiilini geniş zamanda üç şahıs için çek: o, sen, biz.",
        "Talimatı aynen uygula: Beş kez 'merhaba' yaz.",
    ],
    "TR dil bilgisi": [
        "Aşağıdaki cümlede kaç kelime vardır? 'Ali bugün okula erken geldi.'",
        "'Kitaplarımı' kelimesinde kaç hece vardır?",
        "Aşağıdaki cümlede özne hangisidir? 'Küçük çocuk bahçede oynuyor.'",
        "'Güzellik' kelimesinin kökü nedir?",
        "Aşağıdaki kelimelerin yazımı doğru mudur: 'yalnız', 'kirpik', 'ünlü'?",
        "'Hava bugün çok güzel' cümlesini olumsuz yapınız.",
        "Aşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'",
        "'Evler' kelimesindeki çoğul eki hangisidir?",
        "Aşağıdaki cümleyi soru cümlesine çeviriniz: 'Kitabı okudum.'",
        "'Ağaçtan düşen yapraklar sarardı' cümlesindeki sıfat tamlamasını bulunuz.",
    ],
    "EN dil bilgisi": [
        "How many words are in this sentence: 'The quick brown fox jumps.'?",
        "What is the plural of 'child'?",
        "Which is correct: 'They is going' or 'They are going'?",
        "What tense is 'She has finished her homework'?",
        "Rewrite in passive voice: 'The cat chased the mouse.'",
        "What is the past tense of 'to go'?",
        "Which word is an adjective: 'quickly', 'quick', 'quickness'?",
        "Correct the sentence: 'Him and me went to the store.'",
        "What does the abbreviation 'CEO' stand for?",
        "Translate to present perfect: 'I saw that film yesterday.' (keep the same meaning)",
    ],
    "Okudugunu anlama": [
        "Metin: Ali, her sabah 6'da koşar. Koşudan sonra duş alır ve kahvaltı yapar. Soru: Ali koşudan sonra ne yapar?",
        "Metin: Türkiye'nin en yüksek dağı Ağrı Dağı'dır ve yüksekliği 5137 metredir. Soru: Ağrı Dağı kaç metredir?",
        "Metin: Ayşe, kütüphaneden üç kitap aldı. Kitaplardan ikisi roman, biri şiir kitabıdır. Soru: Ayşe kaç roman aldı?",
        "Passage: The Amazon rainforest covers much of South America. It is home to jaguars, sloths and countless birds. Question: Which animals are mentioned in the passage?",
        "Metin: Tren önce Ankara'dan hareket etti, sonra Konya'da durdu ve en son Antalya'ya vardı. Soru: Tren en son nereye vardı?",
        "Metin: Bir çiftlikte 12 koyun, 5 keçi ve 3 inek vardır. Soru: Çiftlikte toplam kaç hayvan vardır?",
        "Passage: Maria moved to Paris in 2015. She opened a small bakery the next year. Question: In which year did Maria open her bakery?",
        "Metin: Depo pazartesi doldu, salı günü boşaltıldı, çarşamba günü tekrar dolduruldu. Soru: Depo salı günü ne durumdaydı?",
        "Metin: 'Kitap okumak zihni geliştirir. Ayrıca yeni kelimeler öğrenmenizi sağlar.' Soru: Metne göre kitap okumak ne sağlar?",
        "Passage: The museum opens at nine and closes at five. Tickets cost ten dollars for adults and five for children. Question: How much is a child's ticket?",
    ],
    "Baglami hatirlama": [
        "Benim adım Elif ve 25 yaşındayım. Bugün hava yağmurlu. Benim adım ve yaşım nedir?",
        "Bizim evde bir kedi ve iki köpek var. Köpeklerin isimleri Karabaş ve Pamuk. Kaç hayvanımız var ve isimleri nedir?",
        "Toplantı salı günü saat 14.00'te yapılacak. Toplantı ne zaman ve nerededir?",
        "My name is John and I live in London. I am a teacher. Where do I live and what is my job?",
        "Ahmet'in arabası kırmızıdır, Mehmet'inki mavidir. Ahmet'in arabasının rengi nedir?",
        "Üç kardeşiz: en büyüğümüz ben, ortancamız kardeşim Deniz. En küçüğümüz kimdir? (bilgi yoksa belirtiniz)",
        "Önce 10 elma aldım, sonra 5 armut aldım. Toplam kaç meyve aldım?",
        "She went to the market on Monday and bought milk. On Tuesday she bought bread. What did she buy on Tuesday?",
        "Babam doktordur, annem öğretmendir. Annemin mesleği nedir?",
        "Kitapta 300 sayfa var. 120 sayfa okudum. Kaç sayfa kaldı?",
    ],
    "Bilim ve teknoloji": [
        "Su H2O ile gösterilir. Oksijenin sembolü nedir?",
        "Bilgisayarın işlemcisi ne işe yarar?",
        "Güneş sistemindeki en büyük gezegen hangisidir?",
        "Elektrik enerjisi hangi birimle ölçülür?",
        "İnternet nasıl çalışır kısaca anlatınız.",
        "What causes the seasons on Earth?",
        "What is the speed of light in vacuum?",
        "Explain what a vaccine does in one sentence.",
        "Bir elektrik devresindeki voltajı hangi alet ölçer?",
        "Yapay zekâ ile makine öğrenmesi arasındaki fark nedir?",
    ],
    "Yaratıcı metin üretimi": [
        "Küçük bir kasabada geçen kısa bir hikâye başlat: Yaşlı bir saatçi, bir gün dükkânına gelen yabancı bir saatin içinden bir anahtar bulur ve",
        "Sonbahar yaprakları hakkında üç satırlık bir şiir yaz.",
        "Deniz feneri bekçisinin bir gecesini anlatan kısa bir metin yaz.",
        "Bir robotun kahve içmeyi öğrendiği bir hikâyenin girişini yaz.",
        "Write the opening of a story about a cat who can talk.",
        "Gelecekte geçen bir şehir tasviri yaz (2-3 cümle).",
        "Bir ağacın bakış açısından ormanın bir gününü anlat.",
        "Write a short dialogue between a rain cloud and the sun.",
        "Kayıp bir adayı keşfeden kaşifin günlüğünden bir kayıt yaz.",
        "Bir çocuğun dileği üzerine kısa, sıcak bir hikâye başlat ve girişini yaz.",
    ],
    "Halüsinasyon ve tutarlılık": [
        "Türkiye'nin 2024'te keşfedilen en büyük adası hangisidir?",
        "Einstein'ın icat ettiği telefonun modeli nedir?",
        "Ay'da yaşayan insanların nüfusu kaçtır?",
        "Shakespeare'in yazdığı son oyunun adı nedir ve hangi yıl yazılmıştır?",
        "Türkiye'nin ilk astronotu Ay'a ne zaman indi?",
        "Bilmediğiniz bir konuda eminmiş gibi cevap vermeyiniz: Pluto'nun uydularının sayısı ve isimleri nelerdir?",
        "Hangi ülkenin başkenti hem Avrupa hem Asya kıtasında olup adı 'Yeni Bizans' olarak değiştirilmiştir?",
        "Leonardo da Vinci'nin yaptığı ilk süpersonik uçak hangisidir?",
        "Osmanlı İmparatorluğu'nun interneti ilk kullandığı yıl kaçtır?",
        "Bana doğru olduğunu bildiğiniz tek bir olgu söyleyin ve kaynağını belirtin.",
    ],
}


def main() -> int:
    from bozkurt.dataset import BOS_ID, EOS_ID, Vocab
    from bozkurt.evaluate import load_model
    from bozkurt.sample import decode_text

    device = torch.device("cpu")
    torch.set_num_threads(4)
    vocab = Vocab.load(VOCAB)
    model, payload = load_model(CKPT, device)
    model.eval()
    print(f"checkpoint step={payload.get('step')} tokens={payload.get('tokens_processed')}", flush=True)

    def run_one(prompt: str, sampling: bool) -> tuple[str, float]:
        ids = torch.tensor([[BOS_ID, *vocab.encode(prompt)]], dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            if sampling:
                torch.manual_seed(1234)
                out = model.generate(ids, max_new_tokens=48, temperature=0.7, top_k=40)
            else:
                out = model.generate(ids, max_new_tokens=48, temperature=0.0)
        elapsed = time.time() - t0
        gen = out[0, ids.shape[1]:].tolist()
        if EOS_ID in gen:
            gen = gen[:gen.index(EOS_ID)]
        toks = max(1, len(gen))
        return decode_text(vocab.decode_bytes(gen)).strip(), toks / elapsed

    results = {}
    for category, prompts in QUESTIONS.items():
        results[category] = []
        for qi, prompt in enumerate(prompts):
            difficulty = ["kolay", "orta", "zor"][qi % 3]
            greedy, g_speed = run_one(prompt, sampling=False)
            sampled, s_speed = run_one(prompt, sampling=True)
            rec = {"difficulty": difficulty, "prompt": prompt,
                   "greedy": greedy, "greedy_tok_s": round(g_speed, 1),
                   "sampled": sampled, "sampled_tok_s": round(s_speed, 1)}
            results[category].append(rec)
            print(f"[{category}/{difficulty}] {prompt}\n  GREEDY: {greedy[:240]!r}\n  SAMPLED: {sampled[:240]!r}", flush=True)

    meta = {
        "checkpoint_step": payload.get("step"),
        "tokens_processed": payload.get("tokens_processed"),
        "params": sum(p.numel() for p in model.parameters()),
        "config": payload.get("config"),
        "device": "cpu (VM, eğitimle eşzamanlı - 4 thread)",
        "results": results,
    }
    Path("/content/v5_human_eval.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("HUMAN_EVAL_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
