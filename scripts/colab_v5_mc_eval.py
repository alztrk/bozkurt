"""Colab VM (CPU): v5 multiple-choice likelihood degerlendirmesi (base model).

Her soru icin secenek metinlerinin prompt-devami ortalama log-olabilirligi
hesaplanir; en yuksek secilir. Kategori basina 10 soru (60 toplam).
Cikti: /content/v5_mc_eval.json (+ orijinal ckpt yolu argumana gore).
"""

import json
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn.functional import log_softmax

torch.set_num_threads(4)

# (prompt, [secenekler], dogru_indeks)
ITEMS: dict[str, list[tuple[str, list[str], int]]] = {
    "TR genel kultur": [
        ("Türkiye'nin başkenti neresidir? Cevap:", ["İzmir", "Ankara", "Bursa", "Konya"], 1),
        ("Türkiye Cumhuriyeti hangi yıl kurulmuştur? Cevap:", ["1920", "1923", "1929", "1938"], 1),
        ("Türkiye'nin en kalabalık ili hangisidir? Cevap:", ["Ankara", "İzmir", "İstanbul", "Bursa"], 2),
        ("Atatürk hangi şehirde doğmuştur? Cevap:", ["Selanik", "İstanbul", "Samsun", "Ankara"], 0),
        ("Türkiye'nin en uzun nehri hangisidir? Cevap:", ["Sakarya", "Fırat", "Kızılırmak", "Yeşilırmak"], 2),
        ("Kapadokya hangi bölgededir? Cevap:", ["Akdeniz", "İç Anadolu", "Karadeniz", "Ege"], 1),
        ("Ağrı Dağı kaç metredir? Cevap:", ["3937", "5137", "4137", "3037"], 1),
        ("Türk Lirası'nın simgesi nedir? Cevap:", ["$", "€", "₺", "£"], 2),
        ("Türkiye'nin en büyük gölü hangisidir? Cevap:", ["Tuz Gölü", "Van Gölü", "Beyşehir Gölü", "Eğirdir Gölü"], 1),
        ("Anıtkabir hangi şehirde yer alır? Cevap:", ["İstanbul", "İzmir", "Ankara", "Konya"], 2),
    ],
    "EN genel kultur": [
        ("What is the capital of France? Answer:", ["London", "Berlin", "Paris", "Madrid"], 2),
        ("In which year did World War II end? Answer:", ["1943", "1944", "1945", "1946"], 2),
        ("Which planet is known as the Red Planet? Answer:", ["Venus", "Mars", "Jupiter", "Mercury"], 1),
        ("Who wrote Romeo and Juliet? Answer:", ["Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain"], 1),
        ("What is the largest ocean on Earth? Answer:", ["Atlantic", "Indian", "Arctic", "Pacific"], 3),
        ("Which country built the Great Wall? Answer:", ["Japan", "China", "India", "Mongolia"], 1),
        ("What is the chemical symbol for gold? Answer:", ["Gd", "Au", "Ag", "Go"], 1),
        ("Who proposed evolution by natural selection? Answer:", ["Gregor Mendel", "Louis Pasteur", "Charles Darwin", "Isaac Newton"], 2),
        ("What is the longest river in the world? Answer:", ["Amazon", "Nile", "Yangtze", "Mississippi"], 1),
        ("In which century was the printing press invented? Answer:", ["13th", "14th", "15th", "16th"], 2),
    ],
    "Matematik": [
        ("2 + 2 kaç eder? Cevap:", ["3", "4", "5", "6"], 1),
        ("15 − 7 kaç eder? Cevap:", ["7", "8", "9", "6"], 1),
        ("6 × 8 kaç eder? Cevap:", ["42", "48", "54", "36"], 1),
        ("100'ün %20'si kaçtır? Cevap:", ["15", "20", "25", "30"], 1),
        ("Bir kenarı 5 cm olan karenin çevresi kaç cm'dir? Cevap:", ["15", "20", "25", "10"], 1),
        ("36'nın karekökü kaçtır? Cevap:", ["5", "6", "7", "8"], 1),
        ("28 öğrenci, her sıraya 4 kişi: kaç sıra gerekir? Cevap:", ["6", "7", "8", "9"], 1),
        ("Saatlik 80 km hızla 2,5 saatte kaç km gidilir? Cevap:", ["180", "190", "200", "210"], 1),
        ("3/4 kesrinin ondalık karşılığı nedir? Cevap:", ["0,25", "0,50", "0,75", "1,25"], 2),
        ("24 TL'ye alınıp 36 TL'ye satılan ürünün kârı yüzde kaçtır? Cevap:", ["%25", "%33", "%50", "%75"], 2),
    ],
    "Mantık ve muhakeme": [
        ("Ahmet, Mehmet'ten uzundur. Mehmet, Ali'den uzundur. En uzun kimdir? Cevap:", ["Mehmet", "Ali", "Ahmet", "Bilinemez"], 2),
        ("Bir haftada 7 gün vardır. İki haftada kaç gün vardır? Cevap:", ["12", "13", "14", "15"], 2),
        ("Bugün Çarşamba ise yarın hangi gündür? Cevap:", ["Salı", "Perşembe", "Cuma", "Pazartesi"], 1),
        ("Bir düzine yumurta 12 tanedir. Yarım düzine kaç tanedir? Cevap:", ["4", "5", "6", "8"], 2),
        ("Köyde 10 ev, her evde 2 pencere vardır. Toplam pencere sayısı: Cevap:", ["12", "20", "24", "15"], 1),
        ("A, B'nin kardeşidir. B, C'nin babasıdır. A, C'nin nesidir? Cevap:", ["Amcası", "Dayısı", "Babası", "Kuzeni"], 0),
        ("3 kırmızı ve 2 mavi top arasından rastgele çekilen topun kırmızı olma olasılığı: Cevap:", ["2/5", "3/5", "1/2", "3/2"], 1),
        ("Tüm kuşlar uçar. Penguen kuş değildir önermesi verilmezse, penguen hakkında çıkarım:", ["Uçar", "Uçamaz", "Kesin yargı verilemez", "Yüzer"], 2),
        ("5 < 7 önermesi doğru mudur? Cevap:", ["Evet", "Hayır"], 0),
        ("Bir üçgenin iç açıları toplamı kaç derecedir? Cevap:", ["90", "180", "270", "360"], 1),
    ],
    "Bilim ve teknoloji": [
        ("Oksijenin sembolü nedir? Cevap:", ["Ox", "O", "Og", "Om"], 1),
        ("Güneş sisteminin en büyük gezegeni hangisidir? Cevap:", ["Satürn", "Neptün", "Jüpiter", "Uranüs"], 2),
        ("Elektrik enerjisi hangi birimle ölçülür? Cevap:", ["Volt", "Amper", "Watt", "Joule"], 2),
        ("Suyun donma sıcaklığı kaç derecedir? Cevap:", ["0 °C", "10 °C", "−10 °C", "5 °C"], 0),
        ("Işık hızı yaklaşık kaç km/sn'dir? Cevap:", ["300.000", "30.000", "3.000.000", "150.000"], 0),
        ("Bilgisayar işlemcisi neyi ifade eder? Cevap:", ["CPU", "RAM", "GPU", "ROM"], 0),
        ("What causes the seasons? Answer:", ["Moon phases", "Earth's tilted axis", "Ocean currents", "Solar flares"], 1),
        ("What does a vaccine do? Answer:", ["Cures broken bones", "Prevents infectious disease", "Lowers blood pressure", "Improves eyesight"], 1),
        ("Voltajı ölçen alet hangisidir? Cevap:", ["Ampermetre", "Voltmetre", "Ohmmetre", "Barometre"], 1),
        ("Yapay zekâ, makine öğrenmesini kapsar mı? Cevap:", ["Evet, makine öğrenmesi alt alanıdır", "Hayır, tamamen ayrıdır", "Sadece donanımdır", "Bilinemez"], 0),
    ],
    "Dil bilgisi": [
        ("'Evler' kelimesindeki çoğul eki hangisidir? Cevap:", ["-ev", "-ler", "-son", "Çoğul ek yok"], 1),
        ("'Biz dün sinemaya gittik.' cümlesindeki zaman: Cevap:", ["Gelecek", "Geniş", "Geçmiş", "Şimdiki"], 2),
        ("Aşağıdakilerden hangisi sıfattır? Cevap:", ["Hızlıca", "Hızlı", "Hız", "Hızlanmak"], 1),
        ("'Kitabı okudum.' cümlesinin soru hâli: Cevap:", ["Kitabı okudun mu?", "Kitabı okuyor musun?", "Kitabı okuyacak mısın?", "Kitabı okudun"], 0),
        ("What is the plural of 'child'? Answer:", ["Childs", "Children", "Childes", "Childrens"], 1),
        ("Which is correct? Answer:", ["They is going", "They are going", "They be going", "They going"], 1),
        ("What is the past tense of 'go'? Answer:", ["Goed", "Went", "Gone to", "Going"], 1),
        ("Which word is an adjective? Answer:", ["Quickly", "Quick", "Quickness", "Quicken"], 1),
        ("'She has finished her homework' hangi zamandır? Cevap (EN terim):", ["Simple present", "Present perfect", "Past continuous", "Future"], 1),
        ("'Hava bugün çok güzel' cümlesinin olumsuzu: Cevap:", ["Hava bugün çok güzeldir", "Hava bugün hiç güzel değil", "Hava bugün güzeldir", "Hava bugün de güzel"], 1),
    ],
}


def main() -> int:
    from bozkurt.dataset import BOS_ID, Vocab
    from bozkurt.evaluate import load_model

    import os

    ckpt_path = os.environ.get("MC_CKPT", "/content/checkpoints/bozkurt-150m-v5.pt")
    out_path = os.environ.get("MC_OUT", "/content/v5_mc_eval.json")
    device = torch.device("cpu")
    vocab = Vocab.load("/content/tokenizer_16k_v2.vocab")
    model, payload = load_model(ckpt_path, device)
    model.eval()

    def avg_logprob(prompt: str, option: str) -> float:
        prompt_ids = [BOS_ID, *vocab.encode(prompt)]
        full = prompt_ids + vocab.encode(option)
        input_ids = torch.tensor([full], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids)[0, len(prompt_ids) - 1:-1].float()
        targets = torch.tensor(full[len(prompt_ids):], dtype=torch.long)
        return float(log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).mean())

    results = {}
    total_correct = 0
    total = 0
    for category, items in ITEMS.items():
        correct = 0
        records = []
        for prompt, options, answer in items:
            scores = [avg_logprob(prompt, opt) for opt in options]
            chosen = max(range(len(options)), key=lambda i: scores[i])
            ok = chosen == answer
            correct += int(ok)
            records.append({"prompt": prompt, "options": options, "answer": answer,
                            "chosen": chosen, "correct": ok,
                            "scores": [round(s, 4) for s in scores]})
        results[category] = {"correct": correct, "total": len(items), "items": records}
        total_correct += correct
        total += len(items)
        print(f"{category}: {correct}/{len(items)}", flush=True)
    meta = {"checkpoint": ckpt_path, "step": payload.get("step"),
            "tokens_processed": payload.get("tokens_processed"),
            "total_correct": total_correct, "total": total,
            "accuracy": total_correct / total, "results": results}
    Path(out_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"MC TOPLAM: {total_correct}/{total} = {total_correct/total:.3f}", flush=True)
    print("MC_EVAL_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
