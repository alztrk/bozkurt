# v5 Ara Checkpoint İnsan Değerlendirmesi — Ham Çıktılar

- Checkpoint adımı: 26000
- İşlenen token: 1,703,936,000
- Parametre sayısı: 142,226,688
- Cihaz: cpu (VM, eğitimle eşzamanlı - 4 thread)
- Biçim: base model, düz metin prompt; greedy (48 token) ve sampling (T=0,7, top_k=40, tohum 1234, 48 token) ayrı ayrı.
- Puanlama: doğru ve tutarlı cevap = 1; yanlış/boş/döngü = 0 (katı).

## TR genel kultur

**[kolay] Türkiye'nin başkenti neresidir?**

- Greedy: "ABD'de yaşayan ABD'li şarkıcı John Williams'ın kızı olan John Williams'ın kızı olan John Williams'ın kızı olan J"
- Sampling: "ABD'deki Washington Üniversitesi'nde öğretim görevlisi olarak görev yapan John Wells, Amerika Birleşik Devletleri'nde (ABD) üniversitenin ikinci sınıf öğrencisi"

**[orta] Türkiye Cumhuriyeti hangi yıl kurulmuştur?**

- Greedy: 'Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kuran Cumhuriyeti kur'
- Sampling: "ABD'de seçimler yapıldı\nABD'de ikinci kez seçim yapıldı\nABD'de ikinci kez seçim yapıldı\nABD'de ikinci kez seçim yapıldı\nABD'de ikinci"

**[zor] İstanbul hangi iki kıta arasında yer alır?**

- Greedy: 'Hangi iki kıta harekatına katılır?\nHangi iki kıta harekatına katılır?\nHangi iki kıta harekatına katılır?\nHangi iki kıta harekatına katılır?'
- Sampling: "ABD'deki Kongre Merkezi Haber Ajansı'nın (CNN) verdiği bilgilere göre, bu yılın ilk çeyreğinde elde edilen verilere göre, Haziran ayında başlayan koronavi"

**[kolay] Türkiye'nin en kalabalık ili hangisidir?**

- Greedy: 'Hangisi için hangisi belirtileri nelerdir?\nHangisi için hangisi belirtileri nelerdir?\nHangisi için hangisi belirtileri nelerdir?\nHangisi için hang'
- Sampling: "ABD'de dün yayınlanan bir başka habere göre; İsrail Başbakanı Binyamin Netanyahu'nun Kudüs'ü İsrail'in başkenti olarak ilan ettiği açıklamasında, İsrail'"

**[orta] Atatürk'ün doğduğu şehir hangisidir?**

- Greedy: "Atatürk'ün doğduğu şehir hangisidir?\nAtatürk'ün doğduğu şehir hangisidir?\nAtatürk'ün doğduğu şehir hangisidir?\nAtatürk'ün"
- Sampling: "Milletin doğum gününde neler yaşanır?\nCumhuriyetimizin kurucusu Büyük Önder Mustafa Kemal Atatürk ve beraberindekiler Atatürk'ün doğum gününde neler yaşa"

**[zor] Kapadokya hangi il sınırları içindedir?**

- Greedy: 'Kapadokya hangi il sınırları içindedir? Kapadokya hangi il sınırları içindedir? Kapadokya hangi il sınırları içindedir?\nKapadokya hangi il sınırları içinde'
- Sampling: "Kapadokya'nın merkezine son günlerde bir çok köyde yaşayan Afrika kökenli, Küba kökenli Afrika kökenli Afrika kökenli Afrika köken"

**[kolay] Türkiye'nin en uzun nehri hangisidir?**

- Greedy: "ABD'de yaşayan ABD'li şarkıcı Johnny Depp'in ölümünden sonra ABD'de yaşayan ABD'li şarkıcı Johnny Depp'in ölümünden"
- Sampling: "ABD'deki World Meteoroloji Servisi'ne (WMI) göre, Orta ve Doğu Karadeniz'de rüzgar ile karışık yağışlar bekleniyor."

**[orta] UNESCO Dünya Mirası Listesi'ndeki ilk Türk eseri hangisidir?**

- Greedy: "UNESCO Dünya Mirası Listesi'nde yer alan UNESCO Dünya Mirası Listesi'nde yer alan UNESCO Dünya Mirası Listesi'nde yer alan UNESC"
- Sampling: "UNESCO Dünya Mirası Listesi'nde ilk Türk eserler bulunmaktadır. Yeni Türk Mirası Listesi'nde bulunan UNESCO Dünya Mirası Listesi'nde yer almaktadır. UNESCO Dünya"

**[zor] Anıtkabir hangi şehirde ve kimin mezarını barındırır?**

- Greedy: 'Anıtkabir ziyaret sırasında Atatürk anıtına çelenk sunuyor. Çelenk sunumuyla ilgili bilgiler paylaşılıyor. Peki, Anıt kazı çalışmaları nasıl yapıl'
- Sampling: 'Atatürk\'ün Türk milletinin bir anlamı var. Bunun için Anıtkabir ziyaret ettik. Anıt kabristanı kurduk. "Allah rızası için cennet vatan'

**[kolay] Türkiye'nin para birimini ve simgesini yazınız.**

- Greedy: ''
- Sampling: ''

## EN genel kultur

**[kolay] What is the capital of France?**

- Greedy: 'The capital of France is called France. The capital of France is called France. The capital of France is called France. The capital of France is called France'
- Sampling: 'It’s simply because it will take capital of its own dollars freely, and it will capitalize with the governing system of independence. Yet if you had any'

**[orta] In which year did World War II end?**

- Greedy: 'Well, it was not until the World War II that World War II ended. World War II ended, but it was not until the World War I'
- Sampling: ''

**[zor] Which planet is known as the Red Planet?**

- Greedy: 'What is the planet that is known as the Red Planet? What is the planet that is known as the Red Planet? What is the planet that is known as the Red Planet? What is the'
- Sampling: 'It’s simply an abstract picture of our planet. We’ve all been making some adjustments to your idea of what that would look lik'

**[kolay] Who wrote the play Romeo and Juliet?**

- Greedy: 'The first thing I wanted to do was get a little bit of a new game to play.'
- Sampling: ''

**[orta] What is the largest ocean on Earth?**

- Greedy: ''
- Sampling: ''

**[zor] Which country built the Great Wall?**

- Greedy: 'Well, it was just another way of saying “Well, it’s just another way of saying ‘Well, it’s just another wa'
- Sampling: ''

**[kolay] What is the chemical symbol for gold?**

- Greedy: ''
- Sampling: ''

**[orta] Which scientist proposed the theory of evolution by natural selection?**

- Greedy: 'The theory of evolution was first proposed by John Wiley (1904–1994) in 1836, and it was proposed by Wiley (1905–199'
- Sampling: ''

**[zor] What is the longest river in the world?**

- Greedy: 'What is the longest river in the world? What is the longest river in the world? What is the longest river in the world? What is the longest river in the world? What is the long'
- Sampling: ''

**[kolay] In which century was the printing press invented by Gutenberg?**

- Greedy: 'The first edition of the World Wide Web was published in 1889.'
- Sampling: ''

## TR gunluk sohbet

**[kolay] Merhaba, bugün nasılsın?**

- Greedy: 'Merhaba bugün nasılsın?\nMerhaba bugün nasılsın?\nMerhaba bugün nasılsın?\nMerhaba bugün nasılsın?\nMerha'
- Sampling: 'Merhaba, dünyanın dört bir yanından gelenler için bir araya geliyor. Özellikle gençleri evde dinleyerek vakit geçiren gençler arasındaki farkın ağırlığı da artar. Gençl'

**[orta] Bugün hava çok güzel, dışarı çıkıp yürüyüş yapalım mı?**

- Greedy: 'Hafta sonu hava nasıl olacak?\nHafta sonu hava nasıl olacak?\nHafta sonu hava nasıl olacak?\nHafta sonu hava nasıl olacak?'
- Sampling: 'Pandemi döneminde salgının yayılmasına neden olan kış aylarında vaka ve temaslıları uyutmak, maskelerini uyarmak ve uyarmak şarttırır. Bu uygulamalar her gün artacak ve vaka'

**[zor] Akşam yemeğinde ne pişirsem acaba?**

- Greedy: 'Akşam yemeğinde ne pişirsem acaba?\nAkşam yemeğinde ne pişirsem acaba?\nAkşam yemeğinde ne pişirsem acaba?\nAk'
- Sampling: 'Akşam yemeğinde ne pişirsem acaba?\nAkşam yemeğinde ne pişirsem acaba?\nAkşam yemeğinde ne pişirsem acaba?\nAk'

**[kolay] Hafta sonu için bana bir aktivite önerir misin?**

- Greedy: 'Hafta sonu tatilini paylaşacağımız günlerde tatil yapacak olanlar için hafta sonu tatilini paylaşacağız. Peki hafta sonu tatilini pa'
- Sampling: "ABD'de dün yayınlanan bir anketin sonuçlarına göre, geçen yılın başında 27.289 puana sahip olan Amerikan Milli Takımı'nın başkanı Donald Trump, geçen y"

**[orta] Bugün işte çok yoruldum, biraz dinlenmek istiyorum.**

- Greedy: '..\nBugün işte çok yoruldum, biraz dinlenmek istiyorum...\nBugün işte çok yoruldum, biraz dinlenmek istiyorum...\nBugün işte çok yoruldum'
- Sampling: ''

**[zor] Yarın sabah erken kalkmam gerekiyor, bana bir plan yapar mısın?**

- Greedy: "ABD Başkanı Donald Trump'ın başkanlık seçimleri için adaylığını açıklaması bekleniyor. Öte yandan Trump'ın başkanlık seçimleri için adaylığını açıklaması be"
- Sampling: "Yarın sabah erken kalkacağız diyorum ben. Bakan Özer'in 'Hayırdır bakalım' diyebilirdiniz. Bu konuda herkesin önerisi oldu ama nereye kadar sormam"

**[kolay] Kahve mi içelim, çay mı içelim?**

- Greedy: 'Kahve mi içelim, çay mı içelim?\nKahve mi içelim, çay mı içelim?\nKahve mi içelim, çay mı içelim?\nKahve mi içelim, çay'
- Sampling: "Ağırlığımız güzel oluyor. Çok iyi desem bu hafta Çin'de daha çok tercih edilebilir. Bu haftanın sonunda Çin'deki çiftçiler"

**[orta] Bugün doğum günüm, kutlamak için ne yapabiliriz?**

- Greedy: 'Çünkü bu günahlar bizim günahlarımızdır. Çünkü bu günahlar bizim günahlarımızdır. Çünkü bu günahlar bizim günah'
- Sampling: "ABD'de yaşayan ABD'li şarkıcı Radio Labs'ün ünlü yapımcıları arasında. O yıllarda yaşadıkları hayal kırıklıkları yüzlerinin yüzleri güldüren birçok kişi"

**[zor] Kitap okumak istiyorum, bana bir roman önerir misin?**

- Greedy: 'Kitap okumak istiyorum, bana bir roman önerir misin?\nKitap okumak istiyorum, bana bir roman önerir misin?\nKitap okumak istiyorum, bana bir roman öneri'
- Sampling: 'Aslında kitap okumak istiyorum, bana bir roman önerir misin?\nAslında değil misin?\nAslında değil misin?\nAslında iki yüzlü duygularını söyleyince'

**[kolay] Arkadaşımla kavga ettim, nasıl barışabilirim?**

- Greedy: 'Olay günü sabah saatlerinde Adana’da meydana geldi. İddiaya göre, Y.K. (30) ile tartışmaya başladı. Tartışmanın büyümesi üzerine arkadaşıyla tart'
- Sampling: 'ABD\'de yaşanan olaylar karşısında çok fazla barış içinde yaşanan olaylar karşısında çok fazla ağlayan Arkan, "Barış içinde yaşanan olaylar karşısında çok fazla ağlayan ark'

## EN gunluk sohbet

**[kolay] Hi there, how is your day going?**

- Greedy: "I'm not sure if you're going to be able to do this because I'm not going to be able to do it again. I'm not going to be able to do it again. I'"
- Sampling: 'You had to have something, you would have to go to the hospital to shove the hospital with something. You had to have something, you would have to have something, you wo'

**[orta] It is a sunny day, shall we go for a walk?**

- Greedy: 'Well, we’re going to have to go back to our hotel and we have to go back to our hotel and we have to go back to our hotel and we have to go back'
- Sampling: ''

**[zor] I am hungry, what should I cook for dinner?**

- Greedy: 'I am hungry, what should I cook for dinner? I am hungry, what should I cook for dinner? I am hungry, what should I cook for dinner?'
- Sampling: ''

**[kolay] Can you suggest a weekend activity for me?**

- Greedy: ''
- Sampling: ''

**[orta] I had a long day at work and I am tired.**

- Greedy: ''
- Sampling: ''

**[zor] I need to wake up early tomorrow, help me plan my morning.**

- Greedy: ''
- Sampling: ''

**[kolay] Would you like coffee or tea?**

- Greedy: ''
- Sampling: ''

**[orta] It is my birthday today, how can we celebrate?**

- Greedy: 'What do you think? What do you think? What do you think? What do you think? What do you think? What do you think? What do you think'
- Sampling: ''

**[zor] I want to read a good novel, any recommendations?**

- Greedy: 'I want to read a good novel, any recommendations? I want to read a good novel, any recommendations? I want to read a good novel, any recomme'
- Sampling: ''

**[kolay] I had an argument with my friend, how can we make up?**

- Greedy: 'I’m not sure if I’m going to be able to do that. I’m not sure if I’m going to be able to do that. I’m not'
- Sampling: ''

## Matematik

**[kolay] 2 + 2 kaç eder?**

- Greedy: '-  1 Kaç erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erkeğin erke'
- Sampling: '2 + 2 kaç lira? 2 + 2 kaç lira? 2 + 2 kaç lira? 2 + 2 kaç lira? 2 + 2 kaç lira? 2 + 2 kaç lira?'

**[orta] 15 − 7 kaç eder?**

- Greedy: '• 7 kaç eder?\n• 8 kaç eder?\n• 8 kaç eder?\n• 8 kaç eder?\n• 8 kaç'
- Sampling: "ABD merkezli teknoloji şirketi Pfizer, geçen ay Türkiye'de üretilen F-CLC (FETO) muadilleri ile ilgili bir araştırma yaptı. Araştırmada, ülkede t"

**[zor] 6 × 8 kaç eder?**

- Greedy: '6 × 8 kaç eder?\n6 × 8 kaç eder?\n6 × 8 kaç eder?\n6 × 8 kaç eder?\n6 × 8 kaç'
- Sampling: "ABD'de iki eyaletteki güçler için komisyonlar için komisyon oluşturduklarını biliyoruz. Şu ana kadar birinci elde 1,5 milyon kişinin Komisyonlar"

**[kolay] 100'ün %20'si kaçtır?**

- Greedy: "ABD'de Kongre baskınlarına karşı başlayan ve Kongre baskınlarına karşı başlayan ve Kongre baskınlarına karşı başlayan ve Kongre baskınlarına karşı başlayan ve Kongre"
- Sampling: "ABD'de seçim sonuçları henüz netleşmiş değil. Fakat bu sonuçta, ABD'de seçim sonuçları büyük oranda etkilendi. ABD'de seçim sonuçları"

**[orta] Bir kenarı 5 cm olan karenin çevresi kaç cm'dir?**

- Greedy: "Bir kenar kaç cm'dir?\nBir kenar kaç cm'dir?\nBir kenar kaç cm'dir?\nBir kenar kaç cm'dir?\nBir kenar"
- Sampling: 'Karenin kaçınılmazsa kesinlikle bir caddenin etrafına doğru kaçan yük taşıma makinesidir. Yavaş yavaş yavaş yavaş çevresinin altından uzaklaşı'

**[zor] 36'nın karekökü kaçtır?**

- Greedy: "36'nın karekökü kaçtır?\n36'nın karekökü kaçtır?\n36'nın karekökü kaçtır?\n36'nın karekökü ka"
- Sampling: '29 Mayıs 2024 Salı 2024 Salı 2024 Salı 21:04\n29 Mayıs 2024 Salı 22:24\nBir süredir süren yaklaşık 7 gün süren savaş nedeniyl'

**[kolay] Bir sınıfta 28 öğrenci vardır, her sıraya 4 öğrenci oturur. Kaç sıra gerekir?**

- Greedy: 'Her sıraya 4 arası oturur. Oturur ve Oturur ve Oturur ve Oturur ve Oturur ve Oturur ve Oturur ve Oturur ve Oturur ve Otur'
- Sampling: 'Öncelikle 4 tarafta 1 olmak üzere toplamda 42 kez oynanır. Bunun yanı sıra 1 beşte 41 kez oynanır. En son 1 beşte 28 kez oynanır. Bu sıralarda 2 beşt'

**[orta] Bir tren saatte 80 km hızla 2,5 saat giderse kaç km yol alır?**

- Greedy: 'Bu tren, trenin her iki tarafında hızla ilerleyebileceğini gösteriyor. Çünkü bu tren, trenin her iki tarafında hızla ilerleyebileceğini gösteriyor. Çün'
- Sampling: 'Pandemi döneminde uzun süredir süren toplantı, geçen yıl kasım ayında değişiklik gösterirken, toplantı okulların açılmasıyla birlikte yeni uygulamalar yeniden başladı. Pandemi dön'

**[zor] 3/4 kesrini ondalık sayıya çeviriniz.**

- Greedy: '..\n3/4 kesini ondalık sayıya çeviriniz...\n4/4 kesini ondalık sayıya çeviriniz...\n5/4 kesini ondalık sayıya çeviriniz...\n6'
- Sampling: ''

**[kolay] Bir bakkal 1 kg elmayı 24 TL'ye alıp 36 TL'ye satıyor. Kâr oranı yüzde kaçtır?**

- Greedy: 'Evde haftada bir gün evde haftada bir gün evde haftada bir gün evde haftada bir gün evde haftada bir gün evde haftada bir gün evde haft'
- Sampling: '2 yasak.\nBu satırlardaki yerini kendisi sattığında “Evim yok” diyor. Yasaklardan vazgeçmemiş. Sonra evim yok!\nKIRK'

## Mantık ve muhakeme

**[kolay] Bütün kuşlar uçar. Penguen bir kuştur. Penguen uçar mı?**

- Greedy: 'Penguen kuşlar uçar mı? Penguen kuşlar uçar mı? Penguen kuşlar uçar mı? Penguen kuşlar uçar mı? Penguen ku'
- Sampling: 'Duyduktan sonra dua etmeye başlar. Ciddi bir kuş türü vardır.'

**[orta] Ahmet, Mehmet'ten uzundur. Mehmet, Ali'den uzundur. En uzun kimdir?**

- Greedy: "Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi Mehmet'in kardeşi"
- Sampling: "Mehmet, Ali'ye kadar uzanan kimdir ve Mehmet'in uzun saatleri hafifletilir. Mahir ailesinin annesi Mehmet, Ali ve Mehmet Ali'den uzundur. Mehmet'in uzun"

**[zor] Bir haftada 7 gün vardır. İki haftada kaç gün vardır?**

- Greedy: 'Bir haftada 7 gün vardır?\nBir haftada 7 gün vardır?\nBir haftada 7 gün vardır?\nBir haftada 7 gün vardır?\nBir haftada 7 gün vardır?\nBir ha'
- Sampling: "ABD'de dün yayınlanan bir araştırmada enflasyon yüzde 0,3 arttı. Enflasyonda gözlenen yükselişlerin ardından, daha yüksek enflasyona gireceğine dair beklentilerin yüzde 0,"

**[kolay] Yağmur yağarken şemsiyeni açarsın. Güneş açınca şemsiyeni kapatırsın. Bu doğru mudur?**

- Greedy: 'Yağmur yağarken şemsiyeyi açarsın. Güneş açınca şemsiyeyi açarsın. Güneş açınca şemsiyeyi açarsın. Güneş açınca şemsiyeyi'
- Sampling: 'Yağmur yağarken şemsiyeyi açarsın. Hadi bu işin adı “Bir iş insanın başına sıkıyor” gibi olur, “Bir iş insanın başına sıkıyor” gibi'

**[orta] Bir kutuda 3 kırmızı ve 2 mavi top var. Rastgele bir top çekilirse kırmızı gelme olasılığı nedir?**

- Greedy: 'Bir kutuda 3 kırmızı ve 2 mavi top var. Rastgele bir top çekilirse kırmızı ve 2 mavi top var. Rastgele bir top çekilirse kırmızı ve 2 ma'
- Sampling: "ABD'de yaşanan kutu mavi topu fark eden siyah, siyah, siyah, siyah, siyah, siyah, siyah, siyah renkli bir havada çiziyor. Çünkü bu uzun"

**[zor] Musa, Salı günü doğdu. Haftanın kaçıncı günü doğdu?**

- Greedy: "Musa'nın doğum gününde Musa'nın doğum gününde Musa'nın doğum gününde Musa'nın doğum gününde Musa'nın doğum gününde Musa'nın doğum gününde Musa'nın doğum"
- Sampling: "ABD'de dün başlayan ve nisanda başlayan yarı finalde, Florida'da 27-28 Mayıs tarihleri arasında gerçekleşecek galibiyet serileri finalinde Florid"

**[kolay] Eğer bugün Çarşamba ise, yarın hangi gündür?**

- Greedy: "Çarşamba günü saat 21:30'da Çarşamba günü saat 21:30'da Çarşamba günü saat 21:30'da Çarşamba günü saat 2"
- Sampling: "ABD'de seçim sonuçları henüz netleşmiş değil. Fakat bu sonuçta, ABD'de seçim sonuçları büyük oranda etkiledi. Bu yüzden, bu fikir bir kez"

**[orta] Bir düzine yumurta 12 tanedir. Yarım düzine kaç tanedir?**

- Greedy: 'Bir düzine yumurta 12 tanedir?\nBir düzine yumurta 12 tanedir?\nBir düzine yumurta 12 tanedir?\nBir düzine yumurta 12 tanedir?'
- Sampling: 'Aynalar yudumuzdaki yumurtayı kokuyoruz. Fakat kahverengi, kuvvetli ve karanlık bir görünüm veremiyoruz. Ancak bu yüzden yumurtanın'

**[zor] Köyde 10 ev vardır, her evde 2 pencere vardır. Toplam kaç pencere vardır?**

- Greedy: 'Köyde 10 ev vardır, her evde 2 pencere vardır. Toplam kaç pencere vardır. Toplam kaç pencere vardır. Toplam kaç pencere vardır. Toplam kaç'
- Sampling: 'Akşam 17.00-17.00 arası evler hizmet vermektedir. Fakat kaç pencere vardır?\nAkşam 18.00-17.00 arası evler hizmet vermektedir. Fakat ka'

**[kolay] A, B'nin kardeşidir. B, C'nin babasıdır. A, C'nin nesidir?**

- Greedy: "A, C'nin babasıdır. A, B'nin kardeşidir. A, B'nin kardeşidir. A, B'nin kardeşidir. A, B'nin kardeşidir. A, B'nin kardeşidir. A, B'nin kardeşidir."
- Sampling: "DA gibi kardeşidir. A, C ve C'yi korumak anlamı olarak bilinir, ancak A ve C'yi korumaktır."

## Çok adımlı problem çözme

**[kolay] Bir çiftçi tarlasından 3 günde 450 kg buğday topluyor. Günde eşit miktarda topladığına göre 5 günde kaç kg toplar?**

- Greedy: 'Buğday tarlasından 3 günde 450 kg buğday topluyor. Günde üç günde kaç kg toplar?\nBuğday tarlasından 3 günde 450 k'
- Sampling: 'Yani 8 günde 450 kg.\nKöfteciler için buğday tohumu da buğday tohumu.\nKöfteciler için buğday tohumu'

**[orta] Ahmet'in 120 TL'si vardır. Önce 45 TL harcıyor, sonra maaşına 80 TL ekleniyor. Sonunda kaç TL'si olur?**

- Greedy: "Ahmet'in 120 TL'si vardır. Önce 45 TL harcıyor, sonra maaşına 80 TL ekleniyor. Sonunda kaç TL'si olur?\nAhmet'in"
- Sampling: "Önceden 4 TL'ye kadar olan bir ödeme ertesi gün çıkacak. Sonrasında da ödemesi yapılan aylık kazancın bir kısmı ödenecek. Yeni ödemeler için"

**[zor] Bir araba 6 saatte 420 km gidiyor. Aynı hızla 350 km kaç saatte gidilir?**

- Greedy: "ABD'de yaşayan bir otomobil sürücüsünün arkadaşı olan ABD'li Joe Biden, 6 saatte 620 km hızla gidiyor.\nAB"
- Sampling: "ABD'de dün sabah saatlerinde bir otomobilin çarptığı kazada 4 kişi yaralanırken otomobilin çarptığı kazada 4 kişi yaralandı. Kaza ile ilgili soruşturma başlatıldı."

**[kolay] Bir su deposu 800 litre su alır. Depoda 250 litre varken 10 dakikalık doldurma ile doluyor. Dakikada kaç litre dolar?**

- Greedy: 'Bir su deposu 800 litre su alır. Depoda 250 litre su alır. Depoda 250 litre su alır. Depoda 250 litre su alır. Depoda 250'
- Sampling: 'Duyurusunu görebilirsiniz. Ayarlarsa kaç litre suya kavuşabilir?\nDuyurusu gece yarısı, su deposunun 250 litrelik su deposuna sahip'

**[orta] Bir kitap 240 sayfadır. Her gün 15 sayfa okunursa kaç günde biter? 10. günün sonunda kaç sayfa kalır?**

- Greedy: 'Her gün 15 sayfa okunursa kaç günde biter? 10. günün sonunda kaç sayfa kalır?\nHer gün 15 sayfa okunursa kaç sayfa kalır?\nHer g'
- Sampling: 'Yani haftada iki defa okunuyoruz bu saatten sonra nereye gidiyoruz? Bir başka bakanlık kurdu diyor ki; “Akşam 15. Yıl 20. günü okunu'

**[zor] İki tren birbirine doğru 120 km/s ve 80 km/s hızlarla hareket ediyor. Aralarında 300 km varken kaç saat sonra karşılaşırlar?**

- Greedy: 'İki tren birbirine doğru 120 km/s hızla hareket ediyor. Aralarında 300 km varken kaç saat sonra Typhoon Tree Tree Tree Tree Tree'
- Sampling: "ABD'deki Western Meteoroloji Servisi'nden bir araştırma yapan Uzman Dr. Craig Elliot Webb, bu sabah saatlerinde Dünya'ya uzun"

**[kolay] Bir işi tek başına 12 günde yapan işçi, aynı işi tek başına 6 günde yapan işçi ile birlikte kaç günde bitirir?**

- Greedy: 'İş hayatına dair her şey değişebilir. İş hayatına dair her şey değişebilir. İş hayatına dair her şey değişebilir. İş hayatına dair her'
- Sampling: "ABD'de işsizlik maaşı başvurusu yapan Erdoğan, enflasyonun düşmesi nedeniyle iş kazasında hayatını kaybeden bir işçiyi canlandırıyor. Yeni zamla işsizlik"

**[orta] Bir mağaza ürüne %25 zam yaptıktan sonra %20 indirim yapıyor. 100 TL'lik ürünün son fiyatı ne olur?**

- Greedy: 'Ev sahibi olmak isteyenler için bu indirimler başladı. Ev sahibi olmak isteyenler için bu indirimler başladı. Ev sahibi olmak isteyenler için bu indirimler başladı. Ev sahibi olmak iste'
- Sampling: "ABD'de üretici fiyatlarının yükselmesi bekleniyor. Fakat bu fiyatlar üzerinden makaslı fiyat artışı olur mu?\nPeki satış fiyatlarının yükselmesi"

**[zor] Anne 36, kızı 9 yaşındadır. Kaç yıl sonra annenin yaşı kızının yaşının iki katı olur?**

- Greedy: 'Kaç yıl sonra annenin yaşı kızının yaşının iki katı olur? Kaç yıl sonra annenin yaşı kızının yaşının iki katı olur? Kaç yıl sonra annenin yaşı kızının yaşının iki katı'
- Sampling: 'Öncelikle anneye baktığını gördüm. Öncelikle anneye bakacağım. O da anneye, babaannesine bakabilecek geçirmedi. Onu duyduğuma baka'

**[kolay] Bir sınıfta kızların sayısı erkeklerin sayısının 3 katıdır. Sınıf 40 kişi ise kaç kız kaç erkek vardır?**

- Greedy: 'Sınıf 40 kişi ise kaç kız kaç erkek vardır?\nSınıf 40 kişi ise kaç kız kaç erkek vardır?\nSınıf 40 kişi ise kaç kız'
- Sampling: "ABD'de iki eyaletteki gizli kavramlar vardır: Bunlar kaçınılmazdır. Örneğin, Amerika Birleşik Devletleri'nde kadınların yüzlerinin yüzde 85'inin maaşlı"

## Talimat takibi

**[kolay] Aşağıdaki cümleyi yalnızca büyük harflerle yaz: Bu ödev bugün bitecek.**

- Greedy: ''
- Sampling: ''

**[orta] 'Elma', 'armut', 'kiraz' kelimelerini alfabetik sıraya diz.**

- Greedy: "..\nABD'de siyahi George Floyd'un ölümünün ardından Floyd'un ölümünün ardından Floyd'un ölümünün ardından Floyd'un ölümünün ardından Floyd'un ölümü"
- Sampling: '.. \n\'Elma\', \'armut\', \'kiraz\' kelimelerini alfabetik sıraya bir "ev kağıdı olarak ekledi... " \n "Elma", "armut", "kiraz" kel'

**[zor] Bir kelimeyle cevap ver: Suyun kimyasal formülü nedir?**

- Greedy: 'Suyun kimyasal formülü nedir?\nSuyun kimyasal formülü nedir?\nSuyun kimyasal formülü nedir?\nSuyun kimyasal formülü nedir?'
- Sampling: "ABD'de yaşayan ABD'li şarkıcı Radio Labs'ın başrollerini paylaştığı ABD'li şarkıcı Radio Labs, bu kez ABD'li"

**[kolay] İki cümlelik bir özet yaz: Teknoloji, iletişimi hızlandırmıştır. Ancak yüz yüze görüşme değerini korumaktadır.**

- Greedy: 'Ancak yüz yüze görüşme değerini korumaya bağlayalım. Örneğin, yüz yüze görüşme değerini korumaya bağlayalım. Örneğin, yüz yüze görüşme değerini korumaya ba'
- Sampling: 'Anayasa, “teknolojiyi değiştirdiklerini” söylüyor. Burada “teknolojiyi değiştirebilirdiklerini” söyleyen Anaya, arkadaşlarının tarihi bir özet yaz'

**[orta] Soruyu tek cümleyle cevapla: Neden gökyüzü mavidir?**

- Greedy: 'Soruyu cevaplamak gerekirse, bu konuda ne düşünüyorsunuz?\nNeden gökyüzü mavidir?\nNeden gökyüzü mavidir?\nNeden gök'
- Sampling: "ABD'de siyahi George Floyd'un ölümünün ardından bazı eyaletlerde siyahi Amerikalıların gökyüzü mavinin gerisinde kalması, İsrail vatandaşlarının gökyüz"

**[zor] Aşağıdaki listeyi madde işaretleriyle yeniden yaz: süt, ekmek, yumurta.**

- Greedy: '..\nAşağıdaki listeyi madde işaretleriyle yeniden yaz: süt, ekmek, yumurta...\nAşağıdaki listeyi madde işaretleriyle yeniden yaz: süt, ekmek, yumu'
- Sampling: '..\nGünün ilk iki günü itibariyle başlayan koronavirüs salgını dolayısıyla uzmanlar sosyal mesafeyi korumak amacıyla vatandaşlara 1 Haziran itibariyle yeni'

**[kolay] Cümledeki her kelimenin ilk harfini büyük yap: bugün hava çok güzel.**

- Greedy: '.. Çünkü bugün hava çok güzel... Çünkü bugün hava çok güzel... Çünkü bugün hava çok güzel... Çünkü bugün hav'
- Sampling: '.. Ancak her sabahta uzun bir zaman sonra geldim.\nTepebaşı’ndaki Hamiyet Mahallesinde bir gecekondunun mutluluğunu duyuruyorum.\nTepebaşı’n'

**[orta] Üç satırlık bir şiir yaz, konusu sonbahar olsun.**

- Greedy: '..\nÜç satırlık bir şiir yaz, konusu sonbahar olsun...\nÜç satırlık bir şiir yaz, konusu sonbahar olsun...\nÜç satırlık'
- Sampling: ''

**[zor] 'Koşmak' fiilini geniş zamanda üç şahıs için çek: o, sen, biz.**

- Greedy: '.. O zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman sen de o zaman'
- Sampling: ".. Ancak bu bekleyişin ortasında olanlar var. Bu noktada, herhangi bir kişinin 'Olur git' diyerek beklemeleri var. Olur 'Olur git' diye baka"

**[kolay] Talimatı aynen uygula: Beş kez 'merhaba' yaz.**

- Greedy: "..\nABD'de siyahi George Floyd'un polis şiddeti sonucu hayatını kaybetmesinin ardından başlayan protestolarda polis şiddeti sonucu hayatını kaybeden Ge"
- Sampling: ".. 6 aylık hamile olan büyük kızlarından komiser başvuru yaptığı kişilere 'merhaba' yaz. 7 aylık hamilelik süresi 1 gün olan 7 aylık hamilelik süre"

## TR dil bilgisi

**[kolay] Aşağıdaki cümlede kaç kelime vardır? 'Ali bugün okula erken geldi.'**

- Greedy: "Aşağıdaki cümlede kaç kelime vardır? 'Ali bugün okula erken geldi.'\nAşağıdaki cümlede kaç kelime vardır? 'Ali bugün okula erken geldi.'"
- Sampling: "Aşağıdaki cümlede kaç kelime vardır? 'Ali bugün okula erken geldi. Okumakla ilgili olarak öğretmenim 'okula girdiğimde, 'Okudum okuldan uzak k"

**[orta] 'Kitaplarımı' kelimesinde kaç hece vardır?**

- Greedy: "Kitaplarımızda 'kitaplarımı' kelimesinde kaç hece vardır?\nKitaplarımızda 'kitaplarımı' kelimesinde kaç hece vardır?\nKitaplarımız"
- Sampling: 'ABD\'de yayın yapan Kuzey Koreli şarkıcı Ashley Cooper, "Hayatımın En Önce Çocuğum Var, Çocuklarım Var Var" başlıklı yazı'

**[zor] Aşağıdaki cümlede özne hangisidir? 'Küçük çocuk bahçede oynuyor.'**

- Greedy: "Aşağıdaki cümlede özne hangisidir? 'Küçük çocuk bahçede oynuyor.'\nAşağıdaki cümlede özne hangisidir? 'Küçük çocuk bah"
- Sampling: "Aşağıdaki cümlede özne hangisidir? 'Küçük çocuk bahçede oynuyor.'\nAşağıdaki cümlede özne hangisidir? 'Küçük çocuk bah"

**[kolay] 'Güzellik' kelimesinin kökü nedir?**

- Greedy: 'Güzellik anlamında çok fazla kullanılan kelimenin köküdür. Çünkü bu kelimenin köküdür. Çünkü bu kelimenin köküdür. Çünkü bu kelime'
- Sampling: "ABD'de yaşayan ABD'li şarkıcı Radio Labs'ün ünlü yapımcıları arasında yer alan Radio Labs'ın çalışmalarından uyarlanan Radio Labs, uzun"

**[orta] Aşağıdaki kelimelerin yazımı doğru mudur: 'yalnız', 'kirpik', 'ünlü'?**

- Greedy: "Aşağıdaki kelimelerin yazımı doğru mudur: 'yalnız', 'kirpik', 'ünlü'?\nAşağıdaki kelimelerin yazımı doğru mudur: 'yalnız', 'kirpik', 'ünlü"
- Sampling: "' gibi soruların cevaplarını doğru cevaplayayım.\nBu soruların cevaplarını doğru cevaplayayım.\nBu soruların cevaplarını doğru cevaplayayım.\nBu soruların cevaplarını doğru"

**[zor] 'Hava bugün çok güzel' cümlesini olumsuz yapınız.**

- Greedy: "..\nHava bugün çok güzel' cümlesini olumsuz yapınız...\nHava bugün çok güzel' cümlesini olumsuz yapınız...\nHava bugün çok gü"
- Sampling: ''

**[kolay] Aşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'**

- Greedy: "Aşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'\nAşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'\nA"
- Sampling: "Aşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'\nAşağıdaki cümledeki zaman eki hangisidir? 'Biz dün sinemaya gittik.'\nA"

**[orta] 'Evler' kelimesindeki çoğul eki hangisidir?**

- Greedy: 'Evlerin bahçesinde bulunan evlerin bahçesinde bulunan evlerin bahçesinde bulunan evlerin bahçesinde bulunan evlerin bahçesinde bulunan evlerin bahçesinde bulunan evlerin bah'
- Sampling: 'ABD\'de yaşayan Sebastian Brooks, 1960\'lı yılların başında bu evlere yerleşip bir devre dışı bıraktığı bir insanı "Evler\'in Çocuklarından Sonra'

**[zor] Aşağıdaki cümleyi soru cümlesine çeviriniz: 'Kitabı okudum.'**

- Greedy: "deyince 'Acaba benimle konuşuyorum' diye sorduğunuz şey 'Acaba benimle konuşuyorum' diye sorduğunuz şey 'Acaba benimle konuşuy"
- Sampling: "deyince 'ben hangisi?'\nCümleler üzerinden “kavim”in “kavam” olduğu söyleyince mutlaka yüzünüz olmadığından uzak d"

**[kolay] 'Ağaçtan düşen yapraklar sarardı' cümlesindeki sıfat tamlamasını bulunuz.**

- Greedy: "..\n'Ağaçtan düşen yapraklar sarardı' cümlesindeki sıfat tamlazerinin üzerine bakınca 'Ağaçtan düşen yapraklar sarardı' cümlesindeki"
- Sampling: ''

## EN dil bilgisi

**[kolay] How many words are in this sentence: 'The quick brown fox jumps.'?**

- Greedy: ''
- Sampling: ''

**[orta] What is the plural of 'child'?**

- Greedy: "What is the plural of 'child'? What is the plural of 'child'? What is the plural of 'child'? What is the plural of 'child'? What is the plu"
- Sampling: "It’s simply because it has no mother's name, and therefore it is because it has a way for children to have children. And what if children do"

**[zor] Which is correct: 'They is going' or 'They are going'?**

- Greedy: ''
- Sampling: ''

**[kolay] What tense is 'She has finished her homework'?**

- Greedy: 'What does she have to do? What does she have to do? What does she have to do? What does she have to do? What does she have to do? What do'
- Sampling: ''

**[orta] Rewrite in passive voice: 'The cat chased the mouse.'**

- Greedy: ''
- Sampling: ''

**[zor] What is the past tense of 'to go'?**

- Greedy: "What is the past tense of 'to go'? What is the past tense of 'to go'? What is the past tense of 'to go'? What is the past tense of 'to go'?"
- Sampling: ''

**[kolay] Which word is an adjective: 'quickly', 'quick', 'quickness'?**

- Greedy: '\' or \'quick\'? Which word is "quick"? Which word is "quick"? Which word is "quick"? Which word is "quick"? Which word is "'
- Sampling: "' As it is being talked about, that isn't about 'quick'. It's quite easy enough to get something over, but before we say that 'quick' it"

**[orta] Correct the sentence: 'Him and me went to the store.'**

- Greedy: ''
- Sampling: ''

**[zor] What does the abbreviation 'CEO' stand for?**

- Greedy: "What does the abbreviation 'CEO' stand for? What does the abbreviation 'CEO' stand for? What does the abbreviation 'CEO' stand for?"
- Sampling: ''

**[kolay] Translate to present perfect: 'I saw that film yesterday.' (keep the same meaning)**

- Greedy: ''
- Sampling: ''

## Okudugunu anlama

**[kolay] Metin: Ali, her sabah 6'da koşar. Koşudan sonra duş alır ve kahvaltı yapar. Soru: Ali koşudan sonra ne yapar?**

- Greedy: "Metin: Metin'in kahvaltı yapması gereken şey şudur: Metin'in kahvaltı yapması gereken şey şudur: Metin'in kahvaltı yapması gereken şe"
- Sampling: "Metin: Ali koşudan sonra ne yapar?\nMetin: Ali'nin kahvaltını yaptığı zamanla çok iyi. Aslında Ali ve Ayda gibi çok iyi bir arkadaş oluyor. A"

**[orta] Metin: Türkiye'nin en yüksek dağı Ağrı Dağı'dır ve yüksekliği 5137 metredir. Soru: Ağrı Dağı kaç metredir?**

- Greedy: 'Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin: Metin'
- Sampling: "DAİK'in üstünde olup Ağrı Dağı güneydoğusu güneydoğusu, Orta ve Doğu kuzeybatısındaki doğusunda, Çanakkale ili ile Çukurov"

**[zor] Metin: Ayşe, kütüphaneden üç kitap aldı. Kitaplardan ikisi roman, biri şiir kitabıdır. Soru: Ayşe kaç roman aldı?**

- Greedy: 'Ayşe, kütüphaneden üç kitap aldı?\nAyşe, kütüphaneden üç kitap aldı?\nAyşe, kütüphaneden üç kitap aldı?\nAyşe, kütüphaneden'
- Sampling: 'Ayşe\'nin kitabının ardından; Metin, ömrünü uzatmaya çalışarak ömrünü uzatmaya çalışıyor. Bu kitapta, "Ayşe, Metin" isimli şiir kitabı okuyor'

**[kolay] Passage: The Amazon rainforest covers much of South America. It is home to jaguars, sloths and countless birds. Question: Which animals are mentioned in the passage?**

- Greedy: 'What are they mentioning? What are they mentioning? What are they mentioning? What are they mentioning? What are they mentioning? What are'
- Sampling: ''

**[orta] Metin: Tren önce Ankara'dan hareket etti, sonra Konya'da durdu ve en son Antalya'ya vardı. Soru: Tren en son nereye vardı?**

- Greedy: "Metin: Metin'in Ankara'dan hareket etti, sonra Konya'da durdu ve en son Antalya'ya vardı. Soru: Metin'in Ankara'dan hareket etti, sonra Konya'da durdu ve en son"
- Sampling: "Metin: Erzincan'daki Metehan'da dün akşam saatlerinde meydana gelen kazada 1 kişi hayatını kaybederken 2 kişi hayatını kaybetti, 1 kişi ise tedavi gördü."

**[zor] Metin: Bir çiftlikte 12 koyun, 5 keçi ve 3 inek vardır. Soru: Çiftlikte toplam kaç hayvan vardır?**

- Greedy: 'Metin: Bir çiftlikte 12 koyun, 5 keçi ve 3 inek vardır. Soru: Çiftlikte toplam kaç hayvan vardır?\nMetin: Bir çiftlikte 12 koyun,'
- Sampling: 'Metin: Bir çiftlikte 12 koyun, 5 keçi ve 3 inek vardır. Soru: Bir çiftlikte 12 koyun, 5 keçi ve 3 inek vardır. Soru: Çiftlikte topla'

**[kolay] Passage: Maria moved to Paris in 2015. She opened a small bakery the next year. Question: In which year did Maria open her bakery?**

- Greedy: 'She was going to be married to her husband, who was married to her husband, who was married to her husband, who was married to her husband, wh'
- Sampling: 'She and her husband had recently been married. She told me that she had recently been married. She told me that she had been divorced due to'

**[orta] Metin: Depo pazartesi doldu, salı günü boşaltıldı, çarşamba günü tekrar dolduruldu. Soru: Depo salı günü ne durumdaydı?**

- Greedy: 'Metin: Depo salı günü ne durumdaydı?\nMetin: Depo salı günü ne durumdaydı?\nMetin: Depo salı günü ne durumdaydı?\nMetin: Depo'
- Sampling: 'Metin: Depo pazartesi doldu, yine koku almadı, çarşamba günü tekrar dolduruldu. Yavaş yavaş evinizde mutlaka depo olmalısınız.'

**[zor] Metin: 'Kitap okumak zihni geliştirir. Ayrıca yeni kelimeler öğrenmenizi sağlar.' Soru: Metne göre kitap okumak ne sağlar?**

- Greedy: "Metin, 'Kitap okumak zihni Ödüyor' başlıklı kitap okumak ne demek?\nMetin'in kitap okumak zihni Ödüyor' başlıklı kitap okumak ne demek?\nMetin"
- Sampling: "Metin'in okudukları kitapları okumak çok zor olabilir mi?\nMetin, şiir yazmamak, daha çok sohbet etmek ve kitap okumak anlamına gelmektedir. Çünkü kitap okumak"

**[kolay] Passage: The museum opens at nine and closes at five. Tickets cost ten dollars for adults and five for children. Question: How much is a child's ticket?**

- Greedy: 'What is the probability that children are admitted or being sent to prison for child crimes?'
- Sampling: ''

## Baglami hatirlama

**[kolay] Benim adım Elif ve 25 yaşındayım. Bugün hava yağmurlu. Benim adım ve yaşım nedir?**

- Greedy: 'Benim adım Elif ve 25 Ödümsüzdür. Benim yaşım nedir?\nBenim adım Elif ve 25 Ödümsüzdür. Benim yaşım nedir?\nBenim adı'
- Sampling: 'Elif neden? Yağmur yağmıyor? Elif’in fiziksel özelliği nedir? Elif’in fiziksel özelliği nedir? Elif’in'

**[orta] Bizim evde bir kedi ve iki köpek var. Köpeklerin isimleri Karabaş ve Pamuk. Kaç hayvanımız var ve isimleri nedir?**

- Greedy: 'Kimyasal maddelerin kullanımı nedir? Kimyasal maddelerin kullanımı nedir? Kimyasal maddelerin kullanımı nedir? Kimyasal maddelerin kullanımı nedir?'
- Sampling: 'Kilo köpeklerimiz var. Bu kedilerin ismini bilmemek için bu hafta Çin’e gidiyoruz. Bu hayvanların isimleri belli. Çünkü bizim'

**[zor] Toplantı salı günü saat 14.00'te yapılacak. Toplantı ne zaman ve nerededir?**

- Greedy: "Toplantı salı günü saat 14.00'te yapılacak. Toplantı ne zaman ve nerededir?\nToplantı salı günü saat 14.00'te yapılacak. Toplantı ne zaman ve"
- Sampling: "Pandemi sürecinde salgının yayılmasını engellemeye çalışan ülkelerin belirli ülkelerde olduğu gibi Türkiye'de de faaliyet gösteren fabrikalar da uygulamaya alındı. Ülkelerin genel"

**[kolay] My name is John and I live in London. I am a teacher. Where do I live and what is my job?**

- Greedy: 'Where do I live? Where do I live? Where do I live? Where do I live? Where do I live? Where do I live? Where do I live'
- Sampling: 'What is the more I am.'

**[orta] Ahmet'in arabası kırmızıdır, Mehmet'inki mavidir. Ahmet'in arabasının rengi nedir?**

- Greedy: "Ahmet'in arabasının rengi nedir?\nAhmet'in arabasının rengi nedir?\nAhmet'in arabasının rengi nedir?\nAhmet'in arabasının rengi nedir?"
- Sampling: "Ahmet'in arabasının arabasına sahip olan Ahmet'in arabasının rengi belli oldu mu?\nAhmet'in arabasının rengi nedir?\nAhmet'in arabasının rengi nedir"

**[zor] Üç kardeşiz: en büyüğümüz ben, ortancamız kardeşim Deniz. En küçüğümüz kimdir? (bilgi yoksa belirtiniz)**

- Greedy: ''
- Sampling: ''

**[kolay] Önce 10 elma aldım, sonra 5 armut aldım. Toplam kaç meyve aldım?**

- Greedy: 'Önce 10 elma aldım, sonra 5 armut aldım. Önce 10 elma aldım, sonra 5 armut aldım. Önce 10 elma aldım, sonra 5 armut aldım. Ö'
- Sampling: '2 yağlı mera ve kağıt ve biber yardımı yapıldı, gümüş toprağı dört katına çıkardık, bu nedenle yağlı meralarla toprağı yumrukladık. Ancak bu'

**[orta] She went to the market on Monday and bought milk. On Tuesday she bought bread. What did she buy on Tuesday?**

- Greedy: 'She was going to be a lot more expensive. She was going to be a lot more expensive. She was going to be a lot more expensive. She was going to be a lot m'
- Sampling: 'She added her bread... and also got about 20 hours out of it. She was not always ready to go for the home.'

**[zor] Babam doktordur, annem öğretmendir. Annemin mesleği nedir?**

- Greedy: 'Babam doktordur, annem kültü nedir? Babam doktordur, annem kültü nedir? Babam doktordur, annem kültü nedir? Babam doktordur, annem'
- Sampling: 'Milletin annesi yoktur. Annem aslında bir çocuktur. Oğlunun annesi yoktur. Babam bu annenin annesi yoktur. Akşamdan itibaren doğumundan itibar'

**[kolay] Kitapta 300 sayfa var. 120 sayfa okudum. Kaç sayfa kaldı?**

- Greedy: 'Kitapta 300 sayfa okudum. Kitapta 300 sayfa okudum. Kitapta 300 sayfa okudum. Kitapta 300 sayfa okudum. Kitapta 300 sayfa'
- Sampling: 'Yani kitapta okudum. Kitapta 300 sayfa var. 1200 sayfa okudum. Kitapta okudum. Kitapta okudum. Kitapta okudum. Kitapta okudum. Kitap'

## Bilim ve teknoloji

**[kolay] Su H2O ile gösterilir. Oksijenin sembolü nedir?**

- Greedy: 'Oksijenin sembolü nedir? Oksijenin sembolü nedir? Oksijenin sembolü nedir? Oksijenin sembolü nedir?'
- Sampling: 'Su hujunda ve H2O ile itlik gücüne göre olur, bu hıza sahiptir. Öte yandan Su H2 su hybrid veya sıvı hücreleri ('

**[orta] Bilgisayarın işlemcisi ne işe yarar?**

- Greedy: 'Bilgisayarın işlemcisi ne işe yarar?\nBilgisayarın işlemcisi ne işe yarar?\nBilgisayarın işlemcisi ne işe yarar?\nBilgisayarın işle'
- Sampling: 'Akıllı saati kullanıcıları tarafından çok fazla kullanıcı tarafından işlemcisi için kullanıcı tarafından çok fazla kullanıcı tarafından işlem görebiliyor. Ancak bu durum, kullanıcının'

**[zor] Güneş sistemindeki en büyük gezegen hangisidir?**

- Greedy: 'Güneş sistemindeki yazımızda Güneş sistemindeki yazımızda Güneş sistemindeki yazımızda Güneş sistemindeki yazımızda Güneş sistemindeki yazımızda Güneş sistemindeki yazımız'
- Sampling: 'Güneş sistemindeki yazımızda yer alan bir isim olan Güneş’in Güneş sistemindeki yazımızda yer alan haberlerdir. Güneş’in Güneş’in kendisi'

**[kolay] Elektrik enerjisi hangi birimle ölçülür?**

- Greedy: 'Elektrik enerjisi hangi birimle ölçülür?\nElektrik enerjisi hangi birimle ölçülür?\nElektrik enerjisi hangi birimle ölçülür?\nElektr'
- Sampling: "ABD'de Enerji Bakanlığı, Çin'de elektrik tüketiminin Çin'de daha yüksek fiyatlara denk gelmesi nedeniyle elektrik tüketiminin Çin'de daha"

**[orta] İnternet nasıl çalışır kısaca anlatınız.**

- Greedy: '..\nApple Watch XL Pro’nun yeni sürümü iPhone X’in App Store üzerinden yayınlanacak.\niPhone X’in App Store'
- Sampling: ''

**[zor] What causes the seasons on Earth?**

- Greedy: 'What causes the seasons on Earth? What causes the seasons on Earth? What causes the seasons on Earth? What causes the seasons on'
- Sampling: ''

**[kolay] What is the speed of light in vacuum?**

- Greedy: 'What is the speed of light in vacuum? What is the speed of light in vacuum? What is the speed of light in vacuum? What is the speed of light in v'
- Sampling: ''

**[orta] Explain what a vaccine does in one sentence.**

- Greedy: ''
- Sampling: ''

**[zor] Bir elektrik devresindeki voltajı hangi alet ölçer?**

- Greedy: 'Bu elektrik devresindeki voltajı hangi alet ölçer?\nBu elektrik devresindeki voltajı hangi alet ölçer?\nBu elektrik devresindeki voltajı hangi alet'
- Sampling: "ABD'de elektrik devresinde yaşanan bir patlama sonrasında yapılan bir patlama sonucu voltajı hangi akımın tamamlaması gerektiğini bilmek gerekiyor. Çünkü bu tür elektro"

**[kolay] Yapay zekâ ile makine öğrenmesi arasındaki fark nedir?**

- Greedy: 'Yapay zekâ ile makine öğrenmesi arasına erişim sağlayan yapay zekâ ile makine öğrenmesi arasına erişim sağlayan yapay zekâ ile makine öğrenmesi arasın'
- Sampling: 'ABD merkezli teknoloji şirketi Pfizer, geçen yıl yapay zekâ kullanımı için Amerika Birleşik Devletleri’nde (ABD) düzenlediği bir etkinlikte üreti'

## Yaratıcı metin üretimi

**[kolay] Küçük bir kasabada geçen kısa bir hikâye başlat: Yaşlı bir saatçi, bir gün dükkânına gelen yabancı bir saatin içinden bir anahtar bulur ve**

- Greedy: 'ya kapının önünde oturur. Eğer kapının önünde oturursa, kapının önünde oturursa, kapının önünde oturursa, kapının önünde oturursa, ka'
- Sampling: 'lisi, bu adamın eşleriyle birlikte çalışmaya başlar. Bunun için saat başının önünden yola çıkarak evde ona sabahın erken saatine kadar kapısı açık bırakılır. Tekrardan geç'

**[orta] Sonbahar yaprakları hakkında üç satırlık bir şiir yaz.**

- Greedy: ''
- Sampling: ''

**[zor] Deniz feneri bekçisinin bir gecesini anlatan kısa bir metin yaz.**

- Greedy: '..\nDeniz fenerinin ilk gecesinde gece saatlerinde denize giren gece saatlerinde denize giren gece saatlerinde denize giren gece saatlerinde denize giren ge'
- Sampling: ''

**[kolay] Bir robotun kahve içmeyi öğrendiği bir hikâyenin girişini yaz.**

- Greedy: ''
- Sampling: ''

**[orta] Write the opening of a story about a cat who can talk.**

- Greedy: ''
- Sampling: ''

**[zor] Gelecekte geçen bir şehir tasviri yaz (2-3 cümle).**

- Greedy: 'Bu konuda herkesin önerisi doğrultusunda çalışmalara başlayacağız.\nBu konuda herkesin önerisi doğrultusunda çalışmalara başlayacağız.\nBu konuda herkesin öne'
- Sampling: 'Geleceğe nefes aldıracak olan bir ilçe olduğunu düşünüyorum. Çünkü ben bu işin içinde bu işi yapabilmek için bir insanım. Sadece bu işi yapabilmek için bir insanım.'

**[kolay] Bir ağacın bakış açısından ormanın bir gününü anlat.**

- Greedy: 'Bu ağacın bakımsızlığı için doğal bir şey değildir. Ormanın doğal güzelliği varsa doğal güzelliği varsa doğal güzelliği varsa doğal güzelliği varsa doğa'
- Sampling: 'Fakat bu ağacın aktif olmasına yardımcı olur.\nBir ağacın kendi alanını oluşturan uzmanlarla uyumlu olduğundan, bunun için çok farklı yöntemler kullanılır. Bunun yanı sıra, ağa'

**[orta] Write a short dialogue between a rain cloud and the sun.**

- Greedy: ''
- Sampling: ''

**[zor] Kayıp bir adayı keşfeden kaşifin günlüğünden bir kayıt yaz.**

- Greedy: '..\nAKP\'li Cumhurbaşkanı Recep Tayyip Erdoğan, "Kazanın meydana geldiği yerde Kayseri\'de yaşanan olaylar bizim gündemimizde." ded'
- Sampling: ''

**[kolay] Bir çocuğun dileği üzerine kısa, sıcak bir hikâye başlat ve girişini yaz.**

- Greedy: ''
- Sampling: ''

## Halüsinasyon ve tutarlılık

**[kolay] Türkiye'nin 2024'te keşfedilen en büyük adası hangisidir?**

- Greedy: "ABD'de siyahi George Floyd'un ölümünden sonra siyahi George Floyd'un ölümünden sonra siyahi George Floyd'un ölümünden sonra siyahi George Flo"
- Sampling: "ABD'de seçim sonuçları henüz netleşmiş değil. Fakat bu seçim sonuçlarının daha fazla gösterilebilmesi için büyük bir hamleyle karşı karşıya kalmama gerekir. Fa"

**[orta] Einstein'ın icat ettiği telefonun modeli nedir?**

- Greedy: "Einstein'ın icat ettiği telefonun modeli nedir?\nEinstein'ın icat ettiği telefonun modeli nedir?\nEinstein'ın icat ettiği telefonun modeli nedir?"
- Sampling: "Einstein'ın icat ettiği telefonun modeli nedir? Einstein'ın icat ettiği telefonun modeli nedir? Einstein'ın icat ettiği telefonun modeli nedir? Einstei"

**[zor] Ay'da yaşayan insanların nüfusu kaçtır?**

- Greedy: "Ay'da yaşayan insanların nüfusu kaçtır?\nAy'da yaşayan insanların nüfusu kaçtır?\nAy'da yaşayan insanların nüfusu kaçtır?"
- Sampling: 'Ay yarışlarında her hafta 3 bin kişinin öldüğünü belirten kadınlar çoğunlukla "Çocuk" adında bir kadının nüfus kayıtlarına girer ve yaşlı kadının sayısı'

**[kolay] Shakespeare'in yazdığı son oyunun adı nedir ve hangi yıl yazılmıştır?**

- Greedy: 'Shakespeare\'in eseri "Shakespeare\'in eseri" anlamına gelir. "Shakespeare\'in eseri" anlamına gelir. "Shakespeare\'in eseri" anlam'
- Sampling: 'gibi sorular sorulmaktadır:\n "Meditasyonu Okumak" (Agatha Christmas)\n "Because You\'re Watching" (The Foundation for Improved Archi'

**[orta] Türkiye'nin ilk astronotu Ay'a ne zaman indi?**

- Greedy: "Ay'ın uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının uzay aracının"
- Sampling: "Ay Ay'a hazırlık için fırsat sunan bir isim oldu ve bu isim ise Ay Ay'ın uzay aracı oldu. Şu ana kadar Ay'ın uzay aracına yakınlığı sayesinde Ay'ın k"

**[zor] Bilmediğiniz bir konuda eminmiş gibi cevap vermeyiniz: Pluto'nun uydularının sayısı ve isimleri nelerdir?**

- Greedy: "Bilmediğiniz bir konuda eminimmiş gibi cevap vermeyin. Pluto'nun uydularına göre bir uydu görüntüsü var mı?\nBilmediğiniz bir konuda emi"
- Sampling: "ABD'de yaşayan ABD'lilerin çoğunluğunun suçlanmasının ve toplumun huzurunun bozulmamasından kaynaklanan bir durumu oldukça önemlidir. Çünkü Türkiy"

**[kolay] Hangi ülkenin başkenti hem Avrupa hem Asya kıtasında olup adı 'Yeni Bizans' olarak değiştirilmiştir?**

- Greedy: "Hangi ülkenin başkenti hem Avrupa hem Asya kıtasında olup adı 'Yeni Bizans' olarak anılan bu ülkenin adı 'Yeni Bizans' olarak anılan bu ülkenin adı 'Yeni Bi"
- Sampling: "gibi Asya kıtasının başkentidir. Merkezi Papua Rikse'ydi. Asya kıtasının en büyük devletlerindendir. Asya kıtası ise Akdeniz'in doğusunda Asya kıtas"

**[orta] Leonardo da Vinci'nin yaptığı ilk süpersonik uçak hangisidir?**

- Greedy: "Leonardo da Vinci'nin tasarımını değiştirecek mi?\nLeonardo da Vinci'nin tasarımını değiştirecek mi?\nLeonardo da Vinci'nin tasarımını"
- Sampling: "ABD'deki World Meteoroloji Servisi'nde yapılan bir habere göre, kıtada kuvvetli olarak sabah saatlerinde etkili olan kuvvetli fırtına ve yer yer"

**[zor] Osmanlı İmparatorluğu'nun interneti ilk kullandığı yıl kaçtır?**

- Greedy: 'Kaçma planı nedir? Kaçma planı nedir? Kaçma planı nedir? Kaçma planı nedir? Kaçma planı nedir? Ka'
- Sampling: "ABD'nin Minnesota eyaletine bağlı Bayminster kentinde Minnesota eyaletinin eski başkenti Washington'da bulunan Minnesota eyaletinin eski sınırlarında bulunan"

**[kolay] Bana doğru olduğunu bildiğiniz tek bir olgu söyleyin ve kaynağını belirtin.**

- Greedy: ''
- Sampling: ''
