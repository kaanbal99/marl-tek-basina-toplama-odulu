# Deney ve Analiz Protokolü

Sürüm 2, 23 Aralık 2026. Tüm deneyler bu sürümle baştan çalıştırılmıştır.
Bu dosyadaki karar kuralları sonuçlar görüldükten sonra değiştirilmemiştir. Sonradan eklenen her analiz
raporda "keşifsel" olarak etiketlenir.

## 1. Bağımsız değişken
Tek başına toplama ödülü r_s (R_c = 1 sabit). κ ve P parametreleri kullanılmaz; eski on (κ, P) ayarı
sekiz benzersiz r_s değerine indirgenir.

- Ana ızgara (8 değer): 1, 0.75, 0.625, 0.5, 0.25, 0, -0.125, -0.5
- Sıfır çevresi (8 değer): -0.10, -0.05, -0.025, -0.01, 0.01, 0.025, 0.05, 0.10
- Toplam 16 r_s değeri.

## 2. Tohumlar ve koşular
- Her (algoritma, r_s) için 20 bağımsız eğitim koşusu; tohum listesi 1000–1019.
- Aynı tohum indeksi her algoritmada aynı ajan ağı başlangıç ağırlıklarını ve aynı değerlendirme
  bölümlerini kullanır. Eğitim ortamı ve keşif akışları da aynı tohumdan türetilir, ancak politikalar
  farklılaştıkça eğitim yörüngeleri ayrışır.
- Tüm koşular toplu uygulama (bmarl.py) ile sıfırdan yapılır. İlk uygulamanın beş tohumluk sonuçları
  birleştirilmez; yalnızca uygulama tutarlılık kontrolü olarak raporlanır.

## 3. Sabit eğitim protokolü
- 200 000 ortam adımı (kopya başına; 8 paralel ortam), double DQN, deneyim tekrarı 50 000, mini-yığın 64,
  Adam (lr 5e-4), γ = 0.95, hedef ağ her 200 güncellemede kopyalanır, gradyan normu 10'da kırpılır,
  güncellemeler 1000 geçişten sonra başlar.
- ε-açgözlü: ε, eğitimin ilk %30'unda 1.0'dan 0.05'e doğrusal azalır, sonra 0.05'te kalır.
- Öğrenme eğrisi: her 10 000 adımda 40 bölümlük açgözlü (ε = 0) değerlendirme.
- Son değerlendirme: eğitim bitiminde, eğitimden bağımsız tohum akışıyla üretilmiş 200 bölüm, açgözlü politika.

## 4. Ek deneyler
- E2 Uzatılmış eğitim: tüm koşuların çöktüğü r_s ≤ −0.10 düzeyleri dışındaki 13 düzeyde 500 000 adım; r_s = 0'da ayrıca 1 000 000 adım (ε takvimi bütçeye göre ölçeklenir), 3 algoritma × 20 tohum.
- E3 Kısıtlı gözlem: görüş yarıçapı 2 (Chebyshev); r_s ∈ {1, 0.25, 0}; 3 algoritma × 20 tohum.
  QMIX'in karıştırıcısı tam küresel durumu kullanmaya devam eder (CTDE).
- E4 Öğrenme oranı duyarlılığı: lr ∈ {2.5e-4, 1e-3}; r_s ∈ {1, 0.25, 0}; 3 algoritma × 10 tohum (1000–1009).
- E5 IQL kayıp ölçeği: ajanlar üzerinden toplam alınan IQL kaybı; r_s ∈ {1, 0.25, 0}; 20 tohum.
- E6 Kontrol görevleri: (a) tırmanma oyunu, (b) cezasız koordinasyon oyunu
  diag(10, 5, 2.5); 3 algoritma × 20 tohum, 20 000 güncelleme. Ödüller tablo içindeki en büyük mutlak değere bölünür,
  sonuçlar özgün ölçekte raporlanır.
- E7 Kural tabanlı referans: koordineli ve bireysel sezgisel politikalar, son değerlendirme bölümlerinde.

## 5. İstatistik
- Örneklem birimi: bağımsız eğitim koşusu (n = 20). Bölümler örneklem birimi değildir.
- Birincil ölçüt: son değerlendirmede ortalama getiri.
- Tanımlayıcılar: ortalama, standart sapma, medyan, ortalama için yüzdelik bootstrap %95 GA (10 000 örneklem).
- Birincil test: iki yönlü permütasyon testi (ortalama farkı, 100 000 Monte Carlo permütasyonu, eşleştirmesiz).
  Gerekçe: ortak başlangıç ağırlıkları ve değerlendirme bölümleri ilk güncellemeden sonra anlamlı bir eşleşme
  üretmez; bu varsayım koşu düzeyindeki algoritmalar arası Spearman korelasyonuyla kontrol edilir. Eşleştirilmiş
  işaret çevirme testi duyarlılık analizi olarak raporlanır.
- Etki büyüklüğü: Hedges g (bootstrap %95 GA).
- Anlamlılık düzeyi α = 0.05; karar Holm–Bonferroni ile düzeltilmiş permütasyon p değerine göre verilir.
  Bootstrap GA ile permütasyon kararı çelişirse permütasyon kararı esastır; GA tanımlayıcıdır.
- Hipotez aileleri: F1 = sabit bütçede 16 r_s × 3 algoritma çifti (48 test). F2 = uzatılmış eğitim
  (500 bin adımda 13 r_s × 3 çift ve 1 milyon adımda 3 çift; 42 test). F3 = kısıtlı gözlem (3 r_s × 3 çift). F4 = gözlem yapısının etkisi (3 r_s × 3 algoritma).
  E4–E5 tanımlayıcıdır. Holm her aile içinde ayrı uygulanır.
- Eşdeğerlik: TOST, eşdeğerlik sınırı Δ = 0.25 getiri (en yüksek getirinin yaklaşık %8'i); 90% bootstrap
  GA tamamen (−Δ, Δ) içindeyse "pratik olarak eşdeğer" denir. Eşdeğerlik iddiası yalnızca bu ölçütle yapılır.
- Çöküş tanımı: son değerlendirmede bölüm başına başarılı toplama < 0.1 (hedeflerin %3.3'ünden azı).
  Çöküş oranı Wilson %95 GA ile raporlanır; algoritma başına çöküş eşiği, çöküş oranının r_s'ye karşı
  lojistik uyumunda %50 noktası olarak tahmin edilir (keşifsel).
- Tanımsız oranlar: hiç toplama olmayan koşularda koordinasyon oranı ve katkı dengesizliği N/A'dır; bu koşular
  ilgili ölçütün ortalamasından çıkarılır ve tablolarda tanımlı koşu sayısı (k/20) verilir.

## 6. Araştırma soruları (keşifsel)
- AS1: r_s, IQL, VDN ve QMIX'in son getirisini nasıl etkiler?
- AS2: r_s, koordineli/bireysel toplama dağılımını ve ajan davranışını nasıl etkiler?
- AS3: Performans çöküşü hangi r_s aralığında başlar ve algoritmalar arasında fark var mı?
- AS4: Sonuçlar eğitim bütçesine, gözlem yapısına ve öğrenme oranına ne kadar duyarlıdır?


## 7. Sürüm notu
Sürüm 1'e göre tek değişiklik E2'nin kapsamıdır. Ön çalıştırmada 200 000 adım sonunda öğrenme eğrilerinin
r_s ≥ −0.05 düzeylerinin çoğunda yükselmeye devam ettiği görüldüğünden, uzatılmış eğitim bu düzeylerin tamamına
genişletilmiştir. Analiz kuralları, anlamlılık düzeyi, testler ve hipotez aileleri değiştirilmemiştir.
