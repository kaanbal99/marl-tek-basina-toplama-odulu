# Tek başına toplama ödülü ve IQL / VDN / QMIX — kod ve ham veriler

Bu depo, "Tek Başına Toplama Ödülünün Bağımsız ve Değer Ayrıştırmalı Çok Ajanlı Pekiştirmeli Öğrenme
Yöntemlerine Etkisi: Kontrollü Bir Deneysel Çalışma" makalesindeki tüm deneylerin kodunu, protokolünü ve
ham sonuçlarını içerir.

## İçerik

| Dosya | Açıklama |
|---|---|
| `PROTOKOL.md` | Ek deneylerden önce sabitlenen deney ve istatistik protokolü |
| `bmarl.py` | Koordinasyon ızgarası ortamı, IQL / VDN / QMIX, değerlendirme, kural tabanlı referans, matris oyunları |
| `run_all.py` | E1–E7 deneylerini çalıştırır, sonuçları `results/*.json` olarak yazar |
| `analysis.py` | Protokoldeki istatistiksel analiz (bootstrap, permütasyon, Holm, Hedges g, TOST, çöküş eşiği) |
| `export_summary.py` | Analiz çıktılarından şekil verisini (data/) hazırlar |
| `make_tables.py` | Makaledeki sonuç tablolarını (tables/*.md) üretir |
| `run_log.txt` | Toplu işlerin çalışma günlüğü |
| `tables/`, `data/`, `sekil*.png` | Üretilen tablolar, şekil verisi ve şekiller |
| `make_figures.py` | Makaledeki şekilleri (Şekil 2–6) üretir: `python make_figures.py data .` |
| `results/` | Her toplu işin ham sonucu (son değerlendirme ölçütleri ve öğrenme eğrileri, koşu başına) |
| `results/analysis/` | Analiz tabloları (CSV) |
| `ENV.txt` | Kullanılan Python ve kütüphane sürümleri |

## Yeniden üretme

```
pip install numpy pandas torch matplotlib
python run_all.py          # 4 çekirdekli CPU sanal makinede yaklaşık 6,1 saat (21.967 s)
python analysis.py
python make_tables.py      # tables/ altındaki Markdown tablolar
python export_summary.py   # data/ altına şekil verisi
python make_figures.py data .
```

## Çalışma ortamı

Tüm deneyler yazarın kişisel bilgisayarında, dört çekirdekli bir sanal makinede (GPU yok) 126 toplu iş olarak çalıştırılmıştır. Sürümler `ENV.txt` dosyasındadır.

## Tohumlar

Her deney koşulunda 20 bağımsız koşu yapılır; tohum listesi 1000–1019'dur (E4'te 1000–1009).
Her tohum `numpy.random.SeedSequence(tohum).spawn(5)` ile beş bağımsız akışa bölünür:
0 eğitim ortamı, 1 keşif, 2 mini yığın örneklemesi, 3 öğrenme eğrisi değerlendirmesi, 4 son değerlendirme.
Ajan ağı başlangıç ağırlıkları `torch.Generator().manual_seed(tohum)`, QMIX karıştırıcısı
`manual_seed(10000 + tohum)` ile üretilir.

## Ham sonuç biçimi

Her `results/E*_*.json` dosyası bir toplu işi içerir: `method`, `rs` (koşu başına), `seeds`, `steps`, `lr`,
`view`, `iql_sum`, `curve` (her 10.000 adımda 40 bölümlük değerlendirme; koşu başına getiri, başarılı ve
koordineli toplama) ve `final` (200 bölümlük son değerlendirme; koşu başına tüm ölçütler). Tanımsız oranlar
`null` (N/A) olarak kaydedilmiştir.

## Lisans

Kod MIT lisansıyla, veriler CC BY 4.0 lisansıyla paylaşılmaktadır.
