# EMNS: Evrimleşebilir Modüler Sinir Sistemleri, yeniden ele alındı

> 🌐 Deneylerin hepsini tarayıcında çalıştırabileceğin web sitesi: [theomgdev.github.io/EMNS/tr](https://theomgdev.github.io/EMNS/tr/)
>
> Bu dosya Türkçe özettir. Asıl belge İngilizce: [README.md](README.md) ve makale [paper/EMNS.md](paper/EMNS.md).

EMNS, her parametrenin her adımda mutasyona uğradığı ve her parametrenin kendi mutasyonlarını küçülten bir **direnç** (resistance) değeri taşıdığı, gradyansız bir ağ. Haziran 2025'teki ilk sürüm, direncin kendiliğinden evrimleşip önemli parametreleri koruyacağını iddia ediyordu. Bu ikinci sürüm o iddiayı birebir yeniden üretim, kontrol grupları, ablasyonlar ve biraz teoriyle sınıyor, fikrin ayakta kalan kısmını da koruyor.

## Kısaca sonuçlar

| Soru | Cevap |
|---|---|
| Orijinal sayılar gerçek mi? | Evet, son basamağına kadar yeniden üretildi (epoch 6986, MSE 0.004533). Ama "test seti" elle seçilmiş 3 girdiydi. 5.000 yeni girdide hata 0.022 ± 0.025 |
| Direnç hangi parametrenin önemli olduğunu öğreniyor mu? | **Hayır.** Son direnç ile başlangıç direnci arasındaki korelasyon 0.9996. Yayımlanan kodda direnç kullanıldıktan *sonra* değiştiği için seçilim onu hiç görmüyor (Önerme 1). Çıktıya hiç dokunmayan "hayalet" parametreler de en önemli parametrelerle aynı dirençte bitiyor, denenen dört varyantın hepsinde |
| EMNS ne kadar isabetli? | Evrimleşebilir aktivasyon ve toplama tabanları çıkarılınca 10 tohumun 9'unda daha iyi (0.0060). En iyi gradyansız yöntem sade bir tanh ağında klasik (1+1)-ES: 0.0038, Adam ile başa baş |
| Direnç eski bilgiyi koruyabilir mi? | Ancak biri onun yerine önemi ölçerse. Eğrilikten türetilen direnç unutmayı azaltıyor (8 tohumun 7'si, p = 0.04); karıştırılmış direnç işe yaramıyor; EWC tarzı çapa ise durumu kötüleştiriyor |
| GPU ölçeklemeyi kurtarır mı? | Her değerlendirmeyi ucuzlatır ama sadece mutasyonla öğrenen bir yöntem iyi koşullu bir problemde bile **15.3·d** değerlendirme istiyor; gradyan yöntemleri boyuttan bağımsız sabit adım sayısıyla bitiriyor |

Ayakta kalan fikir: **direnç, önemi saklamak için iyi bir kap, önemi keşfetmek için kötü bir yol.**

## Çalıştırma

```bash
pip install -r requirements.txt
python -m pytest -q
bash reproduce.sh   # 4 çekirdekli CPU'da yaklaşık 40 dakika, GPU gerekmez
```

Tüm sayılar `results/` altındaki JSON dosyalarından, tüm grafikler `figures/` altından gelir. İlk sürüm `archive/` klasöründe duruyor.

## Sorular, fikirler, tekrar üretimler

Soru sormak, fikir paylaşmak ya da kendi sonuçlarını göstermek için [Tartışmalar](https://github.com/theomgdev/EMNS/discussions) sayfası açık; Türkçe yazabilirsin. Hata bildirimleri ve makaledeki düzeltmeler [issues](https://github.com/theomgdev/EMNS/issues) kısmına. En çok neyin işe yaradığı [CONTRIBUTING.md](CONTRIBUTING.md) dosyasında.
