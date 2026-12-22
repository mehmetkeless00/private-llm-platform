# Yerel insan incelemesi

Bu çalışma kaynaktaki metnin yanıtı destekleyip desteklemediğini ölçer. Güncel hukuk
veya sağlık önerisi vermeyi amaçlamaz. İnceleme sırasında yalnızca gösterilen sayfaya
ve soruya bakın. Diğer kişilerin kararlarına, eski model puanlarına ve otomatik
doğrulayıcının sonuçlarına inceleme bitene kadar bakmayın.

## Başlangıç

Depo kökünden mevcut Python ortamıyla çalışın. Kaynaklar yerel `data/raw` dizininde
olmalı. Uygulama ağ bağlantısı, model veya Docker kullanmaz. PDF metinlerinin
çıkarılması birkaç saniye sürebilir.

```bash
cd 03-rag-service
.venv/bin/python scripts/human_review.py check
.venv/bin/python scripts/human_review.py review r1
```

`r1` yerine kişisel bilgi içermeyen küçük harfli bir takma ad seçebilirsiniz.
Araç kaynak sayfasını, soruyu ve aday yanıtı gösterir. Sayfa sırası karıştırılır.
Her beş soruda da `o` doğru, `i` sorun var, `n` uygulanamaz ve `u` belirsiz demektir.

| Alan | Kontrol |
|---|---|
| Atıf doğruluğu | Numaralar geçerli mi ve atıf ilgili iddiayı destekliyor mu? |
| Desteksiz iddialar | Her iddia için sayfada destek var mı? İzin, zorunluluk ve koşullara dikkat edin. |
| Sayısal doğruluk | Kişi, miktar, sınır, birim, dönem ve tarih doğru mu? Sayı yoksa `n` seçin. |
| Eksik kanıt | Her doğrulanabilir iddiada gerekli kaynak ve bağlam var mı? Soru kanıt sayılmaz. |
| Çelişki | Kaynak ile yanıt birbiriyle uyumlu mu? Açık çelişki varsa `i` seçin. |

Kanıtın sessiz kalması ile tersini söylemesini ayırın. Bir iddianın desteklenmemesi
tek başına açık bir çelişki değildir. Genel karar olarak tamamı destekliyse `s`,
bir sorun varsa `r`, karar veremiyorsanız `u` girin. Gerekçeye sorunlu iddiayı ve
ilgili kısa kaynak ifadesini yazın. Yalnızca bizzat incelediyseniz `yes` yazarak
kaydedin. Her karar ayrı kaydedilir. `q` ile çıkıp aynı komutla devam edebilirsiniz.
Aynı takma adla eşzamanlı iki oturum açmayın.

## İkinci inceleme ve dışa aktarma

İkinci kişi, diğerinin kayıtlarını görmeden farklı bir takma adla çalışmalı.
Her kişi kendi `outputs/review-TAKMAAD.jsonl` dosyasını oluşturur. Ayrı makinelerde
çalışıldıysa özet için iki dosyayı aynı `outputs/` klasörüne koyun. Bu dizin Git ve
Docker bağlamından hariç tutulur. Tek kişi için `report r1` yeterlidir.

```bash
.venv/bin/python scripts/human_review.py review r2
.venv/bin/python scripts/human_review.py report r1 r2
(set -C; .venv/bin/python scripts/human_review.py report r1 r2 > outputs/rapor-01.json)
```

`reviewed` en az bir kararı olan vaka sayısı, `votes` toplam kişi kararı,
`overlap` birden fazla kişi tarafından incelenen vaka sayısıdır. `disagreements`
alanında vaka kimliğine göre farklı karar verilen boyutlar listelenir. Kayıtları
değiştirmeden farkları ayrı bir oturumda tartışın. `agreed_scores` yalnızca en az
iki farklı takma adın tüm boyutlarda ve genel kararda uzlaştığı, belirsizlik
içermeyen vakaları değerlendirir. Uygun vaka yoksa değer `null` kalır.
Pozitif sınıf inceleme gerektiren yanıttır. Bu seçilmiş örneklerdeki performansın
yanında örtüşme ve anlaşmazlık sayılarını da raporlayın. Takma adlar ve inceleme
beyanı bağımsız kimlik doğrulaması sağlamaz.

## Veri ayrımı ve sınırlamalar

- `public_prompt_ai` grubunda 50 yeni soru ve aday yanıt AI tarafından hazırlanmıştır.
  Sorular eski soru ve geliştirme kümeleriyle birebir eşleşmez. Kaynak sayfaları
  eski referans ve kayıtlı atıf sayfaları dışından seçilmiştir. Konular ve belgeler
  kısmen ortak olabilir. Her örnekte bir sayfa vardır. Bu grup kaynaklar arasındaki
  çelişkileri ölçmez.
- `historical_pages` grubu `results/answers_hybrid-region-k4.json` dosyasından,
  tek bir kaynak sayfası kaydedilmiş ve yalnızca [1] atfı olan, sayfası tekrarlanmayan
  ilk 20 uygun Llama yanıtını içerir. Tarihsel sorular daha önce kullanılmıştır.
  Tam kaynak parçası ve sırası saklanmadığından yalnızca sayfa desteği incelenir.
  HTML belgelerinde sayfa bir başlık bölümünü ifade eder.
- Kaynak dosyalarının ve her soru, yanıt, kaynak metni birleşiminin SHA-256 özetleri
  denetlenir. Kayıtlar insan etiketi içermez. Eski AI puanları içeri alınmaz.
- Bu grupları ayrı raporlayın. Yeni kuralları bu örneklere göre ayarlamayın.
  Ayarlamada kullanılan örnekleri geliştirme kümesine taşıyıp değerlendirme için yeni
  örnekler ayırın. Uygulama dizinine, model istemlerine veya otomatik regresyon
  testlerine inceleme verisi eklemeyin.
