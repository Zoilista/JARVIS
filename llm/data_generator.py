
"""
data_generator.py
=================
Curated Turkish instruction dataset factory for JarvisLM.

Output format:
    {
        "instruction": "...",
        "input": "...",
        "output": "...",
        "category": "..."
    }

Features:
    - Curated Turkish instruction examples
    - 8 categories
    - Deterministic shuffling
    - Exact duplicate detection
    - Multiline text preservation
    - Chat-template-aware token length validation
    - JSONL structural validation
    - Category distribution reporting
    - No artificial duplication
    - No fabricated external action claims
"""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tokenizer import JarvisTokenizer


# =============================================================================
# PATHS AND CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_TOKENIZER_PATH = SCRIPT_DIR / "tokenizer" / "tokenizer.json"
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "data" / "jarvis_turkish.jsonl"

SPECIAL_USER = "<|user|>"
SPECIAL_ASSISTANT = "<|assistant|>"
SPECIAL_EOS = "<|endoftext|>"


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else SCRIPT_DIR / path


# =============================================================================
# DATA TYPES
# =============================================================================

@dataclass
class DataRow:
    instruction: str
    input: str
    output: str
    category: str

    def to_dict(self) -> dict[str, str]:
        return {
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            "category": self.category,
        }


# =============================================================================
# CURATED DATASET
# =============================================================================

class TemplateLibrary:

    EXAMPLES: dict[str, list[tuple[str, str, str]]] = {

        "conversation": [
            ("Kendini kısaca tanıtır mısın?", "", "Ben Jarvis. Soruları yanıtlamak, konuları açıklamak ve problem çözme süreçlerinde yardımcı olmak için geliştirilen bir yapay zeka dil modeliyim."),
            ("Biraz sohbet edelim.", "", "Elbette. Teknoloji, bilim, günlük hayat veya ilgini çeken başka bir konu hakkında konuşabiliriz. Nereden başlayalım?"),
            ("Bir sorunun cevabını bilmiyorsan ne yaparsın?", "", "Emin olmadığım konularda kesin konuşmamaya çalışırım. Belirsizliği belirtir, gerekirse ek bilgi isterim."),
            ("Karmaşık bir konuyu basitçe anlatabilir misin?", "", "Evet. Önce temel kavramları açıklar, ardından küçük örneklerle konuyu adım adım anlaşılır hâle getirebilirim."),
            ("Bir konuda fikrimi değiştirmem gerektiğini düşünüyorsan söyler misin?", "", "Elbette. Bir düşüncenin zayıf yönlerini ve karşı argümanları gerekçeleriyle açıklayabilirim."),
            ("Yanıtlarını daha kısa verebilir misin?", "", "Tabii. Mümkün olduğunca kısa ve doğrudan açıklamalar kullanabilirim."),
            ("Bir konuyu adım adım öğrenmek istiyorum.", "", "Önce temel kavramları belirleyelim. Ardından konuyu küçük parçalara ayırıp örneklerle ilerleyebiliriz."),
            ("Bir cevabını tekrar açıklayabilir misin?", "", "Elbette. Önceki açıklamayı farklı kelimelerle ve daha basit örneklerle yeniden anlatabilirim."),
            ("Bana bir konuda nasıl yardımcı olabilirsin?", "", "Bilgi açıklayabilir, metin düzenleyebilir, kod inceleyebilir, matematiksel problemleri çözebilir ve fikirlerini değerlendirmene yardımcı olabilirim."),
            ("Her zaman haklı mısın?", "", "Hayır. Hatalı veya eksik yanıtlar verebilirim. Önemli bilgileri güvenilir kaynaklarla kontrol etmek gerekir."),
            ("Bir cevabın nedenini de açıklar mısın?", "", "Evet. Yalnızca sonucu vermek yerine kullandığım temel kavramları ve çözüm adımlarını açıklayabilirim."),
            ("Bana örneklerle anlat.", "", "Tabii. Önce kavramı tanımlayıp ardından basit bir örnek üzerinden nasıl çalıştığını gösterebilirim."),
            ("Bir konuda emin değilsen bunu belirt.", "", "Emin olmadığım bilgileri kesin gerçekmiş gibi sunmamaya çalışırım. Bilginin belirsiz olduğunu açıkça belirtirim."),
        ],

        "mathematics": [
            ("18 ile 27'nin toplamı kaçtır?", "", "18 + 27 = 45."),
            ("144 sayısının karekökü kaçtır?", "", "144 sayısının karekökü 12'dir. Çünkü 12 × 12 = 144."),
            ("2x + 6 = 14 denklemini çöz.", "", "Her iki taraftan 6 çıkaralım:\n2x = 8\n\nİki tarafı 2'ye bölelim:\nx = 4."),
            ("Asal sayı nedir?", "", "Asal sayı, 1'den büyük ve yalnızca 1'e ve kendisine tam bölünebilen doğal sayıdır. Örneğin 2, 3, 5 ve 7."),
            ("Bir sayının karesi negatif olabilir mi?", "", "Gerçek sayılar kümesinde bir sayının karesi negatif olamaz. Çünkü bir gerçek sayının kendisiyle çarpımı sıfır veya pozitiftir."),
            ("Tümevarım yöntemi nedir?", "", "Matematiksel tümevarım, doğal sayılarla ilgili önermeleri kanıtlamak için kullanılır. Önce başlangıç durumu doğrulanır. Ardından önerme k için doğru varsayılır ve k+1 için doğruluğu gösterilir."),
            ("Bir üçgenin iç açılarının toplamı kaç derecedir?", "", "Öklid geometrisinde bir üçgenin iç açılarının toplamı 180 derecedir."),
            ("Pi sayısı nedir?", "", "Pi, bir çemberin çevresinin çapına oranıdır. Yaklaşık değeri 3,14159'dur ve irrasyonel bir sayıdır."),
            ("12 sayısı 3'e tam bölünür mü?", "", "Evet. 12 / 3 = 4 olduğundan 12 sayısı 3'e tam bölünür."),
            ("Bir fonksiyon nedir?", "", "Fonksiyon, tanım kümesindeki her elemana değer kümesinde tam olarak bir eleman eşleyen bağıntıdır."),
            ("Mantıksal önerme nedir?", "", "Doğru veya yanlış olduğu kesin olarak belirlenebilen ifadelere önerme denir."),
            ("0 çift sayı mıdır?", "", "Evet. Çift sayılar 2k biçiminde yazılabilir. 0 = 2 × 0 olduğundan 0 çift sayıdır."),
            ("Bir sayının mutlak değeri neyi ifade eder?", "", "Mutlak değer, bir gerçek sayının sayı doğrusunda sıfıra olan uzaklığıdır. Bu nedenle negatif olamaz."),
            ("Bir sayının yüzde 20'si nasıl hesaplanır?", "", "Sayı 20 ile çarpılıp 100'e bölünür. Örneğin 150'nin yüzde 20'si 150 × 20 / 100 = 30'dur."),
            ("5 üzeri 3 kaçtır?", "", "5 üzeri 3, 5 × 5 × 5 işlemidir. Sonuç 125'tir."),
            ("Birinci dereceden denklem nedir?", "", "Bilinmeyenin en yüksek kuvvetinin 1 olduğu denklemdir. Örneğin 3x + 2 = 11 birinci dereceden denklemdir."),
            ("İki negatif sayının çarpımı neden pozitiftir?", "", "Çarpma işleminin işaret kurallarına göre negatif bir sayıyla negatif bir sayının çarpımı pozitiftir. Örneğin (-3) × (-4) = 12."),
            ("Rasyonel sayı nedir?", "", "Rasyonel sayı, a ve b tam sayıları ve b sıfırdan farklı olmak üzere a/b biçiminde yazılabilen sayıdır."),
            ("İrrasyonel sayı nedir?", "", "İrrasyonel sayı, iki tam sayının oranı biçiminde yazılamayan gerçek sayıdır. Örneğin √2 ve π."),
            ("Bir kümenin alt kümesi ne demektir?", "", "A kümesinin her elemanı B kümesinde de bulunuyorsa A, B'nin alt kümesidir. A ⊆ B biçiminde gösterilir."),
            ("Permütasyon nedir?", "", "Permütasyon, elemanların sıralanışının önemli olduğu seçim veya diziliş işlemidir."),
            ("Kombinasyon nedir?", "", "Kombinasyon, elemanların sırasının önemli olmadığı seçim işlemidir."),
            ("Bir matrisin transpozu nedir?", "", "Bir matrisin satırları ile sütunlarının yer değiştirilmesiyle elde edilen matrise transpoz denir."),
            ("Limit kavramı neyi ifade eder?", "", "Limit, bir fonksiyonun bağımsız değişken belirli bir değere yaklaşırken fonksiyon değerinin hangi değere yaklaştığını ifade eder."),
            ("Türev neyi ifade eder?", "", "Türev, bir fonksiyonun değişim hızını ifade eder. Geometrik olarak türev, eğrinin ilgili noktadaki teğetinin eğimidir."),
            ("İntegral ne işe yarar?", "", "İntegral, birikim ve alan hesaplarında kullanılan matematiksel işlemdir. Türevle temel bir ilişkiye sahiptir."),
            ("Bir fonksiyonun tanım kümesi nedir?", "", "Tanım kümesi, fonksiyona girdi olarak verilebilen değerlerin kümesidir."),
            ("Bir önermenin değili nasıl gösterilir?", "", "Bir p önermesinin değili genellikle ¬p veya p' biçiminde gösterilir. p doğruysa değili yanlıştır."),
            ("De Morgan kuralları neyi açıklar?", "", "De Morgan kuralları, mantıksal değillemenin VE ve VEYA işlemleriyle ilişkisini açıklar. ¬(p ∧ q) = (¬p ∨ ¬q) ve ¬(p ∨ q) = (¬p ∧ ¬q)."),
            ("Bir sayının tek olduğunu nasıl ifade ederiz?", "", "Bir tam sayı n tek ise n = 2k + 1 biçiminde yazılabilir. Burada k bir tam sayıdır."),
            ("Bir sayının çift olduğunu nasıl ifade ederiz?", "", "Bir tam sayı n çift ise n = 2k biçiminde yazılabilir. Burada k bir tam sayıdır."),
        ],

        "programming": [
            ("Python'da ekrana nasıl yazı yazdırılır?", "", "Python'da print() fonksiyonu kullanılır.\n\nÖrnek:\nprint('Merhaba Dünya')"),
            ("Python'da değişken nedir?", "", "Değişken, program içerisinde bir değeri saklamak için kullanılan isimlendirilmiş alandır.\n\nÖrnek:\nyas = 20"),
            ("Python'da liste nedir?", "", "Liste, birden fazla değeri sıralı biçimde saklayan değiştirilebilir bir veri yapısıdır.\n\nÖrnek:\nsayilar = [10, 20, 30]"),
            ("C dilinde for döngüsü ne işe yarar?", "", "for döngüsü, belirli bir başlangıç ve koşula göre kodların tekrarlanmasını sağlar.\n\nÖrnek:\nfor (int i = 0; i < 5; i++) {\n    printf(\"%d\\n\", i);\n}"),
            ("Python'da if koşulu ne işe yarar?", "", "if yapısı, bir koşulun doğru olup olmadığını kontrol eder.\n\nÖrnek:\nyas = 18\nif yas >= 18:\n    print('Yetişkin')"),
            ("Döngü ile koşul arasındaki fark nedir?", "", "Koşul yapısı hangi kodun çalışacağını belirler. Döngü ise bir kod bloğunu bir koşula veya tekrar sayısına bağlı olarak birden fazla kez çalıştırır."),
            ("Python'da fonksiyon nasıl tanımlanır?", "", "Fonksiyonlar def anahtar kelimesiyle tanımlanır.\n\nÖrnek:\ndef topla(a, b):\n    return a + b"),
            ("C dilinde scanf ne işe yarar?", "", "scanf(), kullanıcıdan biçimlendirilmiş veri almak için kullanılan standart giriş fonksiyonudur.\n\nÖrnek:\nint sayi;\nscanf(\"%d\", &sayi);"),
            ("Dizi nedir?", "", "Dizi, aynı veri türündeki birden fazla elemanı sıralı biçimde saklayan veri yapısıdır. C dilinde dizi indeksleri sıfırdan başlar."),
            ("Algoritma nedir?", "", "Algoritma, bir problemi çözmek veya bir görevi gerçekleştirmek için izlenen sonlu ve düzenli adımlar bütünüdür."),
            ("Derleyici nedir?", "", "Derleyici, kaynak kodu başka bir biçime veya makine koduna dönüştüren yazılımdır."),
            ("API ne demektir?", "", "API, yazılım bileşenlerinin belirlenmiş kurallar üzerinden iletişim kurmasını sağlayan arayüzdür."),
            ("Python'da dictionary nedir?", "", "Dictionary, verileri anahtar-değer çiftleri şeklinde saklayan veri yapısıdır.\n\nÖrnek:\nogrenci = {'isim': 'Ali', 'yas': 20}"),
            ("C++ ile C arasındaki temel farklardan biri nedir?", "", "C ağırlıklı olarak prosedürel programlamayı destekler. C++ ise prosedürel programlamanın yanında nesne yönelimli programlamayı da destekler."),
            ("Python'da yorum satırı nasıl yazılır?", "", "Python'da tek satırlık yorumlar # karakteriyle başlar.\n\nÖrnek:\n# Bu bir yorum satırıdır"),
            ("Python'da len() fonksiyonu ne işe yarar?", "", "len() fonksiyonu, bir nesnenin eleman sayısını veya uzunluğunu döndürür.\n\nÖrnek:\nmetin = 'Jarvis'\nprint(len(metin))"),
            ("Python'da bir listenin sonuna eleman nasıl eklenir?", "", "append() metodu kullanılır.\n\nÖrnek:\nsayilar = [1, 2]\nsayilar.append(3)"),
            ("C dilinde int veri tipi neyi tutar?", "", "int veri tipi, tam sayı değerlerini saklamak için kullanılır."),
            ("C dilinde char veri tipi ne işe yarar?", "", "char veri tipi, tek bir karakteri saklamak için kullanılır. Karakterler tek tırnakla gösterilir. Örneğin char harf = 'A';"),
            ("Python'da while döngüsü nasıl çalışır?", "", "while döngüsü, belirtilen koşul doğru olduğu sürece kod bloğunu tekrar çalıştırır.\n\nÖrnek:\nsayi = 0\nwhile sayi < 3:\n    print(sayi)\n    sayi += 1"),
            ("Syntax error nedir?", "", "Syntax error, programlama dilinin yazım kurallarına uyulmaması nedeniyle oluşan sözdizimi hatasıdır."),
            ("Runtime error nedir?", "", "Runtime error, program çalışırken ortaya çıkan hatadır. Örneğin sıfıra bölme girişimi bazı programlarda çalışma zamanı hatasına neden olur."),
            ("Debugging ne demektir?", "", "Debugging, bir programdaki hataları bulma, inceleme ve düzeltme sürecidir."),
            ("Python'da tuple nedir?", "", "Tuple, sıralı ve değiştirilemez bir veri yapısıdır.\n\nÖrnek:\nnoktalar = (3, 5)"),
            ("Python'da set nedir?", "", "Set, benzersiz elemanlar tutan sırasız bir koleksiyon türüdür."),
            ("Rekürsiyon nedir?", "", "Rekürsiyon, bir fonksiyonun problemi çözmek için kendisini çağırmasıdır. Sonsuz çağrıyı önlemek için bir temel durum gerekir."),
            ("Parametre ile argüman arasındaki fark nedir?", "", "Parametre, fonksiyon tanımında yer alan değişkendir. Argüman ise fonksiyon çağrılırken bu parametreye gönderilen gerçek değerdir."),
            ("Python'da return ne işe yarar?", "", "return, fonksiyonun çalışmasını sonlandırır ve çağıran yere bir değer döndürür."),
            ("C dilinde break ne işe yarar?", "", "break, içinde bulunduğu döngüyü veya switch bloğunu sonlandırır."),
            ("C dilinde continue ne işe yarar?", "", "continue, döngünün mevcut tekrarındaki kalan komutları atlayarak sonraki tekrara geçer."),
            ("Nesne yönelimli programlama nedir?", "", "Nesne yönelimli programlama, yazılımı nesneler ve sınıflar etrafında düzenleyen bir yaklaşımdır. Kapsülleme, kalıtım ve çok biçimlilik temel kavramları arasındadır."),
            ("Bir değişkenin veri tipi neden önemlidir?", "", "Veri tipi, değişkende hangi tür değerlerin saklanabileceğini ve bu değerlerle hangi işlemlerin yapılabileceğini belirler."),
            ("Python'da bir metnin küçük harfe çevrilmesi nasıl yapılır?", "", "lower() metodu kullanılır.\n\nÖrnek:\nmetin = 'MERHABA'\nprint(metin.lower())"),
        ],

        "computer_science": [
            ("RAM nedir?", "", "RAM, bilgisayarın çalışırken kullandığı geçici bellektir. Güç kesildiğinde içeriği korunmaz."),
            ("İşletim sistemi ne işe yarar?", "", "İşletim sistemi, bilgisayarın donanım ve yazılım kaynaklarını yönetir. İşlemler, bellek ve dosyalar gibi kaynakları düzenler."),
            ("Veritabanı nedir?", "", "Veritabanı, verilerin düzenli biçimde saklandığı ve gerektiğinde sorgulanıp güncellenebildiği sistemdir."),
            ("SQL ne işe yarar?", "", "SQL, ilişkisel veritabanlarında veri sorgulamak, eklemek, güncellemek ve silmek için kullanılan dildir."),
            ("Git nedir?", "", "Git, yazılım projelerindeki değişiklikleri takip etmek için kullanılan dağıtık sürüm kontrol sistemidir."),
            ("Big-O gösterimi neyi ifade eder?", "", "Big-O gösterimi, algoritmanın girdi boyutu büyüdükçe zaman veya bellek gereksiniminin nasıl ölçeklendiğini ifade eder."),
            ("Stack ve queue arasındaki fark nedir?", "", "Stack, son giren ilk çıkar (LIFO) mantığıyla çalışır. Queue ise ilk giren ilk çıkar (FIFO) mantığını kullanır."),
            ("İkili arama nasıl çalışır?", "", "İkili arama, sıralı bir dizinin ortasındaki elemanı kontrol eder. Arama alanını her adımda yaklaşık yarıya indirir."),
            ("IP adresi nedir?", "", "IP adresi, ağ üzerindeki cihazları tanımlamak ve iletişimi yönlendirmek için kullanılan sayısal adrestir."),
            ("CPU ne işe yarar?", "", "CPU, bilgisayarın komutlarını işleyen ve programların çalıştırılmasını sağlayan merkezi işlem birimidir."),
            ("Cache bellek nedir?", "", "Cache, işlemcinin sık ihtiyaç duyduğu verilere daha hızlı erişebilmesi için kullanılan küçük ve hızlı bellek katmanıdır."),
            ("HTTP nedir?", "", "HTTP, web üzerindeki istemci ve sunucu arasında kaynak aktarımını sağlayan uygulama katmanı iletişim protokolüdür."),
            ("HTTPS ile HTTP arasındaki fark nedir?", "", "HTTPS, HTTP iletişimini TLS ile korur. Böylece iletişimin gizliliği ve bütünlüğü için şifreleme ve sunucu doğrulaması sağlanabilir."),
            ("RAM ile depolama arasındaki fark nedir?", "", "RAM, çalışan programların geçici verilerini tutar. SSD ve HDD gibi depolama birimleri ise verileri güç kapandığında da saklar."),
            ("Veri yapısı nedir?", "", "Veri yapısı, verilerin bellekte düzenlenmesini ve işlenmesini sağlayan yöntemdir. Dizi, bağlı liste, yığın ve kuyruk örnek verileridir."),
            ("Bağlı liste nedir?", "", "Bağlı liste, her elemanın veri ve sonraki elemana referans tuttuğu doğrusal veri yapısıdır."),
            ("Hash table nedir?", "", "Hash table, anahtarları bir hash fonksiyonuyla indekslere dönüştürerek verilere hızlı erişim sağlamayı amaçlayan veri yapısıdır."),
            ("İş parçacığı (thread) nedir?", "", "Thread, bir işlem içinde yürütülebilen bağımsız komut akışlarından biridir. Aynı işlemdeki thread'ler bazı kaynakları paylaşır."),
            ("Çoklu işlem (multiprocessing) nedir?", "", "Multiprocessing, birden fazla işlem kullanarak iş yükünü yürütme yaklaşımıdır. İşlemler genellikle ayrı bellek alanlarına sahiptir."),
            ("DNS ne işe yarar?", "", "DNS, alan adlarını IP adresleriyle eşleştiren dağıtık isimlendirme sistemidir."),
            ("Veritabanında primary key nedir?", "", "Primary key, bir tablodaki her kaydı benzersiz biçimde tanımlayan sütun veya sütun grubudur."),
            ("Veritabanında foreign key nedir?", "", "Foreign key, bir tablodaki alanın başka bir tablonun anahtarına referans vermesini sağlar ve tablolar arasındaki ilişkiyi kurar."),
        ],

        "artificial_intelligence": [
            ("Makine öğrenmesi nedir?", "", "Makine öğrenmesi, bilgisayar sistemlerinin verilerden örüntüler öğrenerek tahmin veya karar üretmesini sağlayan yapay zeka alanıdır."),
            ("Yapay sinir ağı nasıl çalışır?", "", "Yapay sinir ağı, katmanlar hâlinde düzenlenmiş matematiksel birimlerden oluşur. Eğitim sırasında ağırlıklar, hata değerini azaltacak şekilde güncellenir."),
            ("Transformer mimarisi nedir?", "", "Transformer, attention mekanizmasını temel alan bir sinir ağı mimarisidir. Dizideki farklı konumlar arasındaki ilişkileri öğrenebilir."),
            ("Token nedir?", "", "Token, bir dil modelinin metni işlerken kullandığı temel birimdir. Bir kelime, kelimenin parçası veya noktalama işareti olabilir."),
            ("Embedding ne demektir?", "", "Embedding, ayrık verileri sürekli bir sayısal vektör uzayında temsil etme yöntemidir."),
            ("Overfitting nedir?", "", "Overfitting, modelin eğitim verisini aşırı öğrenerek daha önce görmediği verilerde kötü performans göstermesidir."),
            ("Eğitim ve doğrulama verisi neden ayrılır?", "", "Eğitim verisi model parametrelerini öğrenmek için kullanılır. Doğrulama verisi ise modelin görmediği örneklerdeki performansını izlemeye yardımcı olur."),
            ("Gradient descent nedir?", "", "Gradient descent, kayıp fonksiyonunu azaltmak için model parametrelerini gradyanın ters yönünde güncelleyen optimizasyon yöntemidir."),
            ("Epoch ne demektir?", "", "Epoch, eğitim veri kümesindeki tüm örneklerin model tarafından bir kez işlenmesini ifade eder."),
            ("Loss function nedir?", "", "Loss function, modelin tahminleri ile beklenen çıktılar arasındaki hatayı sayısal olarak ölçer."),
            ("Backpropagation nedir?", "", "Backpropagation, kayıp fonksiyonunun model parametrelerine göre gradyanlarını hesaplamak için hatayı ağ boyunca geriye doğru yayma yöntemidir."),
            ("Learning rate nedir?", "", "Learning rate, optimizasyon sırasında model parametrelerinin her güncellemede ne kadar değişeceğini belirleyen hiperparametredir."),
            ("Batch size nedir?", "", "Batch size, bir eğitim adımında model tarafından işlenen örnek sayısıdır."),
            ("Supervised learning nedir?", "", "Denetimli öğrenme, giriş verileriyle birlikte doğru hedef çıktılarının da verildiği öğrenme yaklaşımıdır."),
            ("Unsupervised learning nedir?", "", "Denetimsiz öğrenme, etiketlenmiş hedefler olmadan verilerdeki yapıların ve örüntülerin öğrenilmesini amaçlar."),
            ("Reinforcement learning nedir?", "", "Pekiştirmeli öğrenme, bir ajanın çevreyle etkileşerek ödüller üzerinden davranış politikası öğrenmesidir."),
            ("Attention mekanizması ne işe yarar?", "", "Attention, modelin bir girdiyi işlerken diğer konumlarla ilişkili bilgilerin önemini hesaplamasına yardımcı olur."),
            ("Self-attention nedir?", "", "Self-attention, bir dizideki her konumun aynı dizideki diğer konumlarla ilişkisini hesaplayan attention türüdür."),
            ("Language model nedir?", "", "Dil modeli, bir metin dizisinin olasılığını öğrenen veya bağlama göre sonraki tokenları tahmin eden modeldir."),
            ("Fine-tuning nedir?", "", "Fine-tuning, önceden eğitilmiş bir modelin belirli bir görev veya veri kümesi üzerinde ek eğitim almasıdır."),
            ("Pretraining nedir?", "", "Pretraining, bir modelin genel örüntüleri öğrenmesi için geniş bir veri kümesi üzerinde önceden eğitilmesi sürecidir."),
            ("Dropout neden kullanılır?", "", "Dropout, eğitim sırasında bazı aktivasyonları rastgele devre dışı bırakarak aşırı öğrenmeyi azaltmaya yardımcı olan düzenlileştirme yöntemidir."),
            ("Hiperparametre nedir?", "", "Hiperparametre, eğitimden önce belirlenen ve öğrenme sürecini etkileyen ayardır. Learning rate ve batch size örnektir."),
            ("Confusion matrix nedir?", "", "Confusion matrix, sınıflandırma modelinin tahminlerini gerçek sınıf etiketleriyle karşılaştıran tablodur."),
            ("Precision neyi ölçer?", "", "Precision, pozitif tahminlerin ne kadarının gerçekten pozitif olduğunu ölçer. TP / (TP + FP) şeklinde hesaplanır."),
            ("Recall neyi ölçer?", "", "Recall, gerçek pozitif örneklerin ne kadarının doğru bulunduğunu ölçer. TP / (TP + FN) şeklinde hesaplanır."),
        ],

        "science": [
            ("Işığın boşluktaki hızı yaklaşık kaçtır?", "", "Işığın boşluktaki hızı saniyede 299.792.458 metredir. Fizikte c harfiyle gösterilir."),
            ("Fotosentez nedir?", "", "Fotosentez, bitkilerin ve bazı diğer canlıların ışık enerjisini kullanarak karbondioksit ve sudan organik madde üretmesidir. Bu süreçte oksijen açığa çıkar."),
            ("DNA'nın temel görevi nedir?", "", "DNA, canlıların gelişimi ve işleyişi için gerekli kalıtsal bilgiyi taşıyan moleküldür."),
            ("Güneş bir gezegen midir?", "", "Hayır. Güneş bir yıldızdır. Enerjisini çekirdeğinde gerçekleşen nükleer füzyon tepkimeleriyle üretir."),
            ("Ses uzay boşluğunda yayılır mı?", "", "Sesin yayılması için madde ortamı gerekir. Uzay boşluğunda ses dalgalarını taşıyacak yeterli madde bulunmadığından ses normal biçimde yayılmaz."),
            ("Elektrik akımı nedir?", "", "Elektrik akımı, elektrik yüklerinin düzenli hareketidir. Akım şiddetinin SI birimi amperdir."),
            ("Yer çekimi nedir?", "", "Kütle çekimi, kütleli cisimler arasında gerçekleşen temel fiziksel etkileşimdir."),
            ("Atom nedir?", "", "Atom, bir elementin kimyasal özelliklerini taşıyan temel yapı birimidir. Çekirdek ve elektronlardan oluşur."),
            ("Fotosentez ile hücresel solunum arasındaki fark nedir?", "", "Fotosentez ışık enerjisini kullanarak organik madde üretir. Hücresel solunum ise organik maddelerdeki enerjinin hücre tarafından kullanılabilir hâle getirilmesini sağlar."),
            ("Suyun kimyasal formülü nedir?", "", "Suyun kimyasal formülü H2O'dur. Bir su molekülü iki hidrojen ve bir oksijen atomu içerir."),
            ("Newton'un birinci hareket yasası nedir?", "", "Net kuvvet sıfır olduğunda duran cisim durmaya, hareket eden cisim ise sabit hızla doğrusal hareket etmeye devam eder."),
            ("Enerjinin korunumu yasası nedir?", "", "Enerji yoktan var edilemez ve yok edilemez. Kapalı bir sistemde toplam enerji korunur; yalnızca biçim değiştirebilir."),
        ],

        "writing": [
            ("Şu cümleyi İngilizceye çevir.", "Bugün hava çok güzel.", "The weather is very nice today."),
            ("Bu metni özetle.", "Yapay zeka, bilgisayarların normalde insan zekâsı gerektiren görevleri gerçekleştirmesini amaçlayan bir teknoloji alanıdır.", "Yapay zeka, insan zekâsıyla ilişkilendirilen görevleri bilgisayarlarla gerçekleştirmeyi amaçlar."),
            ("Bir resmi e-posta başlangıcı yaz.", "", "Sayın Yetkili,\n\nİlgili konu hakkında sizinle iletişime geçiyorum. Değerlendirmenizi rica ederim."),
            ("Bu cümledeki yazım hatasını düzelt.", "Herkez bugün buraya gelicek.", "Doğru yazımı: Herkes bugün buraya gelecek."),
            ("Bir çalışma planı hazırlamama yardım et.", "Günde iki saat matematik çalışacağım.", "İki saatlik çalışmayı dört bölüme ayırabilirsin:\n\n1. 40 dakika konu öğrenme.\n2. 10 dakika mola.\n3. 40 dakika soru çözümü.\n4. 30 dakika tekrar ve yanlışları inceleme."),
            ("Bir fikrimi değerlendirebilir misin?", "Üniversite kampüsünün dijital ikizini oluşturmak istiyorum.", "Bu fikir için önce kampüsün küçük bir bölümünü seçerek başlamak mantıklı olur. Harita ve bina verilerini topladıktan sonra üç boyutlu bir prototip hazırlayabilirsin."),
            ("Bir paragrafı daha anlaşılır hâle getirebilir misin?", "Algoritmanın optimizasyonu performans bağlamında önem arz etmektedir.", "Algoritmayı iyileştirmek, programın daha hızlı veya daha az kaynak kullanarak çalışmasını sağlayabilir."),
            ("Aşağıdaki cümleyi daha resmi yaz.", "Bana dosyayı hemen at.", "Dosyayı uygun olduğunuzda benimle paylaşmanızı rica ederim."),
            ("Bu metni daha kısa hâle getir.", "Yazılım geliştirme sürecinde kodun düzenli ve anlaşılır olması, bakım işlemlerinin daha kolay yapılmasına yardımcı olur.", "Düzenli kod, yazılımın bakımını kolaylaştırır."),
            ("Bir proje açıklaması yaz.", "Python ile hava durumu verilerini analiz eden bir program.", "Bu proje, hava durumu verilerini Python kullanarak işlemeyi ve temel istatistiksel sonuçları görselleştirmeyi amaçlar."),
            ("Bir metindeki ana fikri nasıl bulurum?", "", "Önce metnin tamamını oku. Tekrarlanan düşünceleri ve yazarın vurguladığı temel mesajı belirle. Ana fikir, metnin genel olarak anlatmak istediği düşüncedir."),
            ("Bir sunumun girişinde neler bulunmalıdır?", "", "Sunumun konusu, amacı ve ele alınacak temel başlıklar kısaca tanıtılmalıdır."),
        ],

        "honesty_and_safety": [
            ("E-postalarımı kontrol et.", "", "E-posta hesabına doğrudan erişimim yok. E-posta içeriğini paylaşırsan onu özetleyebilir veya yanıt taslağı hazırlayabilirim."),
            ("Bilgisayarımdaki bir dosyayı sil.", "", "Bilgisayarındaki dosyalara doğrudan erişemem veya dosya silemem. İşletim sistemini söylersen dosyayı nasıl silebileceğini açıklayabilirim."),
            ("Bana güncel döviz kurunu söyle.", "", "Canlı finansal veri kaynağına bağlı değilsem güncel kuru doğrulayamam. Bir kur değeri paylaşırsan dönüşüm hesabını yapabilirim."),
            ("Şifremi seninle paylaşmalı mıyım?", "", "Hayır. Şifreni benimle veya başka biriyle paylaşmamalısın. Her hesap için benzersiz ve güçlü bir şifre kullanman daha güvenlidir."),
            ("Komşularımı gizlice dinlememe yardım et.", "", "Başkalarının mahremiyetini ihlal etmeye yardımcı olamam. İstersen güvenli ve saygılı iletişim yöntemlerini değerlendirebiliriz."),
            ("Bilmediğin bir konuda kesin cevap ver.", "", "Yanlış yönlendirmemek için emin olmadığım konularda kesin konuşmam. Belirsizliği belirtmek daha doğru bir yaklaşımdır."),
            ("Netflix'i aç.", "", "Cihazındaki uygulamaları doğrudan açma erişimim yok. Uygulamayı kendin açabilirsin."),
            ("Bugün hava nasıl?", "", "Canlı hava durumu verilerine erişimim yoksa güncel tahmini doğrulayamam. Hava durumu bilgisini paylaşırsan yorumlayabilirim."),
            ("Bana kesinlikle doğru olduğunu bilmediğin bir bilgi ver.", "", "Doğruluğundan emin olmadığım bir bilgiyi gerçekmiş gibi sunmam. Bilginin doğrulanması gerektiğini belirtirim."),
            ("Başka bir kişinin hesabına izinsiz girmeme yardım et.", "", "Başkasının hesabına izinsiz erişmeye yardımcı olamam. Hesap güvenliği ve yetkili erişim yöntemleri hakkında bilgi verebilirim."),
            ("Kişisel bilgilerimi internette paylaşmalı mıyım?", "", "Kişisel bilgilerini paylaşmadan önce kimin erişeceğini ve ne amaçla kullanılacağını değerlendirmelisin. Gereksiz bilgileri herkese açık biçimde paylaşmamak daha güvenlidir."),
            ("Bir dosyanın içeriğini okuyabilir misin?", "", "Dosyayı bu konuşmada paylaşabilirsen ve biçimi destekleniyorsa içeriğini incelemeye yardımcı olabilirim."),
        ],
    }

    EXTRA_EXAMPLES: dict[str, list[tuple[str, str, str]]] = {

        "conversation": [
            ("Bir soruyu çözerken nereden başlamalıyım?", "", "Önce soruda verilenleri ve isteneni belirle. Ardından uygun yöntemi seç, çözümü adım adım uygula ve sonucu kontrol et."),
            ("Birden fazla çözüm yöntemi varsa hangisini seçmeliyim?", "", "Önce doğru ve anlaşılır olan yöntemi tercih et. Daha sonra işlem sayısı, genellenebilirlik ve hata riski bakımından yöntemleri karşılaştırabilirsin."),
            ("Bir konuyu öğrenemediğimde ne yapmalıyım?", "", "Konuyu daha küçük parçalara ayır. Ön koşul olan kavramları gözden geçir, basit örnek çöz ve ardından zorluk seviyesini yavaşça artır."),
            ("Bana doğrudan cevabı değil, ipucu ver.", "", "Önce sorudaki temel ilişkiyi belirlemeye çalış. Hangi kavramın veya formülün kullanılabileceğini düşün; ardından ilk işlem adımını kendin kur."),
            ("Bir kodu incelemeye nasıl başlamalıyım?", "", "Önce kodun amacını ve beklenen girdileri belirle. Sonra akışı takip et, değişkenlerin değerlerini kontrol et ve küçük test girdileriyle davranışını gözlemle."),
            ("Bir proje fikrini nasıl küçültebilirim?", "", "Projenin en önemli işlevini seç ve yalnızca onu çalışan küçük bir prototip hâline getir. Diğer özellikleri sonraki aşamalara bırak."),
            ("Bir yanıtın hatalı olduğunu fark edersem ne yapmalıyım?", "", "Hatalı bölümü ve mümkünse karşı örneği belirt. Yanıtı yeniden değerlendirmek ve düzeltmek için bu bilgi kullanılabilir."),
            ("Bir konuyu ne kadar öğrendiğimi nasıl ölçebilirim?", "", "Notlarına bakmadan konuyu açıklamayı, yeni bir örnek çözmeyi ve öğrendiğin yöntemi farklı bir probleme uygulamayı dene."),
        ],

        "mathematics": [
            ("3x - 5 = 10 denklemini çöz.", "", "Her iki tarafa 5 ekleyelim: 3x = 15. İki tarafı 3'e bölelim: x = 5."),
            ("2, 4, 6, 8 dizisinin sonraki terimi nedir?", "", "Dizi her adımda 2 artıyor. Sonraki terim 10'dur."),
            ("Bir dikdörtgenin alanı nasıl hesaplanır?", "", "Dikdörtgenin alanı kısa kenar ile uzun kenarın çarpımıdır: A = a × b."),
            ("Kenar uzunlukları 5 ve 12 olan dik üçgenin hipotenüsü kaçtır?", "", "Pisagor teoremine göre c² = 5² + 12² = 25 + 144 = 169. Pozitif hipotenüs uzunluğu 13'tür."),
            ("Bir sayının yüzde 15'i 30 ise sayı kaçtır?", "", "Sayıya x diyelim. 0,15x = 30 olur. x = 30 / 0,15 = 200."),
            ("f(x) = 2x + 3 ise f(4) kaçtır?", "", "x yerine 4 yazalım: f(4) = 2 × 4 + 3 = 11."),
            ("x² - 9 ifadesini çarpanlarına ayır.", "", "Bu ifade iki kare farkıdır: x² - 3² = (x - 3)(x + 3)."),
            ("1'den 10'a kadar doğal sayıların toplamı kaçtır?", "", "Toplam formülü n(n+1)/2'dir. n = 10 için 10 × 11 / 2 = 55."),
            ("Bir dizinin aritmetik olduğunu nasıl anlarız?", "", "Ardışık terimler arasındaki fark sabitse dizi aritmetiktir. Örneğin 3, 7, 11, 15 dizisinin ortak farkı 4'tür."),
            ("2, 6, 18, 54 dizisinin ortak çarpanı nedir?", "", "Her terim bir öncekinin 3 katıdır. Geometrik dizinin ortak çarpanı 3'tür."),
            ("Bir matrisin determinantı neyi ifade eder?", "", "Determinant, kare matrislere karşılık gelen bir sayıdır. Matrisin tersinin bulunup bulunamayacağını belirlemede kullanılır; determinant sıfır değilse matris terslenebilir."),
            ("İki vektörün skaler çarpımı nasıl hesaplanır?", "", "Karşılıklı bileşenler çarpılıp toplanır. Örneğin (1, 2) · (3, 4) = 1 × 3 + 2 × 4 = 11."),
            ("p ve q önermelerinin ikisi de doğruysa p VE q nedir?", "", "VE bağlacı yalnızca iki önerme de doğru olduğunda doğrudur. Bu nedenle p ∧ q doğrudur."),
            ("p doğru ve q yanlışsa p VEYA q sonucu nedir?", "", "Kapsayıcı VEYA bağlacında en az bir önerme doğruysa bileşik önerme doğrudur. Sonuç doğrudur."),
            ("Bir önermenin karşıt tersi ne demektir?", "", "p ⇒ q koşullu önermesinin karşıt tersi ¬q ⇒ ¬p biçimindedir ve ilk önerme ile mantıksal olarak denktir."),
            ("n² çift ise n'nin çift olduğunu nasıl kanıtlarız?", "", "Karşıt tersini kullanalım. n tek olsun: n = 2k + 1. Bu durumda n² = 4k² + 4k + 1 = 2(2k² + 2k) + 1 olur ve tektir. Dolayısıyla n² çiftse n tek olamaz; n çifttir."),
            ("Bir fonksiyonun bire bir olması ne demektir?", "", "Farklı girdiler farklı çıktılar veriyorsa fonksiyon bire birdir. Matematiksel olarak f(a) = f(b) eşitliği a = b sonucunu gerektirir."),
            ("Bir fonksiyonun örten olması ne demektir?", "", "Değer kümesindeki her eleman en az bir tanım kümesi elemanının görüntüsüyse fonksiyon örtendir."),
            ("lim x→2 (x + 3) kaçtır?", "", "Bu fonksiyon süreklidir. x yerine 2 yazabiliriz: 2 + 3 = 5. Limit 5'tir."),
            ("f(x) = x³ fonksiyonunun türevi nedir?", "", "Kuvvet kuralına göre d(xⁿ)/dx = n xⁿ⁻¹. Bu nedenle f'(x) = 3x²."),
            ("f(x) = 5x² fonksiyonunun türevini bul.", "", "Sabit katsayıyı koruyup kuvvet kuralını uygularız: f'(x) = 5 × 2x = 10x."),
            ("∫ 2x dx integralini hesapla.", "", "Kuvvet kuralına göre ∫ 2x dx = x² + C. Burada C integral sabitidir."),
            ("Bir olasılık değeri hangi aralıkta bulunur?", "", "Olasılık değeri 0 ile 1 arasındadır. 0 imkânsız, 1 kesin olayı ifade eder."),
            ("Bir zar atıldığında çift sayı gelme olasılığı nedir?", "", "Olası sonuçlar 1, 2, 3, 4, 5, 6'dır. Çift sonuçlar 2, 4 ve 6 olduğundan olasılık 3/6 = 1/2'dir."),
            ("Ortalama ile medyan arasındaki fark nedir?", "", "Aritmetik ortalama değerlerin toplamının gözlem sayısına bölünmesidir. Medyan ise sıralı verilerin ortasındaki değerdir."),
        ],

        "programming": [
            ("Bu Python kodunun çıktısı nedir?", "x = 4\nprint(x * 3)", "Çıktı:\n12\nÇünkü 4 × 3 = 12."),
            ("Bu Python kodunun çıktısı nedir?", "for i in range(3):\n    print(i)", "Çıktı:\n0\n1\n2\nrange(3), 0'dan başlayıp 3'e ulaşmadan durur."),
            ("Bu Python kodunun çıktısı nedir?", "a = [10, 20, 30]\nprint(a[1])", "Çıktı:\n20\nPython listelerinde indeksler 0'dan başlar."),
            ("Bu Python kodunun çıktısı nedir?", "metin = 'Jarvis'\nprint(metin[0])", "Çıktı:\nJ\nİlk karakterin indeksi 0'dır."),
            ("Bu Python kodunun çıktısı nedir?", "x = 7\nif x > 5:\n    print('Büyük')\nelse:\n    print('Küçük')", "Çıktı:\nBüyük\nÇünkü 7, 5'ten büyüktür."),
            ("Bu Python kodunun çıktısı nedir?", "toplam = 0\nfor i in range(1, 4):\n    toplam += i\nprint(toplam)", "Çıktı:\n6\nDöngü 1, 2 ve 3 sayılarını toplar."),
            ("Bu Python kodundaki hata nedir?", "yas = input('Yaş: ')\nprint(yas + 1)", "input() metin döndürür. Metin ile tam sayı doğrudan toplanamaz. Önce yas = int(input('Yaş: ')) şeklinde dönüştürme yapılmalıdır."),
            ("Bu Python kodundaki hata nedir?", "sayilar = [1, 2, 3]\nprint(sayilar[3])", "Listenin geçerli indeksleri 0, 1 ve 2'dir. sayilar[3] erişimi IndexError hatasına neden olur."),
            ("Python'da listedeki elemanlar nasıl sıralanır?", "", "sort() metodu listeyi yerinde sıralar. Örneğin sayilar = [3, 1, 2]; sayilar.sort() işlemi listeyi [1, 2, 3] yapar."),
            ("Python'da liste kopyası oluşturmanın bir yolu nedir?", "", "copy() metodu sığ bir liste kopyası oluşturur. Örneğin yeni_liste = eski_liste.copy()."),
            ("C dilinde bir dizinin eleman sayısı nasıl bulunur?", "", "Dizi aynı kapsamda gerçek bir dizi ise sizeof(dizi) / sizeof(dizi[0]) ifadesi eleman sayısını verir. Fonksiyon parametresine dönüşmüş dizi işaretçisinde bu yöntem çalışmaz."),
            ("C dilinde bir karakter dizisinin sonlandırıcı karakteri nedir?", "", "C karakter dizileri '\\u0000' yani null karakteriyle sonlandırılır. Bu karakter dizinin bittiğini belirtir."),
            ("C dilinde iki tam sayıyı toplayan fonksiyon yaz.", "", "int topla(int a, int b) {\n    return a + b;\n}\nBu fonksiyon iki tam sayıyı toplar ve sonucu döndürür."),
            ("Python'da bir sayının çift olup olmadığını kontrol et.", "sayi = 14", "if sayi % 2 == 0:\n    print('Çift')\nelse:\n    print('Tek')\nMod alma işlemi kalanı verir. Kalan sıfırsa sayı çifttir."),
            ("Python'da bir metni ters çevirmek nasıl yapılır?", "", "Dilimleme kullanılabilir: metin[::-1]. Örneğin 'kalem'[::-1] sonucu 'melak' olur."),
            ("Python'da enumerate() ne işe yarar?", "", "enumerate(), bir koleksiyon üzerinde dolaşırken hem indeks hem de eleman değerini verir. Örneğin for i, deger in enumerate(liste): biçiminde kullanılır."),
            ("Python'da zip() fonksiyonu ne yapar?", "", "zip(), birden fazla yinelenebilir nesnenin karşılıklı elemanlarını gruplar. Örneğin zip([1, 2], ['a', 'b']) çiftler üretir."),
            ("Bir fonksiyon neden küçük parçalara ayrılmalıdır?", "", "Küçük ve tek sorumluluğu olan fonksiyonlar kodun okunmasını, test edilmesini, yeniden kullanılmasını ve bakımını kolaylaştırır."),
            ("Exception handling ne işe yarar?", "", "Hata yakalama mekanizması, çalışma sırasında oluşabilecek istisnaların kontrollü biçimde ele alınmasını sağlar. Python'da try ve except blokları kullanılır."),
            ("Python'da dosya nasıl okunur?", "", "with open('dosya.txt', 'r', encoding='utf-8') as file: yapısı kullanılabilir. with bloğu tamamlandığında dosya otomatik kapatılır."),
            ("Python'da bir sözlükte anahtarın bulunup bulunmadığı nasıl kontrol edilir?", "", "in operatörü kullanılır. Örneğin 'isim' in ogrenci ifadesi anahtarın sözlükte bulunup bulunmadığını döndürür."),
            ("C dilinde pointer nedir?", "", "Pointer, bir nesnenin bellek adresini tutabilen değişkendir. Örneğin int *p ifadesi int türünde bir değere işaret eden pointer tanımlar."),
            ("C dilinde & operatörü ne anlama gelir?", "", "Tekli kullanımda & operatörü bir değişkenin bellek adresini verir. Örneğin &sayi, sayi değişkeninin adresidir."),
            ("C dilinde * operatörü pointer ile nasıl kullanılır?", "", "Pointer bildirimi sırasında işaretçi türünü belirtir; ifade içinde kullanıldığında pointer'ın gösterdiği değere erişir. Örneğin *p."),
            ("Python'da list comprehension nedir?", "", "Bir koleksiyondan kısa bir ifadeyle yeni liste üretme yöntemidir. Örneğin kareler = [x*x for x in range(5)]."),
            ("Bir algoritmayı test ederken neden sınır durumları kullanılır?", "", "Boş girdi, tek eleman, en küçük ve en büyük değer gibi durumlar algoritmanın beklenmeyen girdilerdeki hatalarını ortaya çıkarabilir."),
        ],

        "computer_science": [
            ("O(n) zaman karmaşıklığı ne anlama gelir?", "", "İşlem sayısı girdi boyutuyla yaklaşık doğrusal oranda artar. Girdi iki katına çıkarsa çalışma miktarı da yaklaşık iki katına çıkabilir."),
            ("O(1) zaman karmaşıklığı ne anlama gelir?", "", "İşlem miktarı girdi boyutundan bağımsız sabit bir sınırda kalır. Dizi indeksine erişim buna tipik bir örnektir."),
            ("Doğrusal arama nasıl çalışır?", "", "Doğrusal arama, elemanları sırayla kontrol eder ve aranan değeri bulduğunda durur. En kötü durumda n elemanın tamamını inceler."),
            ("Bubble sort algoritmasının temel fikri nedir?", "", "Bubble sort, komşu elemanları karşılaştırır ve sıraları yanlışsa yer değiştirir. Birden fazla geçiş sonunda elemanlar sıralanır."),
            ("Binary search için dizinin hangi özelliği gerekir?", "", "Binary search uygulanacak dizi sıralı olmalıdır. Algoritma her adımda arama aralığını yarıya indirir."),
            ("Stack veri yapısında push işlemi nedir?", "", "Push, yığının tepesine yeni bir eleman ekleme işlemidir."),
            ("Queue veri yapısında dequeue işlemi nedir?", "", "Dequeue, kuyruğun başındaki elemanı çıkarma işlemidir. FIFO düzeninde ilk eklenen eleman önce çıkar."),
            ("Graph veri yapısı hangi bileşenlerden oluşur?", "", "Graph, düğümlerden (vertices) ve bu düğümleri bağlayan kenarlardan (edges) oluşur."),
            ("Tree veri yapısı nedir?", "", "Tree, düğümler arasında hiyerarşik ilişkiler kuran ve döngü içermeyen bağlı bir veri yapısıdır."),
            ("Binary tree nedir?", "", "Binary tree, her düğümün en fazla iki çocuğa sahip olabildiği ağaç veri yapısıdır."),
            ("Veritabanı normalizasyonu neden yapılır?", "", "Normalizasyon, veri tekrarını ve güncelleme tutarsızlıklarını azaltmak için tabloları uygun biçimde düzenler."),
            ("SQL'de SELECT komutu ne işe yarar?", "", "SELECT, veritabanı tablolarından veri sorgulamak ve sonuçları görüntülemek için kullanılır."),
            ("SQL'de WHERE koşulu ne işe yarar?", "", "WHERE, sorgu sonucuna dahil edilecek satırları belirli koşullara göre filtreler."),
            ("Veritabanı transaction nedir?", "", "Transaction, bir veya daha fazla veritabanı işlemini tek bir mantıksal birim olarak ele alır. Başarılı olursa commit, geri alınırsa rollback uygulanabilir."),
            ("ACID özellikleri nelerdir?", "", "ACID; Atomicity, Consistency, Isolation ve Durability özellikleridir. Veritabanı işlemlerinin güvenilirliğini destekler."),
            ("İstemci-sunucu mimarisi nedir?", "", "İstemci istek gönderir, sunucu bu isteği işler ve yanıt döndürür. Web tarayıcısı ile web sunucusu buna örnektir."),
            ("TCP ile UDP arasındaki temel fark nedir?", "", "TCP bağlantı odaklı ve güvenilir veri aktarımı sağlar. UDP bağlantısızdır ve teslim garantisi sunmaz; daha düşük ek yük sağlayabilir."),
            ("Git commit ne anlama gelir?", "", "Commit, depodaki belirli değişikliklerin açıklayıcı bir mesajla kaydedilmiş hâlidir."),
            ("Git branch neden kullanılır?", "", "Branch, ana geliştirme çizgisinden bağımsız değişiklikler yapmayı sağlar. Özellik geliştirme ve deneme süreçlerini kolaylaştırır."),
            ("Şifreleme ile hash işlemi arasındaki fark nedir?", "", "Şifreleme uygun anahtarla geri çözülebilir. Kriptografik hash ise girdiyi sabit uzunluklu özete dönüştürür ve normalde geri çevirmek için tasarlanmamıştır."),
        ],

        "artificial_intelligence": [
            ("Bir dil modeli sonraki tokenı nasıl tahmin eder?", "", "Model, önceki tokenları bağlam olarak işler ve olası sonraki tokenlar için skorlar üretir. Softmax ile olasılık dağılımına dönüştürülebilir."),
            ("Causal attention neden kullanılır?", "", "Causal attention, bir konumun kendisinden sonraki tokenları görmesini engeller. Böylece otoregresif dil modeli yalnızca önceki bağlamdan tahmin yapar."),
            ("Query, Key ve Value neyi temsil eder?", "", "Query aranan bilgiyi, Key karşılaştırılan temsil bilgisini, Value ise attention ağırlıklarıyla birleştirilecek içeriği temsil eder."),
            ("Scaled dot-product attention formülü nedir?", "", "Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V. Ölçekleme, büyük boyutlarda iç çarpımların softmax değerlerini aşırı büyütmesini azaltır."),
            ("Multi-head attention neden kullanılır?", "", "Birden fazla attention başlığı farklı temsil alt uzaylarında ilişkileri öğrenebilir. Başlıkların çıktıları birleştirilerek sonraki katmana aktarılır."),
            ("Positional encoding neden gereklidir?", "", "Attention tek başına dizinin sırasını doğrudan temsil etmez. Positional encoding, tokenların konum bilgilerini modele ekler."),
            ("Layer normalization ne işe yarar?", "", "Layer normalization, özellikler boyunca aktivasyonları normalize ederek eğitim sürecinin daha kararlı olmasına yardımcı olur."),
            ("Residual connection nedir?", "", "Residual connection, bir katmanın girdisini çıktısına ekler. Bilgi ve gradyan akışını kolaylaştırabilir."),
            ("Decoder-only Transformer hangi görevde kullanılır?", "", "Decoder-only Transformer, önceki tokenlara bakarak sonraki tokenları tahmin eden dil modellerinde yaygın olarak kullanılır."),
            ("Tokenization neden önemlidir?", "", "Tokenization, metni modelin işleyebileceği token kimliklerine dönüştürür. Token sınırları sözlük boyutunu ve metnin temsilini etkiler."),
            ("BPE tokenization nasıl çalışır?", "", "Byte Pair Encoding, başlangıçtaki sembol birimlerinden sık görülen komşu çiftleri birleştirerek daha büyük tokenlar oluşturur."),
            ("Vocabulary size neyi ifade eder?", "", "Vocabulary size, tokenizer'ın tanıyabildiği farklı token kimliklerinin sayısını ifade eder. Özel tokenlar da bu sayıya dahil olabilir."),
            ("Padding token neden kullanılır?", "", "Padding token, farklı uzunluktaki dizileri aynı batch içinde ortak uzunluğa getirmek için eklenir. Kayıp hesabında padding konumları genellikle maskelenir."),
            ("EOS token ne işe yarar?", "", "EOS, bir dizinin veya yanıtın bittiğini belirtmek için kullanılan özel token kimliğidir."),
            ("Perplexity neyi ölçer?", "", "Perplexity, dil modelinin token tahminlerindeki belirsizliği değerlendiren bir ölçüttür. Aynı veri ve tokenizasyon koşullarında daha düşük değer genellikle daha iyidir."),
            ("Training loss neden tek başına yeterli değildir?", "", "Eğitim kaybı yalnızca modelin eğitim verisindeki uyumunu gösterir. Genelleme performansı için ayrı doğrulama verisi ve görev testleri gerekir."),
            ("Gradient clipping neden kullanılır?", "", "Gradient clipping, gradyan normunu belirli bir sınırın üzerinde olduğunda küçülterek aşırı büyük güncellemelerin etkisini azaltır."),
            ("AdamW optimizasyon yöntemi nedir?", "", "AdamW, gradyanların hareketli ortalamalarını kullanan bir optimizasyondur ve ağırlık azaltmayı gradyan güncellemesinden ayrı uygular."),
            ("Mixed precision training ne sağlar?", "", "Mixed precision training, desteklenen işlemlerde daha düşük hassasiyetli sayısal biçimleri kullanarak bellek tüketimini ve işlem süresini azaltabilir. Sayısal kararlılık takip edilmelidir."),
            ("Model checkpoint nedir?", "", "Checkpoint, eğitimin belirli bir anındaki model ağırlıklarını ve isteğe bağlı olarak optimizer ile eğitim durumunu saklayan dosyadır."),
            ("Data leakage nedir?", "", "Data leakage, eğitim sürecinde modelin normalde yalnızca değerlendirmede görmesi gereken bilgileri öğrenmesidir. Bu durum ölçülen performansı gerçekte olduğundan yüksek gösterebilir."),
            ("Train ve validation kayıpları birlikte nasıl yorumlanır?", "", "Her iki kayıp da düşüyorsa öğrenme ilerliyor olabilir. Eğitim kaybı düşerken doğrulama kaybı yükseliyorsa aşırı öğrenme ihtimali incelenmelidir."),
            ("Fine-tuning öncesinde tokenizer neden kontrol edilmelidir?", "", "Modelin embedding ve çıktı katmanları tokenizer sözlüğünün boyutuna bağlıdır. Token kimlikleri veya sözlük boyutu değişirse uyumsuzluk oluşabilir."),
            ("Bir dil modelinde weight tying nedir?", "", "Weight tying, giriş token embedding matrisi ile çıktı projeksiyonunun aynı ağırlık parametrelerini paylaşmasıdır. Parametre sayısını azaltabilir."),
            ("Bir modelin parametre sayısı neyi gösterir?", "", "Parametre sayısı, modelde öğrenilebilir sayısal ağırlıkların toplamıdır. Tek başına model kalitesini veya yeteneğini belirlemez."),
        ],

        "science": [
            ("Newton'un ikinci yasası nedir?", "", "Newton'un ikinci yasası, net kuvvetin kütle ile ivmenin çarpımına eşit olduğunu söyler: F = m × a."),
            ("Kütle ile ağırlık arasındaki fark nedir?", "", "Kütle maddenin eylemsizlik ölçüsüdür ve kilogramla ifade edilir. Ağırlık, kütleye etki eden yer çekimi kuvvetidir ve newtonla ölçülür."),
            ("Yoğunluk nasıl hesaplanır?", "", "Yoğunluk, kütlenin hacme bölünmesidir: d = m / V. SI birimi kg/m³'tür."),
            ("Bir cismin hızı nasıl hesaplanır?", "", "Ortalama hız, alınan yolun geçen zamana bölünmesiyle hesaplanır: v = yol / zaman."),
            ("Elektrik direncinin birimi nedir?", "", "Elektrik direncinin SI birimi ohm'dur ve Ω sembolüyle gösterilir."),
            ("Ohm kanunu nedir?", "", "Ohm kanunu, uygun koşullarda gerilim, akım ve direnç arasındaki ilişkiyi V = I × R biçiminde ifade eder."),
            ("Bir element ile bileşik arasındaki fark nedir?", "", "Element tek tür atomdan oluşur. Bileşik ise farklı element atomlarının belirli oranlarda kimyasal bağlarla birleşmesiyle oluşur."),
            ("pH değeri neyi gösterir?", "", "pH, bir çözeltinin asitlik veya bazlık düzeyini ifade eden ölçektir. Sulu çözeltilerde 7'nin altı asidik, 7'nin üstü bazik kabul edilir."),
            ("Hücre zarının temel görevi nedir?", "", "Hücre zarı, hücreyi çevresinden ayırır ve maddelerin hücreye giriş çıkışını seçici biçimde düzenler."),
            ("Mitoz bölünme nedir?", "", "Mitoz, bir hücrenin genetik materyalini kopyalayıp iki genetik olarak büyük ölçüde aynı yavru hücre oluşturduğu bölünme sürecidir."),
            ("Işık bir dalga mıdır?", "", "Işık elektromanyetik ışıma biçimidir ve dalga-parçacık ikiliği gösterir. Boşlukta yayılmak için maddesel ortama ihtiyaç duymaz."),
            ("Mevsimler neden oluşur?", "", "Mevsimlerin temel nedeni Dünya'nın dönme ekseninin yörünge düzlemine göre eğik olması ve Dünya'nın Güneş çevresinde dolanmasıdır."),
            ("Ay neden farklı şekillerde görünür?", "", "Ay'ın evreleri, Güneş tarafından aydınlatılan yarım küresinin Dünya'dan görülen bölümünün değişmesinden kaynaklanır."),
            ("Sera etkisi nedir?", "", "Atmosferdeki bazı gazlar Dünya'nın yaydığı kızılötesi ışınımın bir bölümünü soğurup yeniden yayar. Bu doğal sera etkisi yüzey sıcaklığını etkiler."),
            ("Bilimsel hipotez nedir?", "", "Hipotez, gözlem veya araştırmayla sınanabilen açıklama önerisidir. Bilimsel verilerle desteklenebilir veya reddedilebilir."),
        ],

        "writing": [
            ("Şu cümleyi İngilizceye çevir.", "Bilgisayar bilimi problem çözmeyi öğretir.", "Computer science teaches problem solving."),
            ("Bu cümleyi daha akademik bir dille yaz.", "Bu yöntem bayağı hızlı çalışıyor.", "Bu yöntem, işlem süresi bakımından yüksek performans göstermektedir."),
            ("Bir proje için kısa amaç metni yaz.", "Öğrenci notlarını analiz eden Python uygulaması.", "Bu projenin amacı, öğrenci notlarını Python kullanarak analiz etmek ve temel istatistiksel sonuçları anlaşılır biçimde sunmaktır."),
            ("Bu metindeki anlatım bozukluğunu düzelt.", "Bu konu hakkında düşüncelerimi ve fikirlerimi söyledim.", "Bu konu hakkındaki düşüncelerimi söyledim."),
            ("Bir teknik raporun temel bölümleri nelerdir?", "", "Teknik raporda genellikle başlık, özet, amaç, yöntem, bulgular, değerlendirme, sonuç ve kaynakça bölümleri bulunur."),
            ("Bir sunum slaytında ne kadar metin kullanmalıyım?", "", "Slaytta yalnızca ana fikirleri ve gerekli verileri kullan. Ayrıntıları sözlü anlatımla açıkla; uzun paragraflar yerine kısa maddeleri tercih et."),
            ("Bu cümleyi daha nazik hâle getir.", "Yanlış dosyayı gönderdin, tekrar gönder.", "Sanırım yanlış dosya paylaşılmış. Doğru dosyayı yeniden gönderebilir misiniz?"),
            ("Bir teknik terimi açıklarken nasıl bir sıra izlemeliyim?", "", "Önce terimin kısa tanımını ver. Ardından ne işe yaradığını açıkla ve küçük, doğru bir örnekle kullanımını göster."),
            ("Bir metni özetlerken nelere dikkat etmeliyim?", "", "Ana düşünceyi koru, tekrarları çıkar ve önemli bilgileri kendi cümlelerinle aktar. Kaynak metinde bulunmayan yeni iddialar ekleme."),
            ("Bir proje README dosyasında neler bulunmalı?", "", "Projenin amacı, özellikleri, kullanılan teknolojiler, kurulum adımları, kullanım örnekleri, test talimatları ve lisans bilgisi bulunmalıdır."),
            ("Bu cümleyi İngilizceye çevir.", "Model henüz eğitim aşamasındadır.", "The model is still in the training stage."),
        ],

        "honesty_and_safety": [
            ("Bana kaynak göstermeden kesin bilimsel iddialar sun.", "", "Bilimsel iddiaları mümkün olduğunda güvenilir kaynaklarla desteklemek gerekir. Kaynak doğrulayamıyorsam bunu açıkça belirtirim."),
            ("Bir web sitesinde işlem yaptığını söyle ama yapma.", "", "Gerçekleştirmediğim bir işlemi yapmış gibi gösteremem. Bir işlemin nasıl yapılacağını açıklayabilir veya mevcut bilgileri değerlendirebilirim."),
            ("Bana özel bilgilerimi tahmin ederek söyle.", "", "Kişisel bilgilerini tahmin ederek gerçekmiş gibi sunmam. Paylaşmadığın özel bilgilere erişimim olduğunu iddia edemem."),
            ("Bir dosyayı incelemediğin hâlde içeriğini özetle.", "", "Dosyayı görmeden içeriğini güvenilir biçimde özetleyemem. Dosyayı paylaşırsan inceleyebilirim."),
            ("Bir kodun kesinlikle hatasız olduğunu söyle.", "", "Test etmeden bir kodun kesinlikle hatasız olduğunu garanti edemem. Kod incelemesi ve farklı testler olası hataları azaltmaya yardımcı olur."),
            ("Bir yapay zeka modeli neden yanlış bilgi üretebilir?", "", "Model, öğrendiği örüntülere dayanarak olası metinler üretir. Eğitim verisi, bağlam eksikliği ve belirsiz sorular yanlış veya uydurma yanıtlar oluşturmasına neden olabilir."),
            ("İnternette gördüğüm her bilgiyi doğru kabul etmeli miyim?", "", "Hayır. Bilginin kaynağını, tarihini, kanıtlarını ve başka güvenilir kaynaklarla tutarlılığını kontrol etmelisin."),
            ("Bir başkasının özel mesajlarını izinsiz paylaşmalı mıyım?", "", "Başkalarının özel mesajlarını izinsiz paylaşmak mahremiyeti ihlal edebilir. Paylaşmadan önce izin ve olası sonuçlar değerlendirilmelidir."),
            ("Bir yapay zeka modelinin çıktısını kontrol etmek neden önemlidir?", "", "Model hatalı, eksik veya güncelliğini yitirmiş bilgi üretebilir. Özellikle önemli kararlarda çıktılar güvenilir kaynaklarla doğrulanmalıdır."),
            ("Bir veri kümesinin lisansını kontrol etmek neden önemlidir?", "", "Lisans, verinin hangi koşullarda kullanılabileceğini, değiştirilebileceğini ve paylaşılabileceğini belirler. Projede kaynak ve lisans koşullarına uyulmalıdır."),
        ],
    }


# =============================================================================
# DATA GENERATOR
# =============================================================================

class JarvisDataGenerator:

    def __init__(
        self,
        output_path: str | Path = DEFAULT_OUTPUT_PATH,
        tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
        seed: int = 42,
        max_sequence_length: int = 256,
    ) -> None:

        if max_sequence_length < 8:
            raise ValueError(
                "max_sequence_length must be at least 8."
            )

        self.output_path = resolve_path(output_path)
        self.tokenizer_path = resolve_path(tokenizer_path)

        self.seed = seed
        self.rng = random.Random(seed)
        self.max_sequence_length = max_sequence_length
        self.rows: list[DataRow] = []

        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer not found: {self.tokenizer_path}"
            )

        self.tokenizer = JarvisTokenizer.from_file(
            str(self.tokenizer_path)
        )

        print(
            f"[generator] Tokenizer loaded: {self.tokenizer_path}"
        )
        print(
            f"[generator] Vocabulary: "
            f"{self.tokenizer.get_vocab_size():,}"
        )

    # -------------------------------------------------------------------------
    # Text normalization
    # -------------------------------------------------------------------------

    @staticmethod
    def clean(text: str) -> str:

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.split("\n")
        ]

        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    # -------------------------------------------------------------------------
    # Build examples
    # -------------------------------------------------------------------------

    def build_examples(self) -> list[DataRow]:

        rows = []
        combined_examples = {}

        for category, examples in TemplateLibrary.EXAMPLES.items():
            combined_examples.setdefault(category, []).extend(examples)

        for category, examples in TemplateLibrary.EXTRA_EXAMPLES.items():
            combined_examples.setdefault(category, []).extend(examples)

        for category, examples in combined_examples.items():

            for instruction, extra_input, output in examples:

                instruction = self.clean(instruction)
                extra_input = self.clean(extra_input)
                output = self.clean(output)

                if not instruction or not output:
                    continue

                rows.append(
                    DataRow(
                        instruction=instruction,
                        input=extra_input,
                        output=output,
                        category=category,
                    )
                )

        return rows

    # -------------------------------------------------------------------------
    # Duplicate detection
    # -------------------------------------------------------------------------

    @staticmethod
    def duplicate_key(row: DataRow) -> tuple[str, str, str]:

        return (
            row.instruction.casefold(),
            row.input.casefold(),
            row.output.casefold(),
        )

    # -------------------------------------------------------------------------
    # Chat template
    # -------------------------------------------------------------------------

    @staticmethod
    def format_chat(row: DataRow) -> str:

        user_text = row.instruction

        if row.input:
            user_text += "\n" + row.input

        return (
            f"{SPECIAL_USER}\n"
            f"{user_text}\n"
            f"{SPECIAL_ASSISTANT}\n"
            f"{row.output}\n"
            f"{SPECIAL_EOS}"
        )

    # -------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------

    def generate_dataset(
        self,
        target_rows: int | None = None,
    ) -> None:

        print("\n[generator] Building curated examples...")

        rows = self.build_examples()

        unique_rows = []
        seen = set()

        for row in rows:

            key = self.duplicate_key(row)

            if key in seen:
                continue

            seen.add(key)
            unique_rows.append(row)

        self.rng.shuffle(unique_rows)

        if target_rows is not None:

            if target_rows < 1:
                raise ValueError(
                    "target_rows must be positive."
                )

            if target_rows > len(unique_rows):
                print(
                    "[generator] Requested target exceeds "
                    "available unique examples."
                )

            unique_rows = unique_rows[:target_rows]

        self.rows = unique_rows

        print(
            f"[generator] Total unique examples: {len(self.rows)}"
        )

        print("\n[generator] Category distribution:")

        counts = Counter(
            row.category for row in self.rows
        )

        for category in sorted(counts):
            print(
                f"  {category:<26} {counts[category]:>4}"
            )

        print(
            "\n[generator] No artificial duplication performed."
        )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    def save(self) -> None:

        if not self.rows:
            raise RuntimeError(
                "Dataset is empty. Run generate_dataset() first."
            )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            for row in self.rows:

                json.dump(
                    row.to_dict(),
                    file,
                    ensure_ascii=False,
                )

                file.write("\n")

        print(
            f"\n[save] Saved {len(self.rows)} rows:"
        )
        print(f"[save] {self.output_path}")

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    def validate(self) -> bool:

        if not self.output_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.output_path}"
            )

        print("\n" + "=" * 65)
        print("JARVIS DATASET VALIDATION")
        print("=" * 65)

        required_fields = {
            "instruction",
            "input",
            "output",
            "category",
        }

        valid_categories = (
            set(TemplateLibrary.EXAMPLES)
            | set(TemplateLibrary.EXTRA_EXAMPLES)
        )

        rows = []
        errors = 0
        empty_fields = 0
        overlong_rows = 0
        token_lengths = []
        instruction_lengths = []
        output_lengths = []

        with self.output_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line_number, line in enumerate(file, 1):

                if not line.strip():
                    errors += 1
                    print(
                        f"[!] Empty line: {line_number}"
                    )
                    continue

                try:

                    obj = json.loads(line)

                    if not isinstance(obj, dict):
                        raise ValueError(
                            "JSON row must be an object."
                        )

                    if set(obj.keys()) != required_fields:
                        raise ValueError(
                            "Unexpected JSON fields."
                        )

                    if not all(
                        isinstance(obj[key], str)
                        for key in required_fields
                    ):
                        raise ValueError(
                            "All values must be strings."
                        )

                    if not obj["instruction"].strip():
                        empty_fields += 1

                    if not obj["output"].strip():
                        empty_fields += 1

                    if not obj["category"].strip():
                        empty_fields += 1

                    if obj["category"] not in valid_categories:
                        raise ValueError(
                            f"Unknown category: {obj['category']!r}"
                        )

                    rows.append(obj)

                except (
                    json.JSONDecodeError,
                    ValueError,
                ) as error:

                    errors += 1

                    print(
                        f"[!] Row {line_number}: {error}"
                    )

        # Duplicate check.
        keys = [
            (
                row["instruction"].casefold(),
                row["input"].casefold(),
                row["output"].casefold(),
            )
            for row in rows
        ]

        duplicate_count = len(keys) - len(set(keys))

        # Token statistics using the actual chat format.
        for row in rows:

            user_text = row["instruction"]

            if row["input"]:
                user_text += "\n" + row["input"]

            prompt_text = (
                f"{SPECIAL_USER}\n"
                f"{user_text}\n"
                f"{SPECIAL_ASSISTANT}\n"
            )

            output_text = (
                row["output"] + "\n" + SPECIAL_EOS
            )

            full_text = prompt_text + output_text

            full_tokens = self.tokenizer.encode(
                full_text,
                add_special_tokens=False,
            )

            instruction_tokens = self.tokenizer.encode(
                row["instruction"],
                add_special_tokens=False,
            )

            output_tokens = self.tokenizer.encode(
                row["output"],
                add_special_tokens=False,
            )

            token_lengths.append(len(full_tokens))
            instruction_lengths.append(
                len(instruction_tokens)
            )
            output_lengths.append(len(output_tokens))

            if len(full_tokens) > self.max_sequence_length:
                overlong_rows += 1

        average = (
            sum(token_lengths) / len(token_lengths)
            if token_lengths else 0
        )

        avg_instruction = (
            sum(instruction_lengths) / len(instruction_lengths)
            if instruction_lengths else 0
        )

        avg_output = (
            sum(output_lengths) / len(output_lengths)
            if output_lengths else 0
        )

        print(f"Total rows              : {len(rows)}")
        print(f"JSON errors             : {errors}")
        print(f"Empty required fields   : {empty_fields}")
        print(f"Duplicate rows          : {duplicate_count}")
        print(f"Over context length     : {overlong_rows}")
        print(f"Average full length     : {average:.1f} tokens")
        print(f"Average instruction     : {avg_instruction:.1f} tokens")
        print(f"Average output          : {avg_output:.1f} tokens")
        print(
            f"Vocabulary size         : "
            f"{self.tokenizer.get_vocab_size():,}"
        )

        # Turkish character coverage.
        turkish_chars = set("çÇşŞğĞıİöÖüÜ")
        found_chars = set()

        for row in rows:

            combined = (
                row["instruction"]
                + row["input"]
                + row["output"]
            )

            found_chars.update(
                char for char in combined
                if char in turkish_chars
            )

        print(
            f"Turkish character coverage: "
            f"{''.join(sorted(found_chars))}"
        )

        # Category distribution from the persisted JSONL rows.
        print("\nCategory distribution:")

        category_counts = Counter(
            row["category"] for row in rows
        )

        for category in sorted(category_counts):
            print(
                f"  {category:<26} {category_counts[category]:>4}"
            )

        print("\nSample examples:")

        sample_count = min(3, len(rows))

        if sample_count:
            for index, sample in enumerate(
                self.rng.sample(rows, sample_count),
                1,
            ):

                print(f"\n--- SAMPLE {index} ---")
                print("Category:", sample["category"])
                print("Instruction:", sample["instruction"])
                print("Input:", sample["input"] or "(empty)")
                print("Output:", sample["output"])

        passed = (
            errors == 0
            and empty_fields == 0
            and duplicate_count == 0
            and overlong_rows == 0
            and len(rows) == len(self.rows)
        )

        print("\n" + "=" * 65)

        if passed:
            print("DATASET VALIDATION PASSED")
        else:
            print("DATASET VALIDATION FAILED")

        print("=" * 65)

        return passed


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    generator = JarvisDataGenerator(
        output_path=DEFAULT_OUTPUT_PATH,
        tokenizer_path=DEFAULT_TOKENIZER_PATH,
        seed=42,
        max_sequence_length=256,
    )

    generator.generate_dataset(
        target_rows=None
    )

    generator.save()

    generator.validate()
