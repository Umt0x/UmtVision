<div align="center">

# ✨ UmtVision

**Telefon kameranı sihirli bir aynaya çevir.**

İskelet görüşü, el karesi portalları, sonsuzluk taşları, göz ışını ve daha fazlası, hepsi canlı.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-10%2F11-0078D6)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

## Neler yapar?

| | Özellik |
|---|---|
| 🦴 | **3B iskelet:** kafatası, konuşunca açılan çene, göğüs kafesi, el ve kol kemikleri |
| 🖼️ | **El karesi:** ellerinle kare yap, içinde röntgen, termal, neon, matrix gibi 9 farklı dünya |
| 💎 | **Sonsuzluk taşları:** her taşın kendi gücü, parmak şıklatınca beyaz patlama |
| 👁️ | **Göz takibi:** baktığın yöne uzanan ışın |
| 👄 | **Yüz verileri:** dudak şekli, göz kırpma, baş açısı ve ifade |
| ⚡ | **El enerjisi:** iki elin arasında şimşek, parmakla havaya çizim |
| 🎵 | **Şarkı sözü:** Spotify ya da YouTube'da çalan şarkının sözleri elinden yükselir |
| 👻 | **Görünmezlik:** boş odayı çek, sonra ortadan kaybol |

## Başlangıç

1. Telefona **DroidCam** kur ve aç. Telefon ile bilgisayar aynı ağda olsun.
2. Bilgisayarda [Python](https://www.python.org/) kurulu olsun.
3. `Baslat.cmd` dosyasına çift tıkla. Paketler ve takip modelleri ilk açılışta indirilir.

Uygulama telefona doğrudan bağlanmayı dener (adresi DroidCam bilgisayar istemcisinin ayarından okur), olmazsa DroidCam sanal kamerasını kullanır. Akıcı görüntü için bilgisayardaki DroidCam programını kapalı tut.

Adresi elle vermek için:

```powershell
.\Baslat.cmd --stream http://TELEFON_IP:4747/video
```

## El hareketleri

**El karesi:** İki elinin baş ve işaret parmaklarını aç, diğerlerini kapat. Kapatıp yeniden açınca desen değişir. Bir elini kameraya doğru itersen önce üst kenar, ikinci itişte tüm kare sabitlenir.

**Şıklatma:** Baş ve orta parmağını kısa süre birleştir, sonra şıklat.

**Şarkı sözü:** Bir şarkı aç ve elini yan, düz tut.

**Taşların güçleri** (işareti yarım saniye tut):

| İşaret | Taş | Etki |
|---|---|---|
| ✊ Yumruk | Güç | Şok dalgası |
| ✌️ Zafer | Uzay | Girdap |
| Baş + yüzük parmağı | Gerçeklik | Kızıl, dalgalanan dünya |
| Baş + serçe parmak | Ruh | Hayalet iz |
| 👍 Başparmak yukarı | Zaman | Görüntü donar |
| 👌 Baş + işaret parmağı | Zihin | Çoklu görüntü |

## Kısayollar

| Tuş | İşlev | Tuş | İşlev |
|---|---|---|---|
| `1`–`7` | Takip katmanları | `P` | Fotoğraf çek |
| `8` | El karesi | `K` | Kareyi sabitle |
| `9` | Göz ışını | `N` | Sonraki desen |
| `0` | Taşlar | `G` / `H` | Görünmezlik / odayı yeniden çek |
| `E` | El enerjisi | `Y` | Yazısız (480p) görüntü |
| `J` | Şarkı sözü | `L` | Hafif mod |
| `S` | Şıklatmayı dene | `M` | Ayna |
| `U` | Ses aç/kapat | `V` | Veri paneli |
| `F` | Tam ekran | `Q` | Çıkış |

## Nasıl çalışır?

Kamera, takip ve çizim birbirinden ayrıdır: [MediaPipe](https://ai.google.dev/edge/mediapipe) modelleri ayrı bir işlemde çalışır, görüntü ekran kartında (OpenGL 3.3) çizilir, böylece ekran modelleri beklemez.

```
src/      uygulama kodu
assets/   3B kemik modelleri ve sesler
tools/    assets üreticileri
sarki/    kendi müzik ve söz dosyaların (.mp3 + .lrc / .txt)
```

## Gizlilik

Görüntü bilgisayarından dışarı çıkmaz. Yalnız şarkı sözü özelliğinde, çalan şarkının adı, sanatçısı ve süresi [lrclib.net](https://lrclib.net) sitesine gönderilir.

## Lisans

Bu projenin kodu [MIT](LICENSE) lisanslıdır. Kullanılan kütüphaneler kendi lisanslarına tabidir; özellikle **PyQt6 GPL v3** lisanslıdır, uygulamayı onunla birlikte dağıtırsan GPL koşulları da geçerli olur.
