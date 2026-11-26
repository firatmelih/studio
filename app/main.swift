// Studio.app - studio_ui.py için yerel pencere (AppKit + WKWebView).
import AppKit
import WebKit
import Darwin

func gunluk(_ s: String) {
    FileHandle.standardError.write(Data(("[Studio] " + s + "\n").utf8))
}

func zeminRengi() -> NSColor {
    NSColor(name: nil) { gorunum in
        if gorunum.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua {
            return NSColor(srgbRed: 0x0f / 255.0, green: 0x10 / 255.0, blue: 0x12 / 255.0, alpha: 1)
        }
        return NSColor(srgbRed: 0xf3 / 255.0, green: 0xf3 / 255.0, blue: 0xf1 / 255.0, alpha: 1)
    }
}

func bosPortBul() -> Int? {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    if fd < 0 { return nil }
    defer { close(fd) }
    var adres = sockaddr_in()
    adres.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    adres.sin_family = sa_family_t(AF_INET)
    adres.sin_port = 0
    adres.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
    let bagla = withUnsafePointer(to: &adres) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
    }
    if bagla != 0 { return nil }
    var uzunluk = socklen_t(MemoryLayout<sockaddr_in>.size)
    let sorgu = withUnsafeMutablePointer(to: &adres) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &uzunluk) }
    }
    if sorgu != 0 { return nil }
    return Int(UInt16(bigEndian: adres.sin_port))
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, WKScriptMessageHandler {
    var pencere: NSWindow!
    var webView: WKWebView!
    var bekleyenYazi: NSTextField?
    var sunucu: Process?
    var port = 0
    var sunucuHazir = false
    var sayfaYuklendi = false
    var cikiyor = false
    var hataGosterildi = false
    var bekleyenDosyalar: [URL] = []
    // Finder'dan gelen ve sayfaya bildirilen yollar; sayfa yalnız bunları yükletebilir.
    var izinliYollar: Set<String> = []
    var indirmeHedefleri: [ObjectIdentifier: URL] = [:]

    let ekPath = ["/opt/homebrew/bin", "/usr/local/bin", NSHomeDirectory() + "/.local/bin", NSHomeDirectory() + "/.cargo/bin"]

    // MARK: Açılış

    func applicationDidFinishLaunching(_ notification: Notification) {
        menuKur()
        pencereKur()
        NSApp.activate(ignoringOtherApps: true)

        guard let python = pythonBul() else {
            hataGoster("Python 3 bulunamadı",
                       "Studio'nun çalışması için Python 3 gerekli.\n\nTerminal'de şu komutla kurabilirsiniz:\n\nbrew install python\n\nKurduktan sonra Studio'yu yeniden açın.")
            return
        }
        let eksik = ["ffmpeg", "ffprobe"].filter { programBul($0) == nil }
        if !eksik.isEmpty {
            hataGoster("ffmpeg bulunamadı",
                       "Ses işlemek için ffmpeg gerekli (eksik: \(eksik.joined(separator: ", "))).\n\nTerminal'de şu komutla kurabilirsiniz:\n\nbrew install ffmpeg\n\nKurduktan sonra Studio'yu yeniden açın.")
            return
        }
        guard let komut = Bundle.main.resourceURL?.appendingPathComponent("studio_ui.py"),
              FileManager.default.fileExists(atPath: komut.path) else {
            hataGoster("Uygulama dosyası eksik", "studio_ui.py paketin içinde bulunamadı. Uygulamayı yeniden oluşturun.")
            return
        }
        guard let p = bosPortBul() else {
            hataGoster("Boş port bulunamadı", "Yerel sunucu için kullanılabilir bir port ayrılamadı.")
            return
        }
        port = p
        let cikti = NSHomeDirectory() + "/Music/Studio"
        do {
            try FileManager.default.createDirectory(atPath: cikti, withIntermediateDirectories: true)
        } catch {
            hataGoster("Çıktı klasörü oluşturulamadı", "\(cikti)\n\n\(error.localizedDescription)")
            return
        }
        sunucuBaslat(python: python, betik: komut, cikti: cikti)
    }

    func pythonBul() -> String? {
        for d in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            let y = d + "/python3"
            if FileManager.default.isExecutableFile(atPath: y) { return y }
        }
        return nil
    }

    func yolDizinleri() -> [String] {
        let mevcut = (ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin").split(separator: ":").map(String.init)
        var sonuc: [String] = []
        for d in ekPath + mevcut where !sonuc.contains(d) { sonuc.append(d) }
        return sonuc
    }

    func programBul(_ ad: String) -> String? {
        for d in yolDizinleri() {
            let y = d + "/" + ad
            if FileManager.default.isExecutableFile(atPath: y) { return y }
        }
        return nil
    }

    func sunucuBaslat(python: String, betik: URL, cikti: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: python)
        p.arguments = ["-B", betik.path, "--no-open", "--port", String(port), "--cikti-dizini", cikti,
                       "--ebeveyn-pid", String(getpid())]
        var ortam = ProcessInfo.processInfo.environment
        ortam["PATH"] = yolDizinleri().joined(separator: ":")
        ortam["PYTHONDONTWRITEBYTECODE"] = "1"
        ortam["PYTHONUNBUFFERED"] = "1"
        p.environment = ortam
        p.currentDirectoryURL = FileManager.default.temporaryDirectory
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        p.terminationHandler = { [weak self] pr in
            let kod = pr.terminationStatus
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self = self, !self.cikiyor else { return }
                    self.hataGoster("Studio sunucusu kapandı",
                                    "Arka plandaki işlem servisi beklenmedik biçimde durdu (çıkış kodu \(kod)). Studio kapatılacak; yeniden açıp tekrar deneyin.")
                }
            }
        }
        do {
            try p.run()
        } catch {
            hataGoster("Sunucu başlatılamadı", "\(python) çalıştırılamadı.\n\n\(error.localizedDescription)")
            return
        }
        sunucu = p
        gunluk("sunucu başlatıldı: pid \(p.processIdentifier), port \(port)")
        sunucuyuBekle(bitis: Date().addingTimeInterval(10))
    }

    func sunucuyuBekle(bitis: Date) {
        if cikiyor || hataGosterildi { return }
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/durum") else { return }
        var istek = URLRequest(url: url)
        istek.timeoutInterval = 1
        istek.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: istek) { [weak self] _, yanit, _ in
            let tamam = (yanit as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self = self, !self.cikiyor, !self.hataGosterildi else { return }
                    if tamam {
                        self.sunucuHazir = true
                        self.webView.load(URLRequest(url: URL(string: "http://127.0.0.1:\(self.port)/")!))
                    } else if Date() > bitis {
                        self.hataGoster("Studio sunucusu açılmadı",
                                        "Arka plandaki işlem servisi 10 saniye içinde yanıt vermedi. Python 3 kurulumunuzu kontrol edip Studio'yu yeniden açın.")
                    } else {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                            MainActor.assumeIsolated { self.sunucuyuBekle(bitis: bitis) }
                        }
                    }
                }
            }
        }.resume()
    }

    // MARK: Pencere

    func pencereKur() {
        let cfg = WKWebViewConfiguration()
        cfg.userContentController.add(self, name: "studio")
        webView = WKWebView(frame: .zero, configuration: cfg)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        webView.underPageBackgroundColor = zeminRengi()
        webView.autoresizingMask = [.width, .height]
        webView.allowsBackForwardNavigationGestures = false

        let kap = NSView(frame: NSRect(x: 0, y: 0, width: 1100, height: 760))
        kap.autoresizingMask = [.width, .height]
        let yazi = NSTextField(labelWithString: "Başlatılıyor…")
        yazi.textColor = .secondaryLabelColor
        yazi.font = NSFont.systemFont(ofSize: 13)
        yazi.sizeToFit()
        yazi.autoresizingMask = [.minXMargin, .maxXMargin, .minYMargin, .maxYMargin]
        yazi.frame.origin = NSPoint(x: (1100 - yazi.frame.width) / 2, y: (760 - yazi.frame.height) / 2)
        kap.addSubview(yazi)
        bekleyenYazi = yazi
        webView.frame = kap.bounds
        kap.addSubview(webView)

        let pen = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 760),
                           styleMask: [.titled, .closable, .miniaturizable, .resizable],
                           backing: .buffered, defer: false)
        pen.title = "Studio"
        pen.contentView = kap
        pen.contentMinSize = NSSize(width: 420, height: 600)
        pen.backgroundColor = zeminRengi()
        pen.isReleasedWhenClosed = false
        pen.center()
        pen.setFrameAutosaveName("StudioAnaPencere")
        pen.makeKeyAndOrderFront(nil)
        pencere = pen
    }

    func menuKur() {
        let ana = NSMenu()
        func kalem(_ baslik: String, _ eylem: Selector?, _ tus: String = "", hedef: AnyObject? = nil) -> NSMenuItem {
            let m = NSMenuItem(title: baslik, action: eylem, keyEquivalent: tus)
            m.target = hedef
            return m
        }
        let uyg = NSMenuItem(); ana.addItem(uyg)
        let uygMenu = NSMenu(title: "Studio"); uyg.submenu = uygMenu
        uygMenu.addItem(kalem("Studio Hakkında", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), hedef: NSApp))
        uygMenu.addItem(.separator())
        uygMenu.addItem(kalem("Studio'yu Gizle", #selector(NSApplication.hide(_:)), "h", hedef: NSApp))
        let diger = kalem("Diğerlerini Gizle", #selector(NSApplication.hideOtherApplications(_:)), "h", hedef: NSApp)
        diger.keyEquivalentModifierMask = [.command, .option]
        uygMenu.addItem(diger)
        uygMenu.addItem(kalem("Tümünü Göster", #selector(NSApplication.unhideAllApplications(_:)), hedef: NSApp))
        uygMenu.addItem(.separator())
        uygMenu.addItem(kalem("Studio'dan Çık", #selector(NSApplication.terminate(_:)), "q", hedef: NSApp))

        let duz = NSMenuItem(); ana.addItem(duz)
        let duzMenu = NSMenu(title: "Düzen"); duz.submenu = duzMenu
        duzMenu.addItem(kalem("Geri Al", Selector(("undo:")), "z"))
        let tekrar = kalem("Yinele", Selector(("redo:")), "z")
        tekrar.keyEquivalentModifierMask = [.command, .shift]
        duzMenu.addItem(tekrar)
        duzMenu.addItem(.separator())
        duzMenu.addItem(kalem("Kes", #selector(NSText.cut(_:)), "x"))
        duzMenu.addItem(kalem("Kopyala", #selector(NSText.copy(_:)), "c"))
        duzMenu.addItem(kalem("Yapıştır", #selector(NSText.paste(_:)), "v"))
        duzMenu.addItem(kalem("Tümünü Seç", #selector(NSText.selectAll(_:)), "a"))

        let pen = NSMenuItem(); ana.addItem(pen)
        let penMenu = NSMenu(title: "Pencere"); pen.submenu = penMenu
        penMenu.addItem(kalem("Küçült", #selector(NSWindow.performMiniaturize(_:)), "m"))
        penMenu.addItem(kalem("Yakınlaştır", #selector(NSWindow.performZoom(_:))))
        penMenu.addItem(.separator())
        penMenu.addItem(kalem("Pencereyi Kapat", #selector(NSWindow.performClose(_:)), "w"))
        NSApp.mainMenu = ana
        NSApp.windowsMenu = penMenu
    }

    func hataGoster(_ baslik: String, _ metin: String) {
        if hataGosterildi { return }
        hataGosterildi = true
        gunluk("HATA: \(baslik)")
        bekleyenYazi?.removeFromSuperview()
        let a = NSAlert()
        a.alertStyle = .critical
        a.messageText = baslik
        a.informativeText = metin
        a.addButton(withTitle: "Kapat")
        NSApp.activate(ignoringOtherApps: true)
        a.runModal()
        NSApp.terminate(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    // MARK: Kapanış

    func applicationWillTerminate(_ notification: Notification) {
        cikiyor = true
        guard let p = sunucu, p.isRunning else { return }
        let pid = p.processIdentifier
        kill(pid, SIGTERM)
        let son = Date().addingTimeInterval(11)
        while p.isRunning && Date() < son { usleep(50_000) }
        if p.isRunning {
            let k = Process()
            k.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            k.arguments = ["-KILL", "-P", String(pid)]
            try? k.run()
            k.waitUntilExit()
            kill(pid, SIGKILL)
        }
        gunluk("sunucu kapatıldı")
    }

    // MARK: Dosya açma (Dock'a bırakma / Birlikte aç)

    func application(_ application: NSApplication, open urls: [URL]) {
        bekleyenDosyalar.append(contentsOf: urls.filter { $0.isFileURL })
        dosyalariGonder()
    }

    // Dosyalar hemen işlenmez: sayfaya "bekleyen" olarak eklenir, kullanıcı ayarları seçip
    // Başlat'a basınca sayfa "baslat" mesajı yollar ve yükleme o zaman yapılır.
    func dosyalariGonder() {
        guard sayfaYuklendi, !bekleyenDosyalar.isEmpty else { return }
        let dosyalar = bekleyenDosyalar
        bekleyenDosyalar = []
        var liste: [[String: Any]] = []
        for f in dosyalar {
            let yol = f.standardizedFileURL.path
            let boyut = (try? FileManager.default.attributesOfItem(atPath: yol)[.size] as? NSNumber)?.intValue ?? 0
            izinliYollar.insert(yol)
            liste.append(["yol": yol, "ad": f.lastPathComponent, "boyut": boyut])
        }
        guard let veri = try? JSONSerialization.data(withJSONObject: liste),
              let json = String(data: veri, encoding: .utf8) else { return }
        webView.evaluateJavaScript("window.__studioEkle && window.__studioEkle(\(json))", completionHandler: nil)
    }

    // MARK: WKScriptMessageHandler (sayfa -> uygulama)

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "studio", let o = message.body as? [String: Any],
              (o["tur"] as? String) == "baslat",
              let yol = o["yol"] as? String, let lid = (o["lid"] as? NSNumber)?.intValue else { return }
        guard izinliYollar.contains(yol) else {
            gunluk("izinsiz yol reddedildi: \(yol)")
            jsHata(lid, "Bu dosyayı yeniden ekleyin.")
            return
        }
        yukle(URL(fileURLWithPath: yol), ayar: (o["ayar"] as? [String: Any]) ?? [:], lid: lid)
    }

    func jsHata(_ lid: Int, _ mesaj: String) {
        guard let veri = try? JSONSerialization.data(withJSONObject: [mesaj]),
              let json = String(data: veri, encoding: .utf8) else { return }
        webView.evaluateJavaScript("window.__studioHata && window.__studioHata(\(lid), \(json)[0])", completionHandler: nil)
    }

    func yukle(_ dosya: URL, ayar: [String: Any], lid: Int) {
        var q = URLComponents()
        q.queryItems = [
            URLQueryItem(name: "motor", value: (ayar["motor"] as? String) ?? "studyo"),
            URLQueryItem(name: "nefes", value: (ayar["nefes"] as? String) ?? ((ayar["motor"] as? String) == "hizli" ? "azalt" : "sil")),
            URLQueryItem(name: "guc", value: (ayar["guc"] as? String) ?? "orta"),
            URLQueryItem(name: "lufs", value: String(describing: ayar["lufs"] ?? -16)),
            URLQueryItem(name: "ai", value: (ayar["ai"] as? Bool ?? true) ? "1" : "0"),
            URLQueryItem(name: "stereo", value: (ayar["stereo"] as? Bool ?? false) ? "1" : "0"),
            URLQueryItem(name: "bicim", value: (ayar["bicim"] as? String) ?? "wav"),
            URLQueryItem(name: "hava", value: (ayar["hava"] as? Bool ?? true) ? "1" : "0"),
            URLQueryItem(name: "onarim", value: (ayar["onarim"] as? Bool ?? true) ? "1" : "0"),
        ]
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/isler?\(q.percentEncodedQuery ?? "")") else { return }
        var istek = URLRequest(url: url)
        istek.httpMethod = "POST"
        istek.setValue("1", forHTTPHeaderField: "X-Studio")
        istek.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        let ad = dosya.lastPathComponent
        istek.setValue(ad.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? "kayit", forHTTPHeaderField: "X-Dosya-Adi")
        URLSession.shared.uploadTask(with: istek, fromFile: dosya) { [weak self] veri, yanit, _ in
            let kod = (yanit as? HTTPURLResponse)?.statusCode ?? 0
            var id: String?
            var mesaj = "Dosya sunucuya yüklenemedi."
            if let veri = veri, let o = try? JSONSerialization.jsonObject(with: veri) as? [String: Any] {
                id = o["id"] as? String
                if let h = o["hata"] as? [String: Any], let a = h["aciklama"] as? String, !a.isEmpty { mesaj = a }
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self = self else { return }
                    if kod == 201, let id = id, id.allSatisfy({ $0.isHexDigit }) {
                        self.webView.evaluateJavaScript("window.__studioBasladi && window.__studioBasladi(\(lid), '\(id)')", completionHandler: nil)
                    } else {
                        self.jsHata(lid, mesaj)
                    }
                }
            }
        }.resume()
    }

    // MARK: WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        bekleyenYazi?.removeFromSuperview()
        bekleyenYazi = nil
        sayfaYuklendi = true
        webView.evaluateJavaScript("document.title") { baslik, _ in
            gunluk("sayfa yüklendi, document.title = \(baslik as? String ?? "?")")
        }
        dosyalariGonder()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        gunluk("gezinme hatası: \(error.localizedDescription)")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        gunluk("ilk gezinme hatası: \(error.localizedDescription)")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        gunluk("web içeriği süreci kapandı, sayfa yeniden yükleniyor")
        webView.reload()
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        if navigationAction.shouldPerformDownload { return .download }
        if let u = navigationAction.request.url, let s = u.scheme?.lowercased(),
           s == "http" || s == "https" || s == "mailto" {
            if (s == "http" || s == "https"), u.host == "127.0.0.1" { return .allow }
            NSWorkspace.shared.open(u)
            return .cancel
        }
        return .allow
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse) async -> WKNavigationResponsePolicy {
        if let h = navigationResponse.response as? HTTPURLResponse,
           let cd = h.value(forHTTPHeaderField: "Content-Disposition"), cd.lowercased().hasPrefix("attachment") {
            return .download
        }
        return navigationResponse.canShowMIMEType ? .allow : .download
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    // MARK: WKUIDelegate

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let u = navigationAction.request.url, u.scheme == "http" || u.scheme == "https" || u.scheme == "mailto" {
            NSWorkspace.shared.open(u)
        }
        return nil
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo) async -> [URL]? {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        panel.message = "İşlenecek ses ya da video dosyalarını seçin"
        panel.prompt = "Seç"
        let sonuc = await panel.beginSheetModal(for: pencere)
        return sonuc == .OK ? panel.urls : nil
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo) async {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "Tamam")
        await a.beginSheetModal(for: pencere)
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo) async -> Bool {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "Tamam")
        a.addButton(withTitle: "Vazgeç")
        return await a.beginSheetModal(for: pencere) == .alertFirstButtonReturn
    }

    // MARK: WKDownloadDelegate

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String) async -> URL? {
        let panel = NSSavePanel()
        panel.directoryURL = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
        panel.nameFieldStringValue = suggestedFilename
        panel.canCreateDirectories = true
        panel.prompt = "Kaydet"
        let sonuc = await panel.beginSheetModal(for: pencere)
        guard sonuc == .OK, let hedef = panel.url else { return nil }
        try? FileManager.default.removeItem(at: hedef)
        indirmeHedefleri[ObjectIdentifier(download)] = hedef
        return hedef
    }

    func downloadDidFinish(_ download: WKDownload) {
        if let hedef = indirmeHedefleri.removeValue(forKey: ObjectIdentifier(download)) {
            NSWorkspace.shared.activateFileViewerSelecting([hedef])
        }
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        indirmeHedefleri.removeValue(forKey: ObjectIdentifier(download))
        let a = NSAlert()
        a.alertStyle = .warning
        a.messageText = "Dosya kaydedilemedi"
        a.informativeText = error.localizedDescription
        a.addButton(withTitle: "Tamam")
        a.beginSheetModal(for: pencere, completionHandler: nil)
    }
}

MainActor.assumeIsolated {
    let uygulama = NSApplication.shared
    uygulama.setActivationPolicy(.regular)
    let delege = AppDelegate()
    uygulama.delegate = delege
    uygulama.run()
}
