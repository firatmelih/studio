// 1024 px uygulama simgesi çizer: koyu yuvarlatılmış kare + kehribar dalga formu çubukları.
import AppKit
import CoreGraphics

guard CommandLine.arguments.count > 1 else { FileHandle.standardError.write(Data("kullanım: ikon <cikis.png>\n".utf8)); exit(2) }
let boyut = 1024
let cs = CGColorSpace(name: CGColorSpace.sRGB)!
guard let ctx = CGContext(data: nil, width: boyut, height: boyut, bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { exit(1) }

func renk(_ r: Int, _ g: Int, _ b: Int, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: cs, components: [CGFloat(r) / 255, CGFloat(g) / 255, CGFloat(b) / 255, a])!
}

// macOS simge ızgarası: 1024 tuval içinde 824 px kare, kenar boşluğu 100 px.
let kare = CGRect(x: 100, y: 100, width: 824, height: 824)
let govde = CGPath(roundedRect: kare, cornerWidth: 184, cornerHeight: 184, transform: nil)

// Gölge
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -14), blur: 28, color: renk(0, 0, 0, 0.45))
ctx.addPath(govde)
ctx.setFillColor(renk(20, 21, 24))
ctx.fillPath()
ctx.restoreGState()

// Zemin degradesi
ctx.saveGState()
ctx.addPath(govde)
ctx.clip()
let zemin = CGGradient(colorsSpace: cs, colors: [renk(38, 40, 46), renk(15, 16, 18)] as CFArray, locations: [0, 1])!
ctx.drawLinearGradient(zemin, start: CGPoint(x: 512, y: 924), end: CGPoint(x: 512, y: 100), options: [])
// Üstte ince ışık çizgisi
ctx.setStrokeColor(renk(255, 255, 255, 0.07))
ctx.setLineWidth(3)
ctx.addPath(CGPath(roundedRect: kare.insetBy(dx: 1.5, dy: 1.5), cornerWidth: 182, cornerHeight: 182, transform: nil))
ctx.strokePath()
ctx.restoreGState()

// Dalga formu çubukları
let yukseklikler: [CGFloat] = [0.20, 0.38, 0.62, 0.86, 0.54, 0.74, 0.40, 0.22]
let cubukW: CGFloat = 52
let aralik: CGFloat = 30
let toplam = CGFloat(yukseklikler.count) * cubukW + CGFloat(yukseklikler.count - 1) * aralik
var x = 512 - toplam / 2
let azami: CGFloat = 520
for (i, h) in yukseklikler.enumerated() {
    let yuk = h * azami
    let r = CGRect(x: x, y: 512 - yuk / 2, width: cubukW, height: yuk)
    let yol = CGPath(roundedRect: r, cornerWidth: cubukW / 2, cornerHeight: cubukW / 2, transform: nil)
    ctx.saveGState()
    ctx.addPath(yol)
    ctx.clip()
    let kenar = (i == 0 || i == yukseklikler.count - 1)
    let ust = kenar ? renk(214, 150, 52) : renk(255, 190, 92)
    let alt = kenar ? renk(170, 114, 30) : renk(242, 169, 59)
    let g = CGGradient(colorsSpace: cs, colors: [ust, alt] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(g, start: CGPoint(x: 0, y: r.maxY), end: CGPoint(x: 0, y: r.minY), options: [])
    ctx.restoreGState()
    x += cubukW + aralik
}

guard let img = ctx.makeImage() else { exit(1) }
let rep = NSBitmapImageRep(cgImage: img)
guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
