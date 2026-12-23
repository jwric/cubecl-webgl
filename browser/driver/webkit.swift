// Shows the page at the URL in its argument in WebKit, the engine of Safari, until it is killed.
// Safari itself has no headless mode and no way to use another profile. This stores no data.
import AppKit
import WebKit

/// Ends the program when the page can no longer run.
final class Watcher: NSObject, WKNavigationDelegate {
    private func end(_ reason: String) -> Never {
        FileHandle.standardError.write(Data("webkit: \(reason)\n".utf8))
        exit(1)
    }

    func webView(_ view: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        end(error.localizedDescription)
    }

    func webViewWebContentProcessDidTerminate(_ view: WKWebView) {
        end("the page's process ended")
    }
}

guard let address = CommandLine.arguments.dropFirst().first.flatMap(URL.init(string:)) else {
    fatalError("give the address of a page")
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)

// Exit with the script that started this program, even if that is killed.
let parent = DispatchSource.makeProcessSource(identifier: getppid(), eventMask: .exit, queue: .main)
parent.setEventHandler { exit(0) }
parent.resume()

// Without these, macOS slows down a program and a page that are not visible.
let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "running a page")
let configuration = WKWebViewConfiguration()
configuration.websiteDataStore = .nonPersistent()
configuration.preferences.inactiveSchedulingPolicy = .none

let watcher = Watcher()
let view = WKWebView(frame: NSRect(x: 0, y: 0, width: 800, height: 600), configuration: configuration)
view.navigationDelegate = watcher

// macOS compiles the shaders of a page without a visible window at the lowest priority, which made
// one 50 times slower. So this page gets a window, off screen, and WebKit does not check whether the
// window is covered.
let window = NSWindow(contentRect: view.frame, styleMask: .borderless, backing: .buffered, defer: false)
window.contentView = view
let detect = NSSelectorFromString("_setWindowOcclusionDetectionEnabled:")
if view.responds(to: detect) {
    typealias Setter = @convention(c) (AnyObject, Selector, Bool) -> Void
    unsafeBitCast(view.method(for: detect), to: Setter.self)(view, detect, false)
}
window.setFrameOrigin(NSPoint(x: -30000, y: -30000))
window.orderBack(nil)

view.load(URLRequest(url: address))
app.run()
