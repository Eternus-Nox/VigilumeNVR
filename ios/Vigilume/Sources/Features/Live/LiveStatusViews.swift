import SwiftUI
import UIKit

/// Red-dot "LIVE" pill shown while a stream is actually rendering frames.
/// No latency claim — HLS live is seconds-class (docs/ios-design.md §2.3).
struct LiveBadge: View {
    var body: some View {
        HStack(spacing: 4) {
            Circle()
                .fill(Theme.danger)
                .frame(width: 6, height: 6)
            Text("LIVE")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(Capsule().fill(Color.black.opacity(0.55)))
    }
}

/// "SD (compat)" pill + a small "HD" retry button, shown while the player is
/// on the substream fallback (docs/ios-design.md §2.1.1).
struct SDCompatBadge: View {
    let onRetryHD: () -> Void

    var body: some View {
        HStack(spacing: 0) {
            Text("SD (compat)")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.white)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
            Rectangle()
                .fill(Color.white.opacity(0.25))
                .frame(width: 1, height: 12)
            Button(action: onRetryHD) {
                HStack(spacing: 3) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 8, weight: .bold))
                    Text("HD")
                        .font(.caption2.weight(.bold))
                }
                .foregroundStyle(Theme.accent)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Retry HD stream")
        }
        .background(Capsule().fill(Color.black.opacity(0.55)))
    }
}

/// Centered status overlay for a live player: offline placeholder, connecting
/// spinner, reconnecting notice, or — when every source has failed — a real
/// error message with a retry button. Empty while playing.
struct PlayerStateOverlay: View {
    let state: LivePlayerModel.State
    let isOnline: Bool
    /// Real reason both streams failed (LivePlayerModel.failureText).
    var failureText: String? = nil
    /// Manual retry for the failure state (usually `retryPrimary`).
    var onRetry: (() -> Void)? = nil

    var body: some View {
        if !isOnline {
            VStack(spacing: 6) {
                Image(systemName: "wifi.slash")
                    .font(.title3)
                    .foregroundStyle(Theme.textSecondary)
                Text("Offline")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Theme.textSecondary)
            }
        } else if let failureText, state != .playing {
            VStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.title3)
                    .foregroundStyle(Theme.warning)
                Text("Live stream failed")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Theme.textPrimary)
                Text(failureText)
                    .font(.caption2)
                    .foregroundStyle(Theme.textSecondary)
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
                if let onRetry {
                    Button(action: onRetry) {
                        Label("Try again", systemImage: "arrow.clockwise")
                            .font(.caption.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .tint(Theme.accent)
                }
            }
            .padding(.horizontal, 24)
        } else {
            switch state {
            case .idle, .connecting:
                ProgressView()
                    .tint(Theme.textSecondary)
            case .retrying:
                VStack(spacing: 6) {
                    ProgressView()
                        .tint(Theme.textSecondary)
                    Text("Reconnecting…")
                        .font(.caption2)
                        .foregroundStyle(Theme.textSecondary)
                }
            case .playing:
                EmptyView()
            }
        }
    }
}

/// The last picture of each camera, kept in memory for the life of the app.
///
/// Two sources, newest wins:
///   * the last LIVE frame of a view that stopped (`LiveController.stop()` /
///     `suspend()`) — exactly what was on screen a moment ago;
///   * the server's cached frame (`GET /api/cameras/{name}/snapshot.jpg`, from
///     the detector's in-memory frame — no camera round-trip).
///
/// WHY. Every live surface paints this under the video while the stream
/// connects. It used to be an `AsyncImage`, which starts EMPTY every time its
/// view is created — and a grid tile's view is recreated each time it scrolls
/// back into view — so the tile went blank until the JPEG came back, then
/// showed it, then the video. Read from here, the picture is there on the very
/// first frame and only ever replaced by a newer one.
@MainActor
final class LiveFrameCache: ObservableObject {
    static let shared = LiveFrameCache()

    /// A picture older than this is refreshed from the server while a view is
    /// showing it (and waiting for video).
    static let refreshAfter: TimeInterval = 5

    private struct Entry {
        let image: UIImage
        let at: Date
    }

    private var entries: [String: Entry] = [:]
    private var fetching: Set<String> = []
    /// Bumped on every store so views showing a picture redraw.
    @Published private(set) var revision = 0

    private let session: URLSession = {
        let config = URLSessionConfiguration.default
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        config.timeoutIntervalForRequest = 8
        return URLSession(configuration: config)
    }()

    func image(for key: String) -> UIImage? { entries[key]?.image }

    func storeLiveFrame(_ image: UIImage, for key: String) {
        entries[key] = Entry(image: image, at: Date())
        revision &+= 1
    }

    /// Fetch the server's frame for `key` if what is held is older than
    /// `refreshAfter`. Never clears what is shown; a failed fetch changes
    /// nothing, and a fetch that a newer live frame overtook is dropped.
    func refresh(_ key: String, from url: URL) async {
        if let held = entries[key], Date().timeIntervalSince(held.at) < Self.refreshAfter { return }
        guard !fetching.contains(key) else { return }
        fetching.insert(key)
        defer { fetching.remove(key) }
        let started = Date()
        guard let result = try? await session.data(from: url),
              (result.1 as? HTTPURLResponse)?.statusCode == 200,
              let image = await Self.decode(result.0)
        else { return }
        if let held = entries[key], held.at > started { return }
        entries[key] = Entry(image: image, at: Date())
        revision &+= 1
    }

    /// Decoded off the main thread, so a tile coming into view never hitches
    /// the scroll on a JPEG decode.
    private nonisolated static func decode(_ data: Data) async -> UIImage? {
        await Task.detached(priority: .userInitiated) {
            UIImage(data: data)?.preparingForDisplay()
        }.value
    }
}

/// Instant first paint: the camera's last picture shown UNDER the video layer
/// while WHEP/HLS negotiates, hidden the moment a real decoded frame lands.
///
/// WHY THIS EXISTS. Nothing here makes the stream connect any faster — it
/// removes the *perceived* wait. A live surface otherwise shows flat
/// `Theme.surfaceAlt` + a spinner for 0.3–2.2 s on the LAN (dominated by the
/// camera's next I-frame) and far longer remote. The picture comes from
/// `LiveFrameCache`: the last live frame this app saw, or the server's cached
/// frame, refreshed every few seconds while the view waits.
///
/// NEVER render this for a PRIVATE camera: the snapshot route 403s by design
/// (routers/cameras.py) and Privacy Mode must not be papered over with a stale
/// frame. Callers already branch on `camera.isPrivate` and show the privacy
/// overlay instead. Offline cameras are skipped too — the frame would be stale
/// with no live video coming to replace it.
struct LivePosterImage: View {
    let url: URL?
    /// True once real video is on screen — the poster's cue to get out of the way.
    let isPlaying: Bool
    /// Match the video layer's gravity so the swap doesn't visibly shift.
    var contentMode: ContentMode = .fill
    /// The camera this is a picture of: the key its last live frame is kept
    /// under (`LiveController.frameCacheKey`). nil keys by the URL's path.
    var cameraName: String? = nil

    @ObservedObject private var cache = LiveFrameCache.shared

    private var key: String? { cameraName ?? url?.path }

    private struct RefreshID: Equatable {
        let url: URL?
        let isPlaying: Bool
    }

    var body: some View {
        // LAYOUT-NEUTRAL, deliberately. `Color.clear` accepts whatever size the
        // parent offers and an overlay can never push back on it, so the image
        // cannot change the tile's dimensions (a resizable image rendered
        // directly here proposed its own size and made the grid jump).
        Color.clear
            .overlay {
                if !isPlaying, let key, let image = cache.image(for: key) {
                    Image(uiImage: image)
                        .resizable()
                        .aspectRatio(contentMode: contentMode)
                }
                // No picture yet: draw nothing and let the background + spinner
                // show. A poster is best-effort; a camera with detection off
                // and an unreachable CGI simply has no cached frame, and that
                // must never surface as an error.
            }
            .clipped()
            // Purely decorative, and it sits UNDER the controls.
            .allowsHitTesting(false)
            .accessibilityHidden(true)
            // While waiting for video, keep the picture current. Cancelled the
            // moment video plays or the view goes away.
            .task(id: RefreshID(url: url, isPlaying: isPlaying)) {
                guard !isPlaying, let url, let key else { return }
                while !Task.isCancelled {
                    await cache.refresh(key, from: url)
                    try? await Task.sleep(nanoseconds: UInt64(LiveFrameCache.refreshAfter * 1_000_000_000))
                }
            }
    }
}
