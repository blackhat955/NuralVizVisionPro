import ARKit

class HandTracker {
    private let handTrackingProvider = HandTrackingProvider()

    func start() {
        // Start hand tracking
    }

    func getHandAnchors() -> (left: HandAnchor?, right: HandAnchor?) {
        let anchors = handTrackingProvider.latestHandTrackingOutput?.anchors
        let left = anchors?.first(where: { $0.chirality == .left })
        let right = anchors?.first(where: { $0.chirality == .right })
        return (left, right)
    }
}
