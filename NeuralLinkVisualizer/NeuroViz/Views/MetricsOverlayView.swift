import SwiftUI
import Charts

struct MetricsOverlayView: View {
    @EnvironmentObject var appState: AppState

    var body: some View {
        VStack {
            Text("Metrics").font(.headline)
            Text("Epoch: \(appState.currentEpoch)")
            Text("Loss: \(appState.currentLoss, specifier: "%.4f")")
            Text("Accuracy: \(appState.currentAccuracy, specifier: "%.2f")%")
            
            Chart(appState.lossHistory, id: \.self) { loss in
                LineMark(
                    x: .value("Batch", appState.lossHistory.firstIndex(of: loss) ?? 0),
                    y: .value("Loss", loss)
                )
            }
        }
        .padding()
        .glassBackgroundEffect()
    }
}
