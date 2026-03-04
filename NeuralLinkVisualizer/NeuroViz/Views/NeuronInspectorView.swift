import SwiftUI

struct NeuronInspectorView: View {
    let neuronInfo: NeuronInfo

    var body: some View {
        VStack(alignment: .leading) {
            Text("Neuron Inspector").font(.headline)
            // Display neuron details from neuronInfo
        }
        .padding()
        .glassBackgroundEffect()
    }
}
