import SwiftUI

/**
 * The main 2D control panel for the NeuroViz application.
 *
 * This view provides users with controls to select the neural network architecture,
 * start and stop the training process, and open the immersive visualization.
 */
struct ControlPanelView: View {
    // The shared app state.
    @EnvironmentObject var appState: AppState
    // An environment value that allows opening the immersive space.
    @Environment(\.openImmersiveSpace) var openImmersiveSpace

    var body: some View {
        VStack {
            Text("NeuroViz Controls").font(.largeTitle)
            
            // A picker to select the neural network architecture.
            Picker("Architecture", selection: $appState.selectedArchitecture) {
                Text("MLP").tag(ArchitectureType.mlp)
                Text("CNN").tag(ArchitectureType.cnn)
                Text("Autoencoder").tag(ArchitectureType.autoencoder)
                Text("Transformer").tag(ArchitectureType.transformer)
            }
            .pickerStyle(SegmentedPickerStyle())
            
            // A button to start or pause the training.
            Button(appState.isTraining ? "Pause Training" : "Start Training") {
                appState.isTraining.toggle()
            }
            
            // A button to enter the immersive 3D visualization.
            Button("Enter Immersive") {
                Task {
                    await openImmersiveSpace(id: "neuroviz")
                }
            }
        }
        .padding()
        .glassBackgroundEffect()
    }
}