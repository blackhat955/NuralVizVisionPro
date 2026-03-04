import Foundation

// Represents the different types of neural network architectures available.
_**// Each case corresponds to a preset network structure.**_
enum ArchitectureType {
    case mlp, cnn, autoencoder, transformer
}

// The different modes for visualizing the network's state.
enum VisualizationMode {
    case activations, gradients, weights, all
}

// The available color schemes for the visualization.
enum VisualizationColorScheme {
    case fire, ocean, matrix, synthwave
}

// A structure to hold information about a selected neuron for inspection.
struct NeuronInfo: Identifiable {
    let id = UUID()
    // TODO: Add properties for neuron info (e.g., activation, bias, etc.)
}

/**
 * A class that holds the shared state of the application.
 *
 * This object is passed around to different views and the renderer, allowing them
 * to stay in sync. When a property marked with `@Published` changes, any view
 * that uses this object will automatically update.
 */
class AppState: ObservableObject {
    // --- Network & Training State ---
    @Published var selectedArchitecture: ArchitectureType = .mlp
    @Published var isTraining: Bool = false
    @Published var trainingSpeed: Float = 1.0
    @Published var currentEpoch: Int = 0
    @Published var currentLoss: Float = 0.0
    @Published var currentAccuracy: Float = 0.0
    @Published var lossHistory: [Float] = []
    
    // --- Visualization State ---
    @Published var visualizationMode: VisualizationMode = .all
    @Published var selectedNeuronInfo: NeuronInfo? = nil
    @Published var showLossLandscape: Bool = false
    @Published var networkScale: Float = 1.0
    @Published var colorScheme: VisualizationColorScheme = .fire
    
    // --- Control Methods ---
    
    // Starts or resumes the training process.
    func startTraining() {
        isTraining = true
    }
    
    // Pauses the training process.
    func pauseTraining() {
        isTraining = false
    }
    
    // Resets the neural network to its initial state.
    func resetNetwork() {
        // TODO: Add logic to re-initialize the network's weights.
    }
    
    // Selects a new neural network architecture.
    func selectArchitecture(_ type: ArchitectureType) {
        selectedArchitecture = type
    }
    
    // Changes the visualization mode.
    func setVisualizationMode(_ mode: VisualizationMode) {
        visualizationMode = mode
    }
}