import SwiftUI

/**
 * The main entry point of the NeuroViz application.
 *
 * This structure defines the app itself and its content. It sets up the main
 * window group for the control panel and the immersive space for the 3D visualization.
 */
@main
struct NeuroVizApp: App {
    // The shared state of the application, accessible by all views.
    @StateObject private var appState = AppState()
    
    var body: some Scene {
        // The 2D window for controlling the visualization.
        WindowGroup {
            ControlPanelView()
                .environmentObject(appState)
        }
        
        // The immersive space where the 3D neural network is rendered.
        ImmersiveSpace(id: "neuroviz") {
            CompositorLayer(configuration: CompositorLayerConfiguration()) { layerRenderer in
                // The SpatialRenderer bridges Swift and the C++ Metal renderer.
                let renderer = SpatialRenderer(layerRenderer: layerRenderer, appState: appState)
            }
        }
    }
}