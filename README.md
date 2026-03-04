# 🧠 NEUROVIZ — visionOS Neural Network Training Visualizer

Real-time 3D visualization of neural networks during training on Apple Vision Pro.

## Concept

Users can visualize any neural network architecture in 3D space on Apple Vision Pro while it trains in real-time. They can:

- **Walk around** the network and view it from any angle
- **See neurons light up** as activations fire during forward passes
- **Watch gradient flow** backward through connections during backpropagation
- **Observe weights** change in real-time (connection thickness/color)
- **Interact with hands** — pinch a neuron to inspect its values, poke a layer to see details
- **See the loss landscape** as a 3D terrain that updates live
- Choose from preset architectures (MLP, CNN, Autoencoder, Transformer attention head)
- Load custom architectures via JSON config

This is a **fully immersive Metal app** using CompositorServices — NOT RealityKit.

## Tech Stack

- **SwiftUI**: App shell, ImmersiveSpace scene, 2D control panel window
- **CompositorServices**: CompositorLayer for Metal rendering in immersive space
- **Metal (C++)**: All rendering via metal-cpp, compute shaders for particle systems
- **C++ (metal-cpp + custom)**: Render engine, neural network simulator, math library
- **ARKit**: Head tracking (camera pose), hand tracking (interaction)
- **Accelerate**: Matrix operations for the neural network forward/backward pass
- **Spatial Audio**: Optional — sonify activations (neurons make sounds when they fire)

## How to Build

1.  Open `NeuroViz.xcodeproj` in Xcode.
2.  Select a visionOS simulator or a connected Apple Vision Pro device.
3.  Build and run the application.
