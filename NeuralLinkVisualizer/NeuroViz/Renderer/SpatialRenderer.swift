//
//  Renderer.swift
//  NeuralLinkVisualizer
//
//  Created by DURGESH TIWARI on 3/4/26.
//

import CompositorServices
import Metal
import MetalKit
import simd

nonisolated let alignedViewProjectionArraySize = (MemoryLayout<ViewProjectionArray>.size + 0xFF) & -0x100

nonisolated let maxBuffersInFlight = 3

extension MTLDevice {
    nonisolated var supportsMSAA: Bool {
        supports32BitMSAA && supportsTextureSampleCount(4)
    }

    nonisolated var rasterSampleCount: Int {
        supportsMSAA ? 4 : 1
    }
}

extension LayerRenderer.Clock.Instant {
    nonisolated var timeInterval: TimeInterval {
        let components = LayerRenderer.Clock.Instant.epoch.duration(to: self).components
        let nanoseconds = TimeInterval(components.attoseconds / 1_000_000_000)
        return TimeInterval(components.seconds) + (nanoseconds / TimeInterval(NSEC_PER_SEC))
    }
}

final class RendererTaskExecutor: TaskExecutor {
    private let queue = DispatchQueue(label: "RenderThreadQueue", qos: .userInteractive)

    func enqueue(_ job: UnownedJob) {
        queue.async {
          job.runSynchronously(on: self.asUnownedSerialExecutor())
        }
    }

    nonisolated func asUnownedSerialExecutor() -> UnownedTaskExecutor {
        return UnownedTaskExecutor(ordinary: self)
    }

    static var shared: RendererTaskExecutor = RendererTaskExecutor()
}

/**
 * This is the main class that bridges the Swift world with the C++ Metal renderer.
 * It sets up the rendering environment, manages the render loop, and passes data
 * to the C++ side.
 */
actor Renderer {

    // Metal objects for rendering
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    #if !targetEnvironment(simulator)
    let residencySets: [MTLResidencySet]
    let commandQueueResidencySet: MTLResidencySet
    #endif

    // Handles depth testing to make sure objects appear in the correct order
    let depthState: MTLDepthStencilState
    // Used to synchronize the CPU and GPU
    let endFrameEvent: MTLSharedEvent
    var committedFrameIndex: UInt64 = 0

    // Manages rendering targets for each drawable
    var perDrawableTarget = [LayerRenderer.Drawable.Target: DrawableTarget]()

    // Provides head tracking data from ARKit
    let worldTracking: WorldTrackingProvider
    let layerRenderer: LayerRenderer
    let appModel: AppModel

    // The bridge to the C++ NeuroViz rendering code
    let bridge: NeuroVizBridge

    // --- State tracking to detect changes --- 
    var lastArchitecture: NVArchitectureType = .MLP
    var lastTraining: Bool = false
    var lastVizMode: NVVisualizationMode = .all
    var lastColorScheme: NVColorScheme = .fire
    var startTime: TimeInterval = 0
    var lastFrameTime: TimeInterval = 0

    /**
     * Initializes the renderer.
     *
     * - Parameters:
     *   - layerRenderer: The layer renderer provided by CompositorServices.
     *   - appModel: The shared application state.
     */
    init(_ layerRenderer: LayerRenderer, appModel: AppModel) {
        self.layerRenderer = layerRenderer
        self.device = layerRenderer.device
        self.appModel = appModel

        let device = self.device
        self.commandQueue = self.device.makeCommandQueue()!

        #if !targetEnvironment(simulator)
        let residencySetDesc = MTLResidencySetDescriptor()
        residencySetDesc.initialCapacity = 3
        self.residencySets = (0...maxBuffersInFlight).map { _ in try! device.makeResidencySet(descriptor: residencySetDesc) }
        #endif

        self.endFrameEvent = device.makeSharedEvent()!
        self.endFrameEvent.signaledValue = UInt64(maxBuffersInFlight)
        committedFrameIndex = UInt64(maxBuffersInFlight)

        self.depthState = Self.buildDepthStencilState(device: device)

        // Create the C++ bridge
        self.bridge = NeuroVizBridge(device: device)

        #if !targetEnvironment(simulator)
        let cqResDesc = MTLResidencySetDescriptor()
        cqResDesc.initialCapacity = 2
        let residencySet = try! self.device.makeResidencySet(descriptor: cqResDesc)
        residencySet.commit()
        commandQueueResidencySet = residencySet
        commandQueue.addResidencySet(residencySet)
        #endif

        worldTracking = WorldTrackingProvider()
    }

    private func startARSession(_ arSession: ARKitSession) async {
        do {
            try await arSession.run([worldTracking])
        } catch {
            fatalError("Failed to initialize ARSession")
        }
    }

    @MainActor
    static func startRenderLoop(_ layerRenderer: LayerRenderer, appModel: AppModel, arSession: ARKitSession) {
        Task(executorPreference: RendererTaskExecutor.shared) {
            let renderer = Renderer(layerRenderer, appModel: appModel)
            await renderer.startARSession(arSession)
            await renderer.renderLoop()
        }
    }

    static func buildDepthStencilState(device: MTLDevice) -> MTLDepthStencilState {
        let depthStateDescriptor = MTLDepthStencilDescriptor()
        depthStateDescriptor.depthCompareFunction = MTLCompareFunction.greater
        depthStateDescriptor.isDepthWriteEnabled = true
        return device.makeDepthStencilState(descriptor: depthStateDescriptor)!
    }

    private func syncAppState() async {
        // Read AppState properties from the MainActor
        let arch: NVArchitectureType
        let selectedArch = await appModel.selectedArchitecture
        switch selectedArch {
        case .mlp: arch = .MLP
        case .cnn: arch = .CNN
        case .autoencoder: arch = .autoencoder
        case .transformer: arch = .transformer
        }

        let vizMode: NVVisualizationMode
        let selectedVizMode = await appModel.visualizationMode
        switch selectedVizMode {
        case .activations: vizMode = .activations
        case .gradients: vizMode = .gradients
        case .weights: vizMode = .weights
        case .all: vizMode = .all
        }

        let colorScheme: NVColorScheme
        let selectedColorScheme = await appModel.colorScheme
        switch selectedColorScheme {
        case .fire: colorScheme = .fire
        case .ocean: colorScheme = .ocean
        case .matrix: colorScheme = .matrix
        case .synthwave: colorScheme = .synthwave
        }

        let isTraining = await appModel.isTraining

        if arch != lastArchitecture {
            bridge.setArchitecture(arch)
            lastArchitecture = arch
        }
        if isTraining != lastTraining {
            bridge.setTraining(isTraining)
            lastTraining = isTraining
        }
        if vizMode != lastVizMode {
            bridge.setVisualizationMode(vizMode)
            lastVizMode = vizMode
        }
        if colorScheme != lastColorScheme {
            bridge.setColorScheme(colorScheme)
            lastColorScheme = colorScheme
        }
    }

    private func updateDynamicBufferState(frameIndex: UInt64) {
        #if !targetEnvironment(simulator)
        let bufferIndex = Int(frameIndex % UInt64(maxBuffersInFlight))
        residencySets[bufferIndex].removeAllAllocations()
        residencySets[bufferIndex].commit()
        #endif

        perDrawableTarget = perDrawableTarget.filter { $0.value.lastUsedFrameIndex + 90 > frameIndex }
    }

    func renderFrame() async {
        guard let frame = layerRenderer.queryNextFrame() else { return }

        guard self.endFrameEvent.wait(untilSignaledValue: committedFrameIndex - UInt64(maxBuffersInFlight), timeoutMS: 10000) else {
            return
        }

        frame.startUpdate()

        self.updateDynamicBufferState(frameIndex: frame.frameIndex)

        // Sync AppState to bridge
        await syncAppState()

        frame.endUpdate()

        guard let timing = frame.predictTiming() else { return }
        LayerRenderer.Clock().wait(until: timing.optimalInputTime)

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            fatalError("Failed to create command buffer")
        }

        #if !targetEnvironment(simulator)
        let bufferIndex = Int(frame.frameIndex % UInt64(maxBuffersInFlight))
        commandBuffer.useResidencySet(self.residencySets[bufferIndex])
        #endif

        let drawables = frame.queryDrawables()
        guard !drawables.isEmpty else { return }

        frame.startSubmission()

        for drawable in drawables {
            render(drawable: drawable, commandBuffer: commandBuffer, frameIndex: frame.frameIndex)
        }

        committedFrameIndex += 1

        commandBuffer.encodeSignalEvent(self.endFrameEvent, value: committedFrameIndex)

        commandBuffer.commit()

        frame.endSubmission()

        // Pull training metrics back to AppState
        if lastTraining {
            let metrics = bridge.getTrainingMetrics()
            Task { @MainActor in
                appModel.updateMetrics(loss: metrics.loss, accuracy: metrics.accuracy, epoch: Int(metrics.epoch))
            }
        }
    }

    func render(drawable: LayerRenderer.Drawable, commandBuffer: MTLCommandBuffer, frameIndex: UInt64) {
        let time = drawable.frameTiming.presentationTime.timeInterval
        let deviceAnchor = worldTracking.queryDeviceAnchor(atTimestamp: time)

        drawable.deviceAnchor = deviceAnchor

        if perDrawableTarget[drawable.target] == nil {
            perDrawableTarget[drawable.target] = .init(drawable: drawable)
        }
        let drawableTarget = perDrawableTarget[drawable.target]!

        let uniformBufferIndex = Int(frameIndex % UInt64(maxBuffersInFlight))
        drawableTarget.updateBufferState(uniformBufferIndex: uniformBufferIndex, frameIndex: frameIndex)
        drawableTarget.updateViewProjectionArray(drawable: drawable)

        let renderPassDescriptor = MTLRenderPassDescriptor()

        if device.supportsMSAA {
            let renderTargets = drawableTarget.memorylessTargets[uniformBufferIndex]
            assert(renderTargets.color.width == drawable.colorTextures[0].width)
            assert(renderTargets.color.height == drawable.colorTextures[0].height)

            renderPassDescriptor.colorAttachments[0].resolveTexture = drawable.colorTextures[0]
            renderPassDescriptor.colorAttachments[0].texture = renderTargets.color
            renderPassDescriptor.depthAttachment.resolveTexture = drawable.depthTextures[0]
            renderPassDescriptor.depthAttachment.texture = renderTargets.depth

            renderPassDescriptor.colorAttachments[0].storeAction = .multisampleResolve
            renderPassDescriptor.depthAttachment.storeAction = .multisampleResolve
        } else {
            renderPassDescriptor.colorAttachments[0].texture = drawable.colorTextures[0]
            renderPassDescriptor.depthAttachment.texture = drawable.depthTextures[0]

            renderPassDescriptor.colorAttachments[0].storeAction = .store
            renderPassDescriptor.depthAttachment.storeAction = .store
        }

        renderPassDescriptor.colorAttachments[0].loadAction = .clear
        renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0)
        renderPassDescriptor.depthAttachment.loadAction = .clear
        renderPassDescriptor.depthAttachment.clearDepth = 0.0
        renderPassDescriptor.rasterizationRateMap = drawable.rasterizationRateMaps.first
        if layerRenderer.configuration.layout == .layered {
            renderPassDescriptor.renderTargetArrayLength = drawable.views.count
        }

        #if !targetEnvironment(simulator)
        let bufferIndex = Int(frameIndex % UInt64(maxBuffersInFlight))
        let residencySet = self.residencySets[bufferIndex]
        residencySet.addAllocations([
            drawable.colorTextures[0],
            drawable.depthTextures[0],
            drawableTarget.viewProjectionBuffer
        ])
        residencySet.commit()
        #endif

        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            fatalError("Failed to create render encoder")
        }

        renderEncoder.label = "NeuroViz Render Encoder"

        // Set viewports and vertex amplification
        let viewports = drawable.views.map { $0.textureMap.viewport }
        renderEncoder.setViewports(viewports)

        if drawable.views.count > 1 {
            var viewMappings = (0..<drawable.views.count).map {
                MTLVertexAmplificationViewMapping(viewportArrayIndexOffset: UInt32($0),
                                                  renderTargetArrayIndexOffset: UInt32($0))
            }
            renderEncoder.setVertexAmplificationCount(viewports.count, viewMappings: &viewMappings)
        }

        // Compute timing
        if startTime == 0 { startTime = time }
        let totalTime = Float(time - startTime)
        let deltaTime = lastFrameTime > 0 ? Float(time - lastFrameTime) : Float(1.0 / 90.0)
        lastFrameTime = time

        // Extract view-projection matrices for the bridge
        var viewProjections: (matrix_float4x4, matrix_float4x4) = (
            drawableTarget.viewProjectionArray[0].viewProjectionMatrix.0,
            drawable.views.count > 1
                ? drawableTarget.viewProjectionArray[0].viewProjectionMatrix.1
                : drawableTarget.viewProjectionArray[0].viewProjectionMatrix.0
        )

        // Call bridge to render neural network
        withUnsafePointer(to: &viewProjections) { ptr in
            ptr.withMemoryRebound(to: matrix_float4x4.self, capacity: 2) { vpPtr in
                bridge.render(with: renderEncoder,
                             viewProjections: vpPtr,
                             viewCount: UInt32(drawable.views.count),
                             deltaTime: deltaTime,
                             totalTime: totalTime)
            }
        }

        renderEncoder.endEncoding()

        drawable.encodePresent(commandBuffer: commandBuffer)
    }

    func renderLoop() async {
        while true {
            if layerRenderer.state == .invalidated {
                print("Layer is invalidated")
                Task { @MainActor in
                    appModel.immersiveSpaceState = .closed
                }
                return
            } else if layerRenderer.state == .paused {
                Task { @MainActor in
                    appModel.immersiveSpaceState = .inTransition
                }
                layerRenderer.waitUntilRunning()
                continue
            } else {
                Task { @MainActor in
                    if appModel.immersiveSpaceState != .open {
                        appModel.immersiveSpaceState = .open
                    }
                }
                await self.renderFrame()
            }
        }
    }
}

extension Renderer {
    class DrawableTarget {
        var lastUsedFrameIndex: UInt64

        let memorylessTargets: [(color: MTLTexture, depth: MTLTexture)]

        let viewProjectionBuffer: MTLBuffer

        var viewProjectionBufferOffset = 0

        var viewProjectionArray: UnsafeMutablePointer<ViewProjectionArray>

        nonisolated init(drawable: LayerRenderer.Drawable) {
            lastUsedFrameIndex = 0

            let device = drawable.colorTextures[0].device
            nonisolated func renderTarget(resolveTexture: MTLTexture) -> MTLTexture {
                assert(device.supportsMSAA)

                let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: resolveTexture.pixelFormat,
                                                                          width: resolveTexture.width,
                                                                          height: resolveTexture.height,
                                                                          mipmapped: false)
                descriptor.usage = .renderTarget
                descriptor.textureType = .type2DMultisampleArray
                descriptor.sampleCount = device.rasterSampleCount
                descriptor.storageMode = .memoryless
                descriptor.arrayLength = resolveTexture.arrayLength
                return device.makeTexture(descriptor: descriptor)!
            }

            if device.supportsMSAA {
                memorylessTargets = .init(repeating: (renderTarget(resolveTexture: drawable.colorTextures[0]),
                                                      renderTarget(resolveTexture: drawable.depthTextures[0])),
                                          count: maxBuffersInFlight)
            } else {
                memorylessTargets = []
            }

            let bufferSize = alignedViewProjectionArraySize * maxBuffersInFlight

            viewProjectionBuffer = device.makeBuffer(length: bufferSize,
                                                     options: [MTLResourceOptions.storageModeShared])!
            viewProjectionArray = UnsafeMutableRawPointer(viewProjectionBuffer.contents() + viewProjectionBufferOffset).bindMemory(to: ViewProjectionArray.self, capacity: 1)
        }
    }
}

extension Renderer.DrawableTarget {
    nonisolated func updateBufferState(uniformBufferIndex: Int, frameIndex: UInt64) {
        viewProjectionBufferOffset = alignedViewProjectionArraySize * uniformBufferIndex

        viewProjectionArray = UnsafeMutableRawPointer(viewProjectionBuffer.contents() + viewProjectionBufferOffset).bindMemory(to: ViewProjectionArray.self, capacity: 1)

        lastUsedFrameIndex = frameIndex
    }

    nonisolated func updateViewProjectionArray(drawable: LayerRenderer.Drawable) {
        let simdDeviceAnchor = drawable.deviceAnchor?.originFromAnchorTransform ?? matrix_identity_float4x4

        nonisolated func viewProjection(forViewIndex viewIndex: Int) -> float4x4 {
            let view = drawable.views[viewIndex]
            let viewMatrix = (simdDeviceAnchor * view.transform).inverse
            let projectionMatrix = drawable.computeProjection(viewIndex: viewIndex)

            return projectionMatrix * viewMatrix
        }

        viewProjectionArray[0].viewProjectionMatrix.0 = viewProjection(forViewIndex: 0)
        if drawable.views.count > 1 {
            viewProjectionArray[0].viewProjectionMatrix.1 = viewProjection(forViewIndex: 1)
        }
    }
}
