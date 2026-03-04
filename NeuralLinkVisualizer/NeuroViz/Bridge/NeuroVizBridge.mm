//
//  NeuroVizBridge.mm
//  NeuralLinkVisualizer
//
//  ObjC++ implementation bridging Swift to C++ Renderer
//

#import "NeuroVizBridge.h"
#include "../Renderer/Renderer.hpp"
#include "../NeuralNet/NetworkArchitectures.hpp"

@implementation NeuroVizBridge {
    std::unique_ptr<Renderer> _renderer;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (self) {
        _renderer = std::make_unique<Renderer>(device);
    }
    return self;
}

- (void)renderWithEncoder:(id<MTLRenderCommandEncoder>)encoder
          viewProjections:(const matrix_float4x4 *)viewProjections
                viewCount:(uint32_t)viewCount
                deltaTime:(float)deltaTime
                totalTime:(float)totalTime {
    if (!_renderer) return;

    // Build PerFrameUniforms from Swift-provided data
    PerFrameUniforms uniforms = {};
    for (uint32_t i = 0; i < viewCount && i < 2; i++) {
        uniforms.camera[i].viewProjectionMatrix = viewProjections[i];
        uniforms.camera[i].time = totalTime;
    }
    uniforms.deltaTime = deltaTime;
    uniforms.totalTime = totalTime;
    uniforms.viewCount = viewCount;

    _renderer->renderFrame(encoder, uniforms, viewCount);
}

- (void)setArchitecture:(NVArchitectureType)type {
    if (!_renderer) return;
    _renderer->setArchitecture(static_cast<int>(type));
}

- (void)setTraining:(BOOL)active {
    if (!_renderer) return;
    _renderer->setTraining(active);
}

- (void)setVisualizationMode:(NVVisualizationMode)mode {
    if (!_renderer) return;
    _renderer->setVisualizationMode(static_cast<int>(mode));
}

- (void)setColorScheme:(NVColorScheme)scheme {
    if (!_renderer) return;
    _renderer->setColorScheme(static_cast<int>(scheme));
}

- (void)setNetworkScale:(float)scale {
    // Currently no C++ API for this; stored in viz uniforms
}

- (NVTrainingMetrics)getTrainingMetrics {
    NVTrainingMetrics metrics = {};
    if (_renderer) {
        metrics = _renderer->getTrainingMetrics();
    }
    return metrics;
}

@end
