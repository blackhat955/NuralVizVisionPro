//
//  NeuroVizBridge.h
//  NeuralLinkVisualizer
//
//  ObjC bridge wrapping the C++ Renderer for Swift interop
//

#ifndef NeuroVizBridge_h
#define NeuroVizBridge_h

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "BridgeTypes.h"

@interface NeuroVizBridge : NSObject

- (instancetype)initWithDevice:(id<MTLDevice>)device;

/// Render the neural network visualization into the given render encoder.
/// viewProjections: pointer to float4x4[2] (left/right eye view-projection matrices)
- (void)renderWithEncoder:(id<MTLRenderCommandEncoder>)encoder
          viewProjections:(const matrix_float4x4 *)viewProjections
                viewCount:(uint32_t)viewCount
                deltaTime:(float)deltaTime
                totalTime:(float)totalTime;

// Configuration
- (void)setArchitecture:(NVArchitectureType)type;
- (void)setTraining:(BOOL)active;
- (void)setVisualizationMode:(NVVisualizationMode)mode;
- (void)setColorScheme:(NVColorScheme)scheme;
- (void)setNetworkScale:(float)scale;

// Metrics
- (NVTrainingMetrics)getTrainingMetrics;

@end

#endif /* NeuroVizBridge_h */
