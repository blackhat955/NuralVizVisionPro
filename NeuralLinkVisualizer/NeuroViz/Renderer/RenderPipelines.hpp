#pragma once

#import <Metal/Metal.h>

class RenderPipelines
{
public:
    static id<MTLRenderPipelineState> createNeuronPipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                            int sampleCount, int maxAmplification);
    static id<MTLRenderPipelineState> createConnectionPipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                                int sampleCount, int maxAmplification);
    static id<MTLRenderPipelineState> createParticlePipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                              int sampleCount, int maxAmplification);
    static id<MTLComputePipelineState> createParticleComputePipeline(id<MTLDevice> device, id<MTLLibrary> library);
};
