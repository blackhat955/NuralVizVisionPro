#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "RenderPipelines.hpp"

// Vertex descriptor matching MeshGenerator::Vertex:
//   float3 position (offset 0)
//   float3 normal   (offset 12)
//   float2 texCoord (offset 24)
//   stride = 32
static MTLVertexDescriptor* createMeshVertexDescriptor()
{
    MTLVertexDescriptor* desc = [[MTLVertexDescriptor alloc] init];

    // Attribute 0: position (float3)
    desc.attributes[0].format = MTLVertexFormatFloat3;
    desc.attributes[0].offset = 0;
    desc.attributes[0].bufferIndex = 0;

    // Attribute 1: normal (float3)
    desc.attributes[1].format = MTLVertexFormatFloat3;
    desc.attributes[1].offset = 12;
    desc.attributes[1].bufferIndex = 0;

    // Attribute 2: texCoord (float2)
    desc.attributes[2].format = MTLVertexFormatFloat2;
    desc.attributes[2].offset = 24;
    desc.attributes[2].bufferIndex = 0;

    // Layout for buffer 0
    desc.layouts[0].stride = 32;
    desc.layouts[0].stepRate = 1;
    desc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

    return desc;
}

id<MTLRenderPipelineState> RenderPipelines::createNeuronPipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                                  int sampleCount, int maxAmplification)
{
    // Validate shader functions exist
    id<MTLFunction> vertexFunction = [library newFunctionWithName:@"neuron_vertex"];
    if (!vertexFunction) {
        NSLog(@"ERROR: Failed to find neuron_vertex function in Metal library");
        return nil;
    }
    
    id<MTLFunction> fragmentFunction = [library newFunctionWithName:@"neuron_fragment"];
    if (!fragmentFunction) {
        NSLog(@"ERROR: Failed to find neuron_fragment function in Metal library");
        return nil;
    }
    
    MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.label = @"NeuronPipeline";
    descriptor.vertexFunction = vertexFunction;
    descriptor.fragmentFunction = fragmentFunction;
    descriptor.vertexDescriptor = createMeshVertexDescriptor();
    
    // Configure color attachment
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    descriptor.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
    
    // Configure depth
    descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    
    // Set sample count (validate it's supported)
    if (sampleCount > 1 && [device supportsTextureSampleCount:sampleCount]) {
        descriptor.rasterSampleCount = sampleCount;
    } else {
        descriptor.rasterSampleCount = 1;
    }
    
    // Only set amplification if device supports it
    if (maxAmplification > 1 && device.supportsVertexAmplificationCount) {
        descriptor.maxVertexAmplificationCount = maxAmplification;
    }

    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        NSLog(@"ERROR: Failed to create neuron pipeline: %@", error.localizedDescription);
        if (error.userInfo) {
            NSLog(@"Error details: %@", error.userInfo);
        }
    }
    return pipeline;
}

id<MTLRenderPipelineState> RenderPipelines::createConnectionPipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                                      int sampleCount, int maxAmplification)
{
    // Validate shader functions exist
    id<MTLFunction> vertexFunction = [library newFunctionWithName:@"connection_vertex"];
    if (!vertexFunction) {
        NSLog(@"ERROR: Failed to find connection_vertex function in Metal library");
        return nil;
    }
    
    id<MTLFunction> fragmentFunction = [library newFunctionWithName:@"connection_fragment"];
    if (!fragmentFunction) {
        NSLog(@"ERROR: Failed to find connection_fragment function in Metal library");
        return nil;
    }
    
    MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.label = @"ConnectionPipeline";
    descriptor.vertexFunction = vertexFunction;
    descriptor.fragmentFunction = fragmentFunction;
    descriptor.vertexDescriptor = createMeshVertexDescriptor();
    
    // Configure color attachment
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    descriptor.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
    
    // Configure depth
    descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    
    // Set sample count (validate it's supported)
    if (sampleCount > 1 && [device supportsTextureSampleCount:sampleCount]) {
        descriptor.rasterSampleCount = sampleCount;
    } else {
        descriptor.rasterSampleCount = 1;
    }
    
    // Only set amplification if device supports it
    if (maxAmplification > 1 && device.supportsVertexAmplificationCount) {
        descriptor.maxVertexAmplificationCount = maxAmplification;
    }

    // Alpha blending for connections
    descriptor.colorAttachments[0].blendingEnabled = YES;
    descriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    descriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    descriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    descriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;

    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        NSLog(@"ERROR: Failed to create connection pipeline: %@", error.localizedDescription);
        if (error.userInfo) {
            NSLog(@"Error details: %@", error.userInfo);
        }
    }
    return pipeline;
}

id<MTLRenderPipelineState> RenderPipelines::createParticlePipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                                    int sampleCount, int maxAmplification)
{
    // Validate shader functions exist
    id<MTLFunction> vertexFunction = [library newFunctionWithName:@"activation_particle_vertex"];
    if (!vertexFunction) {
        NSLog(@"ERROR: Failed to find activation_particle_vertex function in Metal library");
        return nil;
    }
    
    id<MTLFunction> fragmentFunction = [library newFunctionWithName:@"activation_particle_fragment"];
    if (!fragmentFunction) {
        NSLog(@"ERROR: Failed to find activation_particle_fragment function in Metal library");
        return nil;
    }
    
    MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.label = @"ParticlePipeline";
    descriptor.vertexFunction = vertexFunction;
    descriptor.fragmentFunction = fragmentFunction;
    
    // Configure color attachment
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    descriptor.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
    
    // Configure depth
    descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    
    // Set sample count (validate it's supported)
    if (sampleCount > 1 && [device supportsTextureSampleCount:sampleCount]) {
        descriptor.rasterSampleCount = sampleCount;
    } else {
        descriptor.rasterSampleCount = 1;
    }
    
    // Only set amplification if device supports it
    if (maxAmplification > 1 && device.supportsVertexAmplificationCount) {
        descriptor.maxVertexAmplificationCount = maxAmplification;
    }

    // Additive blending for particles
    descriptor.colorAttachments[0].blendingEnabled = YES;
    descriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    descriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
    descriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    descriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;

    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        NSLog(@"ERROR: Failed to create particle pipeline: %@", error.localizedDescription);
        if (error.userInfo) {
            NSLog(@"Error details: %@", error.userInfo);
        }
    }
    return pipeline;
}

id<MTLComputePipelineState> RenderPipelines::createParticleComputePipeline(id<MTLDevice> device, id<MTLLibrary> library)
{
    id<MTLFunction> function = [library newFunctionWithName:@"activation_particle_compute_simple"];
    if (!function) {
        NSLog(@"Failed to find activation_particle_compute_simple function");
        return nil;
    }

    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
        NSLog(@"Failed to create particle compute pipeline: %@", error.localizedDescription);
    }
    return pipeline;
}
