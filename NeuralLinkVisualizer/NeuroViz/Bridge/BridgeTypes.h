//
//  BridgeTypes.h
//  NeuralLinkVisualizer
//
//  Shared C types between Swift and C++/ObjC++
//

#ifndef BridgeTypes_h
#define BridgeTypes_h

#ifdef __METAL_VERSION__
#define NS_ENUM(_type, _name) enum _name : _type _name; enum _name : _type
typedef metal::int32_t EnumBackingType;
#else
#import <Foundation/Foundation.h>
typedef NSInteger EnumBackingType;
#endif

#include <simd/simd.h>

// ============================================================================
// NeuroViz Bridge Enums
// ============================================================================

typedef NS_ENUM(EnumBackingType, NVArchitectureType) {
    NVArchitectureTypeMLP         = 0,
    NVArchitectureTypeCNN         = 1,
    NVArchitectureTypeAutoencoder = 2,
    NVArchitectureTypeTransformer = 3,
};

typedef NS_ENUM(EnumBackingType, NVVisualizationMode) {
    NVVisualizationModeActivations = 0,
    NVVisualizationModeGradients   = 1,
    NVVisualizationModeWeights     = 2,
    NVVisualizationModeAll         = 3,
};

typedef NS_ENUM(EnumBackingType, NVColorScheme) {
    NVColorSchemeFire      = 0,
    NVColorSchemeOcean     = 1,
    NVColorSchemeMatrix    = 2,
    NVColorSchemeSynthwave = 3,
};

// ============================================================================
// NeuroViz Bridge Structs
// ============================================================================

typedef struct {
    float loss;
    float accuracy;
    int epoch;
} NVTrainingMetrics;

typedef struct {
    int layerIndex;
    int neuronIndex;
    float activation;
    float gradient;
} NVNeuronInfo;

// ============================================================================
// Legacy template types (used by SpatialRenderer.swift)
// ============================================================================

typedef NS_ENUM(EnumBackingType, BufferIndex) {
    BufferIndexMeshPositions  = 0,
    BufferIndexMeshGenerics   = 1,
    BufferIndexUniforms       = 2,
    BufferIndexViewProjection = 3,
};

typedef NS_ENUM(EnumBackingType, VertexAttribute) {
    VertexAttributePosition = 0,
    VertexAttributeTexcoord = 1,
};

typedef NS_ENUM(EnumBackingType, TextureIndex) {
    TextureIndexColor = 0,
};

typedef struct {
    matrix_float4x4 viewProjectionMatrix[2];
} ViewProjectionArray;

typedef struct {
    matrix_float4x4 modelMatrix;
} Uniforms;

#endif /* BridgeTypes_h */
