//
//  MeshGenerator.mm
//  NeuroViz
//
//  Implementation of procedural mesh generation
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "MeshGenerator.hpp"
#include <cmath>

namespace neuroviz {

MeshGenerator::MeshGenerator(id<MTLDevice> device)
    : m_device(device)
    , m_sphereVertexBuffer(nil)
    , m_sphereIndexBuffer(nil)
    , m_cylinderVertexBuffer(nil)
    , m_cylinderIndexBuffer(nil)
{
    buildUnitMeshes();
}

MeshGenerator::~MeshGenerator()
{
    // ARC handles cleanup
}

// ============================================================================
// Sphere Generation
// ============================================================================

MeshData MeshGenerator::generateSphere(float radius, int sectors, int stacks)
{
    MeshData mesh;
    
    float sectorStep = 2.0f * M_PI / sectors;
    float stackStep = M_PI / stacks;
    
    // Generate vertices
    for (int stack = 0; stack <= stacks; ++stack) {
        float stackAngle = M_PI / 2 - stack * stackStep;
        float xy = radius * cosf(stackAngle);
        float z = radius * sinf(stackAngle);
        
        for (int sector = 0; sector <= sectors; ++sector) {
            float sectorAngle = sector * sectorStep;
            
            Vertex vertex;
            vertex.position.x = xy * cosf(sectorAngle);
            vertex.position.y = xy * sinf(sectorAngle);
            vertex.position.z = z;
            
            // Normalized normal
            simd_float3 normal = simd_normalize(vertex.position);
            vertex.normal = normal;
            
            // Texture coordinates
            vertex.texCoord.x = (float)sector / sectors;
            vertex.texCoord.y = (float)stack / stacks;
            
            mesh.vertices.push_back(vertex);
        }
    }
    
    // Generate indices
    for (int stack = 0; stack < stacks; ++stack) {
        int k1 = stack * (sectors + 1);
        int k2 = k1 + sectors + 1;
        
        for (int sector = 0; sector < sectors; ++sector, ++k1, ++k2) {
            if (stack != 0) {
                mesh.indices.push_back(k1);
                mesh.indices.push_back(k2);
                mesh.indices.push_back(k1 + 1);
            }
            
            if (stack != (stacks - 1)) {
                mesh.indices.push_back(k1 + 1);
                mesh.indices.push_back(k2);
                mesh.indices.push_back(k2 + 1);
            }
        }
    }
    
    return mesh;
}

// ============================================================================
// Cylinder Generation
// ============================================================================

MeshData MeshGenerator::generateCylinder(float radius, float height, int segments)
{
    MeshData mesh;
    
    float angleStep = 2.0f * M_PI / segments;
    float halfHeight = height * 0.5f;
    
    // Generate vertices for cylinder body
    for (int i = 0; i <= segments; ++i) {
        float angle = i * angleStep;
        float x = radius * cosf(angle);
        float y = radius * sinf(angle);
        
        // Bottom vertex
        Vertex bottomVert;
        bottomVert.position = simd_make_float3(x, y, -halfHeight);
        bottomVert.normal = simd_normalize(simd_make_float3(x, y, 0.0f));
        bottomVert.texCoord = simd_make_float2((float)i / segments, 0.0f);
        mesh.vertices.push_back(bottomVert);
        
        // Top vertex
        Vertex topVert;
        topVert.position = simd_make_float3(x, y, halfHeight);
        topVert.normal = simd_normalize(simd_make_float3(x, y, 0.0f));
        topVert.texCoord = simd_make_float2((float)i / segments, 1.0f);
        mesh.vertices.push_back(topVert);
    }
    
    // Generate indices for cylinder body
    for (int i = 0; i < segments; ++i) {
        int bottomLeft = i * 2;
        int bottomRight = bottomLeft + 2;
        int topLeft = bottomLeft + 1;
        int topRight = bottomRight + 1;
        
        // Triangle 1
        mesh.indices.push_back(bottomLeft);
        mesh.indices.push_back(topLeft);
        mesh.indices.push_back(bottomRight);
        
        // Triangle 2
        mesh.indices.push_back(bottomRight);
        mesh.indices.push_back(topLeft);
        mesh.indices.push_back(topRight);
    }
    
    return mesh;
}

// ============================================================================
// Plane Generation
// ============================================================================

MeshData MeshGenerator::generatePlane(float width, float height)
{
    MeshData mesh;
    
    float halfWidth = width * 0.5f;
    float halfHeight = height * 0.5f;
    
    // Four corners
    Vertex v0, v1, v2, v3;
    
    v0.position = simd_make_float3(-halfWidth, -halfHeight, 0.0f);
    v0.normal = simd_make_float3(0.0f, 0.0f, 1.0f);
    v0.texCoord = simd_make_float2(0.0f, 0.0f);
    
    v1.position = simd_make_float3(halfWidth, -halfHeight, 0.0f);
    v1.normal = simd_make_float3(0.0f, 0.0f, 1.0f);
    v1.texCoord = simd_make_float2(1.0f, 0.0f);
    
    v2.position = simd_make_float3(-halfWidth, halfHeight, 0.0f);
    v2.normal = simd_make_float3(0.0f, 0.0f, 1.0f);
    v2.texCoord = simd_make_float2(0.0f, 1.0f);
    
    v3.position = simd_make_float3(halfWidth, halfHeight, 0.0f);
    v3.normal = simd_make_float3(0.0f, 0.0f, 1.0f);
    v3.texCoord = simd_make_float2(1.0f, 1.0f);
    
    mesh.vertices = { v0, v1, v2, v3 };
    mesh.indices = { 0, 1, 2, 2, 1, 3 };
    
    return mesh;
}

// ============================================================================
// Buffer Creation
// ============================================================================

id<MTLBuffer> MeshGenerator::createVertexBuffer(const MeshData& mesh)
{
    if (mesh.vertices.empty()) return nil;
    
    return [m_device newBufferWithBytes:mesh.vertices.data()
                                 length:mesh.vertexDataSize()
                                options:MTLResourceStorageModeShared];
}

id<MTLBuffer> MeshGenerator::createIndexBuffer(const MeshData& mesh)
{
    if (mesh.indices.empty()) return nil;
    
    return [m_device newBufferWithBytes:mesh.indices.data()
                                 length:mesh.indexDataSize()
                                options:MTLResourceStorageModeShared];
}

// ============================================================================
// Pre-built Unit Meshes
// ============================================================================

void MeshGenerator::buildUnitMeshes()
{
    // Create unit sphere (radius = 1.0)
    m_unitSphere = generateSphere(1.0f, 24, 16);
    m_sphereVertexBuffer = createVertexBuffer(m_unitSphere);
    m_sphereIndexBuffer = createIndexBuffer(m_unitSphere);
    
    // Create unit cylinder (radius = 1.0, height = 1.0)
    m_unitCylinder = generateCylinder(1.0f, 1.0f, 24);
    m_cylinderVertexBuffer = createVertexBuffer(m_unitCylinder);
    m_cylinderIndexBuffer = createIndexBuffer(m_unitCylinder);
}

} // namespace neuroviz
