import test from 'node:test'
import assert from 'node:assert/strict'
import {
  computeCameraFraming,
  computeColorScaleBounds,
  deduplicateMeshVertices,
  expandUniqueTemperatures,
  findClosestPointOnMesh,
  formatSurfaceDistanceMm,
  toSceneProbePosition,
} from './viewerHelpers.js'

test('computeColorScaleBounds handles auto, uniform-range epsilon guard, fallback, and fixed modes', () => {
  assert.deepEqual(
    computeColorScaleBounds('auto', { min: 777.7, max: 967.2 }),
    { min: 777.7, max: 967.2, mode: 'auto', isAuto: true },
  )

  const uniform = computeColorScaleBounds('auto', { min: 800, max: 800 })
  assert.equal(uniform.isAuto, true)
  assert.ok(uniform.max > uniform.min)
  assert.equal(uniform.min, 799.5)
  assert.equal(uniform.max, 800.5)

  assert.deepEqual(computeColorScaleBounds('auto', null), {
    min: 300,
    max: 1300,
    mode: 'auto',
    isAuto: true,
  })

  assert.deepEqual(
    computeColorScaleBounds('fixed', { min: 777.7, max: 967.2 }),
    { min: 300, max: 1300, mode: 'fixed', isAuto: false },
  )
})

test('computeCameraFraming computes tighter distance and proportional zoom limits', () => {
  const framing = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 1.6,
    fillFraction: 0.55,
  })

  const tighter = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 1.6,
    fillFraction: 0.62,
  })
  assert.ok(framing.distance > tighter.distance)

  assert.equal(framing.position.length, 3)
  assert.deepEqual(framing.target, [0, 0, 0])
  assert.ok(framing.radius > 0.03 && framing.radius < 0.05)
  assert.ok(framing.distance > framing.radius * 2)
  assert.ok(framing.minDistance < framing.distance)
  assert.ok(framing.maxDistance > framing.distance)
  assert.ok(framing.near > 0 && framing.far > framing.maxDistance)

  // Narrower aspect ratio should pull camera further back to keep blade framed
  const narrow = computeCameraFraming({
    sizeX: 0.068,
    sizeY: 0.039,
    sizeZ: 0.02,
    fovDeg: 45,
    aspect: 0.6,
    fillFraction: 0.62,
  })
  assert.ok(narrow.distance > framing.distance)
})

test('toSceneProbePosition applies exact mesh centering translation and guards invalid input', () => {
  const center = { x: -0.0330229, y: 0.0185014, z: 0.01 }
  const probe = { x: -0.0330225, y: 0.0185015, z: 0.01 }
  const pos = toSceneProbePosition(probe, center)
  assert.equal(pos.length, 3)
  assert.ok(Math.abs(pos[0] - 0.0000004) < 1e-10)
  assert.ok(Math.abs(pos[1] - 0.0000001) < 1e-10)
  assert.equal(pos[2], 0)

  assert.equal(toSceneProbePosition(null, center), null)
  assert.equal(toSceneProbePosition(probe, null), null)
  assert.equal(toSceneProbePosition({ x: NaN, y: 0, z: 0 }, center), null)
})

test('deduplicateMeshVertices merges exact and within-precision duplicate STL vertices', () => {
  const positions = new Float32Array([
    0.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    // Duplicate of vertex 0 (within 1e-6 precision) and exact duplicate of vertex 1
    0.0000002, -0.0000001, 0.0,
    1.0, 0.0, 0.0,
    // New vertex
    0.0, 0.0, 1.0,
  ])

  const result = deduplicateMeshVertices(positions, 1e-6)
  assert.equal(result.originalCount, 6)
  assert.equal(result.uniqueCount, 4)
  assert.equal(result.uniquePositions.length, 12)
  assert.deepEqual(Array.from(result.vertexToUniqueIndex), [0, 1, 2, 0, 1, 3])
  // Preserves exact first-seen coordinates
  assert.equal(result.uniquePositions[0], 0.0)
  assert.equal(result.uniquePositions[1], 0.0)
  assert.equal(result.uniquePositions[2], 0.0)

  const empty = deduplicateMeshVertices(new Float32Array(0))
  assert.equal(empty.originalCount, 0)
  assert.equal(empty.uniqueCount, 0)
  assert.equal(empty.uniquePositions.length, 0)
  assert.equal(empty.vertexToUniqueIndex.length, 0)
})

test('expandUniqueTemperatures maps unique predictions back to full unindexed vertex order', () => {
  const positions = new Float32Array([
    0.1, 0.2, 0.3,
    0.4, 0.5, 0.6,
    0.1, 0.2, 0.3,
    0.7, 0.8, 0.9,
    0.4, 0.5, 0.6,
  ])
  const { vertexToUniqueIndex } = deduplicateMeshVertices(positions)
  const uniqueTemps = [350.5, 720.25, 980.0]

  const expanded = expandUniqueTemperatures(uniqueTemps, vertexToUniqueIndex)
  assert.deepEqual(expanded, [350.5, 720.25, 350.5, 980.0, 720.25])
})

test('findClosestPointOnMesh matches exact vertices, face interiors, and perpendicular off-surface projections', () => {
  // Single right triangle lying on plane z = 0.01 m, plus a second triangle along x
  const triangles = new Float32Array([
    0.0, 0.0, 0.01,
    0.02, 0.0, 0.01,
    0.0, 0.02, 0.01,
    0.02, 0.0, 0.01,
    0.02, 0.02, 0.01,
    0.0, 0.02, 0.01,
  ])

  // 1) Exact vertex stored in the Float32Array buffer
  const exactVertex = { x: triangles[3], y: triangles[4], z: triangles[5] }
  const vertexHit = findClosestPointOnMesh(exactVertex, triangles)
  assert.equal(vertexHit.distanceMm, 0)
  assert.equal(vertexHit.isOnSurface, true)
  assert.deepEqual(vertexHit.point, exactVertex)

  // 2) Interior point on a triangle face
  const interiorHit = findClosestPointOnMesh({ x: 0.005, y: 0.005, z: 0.01 }, triangles)
  assert.ok(interiorHit.distanceMm < 1e-6)
  assert.equal(interiorHit.isOnSurface, true)
  assert.ok(Math.abs(interiorHit.point.x - 0.005) < 1e-7)
  assert.ok(Math.abs(interiorHit.point.y - 0.005) < 1e-7)
  assert.ok(Math.abs(interiorHit.point.z - 0.01) < 1e-7)

  // 3) Off-surface point 2.40 mm above the face (perpendicular projection onto z = 0.01)
  const offFace = findClosestPointOnMesh({ x: 0.005, y: 0.005, z: 0.0124 }, triangles)
  assert.equal(offFace.isOnSurface, false)
  assert.ok(Math.abs(offFace.distanceMm - 2.4) < 1e-4)
  assert.ok(Math.abs(offFace.point.x - 0.005) < 1e-7)
  assert.ok(Math.abs(offFace.point.y - 0.005) < 1e-7)
  assert.ok(Math.abs(offFace.point.z - 0.01) < 1e-7)
  assert.equal(formatSurfaceDistanceMm(offFace.distanceMm), '2.40 mm')

  // 4) Edge projection beyond triangle boundary
  const offEdge = findClosestPointOnMesh({ x: -0.003, y: 0.01, z: 0.014 }, triangles)
  assert.equal(offEdge.isOnSurface, false)
  assert.ok(Math.abs(offEdge.distanceMm - 5.0) < 1e-4)
  assert.ok(Math.abs(offEdge.point.x - 0.0) < 1e-7)
  assert.ok(Math.abs(offEdge.point.y - 0.01) < 1e-7)
  assert.ok(Math.abs(offEdge.point.z - 0.01) < 1e-7)

  // Guards invalid / empty inputs
  assert.equal(findClosestPointOnMesh(null, triangles), null)
  assert.equal(findClosestPointOnMesh({ x: NaN, y: 0, z: 0 }, triangles), null)
  assert.equal(findClosestPointOnMesh({ x: 0, y: 0, z: 0 }, new Float32Array(6)), null)
  assert.equal(formatSurfaceDistanceMm(0), '0.00 mm')
  assert.equal(formatSurfaceDistanceMm(NaN), '—')
})
