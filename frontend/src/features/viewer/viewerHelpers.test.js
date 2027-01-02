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

test('validateCoordinates matches authoritative STL/backend bounds and rejects empty/non-finite inputs', async () => {
  const {
    DOMAIN_BOUNDS,
    coordsApproximatelyEqual,
    formatCoordDisplay,
    formatLatencyMs,
    formatTemperatureK,
    parseStrictNumber,
    validateCoordinates,
  } = await import('./viewerHelpers.js')

  // Previously rejected real STL boundary vertices must pass without clamping
  const stlEdge = {
    x: -0.06704545021057129,
    y: -0.0009972804691642523,
    z: 0.019999999552965164,
    t: 5.25,
  }
  const edgeRes = validateCoordinates(stlEdge, DOMAIN_BOUNDS)
  assert.equal(edgeRes.valid, true)
  assert.equal(edgeRes.coordinates.x, stlEdge.x)
  assert.equal(edgeRes.coordinates.y, stlEdge.y)
  assert.equal(edgeRes.coordinates.t, 5.25)

  // Exact min and max boundaries
  assert.equal(
    validateCoordinates({ x: -0.0670455, y: -0.0009973, z: 0, t: 0 }).valid,
    true,
  )
  assert.equal(
    validateCoordinates({ x: 0.001, y: 0.038, z: 0.02, t: 10 }).valid,
    true,
  )

  // Out-of-domain values rejected (never silently clamped)
  assert.equal(validateCoordinates({ x: -0.067046, y: 0, z: 0, t: 0 }).valid, false)
  assert.equal(validateCoordinates({ x: 0.0011, y: 0, z: 0, t: 0 }).valid, false)
  assert.equal(validateCoordinates({ x: 0, y: -0.000998, z: 0, t: 0 }).valid, false)
  assert.equal(validateCoordinates({ x: 0, y: 0, z: 0.021, t: 0 }).valid, false)
  assert.equal(validateCoordinates({ x: 0, y: 0, z: 0, t: 10.01 }).valid, false)

  // Empty strings, whitespace, null, booleans, NaN, Infinity never coerce to 0
  for (const bad of ['', '   ', null, undefined, true, false, NaN, Infinity, -Infinity]) {
    assert.equal(parseStrictNumber(bad), null)
    assert.equal(validateCoordinates({ x: bad, y: 0, z: 0, t: 5 }).valid, false)
  }

  // Formatting never coerces missing values to 0
  assert.equal(formatTemperatureK(null), '—')
  assert.equal(formatTemperatureK(undefined), '—')
  assert.equal(formatTemperatureK(''), '—')
  assert.equal(formatTemperatureK(938.725), '938.73 K')
  assert.equal(formatLatencyMs(null), '—')
  assert.equal(formatLatencyMs(-5), '—')
  assert.equal(formatLatencyMs(12.34), '12.3 ms')
  assert.equal(formatCoordDisplay(-0.04426195099949837, 6), '-0.044262')
  assert.equal(coordsApproximatelyEqual(stlEdge, { ...stlEdge }), true)
  assert.equal(coordsApproximatelyEqual(stlEdge, { ...stlEdge, t: 5.5 }), false)
})

test('computeCameraFraming vertex-aware solver targets 60–70% projected height on real STL aspect ratios', async () => {
  const fs = await import('node:fs')
  const buf = fs.readFileSync(
    new URL('../../../../data/meshes/turbine_blade.stl', import.meta.url),
  )
  const triCount = buf.readUInt32LE(80)
  const raw = new Float32Array(triCount * 9)
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let minZ = Infinity
  let maxZ = -Infinity

  for (let i = 0; i < triCount; i++) {
    const base = 84 + i * 50 + 12
    for (let v = 0; v < 3; v++) {
      const x = buf.readFloatLE(base + v * 12)
      const y = buf.readFloatLE(base + v * 12 + 4)
      const z = buf.readFloatLE(base + v * 12 + 8)
      const outIdx = i * 9 + v * 3
      raw[outIdx] = x
      raw[outIdx + 1] = y
      raw[outIdx + 2] = z
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
      if (z < minZ) minZ = z
      if (z > maxZ) maxZ = z
    }
  }

  const cx = (minX + maxX) * 0.5
  const cy = (minY + maxY) * 0.5
  const cz = (minZ + maxZ) * 0.5
  const { uniquePositions, uniqueCount } = deduplicateMeshVertices(raw)
  const centered = new Float32Array(uniqueCount * 3)
  for (let i = 0; i < uniqueCount; i++) {
    centered[i * 3] = uniquePositions[i * 3] - cx
    centered[i * 3 + 1] = uniquePositions[i * 3 + 1] - cy
    centered[i * 3 + 2] = uniquePositions[i * 3 + 2] - cz
  }

  for (const aspect of [1.8, 1.5, 1.3, 1.1]) {
    const framing = computeCameraFraming({
      sizeX: maxX - minX,
      sizeY: maxY - minY,
      sizeZ: maxZ - minZ,
      fovDeg: 45,
      aspect,
      fillFraction: 0.66,
      targetFillW: 0.78,
      vertices: centered,
    })
    assert.ok(
      framing.projectedHeightFraction >= 0.60 &&
        framing.projectedHeightFraction <= 0.70,
      `aspect ${aspect}: height ${(framing.projectedHeightFraction * 100).toFixed(1)}% outside 60–70%`,
    )
    assert.ok(
      framing.projectedWidthFraction <= 0.79,
      `aspect ${aspect}: width ${(framing.projectedWidthFraction * 100).toFixed(1)}% exceeds 79%`,
    )
    assert.ok(framing.minDistance < framing.distance)
    assert.ok(framing.maxDistance > framing.distance)
  }

  const portrait = computeCameraFraming({
    sizeX: maxX - minX,
    sizeY: maxY - minY,
    sizeZ: maxZ - minZ,
    fovDeg: 45,
    aspect: 0.75,
    fillFraction: 0.66,
    targetFillW: 0.78,
    vertices: centered,
  })
  assert.ok(portrait.projectedWidthFraction <= 0.79)
  assert.ok(portrait.projectedHeightFraction <= 0.67)
})

test('clampStlQueryCoordinate snaps only sub-micron float32 STL boundary rounding and rejects real violations', async () => {
  const { ADAPTER_BOUNDS, clampStlQueryCoordinate } = await import('./viewerHelpers.js')

  const snapped = clampStlQueryCoordinate(
    { x: -0.06704545021057129, y: -0.0009972804691642523, z: 0.01 },
    ADAPTER_BOUNDS,
  )
  assert.equal(snapped.x, -0.067045)
  assert.equal(snapped.y, -0.000997)
  assert.equal(snapped.z, 0.01)

  assert.throws(
    () => clampStlQueryCoordinate({ x: -0.068, y: 0.01, z: 0.01 }, ADAPTER_BOUNDS),
    /exceeds adapter tolerance/,
  )
})

test('getEffectivePredictionBounds enforces physical adapter limits and accepts exact boundaries', async () => {
  const { ADAPTER_BOUNDS, getEffectivePredictionBounds, validateCoordinates } =
    await import('./viewerHelpers.js')

  const bounds = getEffectivePredictionBounds('physical-benchmark-v2')
  assert.equal(bounds, ADAPTER_BOUNDS)
  assert.equal(bounds.x.min, -0.067045)
  assert.equal(bounds.y.min, -0.000997)
  assert.equal(getEffectivePredictionBounds(null), ADAPTER_BOUNDS)

  // Exact adapter boundaries pass
  assert.equal(
    validateCoordinates({ x: -0.067045, y: -0.000997, z: 0, t: 0 }, bounds).valid,
    true,
  )
  assert.equal(
    validateCoordinates({ x: 0.001, y: 0.038, z: 0.02, t: 10 }, bounds).valid,
    true,
  )

  // Just-inside values pass
  assert.equal(
    validateCoordinates({ x: -0.0670449, y: -0.0009969, z: 0.000001, t: 0.001 }, bounds).valid,
    true,
  )

  // Coordinates inside API validation bounds but outside adapter bounds are rejected client-side
  const badX = validateCoordinates({ x: -0.06704545, y: 0.01, z: 0.01, t: 5 }, bounds)
  assert.equal(badX.valid, false)
  assert.match(badX.error, /^X must be within \[-0\.067045, 0\.001\] m\.$/)

  const badXEdge = validateCoordinates({ x: -0.0670455, y: 0.01, z: 0.01, t: 5 }, bounds)
  assert.equal(badXEdge.valid, false)

  const badY = validateCoordinates({ x: -0.04, y: -0.00099728, z: 0.01, t: 5 }, bounds)
  assert.equal(badY.valid, false)
  assert.match(badY.error, /^Y must be within \[-0\.000997, 0\.038\] m\.$/)

  const badYEdge = validateCoordinates({ x: -0.04, y: -0.0009973, z: 0.01, t: 5 }, bounds)
  assert.equal(badYEdge.valid, false)
})

test('formatInputCoordDisplay improves readability without mutating precision or masking invalid bounds', async () => {
  const { ADAPTER_BOUNDS, formatInputCoordDisplay } = await import('./viewerHelpers.js')

  assert.equal(
    formatInputCoordDisplay('-0.04426195099949837', ADAPTER_BOUNDS.x, 7),
    '-0.044262',
  )
  assert.equal(
    formatInputCoordDisplay('0.018594497814774513', ADAPTER_BOUNDS.y, 7),
    '0.0185945',
  )
  assert.equal(formatInputCoordDisplay('1e-5', ADAPTER_BOUNDS.z, 7), '0.00001')
  assert.equal(formatInputCoordDisplay('1e-9', ADAPTER_BOUNDS.z, 7), '1e-9')
  assert.equal(formatInputCoordDisplay('-0', ADAPTER_BOUNDS.x, 7), '0')
  assert.equal(formatInputCoordDisplay('', ADAPTER_BOUNDS.x, 7), '')
  assert.equal(formatInputCoordDisplay('abc', ADAPTER_BOUNDS.x, 7), 'abc')

  // Out-of-bounds value is NEVER masked by rounding
  assert.equal(
    formatInputCoordDisplay('-0.06704545', ADAPTER_BOUNDS.x, 7),
    '-0.06704545',
  )
  assert.equal(
    formatInputCoordDisplay('-0.00099728', ADAPTER_BOUNDS.y, 7),
    '-0.00099728',
  )
})

test('resolveLabelForPointChange clears stale auto/restored labels and preserves custom user labels', async () => {
  const { resolveLabelForPointChange } = await import('./viewerHelpers.js')

  const centroid = { x: -0.04426195, y: 0.0185945, z: 0.01067846 }
  const picked = { x: -0.033449, y: 0.016074, z: 0.00869 }

  // Initial auto centroid -> selecting a different surface point clears label
  const fromAuto = resolveLabelForPointChange(
    'Blade Centroid',
    { source: 'auto-centroid', coord: centroid },
    picked,
  )
  assert.equal(fromAuto.label, '')
  assert.equal(fromAuto.meta.source, 'auto-point')

  // Restored Run #1 centroid -> selecting a different surface point clears label (F02)
  const fromRestored = resolveLabelForPointChange(
    'Blade Centroid',
    { source: 'restored', coord: centroid },
    picked,
  )
  assert.equal(fromRestored.label, '')
  assert.equal(fromRestored.meta.source, 'auto-point')

  // Same point within epsilon preserves auto/restored label
  const samePoint = resolveLabelForPointChange(
    'Blade Centroid',
    { source: 'restored', coord: centroid },
    { x: centroid.x + 1e-7, y: centroid.y, z: centroid.z },
  )
  assert.equal(samePoint.label, 'Blade Centroid')
  assert.equal(samePoint.meta.source, 'restored')

  // Explicit user custom label persists across point changes
  const fromUser = resolveLabelForPointChange(
    'Custom Leading Edge Probe',
    { source: 'user', coord: null },
    picked,
  )
  assert.equal(fromUser.label, 'Custom Leading Edge Probe')
  assert.equal(fromUser.meta.source, 'user')

  // Non-parseable/null next coord clears non-user label
  const partialEdit = resolveLabelForPointChange(
    'Blade Centroid',
    { source: 'auto-centroid', coord: centroid },
    null,
  )
  assert.equal(partialEdit.label, '')
})
