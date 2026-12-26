import { TEMP_COLOR_SCALE_K } from './temperatureMapping.js'

const UNIFORM_RANGE_EPSILON = 1e-6

function isFiniteNum(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

/**
 * Resolve the color-scale bounds for 'auto' or 'fixed' mode.
 * Applies a small epsilon guard when max === min to avoid division by zero.
 */
export function computeColorScaleBounds(
  mode = 'auto',
  activeRange = null,
  fixedRange = TEMP_COLOR_SCALE_K,
) {
  if (mode === 'fixed') {
    return {
      min: fixedRange.min,
      max: fixedRange.max,
      mode: 'fixed',
      isAuto: false,
    }
  }

  if (
    activeRange != null &&
    isFiniteNum(activeRange.min) &&
    isFiniteNum(activeRange.max)
  ) {
    if (Math.abs(activeRange.max - activeRange.min) < UNIFORM_RANGE_EPSILON) {
      return {
        min: activeRange.min - 0.5,
        max: activeRange.max + 0.5,
        mode: 'auto',
        isAuto: true,
      }
    }
    return {
      min: activeRange.min,
      max: activeRange.max,
      mode: 'auto',
      isAuto: true,
    }
  }

  return {
    min: fixedRange.min,
    max: fixedRange.max,
    mode: 'auto',
    isAuto: true,
  }
}

/**
 * Compute tight 3/4 isometric camera framing from blade bounding-box dimensions.
 * Ensures the blade fills roughly 55–65% of the limiting viewport dimension.
 */
export function computeCameraFraming({
  sizeX,
  sizeY,
  sizeZ,
  fovDeg = 45,
  aspect = 1.6,
  fillFraction = 0.55,
}) {
  const sx = isFiniteNum(sizeX) && sizeX > 0 ? sizeX : 1
  const sy = isFiniteNum(sizeY) && sizeY > 0 ? sizeY : 1
  const sz = isFiniteNum(sizeZ) && sizeZ > 0 ? sizeZ : 1
  const diagonal = Math.sqrt(sx * sx + sy * sy + sz * sz) || 1
  const radius = diagonal * 0.5

  const safeAspect = isFiniteNum(aspect) && aspect > 0 ? Math.max(aspect, 0.35) : 1.6
  const vFov = (fovDeg * Math.PI) / 180
  const hFov = 2 * Math.atan(Math.tan(vFov / 2) * safeAspect)
  const limitingHalfFov = Math.min(vFov, hFov) * 0.5

  const safeFill = isFiniteNum(fillFraction) ? Math.max(0.2, Math.min(0.95, fillFraction)) : 0.55
  const distance = radius / (Math.sin(limitingHalfFov) * safeFill)

  // Informative 3/4 isometric view direction (normalized)
  const dirX = 0.52
  const dirY = 0.42
  const dirZ = 0.74
  const dirLen = Math.sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ)

  return {
    position: [
      (dirX / dirLen) * distance,
      (dirY / dirLen) * distance,
      (dirZ / dirLen) * distance,
    ],
    target: [0, 0, 0],
    radius,
    diagonal,
    distance,
    near: Math.max(radius / 1000, 0.0001),
    far: radius * 40,
    minDistance: radius * 0.9,
    maxDistance: radius * 8,
  }
}

/**
 * Transform a physical coordinate (meters) into Three.js scene space using
 * the exact same translation applied to the STL mesh (`mesh.position.sub(center)`).
 */
export function toSceneProbePosition(probeCoord, meshCenter) {
  if (
    !probeCoord ||
    !meshCenter ||
    !isFiniteNum(probeCoord.x) ||
    !isFiniteNum(probeCoord.y) ||
    !isFiniteNum(probeCoord.z) ||
    !isFiniteNum(meshCenter.x) ||
    !isFiniteNum(meshCenter.y) ||
    !isFiniteNum(meshCenter.z)
  ) {
    return null
  }

  return [
    probeCoord.x - meshCenter.x,
    probeCoord.y - meshCenter.y,
    probeCoord.z - meshCenter.z,
  ]
}

/**
 * Deduplicate an unindexed STL Float32Array position buffer (3 floats per vertex).
 * Keeps the first encountered exact coordinates for each rounded spatial bucket.
 */
export function deduplicateMeshVertices(positionArray, precision = 1e-6) {
  const length = positionArray?.length ?? 0
  const originalCount = Math.floor(length / 3)
  if (originalCount === 0) {
    return {
      uniquePositions: new Float32Array(0),
      vertexToUniqueIndex: new Uint32Array(0),
      uniqueCount: 0,
      originalCount: 0,
    }
  }

  const safePrecision =
    isFiniteNum(precision) && precision > 0 ? precision : 1e-6
  const invPrecision = 1 / safePrecision

  const keyToIndex = new Map()
  const uniqueCoords = []
  const vertexToUniqueIndex = new Uint32Array(originalCount)

  for (let i = 0; i < originalCount; i++) {
    const base = i * 3
    const x = positionArray[base]
    const y = positionArray[base + 1]
    const z = positionArray[base + 2]

    const qx = Math.round(x * invPrecision) || 0
    const qy = Math.round(y * invPrecision) || 0
    const qz = Math.round(z * invPrecision) || 0
    const key = `${qx},${qy},${qz}`

    let uniqueIdx = keyToIndex.get(key)
    if (uniqueIdx === undefined) {
      uniqueIdx = uniqueCoords.length / 3
      keyToIndex.set(key, uniqueIdx)
      uniqueCoords.push(x, y, z)
    }
    vertexToUniqueIndex[i] = uniqueIdx
  }

  return {
    uniquePositions: new Float32Array(uniqueCoords),
    vertexToUniqueIndex,
    uniqueCount: uniqueCoords.length / 3,
    originalCount,
  }
}

/**
 * Expand unique-vertex temperatures back to the full unindexed vertex order.
 */
export function expandUniqueTemperatures(
  uniqueTemperatures,
  vertexToUniqueIndex,
) {
  const originalCount = vertexToUniqueIndex?.length ?? 0
  const expanded = new Array(originalCount)
  for (let i = 0; i < originalCount; i++) {
    expanded[i] = uniqueTemperatures[vertexToUniqueIndex[i]]
  }
  return expanded
}
