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

export const SURFACE_TOLERANCE_MM = 0.25

/**
 * Format a surface distance in millimetres for compact UI display (e.g., "0.00 mm").
 */
export function formatSurfaceDistanceMm(distanceMm) {
  if (!isFiniteNum(distanceMm)) return '—'
  return `${Math.max(0, distanceMm).toFixed(2)} mm`
}

/**
 * Compute the exact closest point on any triangle of an unindexed STL Float32Array
 * position buffer (9 floats per triangle) using Ericson's analytical region test.
 * Pure JS (no Three.js import) so Node unit tests can execute it directly.
 */
export function findClosestPointOnMesh(
  rawPoint,
  positionArray,
  toleranceMm = SURFACE_TOLERANCE_MM,
) {
  if (
    !rawPoint ||
    !isFiniteNum(rawPoint.x) ||
    !isFiniteNum(rawPoint.y) ||
    !isFiniteNum(rawPoint.z) ||
    !positionArray ||
    positionArray.length < 9
  ) {
    return null
  }

  const px = rawPoint.x
  const py = rawPoint.y
  const pz = rawPoint.z
  const triangleFloats = Math.floor(positionArray.length / 9) * 9
  const safeTolerance =
    isFiniteNum(toleranceMm) && toleranceMm >= 0
      ? toleranceMm
      : SURFACE_TOLERANCE_MM

  let bestDistSq = Infinity
  let bestX = px
  let bestY = py
  let bestZ = pz

  for (let i = 0; i < triangleFloats; i += 9) {
    const ax = positionArray[i]
    const ay = positionArray[i + 1]
    const az = positionArray[i + 2]

    const bx = positionArray[i + 3]
    const by = positionArray[i + 4]
    const bz = positionArray[i + 5]

    const cx = positionArray[i + 6]
    const cy = positionArray[i + 7]
    const cz = positionArray[i + 8]

    // Check if P in vertex region outside A
    const abx = bx - ax
    const aby = by - ay
    const abz = bz - az
    const acx = cx - ax
    const acy = cy - ay
    const acz = cz - az
    const apx = px - ax
    const apy = py - ay
    const apz = pz - az

    const d1 = abx * apx + aby * apy + abz * apz
    const d2 = acx * apx + acy * apy + acz * apz

    let qx
    let qy
    let qz

    if (d1 <= 0 && d2 <= 0) {
      qx = ax
      qy = ay
      qz = az
    } else {
      // Check if P in vertex region outside B
      const bpx = px - bx
      const bpy = py - by
      const bpz = pz - bz
      const d3 = abx * bpx + aby * bpy + abz * bpz
      const d4 = acx * bpx + acy * bpy + acz * bpz
      if (d3 >= 0 && d4 <= d3) {
        qx = bx
        qy = by
        qz = bz
      } else {
        // Check if P in edge region of AB
        const vc = d1 * d4 - d3 * d2
        if (vc <= 0 && d1 >= 0 && d3 <= 0) {
          const denom = d1 - d3
          const v = denom !== 0 ? d1 / denom : 0
          qx = ax + v * abx
          qy = ay + v * aby
          qz = az + v * abz
        } else {
          // Check if P in vertex region outside C
          const cpx = px - cx
          const cpy = py - cy
          const cpz = pz - cz
          const d5 = abx * cpx + aby * cpy + abz * cpz
          const d6 = acx * cpx + acy * cpy + acz * cpz
          if (d6 >= 0 && d5 <= d6) {
            qx = cx
            qy = cy
            qz = cz
          } else {
            // Check if P in edge region of AC
            const vb = d5 * d2 - d1 * d6
            if (vb <= 0 && d2 >= 0 && d6 <= 0) {
              const denom = d2 - d6
              const w = denom !== 0 ? d2 / denom : 0
              qx = ax + w * acx
              qy = ay + w * acy
              qz = az + w * acz
            } else {
              // Check if P in edge region of BC
              const va = d3 * d6 - d5 * d4
              if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                const denom = d4 - d3 + (d5 - d6)
                const w = denom !== 0 ? (d4 - d3) / denom : 0
                qx = bx + w * (cx - bx)
                qy = by + w * (cy - by)
                qz = bz + w * (cz - bz)
              } else {
                // P inside face region; compute via barycentric coordinates
                const denomSum = va + vb + vc
                if (denomSum === 0) {
                  qx = ax
                  qy = ay
                  qz = az
                } else {
                  const invDenom = 1 / denomSum
                  const v = vb * invDenom
                  const w = vc * invDenom
                  qx = ax + abx * v + acx * w
                  qy = ay + aby * v + acy * w
                  qz = az + abz * v + acz * w
                }
              }
            }
          }
        }
      }
    }

    const dx = px - qx
    const dy = py - qy
    const dz = pz - qz
    const distSq = dx * dx + dy * dy + dz * dz
    if (distSq < bestDistSq) {
      bestDistSq = distSq
      bestX = qx
      bestY = qy
      bestZ = qz
    }
  }

  const distanceM = Math.sqrt(bestDistSq)
  const distanceMm = distanceM * 1000
  return {
    point: { x: bestX, y: bestY, z: bestZ },
    distanceM,
    distanceMm,
    isOnSurface: distanceMm <= safeTolerance,
  }
}
