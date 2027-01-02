import { TEMP_COLOR_SCALE_K } from './temperatureMapping.js'

/**
 * Authoritative API request validation bounds matching backend/app/api/validation.py
 * (includes float32 STL tolerances on X and Y minimums).
 */
export const DOMAIN_BOUNDS = Object.freeze({
  x: Object.freeze({ min: -0.0670455, max: 0.001, unit: 'm', hint: '−0.0670455 to 0.001 m' }),
  y: Object.freeze({ min: -0.0009973, max: 0.038, unit: 'm', hint: '−0.0009973 to 0.038 m' }),
  z: Object.freeze({ min: 0, max: 0.02, unit: 'm', hint: '0 to 0.020 m' }),
  t: Object.freeze({ min: 0, max: 10, unit: 's', hint: '0 to 10 s' }),
})

/**
 * PhysicalBenchmarkAdapter checkpoint coordinate bounds (backend/app/inference/
 * physical_benchmark_adapter.py). Tighter than validation.py by <= 0.5 um on X/Y min.
 */
export const ADAPTER_BOUNDS = Object.freeze({
  x: Object.freeze({ min: -0.067045, max: 0.001, unit: 'm', hint: '−0.067045 to 0.001 m' }),
  y: Object.freeze({ min: -0.000997, max: 0.038, unit: 'm', hint: '−0.000997 to 0.038 m' }),
  z: Object.freeze({ min: 0, max: 0.02, unit: 'm', hint: '0 to 0.020 m' }),
  t: Object.freeze({ min: 0, max: 10, unit: 's', hint: '0 to 10 s' }),
})

/**
 * Resolve effective live prediction bounds for the active backend model.
 * Uses ADAPTER_BOUNDS for physical-benchmark-v2 (or unknown real model default)
 * so requests rejected by the checkpoint adapter are caught client-side first.
 */
export function getEffectivePredictionBounds(modelVersion) {
  if (!modelVersion || modelVersion === 'physical-benchmark-v2') {
    return ADAPTER_BOUNDS
  }
  return ADAPTER_BOUNDS
}

/**
 * Format an unfocused coordinate input value to `decimals` decimal places for
 * readability WITHOUT mutating full precision or masking out-of-bounds values.
 */
export function formatInputCoordDisplay(rawValue, axisBounds = null, decimals = 7) {
  const num = parseStrictNumber(rawValue)
  if (num === null) return String(rawValue ?? '')
  if (axisBounds && (num < axisBounds.min || num > axisBounds.max)) {
    return String(rawValue)
  }
  if (num !== 0 && Math.abs(num) < 10 ** -decimals) {
    return String(rawValue)
  }
  const fixed = num.toFixed(decimals)
  const trimmed = fixed.replace(/(\.\d*?[1-9])0+$/, '$1').replace(/\.0+$/, '')
  return trimmed === '-0' ? '0' : trimmed
}

/**
 * Pure label state helper ensuring non-centroid selections never inherit an
 * auto-assigned or restored "Blade Centroid" label while preserving user-typed labels.
 *
 * source: 'auto-centroid' | 'auto-point' | 'restored' | 'user'
 */
export function resolveLabelForPointChange(currentLabel, labelMeta, nextCoord) {
  if (labelMeta?.source === 'user') {
    return { label: currentLabel, meta: labelMeta }
  }
  if (
    labelMeta?.coord &&
    nextCoord &&
    coordsApproximatelyEqual(labelMeta.coord, nextCoord, { includeTime: false, epsilon: 1e-6 })
  ) {
    return { label: currentLabel, meta: labelMeta }
  }
  return {
    label: '',
    meta: { source: 'auto-point', coord: nextCoord ? { x: nextCoord.x, y: nextCoord.y, z: nextCoord.z } : null },
  }
}

/**
 * Snap ONLY sub-micron STL float32 boundary rounding (<= toleranceM) onto
 * ADAPTER_BOUNDS so the real PINN checkpoint accepts all 2,360 mesh vertices.
 * Throws if a vertex genuinely exceeds the tolerance. Never used on user input.
 */
export function clampStlQueryCoordinate(
  coord,
  bounds = ADAPTER_BOUNDS,
  toleranceM = 1e-6,
) {
  const out = {}
  for (const axis of ['x', 'y', 'z']) {
    const val = coord?.[axis]
    const b = bounds?.[axis]
    if (!isFiniteNum(val) || !b) {
      throw new Error(`Invalid STL vertex coordinate on axis ${axis.toUpperCase()}.`)
    }
    if (val < b.min) {
      if (b.min - val > toleranceM) {
        throw new Error(`STL vertex ${axis.toUpperCase()}=${val} exceeds adapter tolerance below ${b.min} m.`)
      }
      out[axis] = b.min
    } else if (val > b.max) {
      if (val - b.max > toleranceM) {
        throw new Error(`STL vertex ${axis.toUpperCase()}=${val} exceeds adapter tolerance above ${b.max} m.`)
      }
      out[axis] = b.max
    } else {
      out[axis] = val
    }
  }
  return out
}

const UNIFORM_RANGE_EPSILON = 1e-6

function isFiniteNum(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

/**
 * Parse a numeric input strictly so empty strings, whitespace, null, undefined,
 * booleans, NaN, and Infinity are rejected instead of coerced to 0.
 */
export function parseStrictNumber(value) {
  if (typeof value === 'boolean' || value === null || value === undefined) {
    return null
  }
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return null
    const parsed = Number(trimmed)
    return Number.isFinite(parsed) ? parsed : null
  }
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/**
 * Validate physical (x, y, z, t) coordinates against DOMAIN_BOUNDS without
 * clamping invalid inputs.
 */
export function validateCoordinates(rawCoords, bounds = DOMAIN_BOUNDS) {
  if (!rawCoords || typeof rawCoords !== 'object') {
    return {
      valid: false,
      coordinates: null,
      error: 'Enter valid numeric values for every coordinate.',
    }
  }

  const parsed = {}
  for (const axis of ['x', 'y', 'z', 't']) {
    const num = parseStrictNumber(rawCoords[axis])
    if (num === null) {
      return {
        valid: false,
        coordinates: null,
        error: `Enter a valid finite number for ${axis.toUpperCase()}.`,
      }
    }
    const axisBound = bounds?.[axis]
    if (axisBound && (num < axisBound.min || num > axisBound.max)) {
      return {
        valid: false,
        coordinates: null,
        error: `${axis.toUpperCase()} must be within [${axisBound.min}, ${axisBound.max}] ${axisBound.unit || ''}.`.trim(),
      }
    }
    parsed[axis] = num
  }

  return { valid: true, coordinates: parsed, error: null }
}

/**
 * Compare two spatial (and optional temporal) coordinate objects within epsilon.
 */
export function coordsApproximatelyEqual(a, b, { includeTime = true, epsilon = 1e-6 } = {}) {
  if (!a || !b) return false
  const axes = includeTime ? ['x', 'y', 'z', 't'] : ['x', 'y', 'z']
  for (const axis of axes) {
    const av = parseStrictNumber(a[axis])
    const bv = parseStrictNumber(b[axis])
    if (av === null || bv === null) return false
    if (Math.abs(av - bv) > epsilon) return false
  }
  return true
}

export function formatCoordDisplay(value, decimals = 6) {
  const num = parseStrictNumber(value)
  if (num === null) return '—'
  const rounded = Number(num.toFixed(decimals))
  return String(Object.is(rounded, -0) ? 0 : rounded)
}

export function formatCoordSummary(coord, decimals = 6) {
  if (!coord || typeof coord !== 'object') return '—'
  const x = formatCoordDisplay(coord.x, decimals)
  const y = formatCoordDisplay(coord.y, decimals)
  const z = formatCoordDisplay(coord.z, decimals)
  if (x === '—' || y === '—' || z === '—') return '—'
  return `${x}, ${y}, ${z}`
}

export function formatTemperatureK(value, decimals = 2) {
  const num = parseStrictNumber(value)
  if (num === null) return '—'
  return `${num.toFixed(decimals)} K`
}

export function formatLatencyMs(value) {
  const num = parseStrictNumber(value)
  if (num === null || num < 0) return '—'
  return `${num.toFixed(1)} ms`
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
 * Compute balanced 3/4 camera framing targeting a requested projected viewport
 * coverage without distorting or scaling the underlying blade geometry.
 *
 * When centered `vertices` (flat Float32Array/Array of x,y,z triples) are
 * provided, performs binary search against exact perspective projection so the
 * visible blade height fills ~`fillFraction` (default 0.66) without exceeding
 * `targetFillW` (default 0.78) or clipping any vertex.
 * Falls back to bounding-sphere framing when `vertices` are omitted.
 */
export function computeCameraFraming({
  sizeX,
  sizeY,
  sizeZ,
  fovDeg = 45,
  aspect = 1.6,
  fillFraction = 0.55,
  targetFillW = 0.78,
  vertices = null,
}) {
  const sx = isFiniteNum(sizeX) && sizeX > 0 ? sizeX : 1
  const sy = isFiniteNum(sizeY) && sizeY > 0 ? sizeY : 1
  const sz = isFiniteNum(sizeZ) && sizeZ > 0 ? sizeZ : 1
  const diagonal = Math.sqrt(sx * sx + sy * sy + sz * sz) || 1
  const radius = diagonal * 0.5

  const safeAspect = isFiniteNum(aspect) && aspect > 0 ? Math.max(aspect, 0.35) : 1.6
  const vFov = (fovDeg * Math.PI) / 180
  const tanHalfV = Math.tan(vFov / 2)
  const hFov = 2 * Math.atan(tanHalfV * safeAspect)
  const tanHalfH = tanHalfV * safeAspect
  const limitingHalfFov = Math.min(vFov, hFov) * 0.5

  const safeFill = isFiniteNum(fillFraction)
    ? Math.max(0.2, Math.min(0.92, fillFraction))
    : 0.55
  const safeFillW = isFiniteNum(targetFillW)
    ? Math.max(0.2, Math.min(0.92, targetFillW))
    : 0.78

  // Balanced 3/4 view direction showcasing broad blade surface, twist, and thermal gradient
  const rawDirX = 0.28
  const rawDirY = 0.42
  const rawDirZ = 0.86
  const dirLen = Math.sqrt(rawDirX * rawDirX + rawDirY * rawDirY + rawDirZ * rawDirZ)
  const fx = rawDirX / dirLen
  const fy = rawDirY / dirLen
  const fz = rawDirZ / dirLen

  let distance = radius / (Math.sin(limitingHalfFov) * safeFill)
  let projectedHeightFraction = null
  let projectedWidthFraction = null

  const vertLen = vertices?.length ? Math.floor(vertices.length / 3) * 3 : 0
  if (vertLen >= 3) {
    // Build orthonormal camera basis matching Three.js lookAt(0,0,0) with world up (0,1,0)
    // right = normalize(cross(worldUp, fwd)) = normalize((fz, 0, -fx))
    let rx = fz
    let ry = 0
    let rz = -fx
    const rLen = Math.hypot(rx, ry, rz) || 1
    rx /= rLen
    ry /= rLen
    rz /= rLen
    // up = cross(fwd, right)
    const ux = fy * rz - fz * ry
    const uy = fz * rx - fx * rz
    const uz = fx * ry - fy * rx

    let maxPz = -Infinity
    for (let i = 0; i < vertLen; i += 3) {
      const pz = vertices[i] * fx + vertices[i + 1] * fy + vertices[i + 2] * fz
      if (pz > maxPz) maxPz = pz
    }

    const measureAtDistance = (d) => {
      let minNx = Infinity
      let maxNx = -Infinity
      let minNy = Infinity
      let maxNy = -Infinity
      for (let i = 0; i < vertLen; i += 3) {
        const vx = vertices[i]
        const vy = vertices[i + 1]
        const vz = vertices[i + 2]
        const zc = d - (vx * fx + vy * fy + vz * fz)
        if (zc <= 1e-6) {
          return { hFrac: Infinity, wFrac: Infinity, clipped: true }
        }
        const px = vx * rx + vy * ry + vz * rz
        const py = vx * ux + vy * uy + vz * uz
        const nx = px / (zc * tanHalfH)
        const ny = py / (zc * tanHalfV)
        if (nx < minNx) minNx = nx
        if (nx > maxNx) maxNx = nx
        if (ny < minNy) minNy = ny
        if (ny > maxNy) maxNy = ny
      }
      const hFrac = (maxNy - minNy) * 0.5
      const wFrac = (maxNx - minNx) * 0.5
      const clipped =
        Math.abs(minNx) > 0.96 ||
        Math.abs(maxNx) > 0.96 ||
        Math.abs(minNy) > 0.96 ||
        Math.abs(maxNy) > 0.96
      return { hFrac, wFrac, clipped }
    }

    let lo = Math.max(maxPz + radius * 0.35, radius * 1.15)
    let hi = Math.max(distance * 1.6, lo * 2)
    while (hi < lo * 32) {
      const m = measureAtDistance(hi)
      if (!m.clipped && m.hFrac <= safeFill && m.wFrac <= safeFillW) break
      hi *= 1.5
    }
    for (let iter = 0; iter < 20; iter++) {
      const mid = (lo + hi) * 0.5
      const m = measureAtDistance(mid)
      if (!m.clipped && m.hFrac <= safeFill && m.wFrac <= safeFillW) {
        hi = mid
      } else {
        lo = mid
      }
    }
    distance = hi
    const finalMetrics = measureAtDistance(distance)
    projectedHeightFraction = finalMetrics.hFrac
    projectedWidthFraction = finalMetrics.wFrac
  }

  return {
    position: [fx * distance, fy * distance, fz * distance],
    target: [0, 0, 0],
    radius,
    diagonal,
    distance,
    projectedHeightFraction,
    projectedWidthFraction,
    near: Math.max(radius / 1000, 0.0001),
    far: radius * 40,
    minDistance: Math.min(Math.max(radius * 1.15, 0.001), distance * 0.85),
    maxDistance: Math.max(radius * 8, distance * 2.5),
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
