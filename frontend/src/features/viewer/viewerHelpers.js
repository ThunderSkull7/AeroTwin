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
