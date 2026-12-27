import { sampleTurboRgb } from './colormap.js'

export const TEMP_VALIDITY_LIMITS_K = Object.freeze({ min: 200, max: 2000 })
export const TEMP_COLOR_SCALE_K = Object.freeze({ min: 300, max: 1300 })
export const DEFAULT_TEMP_MIN_K = TEMP_COLOR_SCALE_K.min
export const DEFAULT_TEMP_MAX_K = TEMP_COLOR_SCALE_K.max

function isValidFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

function isValidRange(range) {
  return (
    range != null &&
    typeof range === 'object' &&
    isValidFiniteNumber(range.min) &&
    isValidFiniteNumber(range.max) &&
    range.min < range.max
  )
}

/**
 * Validate prediction temperature samples against the mesh vertex count.
 *
 * Partial-data policy: A prediction with ANY invalid values ('partial' or 'invalid')
 * or with a length that does not match expectedCount ('mismatch') is NOT coloured
 * as a heatmap and is treated as unavailable. Invalid entries are never substituted
 * with 0 or clamped values.
 *
 * @param {ArrayLike<unknown> | null | undefined} temperatures
 * @param {number} expectedCount
 * @param {{ min: number, max: number } | null} [authoritativeRange=null]
 * @returns {{
 *   status: 'valid' | 'partial' | 'invalid' | 'empty' | 'mismatch',
 *   valid: boolean,
 *   validCount: number,
 *   invalidCount: number,
 *   outOfRangeCount: number,
 *   expectedCount: number,
 *   min: number | null,
 *   max: number | null,
 *   reason: string | null,
 * }}
 */
export function validateTemperatureSamples(
  temperatures,
  expectedCount,
  validityLimits = TEMP_VALIDITY_LIMITS_K,
) {
  const limits = isValidRange(validityLimits) ? validityLimits : TEMP_VALIDITY_LIMITS_K
  const targetCount = Number.isInteger(expectedCount) && expectedCount > 0 ? expectedCount : 0

  if (targetCount <= 0) {
    return {
      status: 'empty',
      valid: false,
      validCount: 0,
      invalidCount: 0,
      outOfRangeCount: 0,
      expectedCount: targetCount,
      min: null,
      max: null,
      reason: 'Mesh has no vertices to color.',
    }
  }

  if (
    temperatures == null ||
    typeof temperatures.length !== 'number' ||
    temperatures.length === 0
  ) {
    return {
      status: 'empty',
      valid: false,
      validCount: 0,
      invalidCount: 0,
      outOfRangeCount: 0,
      expectedCount: targetCount,
      min: null,
      max: null,
      reason: 'No temperature prediction available yet.',
    }
  }

  let validCount = 0
  let invalidCount = 0
  let outOfRangeCount = 0
  let computedMin = Infinity
  let computedMax = -Infinity

  for (let i = 0; i < temperatures.length; i++) {
    const value = temperatures[i]
    if (!isValidFiniteNumber(value)) {
      invalidCount += 1
      continue
    }
    validCount += 1
    if (value < computedMin) computedMin = value
    if (value > computedMax) computedMax = value

    if (value < limits.min || value > limits.max) {
      outOfRangeCount += 1
    }
  }

  const legendMin = validCount > 0 ? computedMin : null
  const legendMax = validCount > 0 ? computedMax : null

  if (temperatures.length !== targetCount) {
    return {
      status: 'mismatch',
      valid: false,
      validCount,
      invalidCount,
      outOfRangeCount,
      expectedCount: targetCount,
      min: legendMin,
      max: legendMax,
      reason: `Prediction length (${temperatures.length}) does not match mesh vertices (${targetCount}).`,
    }
  }

  if (validCount === 0) {
    return {
      status: 'invalid',
      valid: false,
      validCount: 0,
      invalidCount,
      outOfRangeCount,
      expectedCount: targetCount,
      min: null,
      max: null,
      reason: `All ${invalidCount} temperature values are invalid.`,
    }
  }

  if (invalidCount > 0 || outOfRangeCount > 0) {
    const parts = []
    if (invalidCount > 0) parts.push(`${invalidCount} invalid`)
    if (outOfRangeCount > 0) {
      parts.push(
        `${outOfRangeCount} out-of-range (valid limits ${limits.min}–${limits.max} K)`,
      )
    }
    return {
      status: 'partial',
      valid: false,
      validCount,
      invalidCount,
      outOfRangeCount,
      expectedCount: targetCount,
      min: legendMin,
      max: legendMax,
      reason: `Temperature prediction unavailable (${parts.join(', ')} values present).`,
    }
  }

  return {
    status: 'valid',
    valid: true,
    validCount,
    invalidCount: 0,
    outOfRangeCount: 0,
    expectedCount: targetCount,
    min: legendMin,
    max: legendMax,
    reason: null,
  }
}

/**
 * Build a Three.js RGB vertex color Float32Array from validated temperatures.
 * Throws if validation status !== 'valid' so partial, mismatched, or invalid
 * inputs never render as a heatmap.
 *
 * When `targetBuffer` is a Float32Array of length `expectedCount * 3`, it is
 * populated in-place to avoid per-update buffer allocations.
 */
export function buildVertexColorBuffer(
  temperatures,
  expectedCount,
  minTemp = TEMP_COLOR_SCALE_K.min,
  maxTemp = TEMP_COLOR_SCALE_K.max,
  validityLimits = TEMP_VALIDITY_LIMITS_K,
  targetBuffer = null,
) {
  const validation = validateTemperatureSamples(
    temperatures,
    expectedCount,
    validityLimits,
  )
  if (validation.status !== 'valid') {
    throw new Error(validation.reason || 'Temperature prediction unavailable.')
  }

  const scaleMin = minTemp
  const scaleMax = maxTemp
  const requiredLength = expectedCount * 3
  const colors =
    targetBuffer instanceof Float32Array && targetBuffer.length === requiredLength
      ? targetBuffer
      : new Float32Array(requiredLength)

  for (let i = 0; i < expectedCount; i++) {
    const [r, g, b] = sampleTurboRgb(temperatures[i], scaleMin, scaleMax)
    colors[i * 3] = r
    colors[i * 3 + 1] = g
    colors[i * 3 + 2] = b
  }

  return {
    colors,
    min: validation.min,
    max: validation.max,
  }
}

/**
 * Return a plain-language viewer status message for an unavailable prediction.
 */
export function getViewerUnavailableMessage(detail, hasMesh = true) {
  const text = typeof detail === 'string' && detail.trim()
    ? detail.trim()
    : 'No temperature prediction available yet.'
  return hasMesh ? `${text} Showing neutral blade mesh.` : text
}

/**
 * Derive legend display state from a temperature range.
 * Never returns fabricated or default 300-1300 K numbers when unavailable.
 */
export function getLegendDisplayState(temperatureRange) {
  if (
    temperatureRange != null &&
    typeof temperatureRange === 'object' &&
    isValidFiniteNumber(temperatureRange.min) &&
    isValidFiniteNumber(temperatureRange.max)
  ) {
    return {
      available: true,
      minText: `Min: ${temperatureRange.min.toFixed(1)} K`,
      maxText: `Max: ${temperatureRange.max.toFixed(1)} K`,
      label: null,
    }
  }
  return {
    available: false,
    minText: null,
    maxText: null,
    label: 'Temperature range unavailable',
  }
}
