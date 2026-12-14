import { sampleTurboRgb } from './colormap.js'

export const DEFAULT_TEMP_MIN_K = 300
export const DEFAULT_TEMP_MAX_K = 1300

/**
 * Validate that prediction temperatures match the mesh vertex count and are all finite.
 * Returns { valid: true } or { valid: false, reason: string }.
 */
export function validateTemperatureSamples(temperatures, expectedCount) {
  if (!expectedCount || expectedCount <= 0) {
    return { valid: false, reason: 'Mesh has no vertices to color.' }
  }
  if (!temperatures || typeof temperatures.length !== 'number') {
    return { valid: false, reason: 'Temperature samples are missing.' }
  }
  if (temperatures.length !== expectedCount) {
    return {
      valid: false,
      reason: `Temperature count (${temperatures.length}) does not match mesh vertices (${expectedCount}).`,
    }
  }
  for (let i = 0; i < expectedCount; i++) {
    if (!Number.isFinite(Number(temperatures[i]))) {
      return {
        valid: false,
        reason: `Invalid non-finite temperature at vertex index ${i}.`,
      }
    }
  }
  return { valid: true, reason: null }
}

/**
 * Build a Three.js RGB vertex color Float32Array from validated temperatures.
 * Throws if validation fails so mismatched or invalid inputs never render as a heatmap.
 */
export function buildVertexColorBuffer(
  temperatures,
  expectedCount,
  minTemp = DEFAULT_TEMP_MIN_K,
  maxTemp = DEFAULT_TEMP_MAX_K,
) {
  const check = validateTemperatureSamples(temperatures, expectedCount)
  if (!check.valid) {
    throw new Error(check.reason)
  }

  const colors = new Float32Array(expectedCount * 3)
  let min = Infinity
  let max = -Infinity

  for (let i = 0; i < expectedCount; i++) {
    const t = Number(temperatures[i])
    if (t < min) min = t
    if (t > max) max = t

    const [r, g, b] = sampleTurboRgb(t, minTemp, maxTemp)
    colors[i * 3] = r
    colors[i * 3 + 1] = g
    colors[i * 3 + 2] = b
  }

  return { colors, min, max }
}
