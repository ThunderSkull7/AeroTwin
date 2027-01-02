/**
 * Pure chart data preparation and axis-config resolution helpers.
 * @typedef {{ x: number, y: number }} ChartPoint
 * @typedef {{
 *   xLabel: string,
 *   yLabel: string,
 *   xUnit: string,
 *   yUnit: string,
 *   confirmed: boolean,
 * }} ChartConfig
 */

import { TEMP_VALIDITY_LIMITS_K } from '../viewer/temperatureMapping.js'

export const SIMULATION_TIME_MIN_S = 0
export const SIMULATION_TIME_MAX_S = 10

export const DEFAULT_CHART_CONFIG = Object.freeze({
  xField: 't',
  xLabel: 'Time',
  xUnit: 's',
  yLabel: 'Temperature',
  yUnit: 'K',
  confirmed: true,
})

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

function isWithinValidityLimits(value) {
  return (
    isFiniteNumber(value) &&
    value >= TEMP_VALIDITY_LIMITS_K.min &&
    value <= TEMP_VALIDITY_LIMITS_K.max
  )
}

export function validateSimulationTime(value) {
  if (typeof value === 'boolean' || value === null || value === undefined || value === '') {
    return {
      valid: false,
      value: null,
      error: `Time must be between ${SIMULATION_TIME_MIN_S} and ${SIMULATION_TIME_MAX_S} s.`,
    }
  }
  const num = Number(value)
  if (!Number.isFinite(num)) {
    return {
      valid: false,
      value: null,
      error: `Time must be between ${SIMULATION_TIME_MIN_S} and ${SIMULATION_TIME_MAX_S} s.`,
    }
  }
  if (num < SIMULATION_TIME_MIN_S || num > SIMULATION_TIME_MAX_S) {
    return {
      valid: false,
      value: num,
      error: `Time must be between ${SIMULATION_TIME_MIN_S} and ${SIMULATION_TIME_MAX_S} s (received ${num} s).`,
    }
  }
  return { valid: true, value: num, error: null }
}

/**
 * Resolve axis titles and pending-confirmation notice from chartConfig.
 * Units are appended only when config.confirmed is true.
 */
export function resolveChartAxes(config = DEFAULT_CHART_CONFIG) {
  const merged = { ...DEFAULT_CHART_CONFIG, ...(config || {}) }
  if (!merged.confirmed) {
    return {
      xTitle: `${merged.xLabel || 'X'} (pending)`,
      yTitle: `${merged.yLabel || 'Temperature'} (unit pending)`,
      unitText: 'Units pending team confirmation',
      pendingNote: 'Axes/units pending team confirmation',
    }
  }

  const xTitle = merged.xUnit ? `${merged.xLabel} (${merged.xUnit})` : merged.xLabel
  const yTitle = merged.yUnit ? `${merged.yLabel} (${merged.yUnit})` : merged.yLabel
  const unitText = merged.yUnit || ''

  return {
    xTitle,
    yTitle,
    unitText,
    pendingNote: null,
  }
}

/**
 * Prepare and validate raw chart data without mutating the input.
 * Supports Array<{ x, y }> or { x: number[], y: number[] }.
 * Returns { points, invalidCount, isEmpty, error }.
 */
export function prepareChartData(rawData) {
  if (rawData == null) {
    return { points: [], invalidCount: 0, isEmpty: true, error: null }
  }

  if (Array.isArray(rawData)) {
    const points = []
    let invalidCount = 0

    for (let i = 0; i < rawData.length; i++) {
      const item = rawData[i]
      if (
        item != null &&
        typeof item === 'object' &&
        isFiniteNumber(item.x) &&
        isWithinValidityLimits(item.y)
      ) {
        points.push({ x: item.x, y: item.y })
      } else {
        invalidCount += 1
      }
    }

    return {
      points,
      invalidCount,
      isEmpty: points.length === 0,
      error: null,
    }
  }

  if (
    typeof rawData === 'object' &&
    Array.isArray(rawData.x) &&
    Array.isArray(rawData.y)
  ) {
    if (rawData.x.length !== rawData.y.length) {
      return {
        points: [],
        invalidCount: Math.abs(rawData.x.length - rawData.y.length),
        isEmpty: true,
        error: `Mismatched x (${rawData.x.length}) and y (${rawData.y.length}) array lengths.`,
      }
    }

    const points = []
    let invalidCount = 0

    for (let i = 0; i < rawData.x.length; i++) {
      const x = rawData.x[i]
      const y = rawData.y[i]
      if (isFiniteNumber(x) && isWithinValidityLimits(y)) {
        points.push({ x, y })
      } else {
        invalidCount += 1
      }
    }

    return {
      points,
      invalidCount,
      isEmpty: points.length === 0,
      error: null,
    }
  }

  return {
    points: [],
    invalidCount: 0,
    isEmpty: true,
    error: 'Unsupported temperature chart data format.',
  }
}

/**
 * Determine chart view state from model status and prepared chart data.
 * Plots only when status === 'available' and prepared data is non-empty.
 *
 * @param {string} status
 * @param {{ isEmpty?: boolean, error?: string | null } | null | undefined} prepared
 * @returns {'plot' | 'waiting' | 'loading' | 'error' | 'empty'}
 */
export function getChartViewState(status, prepared) {
  if (status === 'loading') return 'loading'
  if (status === 'error' || prepared?.error) return 'error'
  if (status === 'waiting') return 'waiting'
  if (status !== 'available') return 'empty'
  if (!prepared || prepared.isEmpty) return 'empty'
  return 'plot'
}

/**
 * Convert a normalized prediction response into { x, y } chart points
 * using the configured xField (default: DEFAULT_CHART_CONFIG.xField).
 */
export function mapPredictionToChartPoints(
  normalizedPrediction,
  xField = DEFAULT_CHART_CONFIG.xField,
) {
  if (
    !normalizedPrediction ||
    !Array.isArray(normalizedPrediction.predictions) ||
    typeof xField !== 'string' ||
    !xField
  ) {
    return []
  }

  const points = []
  for (let i = 0; i < normalizedPrediction.predictions.length; i++) {
    const item = normalizedPrediction.predictions[i]
    if (
      item != null &&
      typeof item === 'object' &&
      isFiniteNumber(item[xField]) &&
      isFiniteNumber(item.temperature_k)
    ) {
      points.push({ x: item[xField], y: item.temperature_k })
    }
  }
  return points
}

/**
 * Map request lifecycle state to ModelStatusPanel / TemperatureChart props.
 */
export function getLiveAnalyticsState({ loading, error, prediction }) {
  if (loading) {
    return { status: 'loading', dataSource: undefined, errorMessage: undefined }
  }
  if (error) {
    return { status: 'error', dataSource: undefined, errorMessage: error }
  }
  if (
    prediction &&
    Array.isArray(prediction.predictions) &&
    prediction.predictions.length > 0
  ) {
    return {
      status: 'available',
      dataSource: prediction.isMock ? 'mock' : 'live',
      errorMessage: undefined,
    }
  }
  return { status: 'waiting', dataSource: undefined, errorMessage: undefined }
}

/**
 * Build a fixed-point time-sweep coordinate array for t = 0..10 s (11 points).
 */
export function buildTimeSweepCoordinates({
  x,
  y,
  z,
  tStart = 0,
  tEnd = 10,
  step = 1,
}) {
  const coords = []
  for (let t = tStart; t <= tEnd; t += step) {
    coords.push({ x, y, z, t })
  }
  return coords
}

/**
 * Determine whether a multi-point prediction sequence shares a single fixed
 * spatial (x, y, z) coordinate so unrelated spatial samples are never plotted
 * as a fixed-point temperature time series.
 */
export function isFixedPointSeries(points, epsilon = 1e-6) {
  if (!Array.isArray(points) || points.length === 0) return false
  const first = points[0]
  if (
    !first ||
    !isFiniteNumber(first.x) ||
    !isFiniteNumber(first.y) ||
    !isFiniteNumber(first.z)
  ) {
    return false
  }
  for (let i = 1; i < points.length; i++) {
    const pt = points[i]
    if (
      !pt ||
      !isFiniteNumber(pt.x) ||
      !isFiniteNumber(pt.y) ||
      !isFiniteNumber(pt.z) ||
      Math.abs(pt.x - first.x) > epsilon ||
      Math.abs(pt.y - first.y) > epsilon ||
      Math.abs(pt.z - first.z) > epsilon
    ) {
      return false
    }
  }
  return true
}

/**
 * Find an exact point matching activeTimeS (within floating-point epsilon).
 * Never interpolates when no exact timestamp sample exists.
 */
export function findActiveTimestepPoint(points, activeTimeS, epsilon = 1e-6) {
  if (!Array.isArray(points) || points.length === 0) return null
  if (typeof activeTimeS !== 'number' || !Number.isFinite(activeTimeS)) return null

  const matched = points.find(
    (pt) =>
      pt != null &&
      typeof pt.x === 'number' &&
      Number.isFinite(pt.x) &&
      typeof pt.y === 'number' &&
      Number.isFinite(pt.y) &&
      Math.abs(pt.x - activeTimeS) <= epsilon,
  )
  return matched ? { x: matched.x, y: matched.y } : null
}

/**
 * Build a deterministic string key representing the rendered Plotly chart state.
 * Allows skipping redundant Plotly.react redraws when inputs are unchanged.
 */
export function buildChartRenderSignature({
  points,
  axes,
  activeTimeS,
  activePoint,
  colors,
}) {
  const pointKey = Array.isArray(points)
    ? points.map((pt) => `${pt.x}:${pt.y}`).join('|')
    : ''
  const activeKey = activePoint ? `${activePoint.x}:${activePoint.y}` : 'none'
  const lineTimeKey =
    typeof activeTimeS === 'number' && Number.isFinite(activeTimeS)
      ? String(activeTimeS)
      : 'none'
  const axisKey = axes ? `${axes.xTitle}|${axes.yTitle}` : ''
  const colorKey = colors
    ? `${colors.text}|${colors.muted}|${colors.border}|${colors.accent}`
    : ''
  return `${axisKey}#${colorKey}#${lineTimeKey}#${activeKey}#${pointKey}`
}
