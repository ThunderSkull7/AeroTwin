/**
 * Pure validation, alignment, and formatting helpers for PINN vs. Analytical/Numerical
 * Reference comparison charts. Contains no React, CSS, or Plotly imports so Node
 * unit tests can execute this module directly.
 */

export const BENCHMARK_PROVENANCE_TAG = 'analytical_heat_benchmark_not_cfd'
export const BENCHMARK_PROVENANCE_LABEL =
  'Analytical Reference (3D heat equation benchmark — not CFD/FEA ground truth)'

export const COMPARISON_SERIES_STYLES = Object.freeze({
  pinn: Object.freeze({
    name: 'PINN Prediction',
    color: '#B87550',
    dash: 'solid',
    symbol: 'circle',
  }),
  reference: Object.freeze({
    name: 'Analytical Reference',
    color: '#3D5A80',
    dash: 'dash',
    symbol: 'diamond',
  }),
})

const TIME_EPSILON_S = 1e-6
const COORD_EPSILON_M = 1e-5

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

function coordsCompatible(a, b, epsilon = COORD_EPSILON_M) {
  if (!a && !b) return true
  if (!a || !b) return false
  return (
    isFiniteNumber(a.x) &&
    isFiniteNumber(a.y) &&
    isFiniteNumber(a.z) &&
    isFiniteNumber(b.x) &&
    isFiniteNumber(b.y) &&
    isFiniteNumber(b.z) &&
    Math.abs(a.x - b.x) <= epsilon &&
    Math.abs(a.y - b.y) <= epsilon &&
    Math.abs(a.z - b.z) <= epsilon
  )
}

/**
 * Validate a paired PINN vs. Analytical/Numerical Reference comparison dataset.
 * Never assumes array index alignment implies matching timestamps or coordinates.
 *
 * Expected shape:
 * {
 *   id: string,
 *   label: string,
 *   pinnUnit: 'K',
 *   referenceUnit: 'K',
 *   xLabel?: string,
 *   xUnit?: string,
 *   locationLabel?: string,
 *   coordinates?: { x: number, y: number, z: number } | null,
 *   pinnCoordinates?: { x: number, y: number, z: number } | null,
 *   referenceCoordinates?: { x: number, y: number, z: number } | null,
 *   pinnSeries: Array<{ t: number, y: number }>,
 *   referenceSeries: Array<{ t: number, y: number }>,
 *   benchmarkId?: string,
 *   pinnBenchmarkId?: string,
 *   referenceBenchmarkId?: string,
 *   source?: string,
 *   metrics?: Array<object>,
 * }
 */
export function validateComparisonDataset(dataset) {
  if (!dataset || typeof dataset !== 'object') {
    return {
      status: 'unavailable',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: 'No comparison reference dataset is available.',
    }
  }

  const {
    pinnUnit,
    referenceUnit,
    pinnSeries,
    referenceSeries,
    pinnCoordinates,
    referenceCoordinates,
    pinnBenchmarkId,
    referenceBenchmarkId,
  } = dataset

  if (!Array.isArray(referenceSeries) || referenceSeries.length === 0) {
    return {
      status: 'unavailable',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: 'No approved numerical/analytical reference series is available for this selection.',
    }
  }

  if (!Array.isArray(pinnSeries) || pinnSeries.length === 0) {
    return {
      status: 'empty',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: 'No PINN prediction series is available to compare.',
    }
  }

  if (pinnUnit !== 'K' || referenceUnit !== 'K') {
    return {
      status: 'incompatible',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: `Incompatible temperature units (PINN: ${pinnUnit || 'unspecified'}, Reference: ${referenceUnit || 'unspecified'}). Both must be in K.`,
    }
  }

  if (
    pinnBenchmarkId &&
    referenceBenchmarkId &&
    pinnBenchmarkId !== referenceBenchmarkId
  ) {
    return {
      status: 'incompatible',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: `Incompatible benchmark definitions (${pinnBenchmarkId} vs. ${referenceBenchmarkId}).`,
    }
  }

  if (!coordsCompatible(pinnCoordinates, referenceCoordinates)) {
    return {
      status: 'incompatible',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: 'PINN and reference spatial coordinates do not match within tolerance.',
    }
  }

  if (pinnSeries.length !== referenceSeries.length) {
    return {
      status: 'incompatible',
      valid: false,
      points: [],
      omittedCount: 0,
      yRange: null,
      reason: `Series length mismatch (${pinnSeries.length} PINN points vs. ${referenceSeries.length} reference points).`,
    }
  }

  const points = []
  let omittedCount = 0
  let minY = Infinity
  let maxY = -Infinity

  for (let i = 0; i < pinnSeries.length; i++) {
    const p = pinnSeries[i]
    const r = referenceSeries[i]
    if (
      !p ||
      !r ||
      !isFiniteNumber(p.t) ||
      !isFiniteNumber(r.t) ||
      !isFiniteNumber(p.y) ||
      !isFiniteNumber(r.y)
    ) {
      omittedCount += 1
      continue
    }

    if (Math.abs(p.t - r.t) > TIME_EPSILON_S) {
      return {
        status: 'incompatible',
        valid: false,
        points: [],
        omittedCount,
        yRange: null,
        reason: `Timestamp mismatch at index ${i} (PINN: ${p.t} s vs. Reference: ${r.t} s).`,
      }
    }

    const diffK = p.y - r.y
    points.push({
      t: p.t,
      pinnK: p.y,
      referenceK: r.y,
      diffK,
      stepMaeK: isFiniteNumber(p.stepMaeK) ? p.stepMaeK : null,
      stepRmseK: isFiniteNumber(p.stepRmseK) ? p.stepRmseK : null,
    })

    if (p.y < minY) minY = p.y
    if (r.y < minY) minY = r.y
    if (p.y > maxY) maxY = p.y
    if (r.y > maxY) maxY = r.y
  }

  if (points.length === 0) {
    return {
      status: 'invalid',
      valid: false,
      points: [],
      omittedCount,
      yRange: null,
      reason: 'All comparison samples contain missing or non-finite values.',
    }
  }

  points.sort((a, b) => a.t - b.t)

  const pad = Math.max((maxY - minY) * 0.08, 2)
  return {
    status: 'valid',
    valid: true,
    points,
    omittedCount,
    yRange: { min: minY - pad, max: maxY + pad },
    reason: null,
  }
}

/**
 * Determine chart render state while guarding against stale dataset responses.
 */
export function getComparisonViewState(
  validation,
  {
    status = 'ready',
    errorMessage = '',
    activeDatasetKey = null,
    responseDatasetKey = null,
  } = {},
) {
  if (status === 'loading') {
    return { state: 'loading', reason: 'Loading comparison dataset…' }
  }
  if (status === 'error') {
    return {
      state: 'error',
      reason: errorMessage || 'Unable to load comparison dataset.',
    }
  }
  if (
    activeDatasetKey !== null &&
    responseDatasetKey !== null &&
    activeDatasetKey !== responseDatasetKey
  ) {
    return {
      state: 'stale',
      reason: 'Discarded outdated comparison response for a previous selection.',
    }
  }
  if (!validation || !validation.valid || validation.points.length === 0) {
    return {
      state: 'unavailable',
      reason:
        validation?.reason ||
        'No approved numerical/analytical reference data is available.',
    }
  }
  return { state: 'plot', reason: null }
}

/**
 * Format only verified, finite comparison metrics with explicit units and source.
 * Omits any null, undefined, or non-finite metric instead of inventing placeholders.
 */
export function buildComparisonMetricsView(metrics) {
  if (!Array.isArray(metrics)) return []
  const formatted = []
  for (let i = 0; i < metrics.length; i++) {
    const item = metrics[i]
    if (!item || typeof item !== 'object') continue
    if (!item.label || !isFiniteNumber(item.value)) continue

    const decimals = Number.isInteger(item.decimals) ? item.decimals : 2
    const suffix = item.unit ? ` ${item.unit}` : ''
    const displayValue =
      item.format === 'percent'
        ? `${(item.value * 100).toFixed(decimals)}%`
        : `${item.value.toFixed(decimals)}${suffix}`

    formatted.push({
      key: item.key || item.label,
      label: item.label,
      displayValue,
      scope: item.scope || '',
      source: item.source || '',
    })
  }
  return formatted
}

function formatCoordTuple(xyz) {
  if (!Array.isArray(xyz) || xyz.length !== 3) return null
  return { x: Number(xyz[0]), y: Number(xyz[1]), z: Number(xyz[2]) }
}

/**
 * Build verified PINN vs. Analytical Reference datasets directly from Samarth's
 * audited JSON artifacts (`docs/audits/timeseries_bounds_check.json` and
 * `docs/audits/week2_reference_comparison.json`).
 *
 * Does NOT ingest `data/synthetic/benchmark_summary.json` because that artifact
 * uses a different analytical solution (T0 = 300 K, A = 800 K) than the active
 * checkpoint (T_ref = 800 K, A = 250 K).
 */
export function buildComparisonDatasetsFromAudits({
  timeseriesAudit,
  week2Audit,
}) {
  const heldOut = week2Audit?.overall_heldout_grid
  const gridCount = isFiniteNumber(heldOut?.count) ? heldOut.count : null
  const gridScope = gridCount
    ? `Held-out grid (${gridCount.toLocaleString()} pts, t ∈ [0, 10] s)`
    : 'Held-out grid (t ∈ [0, 10] s)'
  const auditSource = 'docs/audits/week2_reference_comparison.json'

  const verifiedGridMetrics = buildComparisonMetricsView(
    heldOut
      ? [
          {
            key: 'mae_k',
            label: 'MAE',
            value: heldOut.mae_k,
            unit: 'K',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'rmse_k',
            label: 'RMSE',
            value: heldOut.rmse_k,
            unit: 'K',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'max_error_k',
            label: 'Max Error',
            value: heldOut.max_error_k,
            unit: 'K',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'rel_l2_total',
            label: 'Rel L₂ (total T)',
            value: heldOut.rel_l2_total,
            format: 'percent',
            decimals: 3,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'rel_l2_perturbation',
            label: 'Rel L₂ (δT vs 800 K)',
            value: heldOut.rel_l2_perturbation,
            format: 'percent',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'pde_residual_rms_k_s',
            label: 'PDE Residual RMS',
            value: heldOut.pde_residual_rms_k_s,
            unit: 'K/s',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
          {
            key: 'pde_residual_mse_k2_s2',
            label: 'PDE Residual MSE',
            value: heldOut.pde_residual_mse_k2_s2,
            unit: '(K/s)²',
            decimals: 2,
            scope: gridScope,
            source: auditSource,
          },
        ]
      : [],
  )

  const timestamps = Array.isArray(timeseriesAudit?.timestamps)
    ? timeseriesAudit.timestamps
    : []
  const probeCoord = formatCoordTuple(timeseriesAudit?.probe_xyz_m)
  const bboxCoord = formatCoordTuple(timeseriesAudit?.bbox_center_xyz_m)
  const checkpoint =
    timeseriesAudit?.checkpoint || week2Audit?.checkpoint_path || 'Unknown checkpoint'
  const benchmarkId =
    week2Audit?.checkpoint_metadata?.benchmark ||
    'analytical_rectangular_domain_heat_equation'
  const epochs = week2Audit?.checkpoint_metadata?.completed_epochs ?? null
  const provenanceSource =
    'docs/audits/timeseries_bounds_check.json (Samarth, Week 3 Day 19)'

  const interiorDataset = {
    id: 'interior_centroid',
    label: 'Blade Interior Centroid',
    shortLabel: 'Blade Centroid',
    locationLabel: probeCoord
      ? `(${probeCoord.x.toFixed(4)}, ${probeCoord.y.toFixed(4)}, ${probeCoord.z.toFixed(4)}) m`
      : 'Blade interior centroid',
    xLabel: 'Time',
    xUnit: 's',
    yLabel: 'Temperature',
    pinnUnit: 'K',
    referenceUnit: 'K',
    pinnCoordinates: probeCoord,
    referenceCoordinates: probeCoord,
    pinnBenchmarkId: benchmarkId,
    referenceBenchmarkId: benchmarkId,
    checkpoint,
    epochs,
    provenanceTag: BENCHMARK_PROVENANCE_TAG,
    source: provenanceSource,
    pinnSeries: timestamps.map((row) => ({
      t: row.t_s,
      y: row.interior_probe_k,
      stepMaeK: row.mae_k,
      stepRmseK: row.rmse_k,
    })),
    referenceSeries: timestamps.map((row) => ({
      t: row.t_s,
      y: row.probe_exact_k,
    })),
    metrics: verifiedGridMetrics,
  }

  const bboxDataset = {
    id: 'bbox_midpoint',
    label: 'Domain BBox Midpoint',
    shortLabel: 'BBox Midpoint',
    locationLabel: bboxCoord
      ? `(${bboxCoord.x.toFixed(4)}, ${bboxCoord.y.toFixed(4)}, ${bboxCoord.z.toFixed(4)}) m`
      : 'Domain bounding-box midpoint',
    xLabel: 'Time',
    xUnit: 's',
    yLabel: 'Temperature',
    pinnUnit: 'K',
    referenceUnit: 'K',
    pinnCoordinates: bboxCoord,
    referenceCoordinates: bboxCoord,
    pinnBenchmarkId: benchmarkId,
    referenceBenchmarkId: benchmarkId,
    checkpoint,
    epochs,
    provenanceTag: BENCHMARK_PROVENANCE_TAG,
    source: provenanceSource,
    pinnSeries: timestamps.map((row) => ({
      t: row.t_s,
      y: row.bbox_center_probe_k,
      stepMaeK: row.mae_k,
      stepRmseK: row.rmse_k,
    })),
    referenceSeries: timestamps.map((row) => ({
      t: row.t_s,
      y: row.bbox_center_exact_k,
    })),
    metrics: verifiedGridMetrics,
  }

  return {
    interior_centroid: interiorDataset,
    bbox_midpoint: bboxDataset,
    verifiedGridMetrics,
    domainTotalPoints: timeseriesAudit?.domain_counts?.total ?? null,
    heldOutCount: gridCount,
    benchmarkId,
    checkpoint,
    epochs,
  }
}

/**
 * Find the exact comparison sample matching activeTimeS (never interpolates).
 */
export function findComparisonTimestep(points, activeTimeS, epsilon = TIME_EPSILON_S) {
  if (!Array.isArray(points) || !isFiniteNumber(activeTimeS)) return null
  return points.find((pt) => pt && Math.abs(pt.t - activeTimeS) <= epsilon) || null
}

/**
 * Build a deterministic string signature to gate redundant Plotly.react redraws.
 */
export function buildComparisonRenderSignature({
  datasetId,
  points,
  activeTimeS,
  colors,
}) {
  const pointKey = Array.isArray(points)
    ? points.map((pt) => `${pt.t}:${pt.pinnK}:${pt.referenceK}`).join('|')
    : ''
  const lineKey = isFiniteNumber(activeTimeS) ? String(activeTimeS) : 'none'
  const colorKey = colors
    ? `${colors.text}|${colors.muted}|${colors.border}|${colors.pinn}|${colors.reference}`
    : ''
  return `${datasetId || ''}#${colorKey}#${lineKey}#${pointKey}`
}
