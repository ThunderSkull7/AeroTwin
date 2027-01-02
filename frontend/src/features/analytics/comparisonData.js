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
    color: '#96543A',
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
 * Build verified PINN vs. Analytical Reference datasets from audited repository
 * JSON artifacts:
 * - Curves (Blade Centroid & BBox Midpoint): `docs/audits/timeseries_bounds_check.json`
 *   (preserved because Day 25 benchmark uses a slightly shifted centroid and lacks BBox Midpoint).
 * - Aggregate error metrics: prefers the verified Day 25 frozen benchmark
 *   (`results/benchmarks/pinn_vs_reference_metrics.json` + `data/benchmarks/frozen_validation_split.json`)
 *   when checkpoint/SHA/provenance compatibility checks pass; otherwise falls back to
 *   `docs/audits/week2_reference_comparison.json`.
 *
 * Does NOT ingest `data/synthetic/benchmark_summary.json` (different T0 = 300 K, A = 800 K solution).
 */
export function buildComparisonDatasetsFromAudits({
  timeseriesAudit,
  week2Audit,
  finalBenchmark = null,
  frozenSplit = null,
}) {
  const tsCheckpoint = timeseriesAudit?.checkpoint || null
  const finalModel =
    finalBenchmark?.benchmark_label === BENCHMARK_PROVENANCE_TAG &&
    Array.isArray(finalBenchmark?.models)
      ? finalBenchmark.models[0]
      : null

  const shaMatches =
    !frozenSplit?.locked_npz_sha256 ||
    finalBenchmark?.validation_npz_sha256 === frozenSplit.locked_npz_sha256

  const checkpointMatches =
    Boolean(finalModel) &&
    (!tsCheckpoint || finalModel.checkpoint_path === tsCheckpoint) &&
    shaMatches

  let verifiedGridMetrics = []
  let heldOutCount = null
  let pdeEvalCount = null
  let meshEvalCount = null
  let below800kCount = null
  let violations300To1300 = null
  let relL2Perturbation = null
  let pdeResidualRmsKS = null
  let metricsSource = null
  let provenanceSummary = null
  let provenanceItems = []

  if (checkpointMatches && finalModel?.accuracy_metrics) {
    const acc = finalModel.accuracy_metrics
    heldOutCount = isFiniteNumber(frozenSplit?.splits?.val_grid_reference?.count)
      ? frozenSplit.splits.val_grid_reference.count
      : null
    pdeEvalCount = isFiniteNumber(frozenSplit?.splits?.val_interior?.count)
      ? frozenSplit.splits.val_interior.count
      : null
    meshEvalCount = isFiniteNumber(frozenSplit?.splits?.val_playback_mesh?.total_frame_evaluations)
      ? frozenSplit.splits.val_playback_mesh.total_frame_evaluations
      : null
    below800kCount = isFiniteNumber(acc.below_800k_count) ? acc.below_800k_count : null
    violations300To1300 = isFiniteNumber(acc.violations_300_1300) ? acc.violations_300_1300 : null
    relL2Perturbation = isFiniteNumber(acc.rel_l2_perturbation) ? acc.rel_l2_perturbation : null
    pdeResidualRmsKS = isFiniteNumber(acc.pde_residual_rms_k_s) ? acc.pde_residual_rms_k_s : null
    metricsSource = 'results/benchmarks/pinn_vs_reference_metrics.json'

    const gridScope = heldOutCount
      ? `Frozen 4D grid (${heldOutCount.toLocaleString()} pts)`
      : 'Frozen 4D grid'
    const pdeScope = pdeEvalCount
      ? `Interior split (${pdeEvalCount.toLocaleString()} pts)`
      : 'Interior split'

    verifiedGridMetrics = buildComparisonMetricsView([
      {
        key: 'mae_k',
        label: 'MAE',
        value: acc.reference_mae_k,
        unit: 'K',
        decimals: 2,
        scope: gridScope,
        source: metricsSource,
      },
      {
        key: 'rmse_k',
        label: 'RMSE',
        value: acc.reference_rmse_k,
        unit: 'K',
        decimals: 2,
        scope: gridScope,
        source: metricsSource,
      },
      {
        key: 'rel_l2_total',
        label: 'Rel L₂ (Total)',
        value: acc.rel_l2_total,
        format: 'percent',
        decimals: 3,
        scope: gridScope,
        source: metricsSource,
      },
      {
        key: 'pde_residual_mse_k2_s2',
        label: 'PDE Residual MSE',
        value: acc.pde_residual_mse_k2_s2,
        unit: '(K/s)²',
        decimals: 2,
        scope: pdeScope,
        source: metricsSource,
      },
    ])

    const parts = [
      'Analytical 3D heat-equation reference (not CFD or FEA ground truth).',
      'Comparison curves: fixed interior centroid and bounding-box midpoint probes over 0–10 s.',
    ]
    if (heldOutCount !== null && pdeEvalCount !== null) {
      parts.push(
        `Aggregate metrics: frozen ${heldOutCount.toLocaleString()}-point 4D grid; PDE residual on ${pdeEvalCount.toLocaleString()} interior points.`,
      )
    }
    if (relL2Perturbation !== null) {
      parts.push(`Rel L₂ (Perturbation vs 800 K): ${(relL2Perturbation * 100).toFixed(2)}%.`)
    }
    if (pdeResidualRmsKS !== null) {
      parts.push(`PDE RMS: ${pdeResidualRmsKS.toFixed(2)} K/s.`)
    }
    if (below800kCount !== null && violations300To1300 !== null) {
      const meshSuffix = meshEvalCount !== null ? ` of ${meshEvalCount.toLocaleString()}` : ''
      parts.push(
        `Analytical floor: ${below800kCount.toLocaleString()}${meshSuffix} mesh evaluations fall below 800 K (${violations300To1300} outside the 300–1300 K operating window).`,
      )
    }
    provenanceSummary = parts.join(' ')
    provenanceItems = [
      {
        label: 'Methodology',
        text: 'Analytical 3D heat-equation reference (not CFD or FEA ground truth).',
      },
      {
        label: 'Comparison curves',
        text: 'Fixed interior centroid and bounding-box midpoint probes over 0–10 s.',
      },
      {
        label: 'Aggregate metrics',
        text:
          heldOutCount !== null && pdeEvalCount !== null
            ? `Frozen ${heldOutCount.toLocaleString()}-point 4D grid; PDE residual evaluated on ${pdeEvalCount.toLocaleString()} interior points.`
            : 'Frozen validation split (exact counts unavailable).',
      },
      {
        label: 'Known limitation',
        text:
          below800kCount !== null && violations300To1300 !== null
            ? `${below800kCount.toLocaleString()}${meshEvalCount !== null ? ` of ${meshEvalCount.toLocaleString()}` : ''} mesh evaluations fall below the 800 K analytical floor (${violations300To1300} outside the 300–1300 K operating window — operating-window compliance does not imply complete physical accuracy).`
            : 'Analytical lower-bound compliance must be assessed separately from the 300–1300 K operating window.',
      },
    ]
  } else {
    const heldOut = week2Audit?.overall_heldout_grid
    heldOutCount = isFiniteNumber(heldOut?.count) ? heldOut.count : null
    pdeEvalCount = heldOutCount
    relL2Perturbation = isFiniteNumber(heldOut?.rel_l2_perturbation)
      ? heldOut.rel_l2_perturbation
      : null
    pdeResidualRmsKS = isFiniteNumber(heldOut?.pde_residual_rms_k_s)
      ? heldOut.pde_residual_rms_k_s
      : null
    metricsSource = 'docs/audits/week2_reference_comparison.json'

    const gridScope = heldOutCount
      ? `Held-out grid (${heldOutCount.toLocaleString()} pts)`
      : 'Held-out grid'

    verifiedGridMetrics = buildComparisonMetricsView(
      heldOut
        ? [
            {
              key: 'mae_k',
              label: 'MAE',
              value: heldOut.mae_k,
              unit: 'K',
              decimals: 2,
              scope: gridScope,
              source: metricsSource,
            },
            {
              key: 'rmse_k',
              label: 'RMSE',
              value: heldOut.rmse_k,
              unit: 'K',
              decimals: 2,
              scope: gridScope,
              source: metricsSource,
            },
            {
              key: 'rel_l2_total',
              label: 'Rel L₂',
              value: heldOut.rel_l2_total,
              format: 'percent',
              decimals: 3,
              scope: gridScope,
              source: metricsSource,
            },
            {
              key: 'pde_residual_mse_k2_s2',
              label: 'PDE Residual MSE',
              value: heldOut.pde_residual_mse_k2_s2,
              unit: '(K/s)²',
              decimals: 2,
              scope: gridScope,
              source: metricsSource,
            },
          ]
        : [],
    )

    const countText = heldOutCount !== null
      ? `Evaluated on ${heldOutCount.toLocaleString()} held-out points.`
      : 'Evaluation sample count unavailable.'
    provenanceSummary = `Analytical 3D heat-equation reference (not CFD or FEA ground truth). ${countText}`
    provenanceItems = [
      {
        label: 'Methodology',
        text: 'Analytical 3D heat-equation reference (not CFD or FEA ground truth).',
      },
      {
        label: 'Comparison curves & metrics',
        text: `Fixed probe locations over 0–10 s; ${countText}`,
      },
    ]
  }

  const timestamps = Array.isArray(timeseriesAudit?.timestamps)
    ? timeseriesAudit.timestamps
    : []
  const probeCoord = formatCoordTuple(timeseriesAudit?.probe_xyz_m)
  const bboxCoord = formatCoordTuple(timeseriesAudit?.bbox_center_xyz_m)
  const checkpoint =
    tsCheckpoint || finalModel?.checkpoint_path || week2Audit?.checkpoint_path || 'Unknown checkpoint'
  const benchmarkId =
    week2Audit?.checkpoint_metadata?.benchmark ||
    'analytical_rectangular_domain_heat_equation'
  const epochs =
    finalModel?.checkpoint_epochs ?? week2Audit?.checkpoint_metadata?.completed_epochs ?? null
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
    metricsSource,
    provenanceSummary,
    provenanceItems,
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
    metricsSource,
    provenanceSummary,
    provenanceItems,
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
    heldOutCount,
    pdeEvalCount,
    meshEvalCount,
    below800kCount,
    violations300To1300,
    relL2Perturbation,
    pdeResidualRmsKS,
    metricsSource,
    provenanceSummary,
    provenanceItems,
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
