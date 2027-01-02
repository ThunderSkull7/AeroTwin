import fs from 'node:fs'
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  BENCHMARK_PROVENANCE_TAG,
  buildComparisonDatasetsFromAudits,
  buildComparisonMetricsView,
  buildComparisonRenderSignature,
  findComparisonTimestep,
  getComparisonViewState,
  validateComparisonDataset,
} from './comparisonData.js'

const BASE_FIXTURE = {
  id: 'unit-test-fixture',
  label: 'Unit Test Fixture (synthetic)',
  pinnUnit: 'K',
  referenceUnit: 'K',
  pinnCoordinates: { x: -0.04, y: 0.018, z: 0.01 },
  referenceCoordinates: { x: -0.04, y: 0.018, z: 0.01 },
  pinnBenchmarkId: 'analytical_test',
  referenceBenchmarkId: 'analytical_test',
  pinnSeries: [
    { t: 0, y: 1002.0 },
    { t: 5, y: 938.7 },
    { t: 10, y: 871.9 },
  ],
  referenceSeries: [
    { t: 0, y: 1015.8 },
    { t: 5, y: 936.4 },
    { t: 10, y: 873.1 },
  ],
}

test('validateComparisonDataset accepts compatible fixture and computes signed differences and range', () => {
  const res = validateComparisonDataset(BASE_FIXTURE)
  assert.equal(res.status, 'valid')
  assert.equal(res.valid, true)
  assert.equal(res.points.length, 3)
  assert.equal(res.omittedCount, 0)
  assert.ok(Math.abs(res.points[0].diffK - (1002.0 - 1015.8)) < 1e-6)
  assert.ok(res.yRange.min < 871.9)
  assert.ok(res.yRange.max > 1015.8)
})

test('validateComparisonDataset handles missing, empty, and all-invalid reference datasets safely', () => {
  assert.equal(validateComparisonDataset(null).status, 'unavailable')
  assert.equal(
    validateComparisonDataset({ ...BASE_FIXTURE, referenceSeries: [] }).status,
    'unavailable',
  )
  assert.equal(
    validateComparisonDataset({ ...BASE_FIXTURE, pinnSeries: [] }).status,
    'empty',
  )

  const partial = validateComparisonDataset({
    ...BASE_FIXTURE,
    pinnSeries: [
      { t: 0, y: Number.NaN },
      { t: 5, y: 938.7 },
      { t: 10, y: Infinity },
    ],
  })
  assert.equal(partial.status, 'valid')
  assert.equal(partial.points.length, 1)
  assert.equal(partial.omittedCount, 2)

  const allInvalid = validateComparisonDataset({
    ...BASE_FIXTURE,
    referenceSeries: [
      { t: 0, y: 'bad' },
      { t: 5, y: null },
      { t: 10, y: Number.NaN },
    ],
  })
  assert.equal(allInvalid.status, 'invalid')
  assert.equal(allInvalid.valid, false)
})

test('validateComparisonDataset rejects incompatible units, timestamps, coordinates, and benchmark IDs', () => {
  const badUnit = validateComparisonDataset({
    ...BASE_FIXTURE,
    referenceUnit: 'C',
  })
  assert.equal(badUnit.status, 'incompatible')
  assert.match(badUnit.reason, /units/i)

  const badTime = validateComparisonDataset({
    ...BASE_FIXTURE,
    referenceSeries: [
      { t: 0, y: 1015.8 },
      { t: 6, y: 936.4 },
      { t: 10, y: 873.1 },
    ],
  })
  assert.equal(badTime.status, 'incompatible')
  assert.match(badTime.reason, /Timestamp mismatch/)

  const badCoord = validateComparisonDataset({
    ...BASE_FIXTURE,
    referenceCoordinates: { x: -0.02, y: 0.018, z: 0.01 },
  })
  assert.equal(badCoord.status, 'incompatible')
  assert.match(badCoord.reason, /coordinates/i)

  const badBench = validateComparisonDataset({
    ...BASE_FIXTURE,
    referenceBenchmarkId: 'different_benchmark',
  })
  assert.equal(badBench.status, 'incompatible')
  assert.match(badBench.reason, /benchmark/i)
})

test('getComparisonViewState rejects stale responses and surfaces unavailable/error states cleanly', () => {
  const valid = validateComparisonDataset(BASE_FIXTURE)
  assert.equal(
    getComparisonViewState(valid, {
      activeDatasetKey: 'bbox_midpoint',
      responseDatasetKey: 'interior_centroid',
    }).state,
    'stale',
  )
  assert.equal(
    getComparisonViewState(valid, { status: 'loading' }).state,
    'loading',
  )
  assert.equal(
    getComparisonViewState(valid, { status: 'error', errorMessage: 'boom' }).reason,
    'boom',
  )
  assert.equal(
    getComparisonViewState(validateComparisonDataset(null)).state,
    'unavailable',
  )
  assert.equal(
    getComparisonViewState(valid, {
      activeDatasetKey: 'interior_centroid',
      responseDatasetKey: 'interior_centroid',
    }).state,
    'plot',
  )
})

test('buildComparisonMetricsView formats verified metrics and omits missing or non-finite values', () => {
  const metrics = buildComparisonMetricsView([
    { key: 'mae', label: 'MAE', value: 4.6901, unit: 'K', decimals: 2 },
    { key: 'rel', label: 'Rel L2', value: 0.007857, format: 'percent', decimals: 3 },
    { key: 'missing', label: 'Missing', value: null, unit: 'K' },
    { key: 'nan', label: 'NaN', value: Number.NaN, unit: 'K' },
  ])
  assert.equal(metrics.length, 2)
  assert.equal(metrics[0].displayValue, '4.69 K')
  assert.equal(metrics[1].displayValue, '0.786%')
})

test('buildComparisonRenderSignature detects data, time, and theme changes', () => {
  const valid = validateComparisonDataset(BASE_FIXTURE)
  const base = {
    datasetId: 'interior_centroid',
    points: valid.points,
    activeTimeS: 5,
    colors: { text: '#1', muted: '#2', border: '#3', pinn: '#B87550', reference: '#3D5A80' },
  }
  const sigA = buildComparisonRenderSignature(base)
  const sigB = buildComparisonRenderSignature({
    ...base,
    points: valid.points.map((pt) => ({ ...pt })),
    colors: { ...base.colors },
  })
  assert.equal(sigA, sigB)
  assert.notEqual(sigA, buildComparisonRenderSignature({ ...base, activeTimeS: 7 }))
  assert.notEqual(sigA, buildComparisonRenderSignature({ ...base, datasetId: 'bbox_midpoint' }))
  assert.deepEqual(findComparisonTimestep(valid.points, 5)?.pinnK, 938.7)
  assert.equal(findComparisonTimestep(valid.points, 2.5), null)
})

test('repository audit JSON artifacts produce valid paired datasets with honest provenance', () => {
  const tsRaw = fs.readFileSync(
    new URL('../../../../docs/audits/timeseries_bounds_check.json', import.meta.url),
    'utf8',
  )
  const w2Raw = fs.readFileSync(
    new URL('../../../../docs/audits/week2_reference_comparison.json', import.meta.url),
    'utf8',
  )
  const bundle = buildComparisonDatasetsFromAudits({
    timeseriesAudit: JSON.parse(tsRaw),
    week2Audit: JSON.parse(w2Raw),
  })

  for (const key of ['interior_centroid', 'bbox_midpoint']) {
    const ds = bundle[key]
    assert.equal(ds.provenanceTag, BENCHMARK_PROVENANCE_TAG)
    const validated = validateComparisonDataset(ds)
    assert.equal(validated.status, 'valid')
    assert.equal(validated.points.length, 11)
    assert.equal(validated.points[0].t, 0)
    assert.equal(validated.points[10].t, 10)
  }
  assert.equal(bundle.verifiedGridMetrics.length, 4)
  assert.deepEqual(
    bundle.verifiedGridMetrics.map((m) => m.key),
    ['mae_k', 'rmse_k', 'rel_l2_total', 'pde_residual_mse_k2_s2'],
  )
  assert.equal(bundle.heldOutCount, 13182)
})

test('Day 25 final benchmark integrates dynamically when compatible and rejects SHA mismatch', () => {
  const tsRaw = fs.readFileSync(
    new URL('../../../../docs/audits/timeseries_bounds_check.json', import.meta.url),
    'utf8',
  )
  const w2Raw = fs.readFileSync(
    new URL('../../../../docs/audits/week2_reference_comparison.json', import.meta.url),
    'utf8',
  )
  const d25Raw = fs.readFileSync(
    new URL('../../../../results/benchmarks/pinn_vs_reference_metrics.json', import.meta.url),
    'utf8',
  )
  const splitRaw = fs.readFileSync(
    new URL('../../../../data/benchmarks/frozen_validation_split.json', import.meta.url),
    'utf8',
  )

  const timeseriesAudit = JSON.parse(tsRaw)
  const week2Audit = JSON.parse(w2Raw)
  const finalBenchmark = JSON.parse(d25Raw)
  const frozenSplit = JSON.parse(splitRaw)

  const bundle = buildComparisonDatasetsFromAudits({
    timeseriesAudit,
    week2Audit,
    finalBenchmark,
    frozenSplit,
  })
  assert.equal(bundle.metricsSource, 'results/benchmarks/pinn_vs_reference_metrics.json')
  assert.equal(bundle.heldOutCount, 14641)
  assert.equal(bundle.pdeEvalCount, 2000)
  assert.equal(bundle.meshEvalCount, 25960)
  assert.equal(bundle.below800kCount, 11310)
  assert.equal(bundle.violations300To1300, 0)
  assert.equal(bundle.verifiedGridMetrics[0].displayValue, '4.60 K')
  assert.equal(bundle.verifiedGridMetrics[0].scope, 'Frozen 4D grid (14,641 pts)')
  assert.equal(bundle.verifiedGridMetrics[2].label, 'Rel L₂ (Total)')
  assert.equal(bundle.verifiedGridMetrics[2].displayValue, '0.777%')
  assert.equal(bundle.verifiedGridMetrics[3].scope, 'Interior split (2,000 pts)')
  assert.match(bundle.provenanceSummary, /not CFD/i)
  assert.match(bundle.provenanceSummary, /11,310/)
  assert.equal(bundle.provenanceItems.length, 4)
  assert.deepEqual(
    bundle.provenanceItems.map((i) => i.label),
    ['Methodology', 'Comparison curves', 'Aggregate metrics', 'Known limitation'],
  )
  assert.match(bundle.provenanceItems[3].text, /11,310/)
  assert.match(bundle.provenanceItems[3].text, /800 K/)
  assert.match(bundle.provenanceItems[3].text, /0 outside/i)

  // Missing split omits sample counts rather than fabricating them
  const noSplitBundle = buildComparisonDatasetsFromAudits({
    timeseriesAudit,
    week2Audit,
    finalBenchmark,
    frozenSplit: null,
  })
  assert.equal(noSplitBundle.heldOutCount, null)
  assert.equal(noSplitBundle.pdeEvalCount, null)
  assert.equal(noSplitBundle.verifiedGridMetrics[0].scope, 'Frozen 4D grid')

  // SHA mismatch falls back cleanly to compatible Week 2 audit
  const mismatchBundle = buildComparisonDatasetsFromAudits({
    timeseriesAudit,
    week2Audit,
    finalBenchmark: { ...finalBenchmark, validation_npz_sha256: 'deadbeef' },
    frozenSplit,
  })
  assert.equal(mismatchBundle.metricsSource, 'docs/audits/week2_reference_comparison.json')
  assert.equal(mismatchBundle.heldOutCount, 13182)
})
