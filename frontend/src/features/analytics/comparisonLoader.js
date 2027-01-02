/**
 * Lazy loader for comparison-only scientific benchmark JSON artifacts.
 * Keeps week2_reference_comparison.json, pinn_vs_reference_metrics.json, and
 * frozen_validation_split.json out of the initial entry chunk while preserving
 * full dynamic compatibility checks and zero duplicated constants.
 */
import timeseriesAudit from '../../../../docs/audits/timeseries_bounds_check.json'
import { buildComparisonDatasetsFromAudits } from './comparisonData.js'

let cachedDatasets = null
let inflightPromise = null

export function loadComparisonDatasets() {
  if (cachedDatasets) {
    return Promise.resolve(cachedDatasets)
  }
  if (inflightPromise) {
    return inflightPromise
  }

  inflightPromise = Promise.all([
    import('../../../../docs/audits/week2_reference_comparison.json'),
    import('../../../../results/benchmarks/pinn_vs_reference_metrics.json'),
    import('../../../../data/benchmarks/frozen_validation_split.json'),
  ])
    .then(([w2Mod, d25Mod, splitMod]) => {
      const built = buildComparisonDatasetsFromAudits({
        timeseriesAudit,
        week2Audit: w2Mod?.default || w2Mod,
        finalBenchmark: d25Mod?.default || d25Mod,
        frozenSplit: splitMod?.default || splitMod,
      })
      cachedDatasets = built
      return built
    })
    .catch((err) => {
      inflightPromise = null
      throw err
    })

  return inflightPromise
}
