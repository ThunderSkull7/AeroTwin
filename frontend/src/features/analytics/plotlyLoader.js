/**
 * Shared singleton lazy loader for Plotly.js (`plotly.js-dist-min`).
 * Avoids duplicate dynamic imports across TemperatureChart and ComparisonChart
 * and clears failed promises so callers can recover on subsequent retries.
 */

let cachedPlotly = null
let inflightPromise = null

export function loadPlotly(importer = () => import('plotly.js-dist-min')) {
  if (cachedPlotly) {
    return Promise.resolve(cachedPlotly)
  }
  if (inflightPromise) {
    return inflightPromise
  }

  inflightPromise = Promise.resolve()
    .then(() => importer())
    .then((mod) => {
      const resolved = mod?.default || mod
      if (!resolved || typeof resolved.react !== 'function') {
        throw new Error('Loaded Plotly module is missing react().')
      }
      cachedPlotly = resolved
      return resolved
    })
    .catch((err) => {
      inflightPromise = null
      throw err
    })

  return inflightPromise
}

/**
 * Create a lightweight visibility gate for deferring heavy chart initialization
 * until the chart enters or approaches the viewport. Once visible, stays ready
 * so brief off-screen scrolls do not tear down already-rendered plots.
 */
export function isWithinViewportMargin(rect, viewportHeight, marginPx = 120) {
  if (!rect || typeof viewportHeight !== 'number' || viewportHeight <= 0) return false
  return rect.top <= viewportHeight + marginPx && rect.bottom >= -marginPx
}

/**
 * Reset loader state (used by unit tests only).
 */
export function __resetPlotlyLoaderForTests() {
  cachedPlotly = null
  inflightPromise = null
}
