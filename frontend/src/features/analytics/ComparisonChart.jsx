import { memo, useEffect, useMemo, useRef, useState } from 'react'
import EmptyState from '../../components/EmptyState'
import SectionPanel from '../../components/SectionPanel'
import StatusBadge from '../../components/StatusBadge'
import {
  COMPARISON_SERIES_STYLES,
  buildComparisonRenderSignature,
  findComparisonTimestep,
  getComparisonViewState,
  validateComparisonDataset,
} from './comparisonData.js'
import { loadComparisonDatasets } from './comparisonLoader.js'
import { isWithinViewportMargin, loadPlotly } from './plotlyLoader.js'
import './Analytics.css'

/**
 * PINN vs. Analytical Reference comparison panel with genuine viewport-deferred
 * Plotly + benchmark JSON loading and targeted relayout updates on timestep change.
 */
function ComparisonChartComponent({
  datasets: datasetsProp = null,
  selectedKey,
  onSelectKey,
  activeTimeS = null,
  status = 'ready',
  errorMessage = '',
}) {
  const hostWrapRef = useRef(null)
  const plotRef = useRef(null)
  const plotlyModuleRef = useRef(null)
  const resizeObserverRef = useRef(null)
  const lastPlotContainerRef = useRef(null)
  const lastBaseSignatureRef = useRef(null)
  const lastPlotSignatureRef = useRef(null)
  const [plotErrorState, setPlotErrorState] = useState(null)
  const [isVisibleOnce, setIsVisibleOnce] = useState(false)
  const [loadedBundle, setLoadedBundle] = useState(null)
  const [bundleError, setBundleError] = useState('')

  // Defer Plotly and comparison-only benchmark JSON imports until near viewport
  useEffect(() => {
    if (isVisibleOnce) return undefined
    const el = hostWrapRef.current
    if (!el) return undefined

    if (isWithinViewportMargin(el.getBoundingClientRect(), window.innerHeight || 0, 120)) {
      setIsVisibleOnce(true)
      return undefined
    }

    if (typeof IntersectionObserver === 'undefined') {
      setIsVisibleOnce(true)
      return undefined
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setIsVisibleOnce(true)
          observer.disconnect()
        }
      },
      { rootMargin: '120px 0px' },
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [isVisibleOnce])

  useEffect(() => {
    if (datasetsProp || !isVisibleOnce || loadedBundle) return undefined
    let cancelled = false
    setBundleError('')
    loadComparisonDatasets()
      .then((bundle) => {
        if (!cancelled) setLoadedBundle(bundle)
      })
      .catch((err) => {
        if (!cancelled) {
          setBundleError(err?.message || 'Unable to load reference benchmark datasets.')
        }
      })
    return () => {
      cancelled = true
    }
  }, [datasetsProp, isVisibleOnce, loadedBundle])

  const datasets = datasetsProp || loadedBundle
  const effectiveStatus = !datasetsProp && !loadedBundle
    ? bundleError
      ? 'error'
      : 'loading'
    : status
  const effectiveErrorMessage = bundleError || errorMessage

  const activeDataset = useMemo(() => {
    if (!datasets) return null
    return datasets[selectedKey] || null
  }, [datasets, selectedKey])

  const validation = useMemo(
    () => validateComparisonDataset(activeDataset),
    [activeDataset],
  )

  const baseKey = useMemo(
    () =>
      buildComparisonRenderSignature({
        datasetId: activeDataset?.id,
        points: validation.points,
        activeTimeS: null,
        colors: null,
      }),
    [activeDataset, validation.points],
  )
  const attemptKey = useMemo(
    () =>
      buildComparisonRenderSignature({
        datasetId: activeDataset?.id,
        points: validation.points,
        activeTimeS,
        colors: null,
      }) + `@${effectiveStatus}`,
    [activeDataset, validation.points, activeTimeS, effectiveStatus],
  )
  const plotError =
    plotErrorState && plotErrorState.key === attemptKey
      ? plotErrorState.message
      : null

  const view = useMemo(
    () =>
      getComparisonViewState(validation, {
        status: plotError ? 'error' : effectiveStatus,
        errorMessage: plotError || effectiveErrorMessage,
        activeDatasetKey: selectedKey,
        responseDatasetKey: activeDataset ? activeDataset.id : selectedKey,
      }),
    [validation, plotError, effectiveStatus, effectiveErrorMessage, selectedKey, activeDataset],
  )

  const activeSample = useMemo(
    () =>
      view.state === 'plot'
        ? findComparisonTimestep(validation.points, activeTimeS)
        : null,
    [view.state, validation.points, activeTimeS],
  )

  const accessibleSummary = useMemo(() => {
    if (view.state !== 'plot' || !validation.points.length) return ''
    const loc = activeDataset?.label || 'selected location'
    const base = `PINN prediction (solid line, circle markers) versus Analytical Reference (dashed line, diamond markers) at ${loc}, ${validation.points.length} samples from 0 to 10 s.`
    if (!activeSample) return base
    const sign = activeSample.diffK >= 0 ? '+' : ''
    return `${base} At t = ${activeSample.t} s: PINN ${activeSample.pinnK.toFixed(2)} K, Reference ${activeSample.referenceK.toFixed(2)} K, difference ${sign}${activeSample.diffK.toFixed(2)} K.`
  }, [view.state, validation.points, activeDataset, activeSample])

  useEffect(() => {
    const container = plotRef.current
    if (!container || view.state !== 'plot') {
      if (resizeObserverRef.current) {
        resizeObserverRef.current.disconnect()
        resizeObserverRef.current = null
      }
      if (lastPlotContainerRef.current && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(lastPlotContainerRef.current)
      }
      lastPlotContainerRef.current = null
      lastBaseSignatureRef.current = null
      lastPlotSignatureRef.current = null
      return undefined
    }

    if (!isVisibleOnce) return undefined

    const computed = getComputedStyle(document.documentElement)
    const themeColors = {
      text: computed.getPropertyValue('--color-dark').trim() || '#302D2A',
      muted: computed.getPropertyValue('--color-muted-text').trim() || '#635950',
      border: computed.getPropertyValue('--color-border').trim() || '#CFC6BC',
      pinn:
        computed.getPropertyValue('--color-chart-pinn').trim() ||
        COMPARISON_SERIES_STYLES.pinn.color,
      reference:
        computed.getPropertyValue('--color-chart-ref').trim() ||
        COMPARISON_SERIES_STYLES.reference.color,
      inputBg: computed.getPropertyValue('--color-input-bg').trim() || '#FFFDF9',
      fontSans: computed.getPropertyValue('--font-sans').trim() || 'system-ui, sans-serif',
    }
    const baseSignature = `${baseKey}#${themeColors.text}|${themeColors.muted}|${themeColors.border}|${themeColors.pinn}|${themeColors.reference}`
    const signature = buildComparisonRenderSignature({
      datasetId: activeDataset?.id,
      points: validation.points,
      activeTimeS,
      colors: themeColors,
    })

    if (
      lastPlotContainerRef.current === container &&
      lastPlotSignatureRef.current === signature
    ) {
      return undefined
    }

    let cancelled = false

    async function renderPlot() {
      try {
        const Plotly = plotlyModuleRef.current || (await loadPlotly())
        if (cancelled || !plotRef.current) return
        plotlyModuleRef.current = Plotly

        const hasActiveTime =
          typeof activeTimeS === 'number' && Number.isFinite(activeTimeS)
        const nextShapes = hasActiveTime
          ? [
              {
                type: 'line',
                xref: 'x',
                x0: activeTimeS,
                x1: activeTimeS,
                yref: 'paper',
                y0: 0,
                y1: 1,
                line: {
                  color: 'rgba(150, 84, 58, 0.5)',
                  width: 1.5,
                  dash: 'dot',
                },
              },
            ]
          : []

        // Fast path: move active-timestep dotted line only via relayout
        if (
          lastPlotContainerRef.current === container &&
          lastBaseSignatureRef.current === baseSignature
        ) {
          await Plotly.relayout(container, { shapes: nextShapes })
          if (cancelled) return
          lastPlotSignatureRef.current = signature
          return
        }

        const tVals = validation.points.map((pt) => pt.t)
        const pinnVals = validation.points.map((pt) => pt.pinnK)
        const refVals = validation.points.map((pt) => pt.referenceK)

        const traces = [
          {
            x: tVals,
            y: pinnVals,
            type: 'scatter',
            mode: 'lines+markers',
            name: COMPARISON_SERIES_STYLES.pinn.name,
            line: {
              color: themeColors.pinn,
              width: 2.25,
              dash: COMPARISON_SERIES_STYLES.pinn.dash,
            },
            marker: {
              color: themeColors.pinn,
              size: 6.5,
              symbol: COMPARISON_SERIES_STYLES.pinn.symbol,
            },
            hovertemplate:
              'PINN Prediction<br>t = %{x:.3~g} s<br>T = %{y:.2f} K<extra></extra>',
          },
          {
            x: tVals,
            y: refVals,
            type: 'scatter',
            mode: 'lines+markers',
            name: COMPARISON_SERIES_STYLES.reference.name,
            line: {
              color: themeColors.reference,
              width: 2,
              dash: COMPARISON_SERIES_STYLES.reference.dash,
            },
            marker: {
              color: themeColors.reference,
              size: 6.5,
              symbol: COMPARISON_SERIES_STYLES.reference.symbol,
            },
            hovertemplate:
              'Analytical Reference<br>t = %{x:.3~g} s<br>T = %{y:.2f} K<extra></extra>',
          },
        ]

        const layout = {
          autosize: true,
          showlegend: true,
          legend: {
            orientation: 'h',
            x: 0,
            xanchor: 'left',
            y: 1.03,
            yanchor: 'bottom',
            font: { family: themeColors.fontSans, color: themeColors.text, size: 12 },
          },
          margin: { l: 56, r: 16, t: 38, b: 44 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { family: themeColors.fontSans, color: themeColors.text, size: 12 },
          hoverlabel: {
            bgcolor: themeColors.inputBg,
            bordercolor: themeColors.border,
            font: { family: themeColors.fontSans, color: themeColors.text, size: 12 },
          },
          xaxis: {
            title: {
              text: 'Time (s)',
              standoff: 8,
              font: { color: themeColors.muted, size: 12.5 },
            },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted, size: 12 },
            dtick: 1,
          },
          yaxis: {
            title: {
              text: 'Temperature (K)',
              standoff: 8,
              font: { color: themeColors.muted, size: 12.5 },
            },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted, size: 12 },
            range: validation.yRange
              ? [validation.yRange.min, validation.yRange.max]
              : undefined,
          },
          shapes: nextShapes,
        }

        await Plotly.react(container, traces, layout, {
          responsive: true,
          displayModeBar: false,
        })
        if (cancelled) return

        lastPlotContainerRef.current = container
        lastBaseSignatureRef.current = baseSignature
        lastPlotSignatureRef.current = signature

        if (!resizeObserverRef.current) {
          resizeObserverRef.current = new ResizeObserver(() => {
            if (plotRef.current && plotlyModuleRef.current) {
              plotlyModuleRef.current.Plots.resize(plotRef.current)
            }
          })
          resizeObserverRef.current.observe(container)
        }
      } catch (err) {
        if (!cancelled) {
          lastBaseSignatureRef.current = null
          lastPlotSignatureRef.current = null
          setPlotErrorState({
            key: attemptKey,
            message: err?.message || 'Unable to render comparison chart.',
          })
        }
      }
    }

    renderPlot()

    return () => {
      cancelled = true
    }
  }, [view.state, activeDataset, validation, activeTimeS, attemptKey, baseKey, isVisibleOnce])

  useEffect(() => {
    return () => {
      if (resizeObserverRef.current) {
        resizeObserverRef.current.disconnect()
        resizeObserverRef.current = null
      }
      if (lastPlotContainerRef.current && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(lastPlotContainerRef.current)
      }
      lastPlotContainerRef.current = null
      lastBaseSignatureRef.current = null
      lastPlotSignatureRef.current = null
    }
  }, [])

  const subtitle = activeDataset
    ? `${activeDataset.label} · ${activeDataset.locationLabel} · 0–10 s`
    : '0–10 s'

  const headerReadout = activeSample
    ? `t = ${activeSample.t} s · PINN ${activeSample.pinnK.toFixed(2)} K · Ref ${activeSample.referenceK.toFixed(2)} K (Δ ${activeSample.diffK >= 0 ? '+' : ''}${activeSample.diffK.toFixed(2)} K)`
    : null

  const badge =
    view.state === 'error'
      ? { label: 'Error', tone: 'error' }
      : view.state === 'loading'
        ? { label: 'Loading', tone: 'neutral' }
        : view.state === 'unavailable' || view.state === 'stale'
          ? { label: 'Unavailable', tone: 'muted' }
          : null

  const metrics = activeDataset?.metrics || []
  const provenanceItems = activeDataset?.provenanceItems || []

  return (
    <div ref={hostWrapRef} className="comparison-visibility-anchor">
      <SectionPanel
        id="comparison-chart"
        title="PINN vs. Analytical Reference"
        subtitle={subtitle}
        status={badge ? badge.label : null}
        statusTone={badge ? badge.tone : undefined}
        headerRight={
          headerReadout ? (
            <span className="chart-header-readout">{headerReadout}</span>
          ) : null
        }
        className="chart-container-panel comparison-panel"
      >
        <div className="comparison-toolbar">
          <div
            className="comparison-tabs"
            role="group"
            aria-label="Reference benchmark location"
          >
            {[
              { id: 'interior_centroid', label: 'Blade Centroid' },
              { id: 'bbox_midpoint', label: 'BBox Midpoint' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`scale-toggle__btn${selectedKey === tab.id ? ' scale-toggle__btn--active' : ''}`}
                aria-pressed={selectedKey === tab.id}
                onClick={() => {
                  setPlotErrorState(null)
                  onSelectKey?.(tab.id)
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <StatusBadge label="Analytical Reference · Not CFD" tone="muted" />
        </div>

        {validation.omittedCount > 0 && view.state === 'plot' && (
          <p className="chart-omitted-note">
            {validation.omittedCount} invalid{' '}
            {validation.omittedCount === 1 ? 'sample' : 'samples'} omitted
          </p>
        )}

        {view.state === 'error' ? (
          <EmptyState title="Comparison chart unavailable" description={view.reason} />
        ) : view.state === 'loading' ? (
          <EmptyState
            title="Loading comparison dataset…"
            description="Validating reference alignment and units."
          />
        ) : view.state === 'unavailable' || view.state === 'stale' ? (
          <EmptyState
            title="Reference comparison unavailable"
            description={view.reason}
          />
        ) : (
          <div className="chart-plot-area comparison-plot-area">
            {accessibleSummary && <p className="sr-only">{accessibleSummary}</p>}
            <div
              ref={plotRef}
              className="temperature-plotly-host"
              role="img"
              aria-label={
                accessibleSummary ||
                'PINN prediction versus analytical reference temperature chart'
              }
            />
          </div>
        )}

        {metrics.length > 0 && (
          <div className="comparison-metrics-strip" aria-label="Verified benchmark error metrics">
            {metrics.map((metric) => (
              <div key={metric.key} className="comparison-metric">
                <span className="comparison-metric__label">{metric.label}</span>
                <strong className="comparison-metric__value">{metric.displayValue}</strong>
                {metric.scope && (
                  <span className="comparison-metric__scope">{metric.scope}</span>
                )}
              </div>
            ))}
          </div>
        )}

        {provenanceItems.length > 0 ? (
          <ul className="comparison-provenance" aria-label="Benchmark source and limitation notes">
            {provenanceItems.map((item) => (
              <li key={item.label}>
                <strong>{item.label}:</strong> {item.text}
              </li>
            ))}
          </ul>
        ) : (
          <p className="comparison-provenance">
            {activeDataset?.provenanceSummary ||
              'Analytical 3D heat-equation reference (not CFD).'}
          </p>
        )}
      </SectionPanel>
    </div>
  )
}

export default memo(ComparisonChartComponent)
