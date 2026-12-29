import { useEffect, useMemo, useRef, useState } from 'react'
import EmptyState from '../../components/EmptyState'
import SectionPanel from '../../components/SectionPanel'
import StatusBadge from '../../components/StatusBadge'
import {
  BENCHMARK_PROVENANCE_LABEL,
  COMPARISON_SERIES_STYLES,
  buildComparisonRenderSignature,
  findComparisonTimestep,
  getComparisonViewState,
  validateComparisonDataset,
} from './comparisonData.js'
import './Analytics.css'

/**
 * PINN vs. Analytical Reference comparison panel reusing AeroTwin's lazy Plotly
 * loading, ResizeObserver reuse, and Plotly.react redraw-gating patterns.
 */
export default function ComparisonChart({
  datasets,
  selectedKey,
  onSelectKey,
  activeTimeS = null,
  currentFormCoords = null,
  status = 'ready',
  errorMessage = '',
}) {
  const plotRef = useRef(null)
  const plotlyModuleRef = useRef(null)
  const resizeObserverRef = useRef(null)
  const lastPlotContainerRef = useRef(null)
  const lastPlotSignatureRef = useRef(null)
  const [plotError, setPlotError] = useState(null)

  const activeDataset = useMemo(() => {
    if (!datasets || selectedKey === 'current_point') return null
    return datasets[selectedKey] || null
  }, [datasets, selectedKey])

  const validation = useMemo(() => {
    if (selectedKey === 'current_point') {
      const coordLabel = currentFormCoords
        ? `(${currentFormCoords.x}, ${currentFormCoords.y}, ${currentFormCoords.z}) m`
        : 'the current form coordinate'
      return {
        status: 'unavailable',
        valid: false,
        points: [],
        omittedCount: 0,
        yRange: null,
        reason: `No approved analytical reference endpoint exists for arbitrary user-picked coordinate ${coordLabel}. Select Blade Centroid or BBox Midpoint to inspect the audited Week 2/3 benchmark comparison.`,
      }
    }
    return validateComparisonDataset(activeDataset)
  }, [selectedKey, activeDataset, currentFormCoords])

  const view = useMemo(
    () =>
      getComparisonViewState(validation, {
        status: plotError ? 'error' : status,
        errorMessage: plotError || errorMessage,
        activeDatasetKey: selectedKey,
        responseDatasetKey: activeDataset ? activeDataset.id : selectedKey,
      }),
    [validation, plotError, status, errorMessage, selectedKey, activeDataset],
  )

  const activeSample = useMemo(
    () =>
      view.state === 'plot'
        ? findComparisonTimestep(validation.points, activeTimeS)
        : null,
    [view.state, validation.points, activeTimeS],
  )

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
      lastPlotSignatureRef.current = null
      return undefined
    }

    const computed = getComputedStyle(document.documentElement)
    const themeColors = {
      text: computed.getPropertyValue('--color-dark').trim() || '#302D2A',
      muted: computed.getPropertyValue('--color-muted-text').trim() || '#635950',
      border: computed.getPropertyValue('--color-border').trim() || '#CFC6BC',
      pinn: COMPARISON_SERIES_STYLES.pinn.color,
      reference: COMPARISON_SERIES_STYLES.reference.color,
    }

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
        let Plotly = plotlyModuleRef.current
        if (!Plotly) {
          const mod = await import('plotly.js-dist-min')
          Plotly = mod.default || mod
          if (cancelled || !plotRef.current) return
          plotlyModuleRef.current = Plotly
        }
        if (cancelled || !plotRef.current) return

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
              size: 6,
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
              size: 6,
              symbol: COMPARISON_SERIES_STYLES.reference.symbol,
            },
            hovertemplate:
              'Analytical Reference<br>t = %{x:.3~g} s<br>T = %{y:.2f} K<extra></extra>',
          },
        ]

        const hasActiveTime =
          typeof activeTimeS === 'number' && Number.isFinite(activeTimeS)

        const layout = {
          autosize: true,
          showlegend: true,
          legend: {
            orientation: 'h',
            x: 0,
            xanchor: 'left',
            y: 1.02,
            yanchor: 'bottom',
            font: { color: themeColors.text, size: 12 },
          },
          margin: { l: 58, r: 20, t: 44, b: 48 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { color: themeColors.text, size: 12 },
          xaxis: {
            title: { text: 'Time (s)', font: { color: themeColors.muted, size: 12 } },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted },
            dtick: 1,
          },
          yaxis: {
            title: { text: 'Temperature (K)', font: { color: themeColors.muted, size: 12 } },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted },
            range: validation.yRange
              ? [validation.yRange.min, validation.yRange.max]
              : undefined,
          },
          shapes: hasActiveTime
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
                    color: 'rgba(184, 117, 80, 0.5)',
                    width: 1.5,
                    dash: 'dot',
                  },
                },
              ]
            : [],
        }

        await Plotly.react(container, traces, layout, {
          responsive: true,
          displayModeBar: false,
        })
        if (cancelled) return

        lastPlotContainerRef.current = container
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
          lastPlotSignatureRef.current = null
          setPlotError(err?.message || 'Unable to render comparison chart.')
        }
      }
    }

    renderPlot()

    return () => {
      cancelled = true
    }
  }, [view.state, activeDataset, validation, activeTimeS])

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
      lastPlotSignatureRef.current = null
    }
  }, [])

  const subtitle = activeDataset
    ? `${activeDataset.label} · ${activeDataset.locationLabel} · 0–10 s`
    : 'User-selected coordinate · Reference endpoint unavailable'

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

  return (
    <SectionPanel
      id="comparison-chart"
      eyebrow="BENCHMARK VERIFICATION"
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
            { id: 'current_point', label: 'Current Form Point' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`scale-toggle__btn${selectedKey === tab.id ? ' scale-toggle__btn--active' : ''}`}
              aria-pressed={selectedKey === tab.id}
              onClick={() => {
                setPlotError(null)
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
          <div
            ref={plotRef}
            className="temperature-plotly-host"
            aria-label="PINN prediction versus analytical reference temperature chart"
          />
        </div>
      )}

      {metrics.length > 0 && (
        <div className="comparison-metrics-strip" aria-label="Verified benchmark error metrics">
          {metrics.map((metric) => (
            <div key={metric.key} className="comparison-metric">
              <span className="comparison-metric__label">{metric.label}</span>
              <strong className="comparison-metric__value">{metric.displayValue}</strong>
            </div>
          ))}
        </div>
      )}

      <p className="comparison-provenance">
        {BENCHMARK_PROVENANCE_LABEL}. Checkpoint:{' '}
        <code>{activeDataset?.checkpoint || 'pinn/models/aerotwin_physical_benchmark.pth'}</code>
        {activeDataset?.epochs ? ` (${activeDataset.epochs} epochs)` : ''}. Series source:{' '}
        <code>docs/audits/timeseries_bounds_check.json</code>; held-out grid metrics:{' '}
        <code>docs/audits/week2_reference_comparison.json</code> (13,182 pts). Separate metric
        categories are never blended.
      </p>
    </SectionPanel>
  )
}
