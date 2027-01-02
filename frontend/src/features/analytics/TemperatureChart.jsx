import { useEffect, useMemo, useRef, useState } from 'react'
import ChartContainer from './ChartContainer'
import {
  DEFAULT_CHART_CONFIG,
  buildChartRenderSignature,
  findActiveTimestepPoint,
  getChartViewState,
  prepareChartData,
  resolveChartAxes,
} from './chartData.js'
import { isWithinViewportMargin, loadPlotly } from './plotlyLoader.js'

/**
 * Responsive Plotly temperature line/marker chart with genuine viewport-deferred
 * module loading and targeted active-timestep updates (restyle/relayout).
 */
export default function TemperatureChart({
  data,
  config = DEFAULT_CHART_CONFIG,
  status = 'available',
  subtitle = 'Temperature vs time',
  errorMessage,
  dataSourceLabel = null,
  activeTimeS = null,
  waitingTitle,
  waitingDescription,
}) {
  const hostWrapRef = useRef(null)
  const plotRef = useRef(null)
  const plotlyModuleRef = useRef(null)
  const resizeObserverRef = useRef(null)
  const lastPlotContainerRef = useRef(null)
  const lastBaseSignatureRef = useRef(null)
  const lastPlotSignatureRef = useRef(null)
  const lastHasMarkerTraceRef = useRef(false)
  const [plotErrorState, setPlotErrorState] = useState(null)
  const [isVisibleOnce, setIsVisibleOnce] = useState(false)

  const prepared = useMemo(() => prepareChartData(data), [data])
  const axes = useMemo(() => resolveChartAxes(config), [config])
  const activePoint = useMemo(
    () => findActiveTimestepPoint(prepared.points, activeTimeS),
    [prepared.points, activeTimeS],
  )
  const viewState = getChartViewState(status, prepared)
  const baseKey = useMemo(
    () =>
      buildChartRenderSignature({
        points: prepared.points,
        axes,
        activeTimeS: null,
        activePoint: null,
        colors: null,
      }),
    [prepared.points, axes],
  )
  const attemptKey = useMemo(
    () =>
      buildChartRenderSignature({
        points: prepared.points,
        axes,
        activeTimeS,
        activePoint,
        colors: null,
      }) + `@${status}`,
    [prepared.points, axes, activeTimeS, activePoint, status],
  )
  const plotError =
    plotErrorState && plotErrorState.key === attemptKey
      ? plotErrorState.message
      : null

  const isLoading = viewState === 'loading'
  const isWaiting = viewState === 'waiting'
  const effectiveError =
    plotError ||
    (viewState === 'error'
      ? errorMessage || prepared.error || 'Temperature prediction data could not be loaded.'
      : null)

  const accessibleSummary = useMemo(() => {
    if (viewState !== 'plot' || !prepared.points.length) return ''
    let minY = Infinity
    let maxY = -Infinity
    for (const pt of prepared.points) {
      if (pt.y < minY) minY = pt.y
      if (pt.y > maxY) maxY = pt.y
    }
    const base = `${prepared.points.length} temperature samples from ${prepared.points[0].x} to ${prepared.points[prepared.points.length - 1].x} s, ranging from ${minY.toFixed(2)} K to ${maxY.toFixed(2)} K.`
    return activePoint
      ? `${base} Active timestep ${activePoint.x} s: ${activePoint.y.toFixed(2)} K.`
      : base
  }, [viewState, prepared.points, activePoint])

  // Defer downloading Plotly until this chart enters or approaches the viewport.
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
  }, [isVisibleOnce, viewState])

  useEffect(() => {
    const container = plotRef.current
    if (!container || viewState !== 'plot' || plotError) {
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
      lastHasMarkerTraceRef.current = false
      return undefined
    }

    if (!isVisibleOnce) return undefined

    const computed = getComputedStyle(document.documentElement)
    const themeColors = {
      text: computed.getPropertyValue('--color-dark').trim() || '#302D2A',
      muted: computed.getPropertyValue('--color-muted-text').trim() || '#635950',
      border: computed.getPropertyValue('--color-border').trim() || '#CFC6BC',
      accent: computed.getPropertyValue('--color-chart-pinn').trim() || '#96543A',
      inputBg: computed.getPropertyValue('--color-input-bg').trim() || '#FFFDF9',
      fontSans: computed.getPropertyValue('--font-sans').trim() || 'system-ui, sans-serif',
    }
    const baseSignature = `${baseKey}#${themeColors.text}|${themeColors.muted}|${themeColors.border}|${themeColors.accent}`
    const signature = buildChartRenderSignature({
      points: prepared.points,
      axes,
      activeTimeS,
      activePoint,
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
                  color: 'rgba(150, 84, 58, 0.55)',
                  width: 1.5,
                  dash: 'dot',
                },
              },
            ]
          : []

        // Fast path: when ONLY activeTimeS/activePoint changed on the same series,
        // move indicator line + marker via relayout/restyle instead of full Plotly.react rebuild.
        const canFastUpdate =
          lastPlotContainerRef.current === container &&
          lastBaseSignatureRef.current === baseSignature &&
          Boolean(activePoint) === lastHasMarkerTraceRef.current

        if (canFastUpdate) {
          if (activePoint) {
            await Plotly.restyle(container, { x: [[activePoint.x]], y: [[activePoint.y]] }, [1])
            if (cancelled) return
          }
          await Plotly.relayout(container, { shapes: nextShapes })
          if (cancelled) return
          lastPlotSignatureRef.current = signature
          return
        }

        const xValues = prepared.points.map((pt) => pt.x)
        const yValues = prepared.points.map((pt) => pt.y)

        const traces = [
          {
            x: xValues,
            y: yValues,
            type: 'scatter',
            mode: 'lines+markers',
            name: axes.yTitle,
            line: { color: themeColors.accent, width: 2.25 },
            marker: { color: themeColors.accent, size: 6.5 },
            hovertemplate: `${axes.xTitle}: %{x:.3~g}<br>${axes.yTitle}: %{y:.2f}<extra></extra>`,
          },
        ]

        if (activePoint) {
          traces.push({
            x: [activePoint.x],
            y: [activePoint.y],
            type: 'scatter',
            mode: 'markers',
            name: 'Active timestep',
            marker: {
              color: themeColors.inputBg,
              size: 11,
              line: { color: themeColors.accent, width: 2.75 },
            },
            hovertemplate: 'Active: t = %{x:.3~g} s · %{y:.2f} K<extra></extra>',
          })
        }

        const layout = {
          autosize: true,
          showlegend: false,
          margin: { l: 54, r: 16, t: 12, b: 44 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { family: themeColors.fontSans, color: themeColors.text, size: 12 },
          hoverlabel: {
            bgcolor: themeColors.inputBg,
            bordercolor: themeColors.accent,
            font: { family: themeColors.fontSans, color: themeColors.text, size: 12 },
          },
          xaxis: {
            title: {
              text: axes.xTitle,
              standoff: 8,
              font: { color: themeColors.muted, size: 12.5 },
            },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted, size: 12 },
          },
          yaxis: {
            title: {
              text: axes.yTitle,
              standoff: 8,
              font: { color: themeColors.muted, size: 12.5 },
            },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted, size: 12 },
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
        lastHasMarkerTraceRef.current = Boolean(activePoint)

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
          lastHasMarkerTraceRef.current = false
          setPlotErrorState({
            key: attemptKey,
            message: err?.message || 'Unable to render temperature chart.',
          })
        }
      }
    }

    renderPlot()

    return () => {
      cancelled = true
    }
  }, [prepared, axes, viewState, plotError, activePoint, activeTimeS, attemptKey, baseKey, isVisibleOnce])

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
      lastHasMarkerTraceRef.current = false
    }
  }, [])

  return (
    <div ref={hostWrapRef} className="chart-visibility-anchor">
      <ChartContainer
        id="analytics-chart"
        title="Temperature Profile"
        subtitle={subtitle}
        isEmpty={viewState === 'empty'}
        waiting={isWaiting}
        loading={isLoading}
        error={effectiveError}
        dataSourceLabel={viewState === 'plot' ? dataSourceLabel : null}
        pendingNote={axes.pendingNote}
        omittedCount={viewState === 'plot' ? prepared.invalidCount : 0}
        waitingTitle={waitingTitle}
        waitingDescription={waitingDescription}
        headerReadout={
          viewState === 'plot' && activePoint
            ? `t = ${activePoint.x} s · ${activePoint.y.toFixed(2)} K`
            : null
        }
      >
        {accessibleSummary && (
          <p className="sr-only">{accessibleSummary}</p>
        )}
        <div
          ref={plotRef}
          className="temperature-plotly-host"
          role="img"
          aria-label={accessibleSummary || 'Temperature profile chart'}
        />
      </ChartContainer>
    </div>
  )
}
