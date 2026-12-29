import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import TemperatureChart from '../features/analytics/TemperatureChart'
import ComparisonChart from '../features/analytics/ComparisonChart'
import { buildComparisonDatasetsFromAudits } from '../features/analytics/comparisonData.js'
import timeseriesAudit from '../../../docs/audits/timeseries_bounds_check.json'
import week2ReferenceAudit from '../../../docs/audits/week2_reference_comparison.json'
import {
  DEFAULT_CHART_CONFIG,
  SIMULATION_TIME_MAX_S,
  SIMULATION_TIME_MIN_S,
  buildTimeSweepCoordinates,
  getLiveAnalyticsState,
  mapPredictionToChartPoints,
  validateSimulationTime,
} from '../features/analytics/chartData.js'
import {
  MOCK_TEMPERATURE_EMPTY,
  MOCK_TEMPERATURE_NORMAL,
  MOCK_TEMPERATURE_PARTIAL_INVALID,
} from '../features/analytics/mockTemperatureChartData.js'
import ThreeViewport from '../features/viewer/ThreeViewport'
import TimePlaybackBar from '../features/playback/TimePlaybackBar'
import { snapTimeToPlaybackStep } from '../features/playback/playbackState.js'
import { createRequestSequencer } from '../features/playback/livePlaybackController.js'
import { TURBO_GRADIENT } from '../features/viewer/colormap'
import {
  TEMP_COLOR_SCALE_K,
  getLegendDisplayState,
} from '../features/viewer/temperatureMapping.js'
import {
  findClosestPointOnMesh,
  formatSurfaceDistanceMm,
} from '../features/viewer/viewerHelpers.js'
import {
  buildRunSavePayload,
  fetchHealth,
  getApiBaseUrl,
  getModelInfoVersions,
  requestPrediction,
} from '../services/predictionApi.js'
import './App.css'

const AnalyticsDevSwitcher = import.meta.env.DEV
  ? lazy(() => import('../features/analytics/AnalyticsDevSwitcher'))
  : null

const MOCK_DATASETS = {
  normal: MOCK_TEMPERATURE_NORMAL,
  empty: MOCK_TEMPERATURE_EMPTY,
  partial: MOCK_TEMPERATURE_PARTIAL_INVALID,
}

const API_URL = getApiBaseUrl()
const PLAYBACK_INTERVAL_MS = 1200

const INPUT_BOUNDS = Object.freeze({
  x: { min: -0.067045, max: 0.001, hint: '−0.067 to 0.001 m' },
  y: { min: -0.000997, max: 0.038, hint: '−0.001 to 0.038 m' },
  z: { min: 0, max: 0.02, hint: '0 to 0.020 m' },
  t: { min: SIMULATION_TIME_MIN_S, max: SIMULATION_TIME_MAX_S, hint: '0 to 10 s' },
})

function roundCoord6(value) {
  return Math.round(value * 1e6) / 1e6 || 0
}

const DEFAULT_CENTROID_COORD = Array.isArray(timeseriesAudit?.probe_xyz_m)
  ? {
      x: roundCoord6(timeseriesAudit.probe_xyz_m[0]),
      y: roundCoord6(timeseriesAudit.probe_xyz_m[1]),
      z: roundCoord6(timeseriesAudit.probe_xyz_m[2]),
    }
  : { x: -0.034454, y: 0.016653, z: 0.009474 }

const INITIAL_INPUT = {
  x: String(DEFAULT_CENTROID_COORD.x),
  y: String(DEFAULT_CENTROID_COORD.y),
  z: String(DEFAULT_CENTROID_COORD.z),
  t: '5',
}

function formatTemperatureK(value, decimals = 2) {
  const num = Number(value)
  if (!Number.isFinite(num)) return '—'
  return `${num.toFixed(decimals)} K`
}

function formatLatencyMs(value) {
  const num = Number(value)
  if (!Number.isFinite(num)) return '—'
  return `${num.toFixed(1)} ms`
}

function formatCoordSummary(coord) {
  if (!coord) return '—'
  return `${coord.x}, ${coord.y}, ${coord.z}`
}

export default function App() {
  const [input, setInput] = useState(INITIAL_INPUT)
  const [label, setLabel] = useState('Blade Centroid')
  const [health, setHealth] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [activePointResult, setActivePointResult] = useState(null)
  const [sweepPrediction, setSweepPrediction] = useState(null)
  const [sweepCoords, setSweepCoords] = useState(null)
  const [history, setHistory] = useState([])
  const [activeRunId, setActiveRunId] = useState(null)
  const [historyLoadedOnce, setHistoryLoadedOnce] = useState(false)
  const [devStatus, setDevStatus] = useState('waiting')
  const [devDatasetKey, setDevDatasetKey] = useState('empty')
  const [viewerTemperatureRange, setViewerTemperatureRange] = useState(null)
  const [colorScaleMode, setColorScaleMode] = useState('auto')
  const [playbackTime, setPlaybackTime] = useState(Number(INITIAL_INPUT.t))
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackViewer, setPlaybackViewer] = useState({
    status: 'loading',
    loadedTimeS: null,
    vertexCount: null,
    errorMessage: '',
  })
  const [lastInferenceMs, setLastInferenceMs] = useState(null)
  const [comparisonKey, setComparisonKey] = useState('interior_centroid')
  const [loading, setLoading] = useState(false)
  const [sweepLoading, setSweepLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [error, setError] = useState('')
  const [sweepError, setSweepError] = useState('')
  const [saveMessage, setSaveMessage] = useState('')
  const [mappingKey, setMappingKey] = useState(0)
  const [meshPositions, setMeshPositions] = useState(null)
  const [snapToSurface, setSnapToSurface] = useState(true)
  const [snapNotice, setSnapNotice] = useState('')
  const [pickedPreviewPoint, setPickedPreviewPoint] = useState(null)

  const sweepSeqRef = useRef(createRequestSequencer())
  const autoLoadedChartRef = useRef(false)

  const comparisonDatasets = useMemo(
    () =>
      buildComparisonDatasetsFromAudits({
        timeseriesAudit,
        week2Audit: week2ReferenceAudit,
      }),
    [],
  )

  const inputSurfaceCheck = useMemo(() => {
    if (!meshPositions) return null
    const x = Number(input.x)
    const y = Number(input.y)
    const z = Number(input.z)
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return null
    }
    return findClosestPointOnMesh({ x, y, z }, meshPositions)
  }, [meshPositions, input.x, input.y, input.z])

  const resultSurfaceCheck = useMemo(() => {
    if (!meshPositions || !activePointResult?.coordinates) return null
    return findClosestPointOnMesh(activePointResult.coordinates, meshPositions)
  }, [meshPositions, activePointResult])

  const legendState = getLegendDisplayState(viewerTemperatureRange)
  const modelInfoVersions = getModelInfoVersions(health, prediction)
  const liveAnalytics = getLiveAnalyticsState({
    loading: loading || sweepLoading,
    error: sweepError || error,
    prediction: sweepPrediction,
  })
  const useDevMock = import.meta.env.DEV && devDatasetKey !== 'empty'
  const analyticsStatus = useDevMock ? devStatus : liveAnalytics.status
  const analyticsDataSource = useDevMock ? 'mock' : liveAnalytics.dataSource
  const analyticsError = useDevMock ? undefined : liveAnalytics.errorMessage
  const liveSweepChartPoints = useMemo(
    () => mapPredictionToChartPoints(sweepPrediction, DEFAULT_CHART_CONFIG.xField),
    [sweepPrediction],
  )
  const analyticsChartData = useDevMock
    ? MOCK_DATASETS[devDatasetKey]
    : liveSweepChartPoints

  const checkBackend = useCallback(async () => {
    try {
      const nextHealth = await fetchHealth()
      setHealth((prev) =>
        JSON.stringify(prev) === JSON.stringify(nextHealth) ? prev : nextHealth,
      )
    } catch {
      setHealth((prev) => (prev === null ? prev : null))
    }
  }, [])

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true)
    try {
      const response = await fetch(`${API_URL}/api/v1/runs?limit=50`)
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.error?.message || 'Could not load run history.')
      }
      setHistory(Array.isArray(data.runs) ? data.runs : [])
    } catch (err) {
      setSaveMessage(err.message || 'Could not load run history.')
    } finally {
      setHistoryLoading(false)
      setHistoryLoadedOnce(true)
    }
  }, [])

  useEffect(() => {
    checkBackend()
    loadHistory()
    const interval = setInterval(checkBackend, 10000)
    return () => clearInterval(interval)
  }, [checkBackend, loadHistory])

  useEffect(() => {
    if (!saveMessage || !saveMessage.startsWith('Simulation saved')) return undefined
    const timer = setTimeout(() => setSaveMessage(''), 5000)
    return () => clearTimeout(timer)
  }, [saveMessage])

  // Auto-pause playback on backend/viewer error
  useEffect(() => {
    if (isPlaying && playbackViewer.status === 'error') {
      setIsPlaying(false)
    }
  }, [isPlaying, playbackViewer.status])

  // Step 0 -> 10 s smoothly while playing without piling up concurrent requests
  useEffect(() => {
    if (!isPlaying || playbackViewer.status === 'loading') return undefined
    const timer = setTimeout(() => {
      setPlaybackTime((prev) => (prev >= SIMULATION_TIME_MAX_S ? SIMULATION_TIME_MIN_S : prev + 1))
    }, PLAYBACK_INTERVAL_MS)
    return () => clearTimeout(timer)
  }, [isPlaying, playbackViewer.status, playbackTime])

  const fetchTimeSweepForPoint = useCallback(async ({ x, y, z }) => {
    const requestId = sweepSeqRef.current.next()
    setSweepLoading(true)
    setSweepError('')
    setSweepCoords({ x, y, z })
    const startedAt = performance.now()
    try {
      const sweepCoordinates = buildTimeSweepCoordinates({ x, y, z })
      const sweepData = await requestPrediction({
        coordinates: sweepCoordinates,
        allowMock: false,
      })
      if (!sweepSeqRef.current.isCurrent(requestId)) return
      setLastInferenceMs(performance.now() - startedAt)
      setSweepPrediction(sweepData)
    } catch (sweepErr) {
      if (!sweepSeqRef.current.isCurrent(requestId)) return
      setSweepPrediction(null)
      setSweepError(sweepErr.message || 'Could not load 0–10 s temperature curve.')
    } finally {
      if (sweepSeqRef.current.isCurrent(requestId)) {
        setSweepLoading(false)
      }
    }
  }, [])

  // Auto-populate Temperature Profile on initial load with latest saved run or blade centroid
  useEffect(() => {
    if (autoLoadedChartRef.current || !health || !historyLoadedOnce) return
    autoLoadedChartRef.current = true

    const latestCoord = history[0]?.coordinates?.[0]
    const target =
      latestCoord &&
      Number.isFinite(Number(latestCoord.x)) &&
      Number.isFinite(Number(latestCoord.y)) &&
      Number.isFinite(Number(latestCoord.z))
        ? {
            x: Number(latestCoord.x),
            y: Number(latestCoord.y),
            z: Number(latestCoord.z),
          }
        : DEFAULT_CENTROID_COORD

    fetchTimeSweepForPoint(target)
  }, [health, historyLoadedOnce, history, fetchTimeSweepForPoint])

  const handleTogglePlay = useCallback(() => {
    setIsPlaying((prev) => !prev)
  }, [])

  const handleManualTimeChange = useCallback((nextTime) => {
    setIsPlaying(false)
    setPlaybackTime(nextTime)
  }, [])

  const handleSelectBladePoint = useCallback(
    (point) => {
      if (!point) return
      const next = {
        x: roundCoord6(point.x),
        y: roundCoord6(point.y),
        z: roundCoord6(point.z),
      }
      setInput((previous) => ({
        ...previous,
        x: String(next.x),
        y: String(next.y),
        z: String(next.z),
      }))
      setPickedPreviewPoint(next)
      setSnapNotice(`Picked (${next.x}, ${next.y}, ${next.z}) m`)
      fetchTimeSweepForPoint(next)
    },
    [fetchTimeSweepForPoint],
  )

  function updateInput(event) {
    const fieldName = event.target.name
    setSnapNotice('')
    if (fieldName === 'x' || fieldName === 'y' || fieldName === 'z') {
      setPickedPreviewPoint(null)
    }
    setInput((previous) => ({
      ...previous,
      [fieldName]: event.target.value,
    }))
  }

  function handleSnapInputToSurface() {
    if (!inputSurfaceCheck || inputSurfaceCheck.isOnSurface) return
    const snapped = {
      x: roundCoord6(inputSurfaceCheck.point.x),
      y: roundCoord6(inputSurfaceCheck.point.y),
      z: roundCoord6(inputSurfaceCheck.point.z),
    }
    setInput((previous) => ({
      ...previous,
      x: String(snapped.x),
      y: String(snapped.y),
      z: String(snapped.z),
    }))
    setPickedPreviewPoint(snapped)
    setSnapNotice(
      `Snapped ${formatSurfaceDistanceMm(inputSurfaceCheck.distanceMm)} to blade surface`,
    )
  }

  async function executePrediction(targetCoordinates, targetLabel, snappedNote = '') {
    sweepSeqRef.current.next()
    setIsPlaying(false)
    setLoading(true)
    setSweepLoading(false)
    setError('')
    setSweepError('')
    setSaveMessage('')
    setSnapNotice(snappedNote)
    setPrediction(null)
    setSweepPrediction(null)
    setActivePointResult(null)
    setActiveRunId(null)
    setPickedPreviewPoint(null)

    const startedAt = performance.now()
    try {
      const singleData = await requestPrediction({
        coordinates: [targetCoordinates],
        allowMock: false,
      })

      if (!singleData.predictions.length) {
        throw new Error('The backend returned no predictions.')
      }

      const duration = performance.now() - startedAt
      setLastInferenceMs(duration)
      setPrediction(singleData)
      setActivePointResult({
        runId: null,
        label: (targetLabel || '').trim() || 'AeroTwin Simulation',
        coordinates: targetCoordinates,
        temperatureK: singleData.predictions[0].temperature_k,
        durationMs: duration,
      })
      setMappingKey((previous) => previous + 1)

      const syncedTime = snapTimeToPlaybackStep(targetCoordinates.t)
      if (syncedTime !== playbackTime) {
        setPlaybackTime(syncedTime)
      }

      fetchTimeSweepForPoint({
        x: targetCoordinates.x,
        y: targetCoordinates.y,
        z: targetCoordinates.z,
      })

      const runPayload = buildRunSavePayload({
        label: targetLabel,
        coordinates: targetCoordinates,
        prediction: singleData,
        health,
        durationMs: duration,
      })

      try {
        const saveResponse = await fetch(`${API_URL}/api/v1/runs`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(runPayload),
        })
        const saveData = await saveResponse.json()
        if (!saveResponse.ok) {
          throw new Error(saveData.error?.message || 'Could not save run.')
        }
        const savedId = saveData.run?.id ?? null
        setActiveRunId(savedId)
        setActivePointResult((prev) =>
          prev
            ? {
                ...prev,
                runId: savedId,
                durationMs: saveData.run?.duration_ms ?? prev.durationMs,
              }
            : prev,
        )
        setSaveMessage(`Simulation saved · Run #${savedId ?? 'Saved'}`)
        await loadHistory()
      } catch (saveError) {
        setSaveMessage(`Prediction succeeded, but saving failed: ${saveError.message}`)
      }
    } catch (err) {
      setError(err.message || 'Could not connect to the AeroTwin backend.')
    } finally {
      setLoading(false)
      checkBackend()
    }
  }

  async function runPrediction(event) {
    event.preventDefault()

    const rawCoordinates = {
      x: Number(input.x),
      y: Number(input.y),
      z: Number(input.z),
      t: Number(input.t),
    }

    if (Object.values(rawCoordinates).some((value) => !Number.isFinite(value))) {
      setError('Enter valid numeric values for every coordinate.')
      return
    }

    const timeCheck = validateSimulationTime(rawCoordinates.t)
    if (!timeCheck.valid) {
      setError(timeCheck.error)
      return
    }

    let targetCoordinates = rawCoordinates
    let snappedNote = ''

    if (snapToSurface && meshPositions) {
      const check = findClosestPointOnMesh(rawCoordinates, meshPositions)
      if (check && !check.isOnSurface) {
        targetCoordinates = {
          x: roundCoord6(check.point.x),
          y: roundCoord6(check.point.y),
          z: roundCoord6(check.point.z),
          t: rawCoordinates.t,
        }
        setInput({
          x: String(targetCoordinates.x),
          y: String(targetCoordinates.y),
          z: String(targetCoordinates.z),
          t: String(targetCoordinates.t),
        })
        snappedNote = `Snapped ${formatSurfaceDistanceMm(check.distanceMm)} to blade surface`
      }
    }

    await executePrediction(targetCoordinates, label, snappedNote)
  }

  async function handleSnapAndRerunResult() {
    if (!resultSurfaceCheck || resultSurfaceCheck.isOnSurface || !activePointResult?.coordinates) {
      return
    }
    if (!health) {
      setError('Connect the backend before re-running on the blade surface.')
      return
    }
    const nextCoords = {
      x: roundCoord6(resultSurfaceCheck.point.x),
      y: roundCoord6(resultSurfaceCheck.point.y),
      z: roundCoord6(resultSurfaceCheck.point.z),
      t: Number(activePointResult.coordinates.t),
    }
    setInput({
      x: String(nextCoords.x),
      y: String(nextCoords.y),
      z: String(nextCoords.z),
      t: String(nextCoords.t),
    })
    const note = `Snapped ${formatSurfaceDistanceMm(resultSurfaceCheck.distanceMm)} to blade surface`
    await executePrediction(nextCoords, activePointResult.label || label, note)
  }

  async function openRun(runId) {
    setError('')
    setSweepError('')
    setSaveMessage('')
    setSnapNotice('')
    setPickedPreviewPoint(null)
    setIsPlaying(false)

    try {
      const response = await fetch(`${API_URL}/api/v1/runs/${runId}`)
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.error?.message || 'Could not retrieve saved run.')
      }

      const run = data.run
      const firstCoord = run.coordinates?.[0]
      const firstPred = run.predictions?.[0]

      setActiveRunId(run.id)
      setActivePointResult({
        runId: run.id,
        label: run.label || `Run ${run.id}`,
        coordinates: firstCoord || null,
        temperatureK: firstPred?.temperature_k ?? null,
        durationMs: run.duration_ms ?? null,
      })

      if (firstCoord) {
        setInput({
          x: String(firstCoord.x),
          y: String(firstCoord.y),
          z: String(firstCoord.z),
          t: String(firstCoord.t),
        })
        const syncedTime = snapTimeToPlaybackStep(firstCoord.t)
        if (syncedTime !== playbackTime) {
          setPlaybackTime(syncedTime)
        }
      }

      if (Array.isArray(run.predictions) && run.predictions.length > 1) {
        sweepSeqRef.current.next()
        setSweepLoading(false)
        setSweepCoords(firstCoord || null)
        setSweepPrediction({
          predictions: run.predictions,
          isMock: false,
          model: run.model ?? null,
        })
      } else if (
        firstCoord &&
        Number.isFinite(Number(firstCoord.x)) &&
        Number.isFinite(Number(firstCoord.y)) &&
        Number.isFinite(Number(firstCoord.z))
      ) {
        await fetchTimeSweepForPoint({
          x: Number(firstCoord.x),
          y: Number(firstCoord.y),
          z: Number(firstCoord.z),
        })
      } else {
        sweepSeqRef.current.next()
        setSweepLoading(false)
        setSweepPrediction(null)
      }
    } catch (err) {
      setError(err.message || 'Could not retrieve saved run.')
    }
  }

  const model = health?.model
  const chartCoords = sweepCoords || activePointResult?.coordinates
  const chartSubtitle = chartCoords
    ? `(${chartCoords.x}, ${chartCoords.y}, ${chartCoords.z}) m · 0–10 s`
    : '0–10 s'

  const resultMetaParts = []
  if (activePointResult) {
    if (activePointResult.runId != null) {
      resultMetaParts.push(`Run #${activePointResult.runId}`)
    }
    if (activePointResult.durationMs != null) {
      resultMetaParts.push(formatLatencyMs(activePointResult.durationMs))
    }
    if (activePointResult.coordinates) {
      const c = activePointResult.coordinates
      resultMetaParts.push(`X: ${c.x}, Y: ${c.y}, Z: ${c.z} m`)
      resultMetaParts.push(`t = ${c.t} s`)
    }
  }

  return (
    <div className="dashboard">
      <header className="header">
        <div>
          <h1>AeroTwin</h1>
          <p>3D Turbine Blade Thermal Digital Twin</p>
        </div>

        <div className={`connection ${health ? 'online' : 'offline'}`}>
          <span className="status-dot" />
          {health ? 'Backend connected' : 'Backend disconnected'}
        </div>
      </header>

      <main className="dashboard-grid">
        <section className="panel viewer-panel">
          <div className="panel-heading">
            <h2>Turbine Blade Temperature Map</h2>
          </div>

          <ThreeViewport
            timeSeconds={playbackTime}
            refreshKey={mappingKey}
            modelKey={`${model?.checkpoint || ''}:${modelInfoVersions.modelVersion || ''}`}
            colorScaleMode={colorScaleMode}
            probePoint={pickedPreviewPoint || activePointResult?.coordinates || null}
            onMeshLoaded={setMeshPositions}
            onSelectBladePoint={handleSelectBladePoint}
            onInferenceLatency={setLastInferenceMs}
            onTemperatureRangeChange={setViewerTemperatureRange}
            onPlaybackStateChange={setPlaybackViewer}
          />

          <TimePlaybackBar
            selectedTimeS={playbackTime}
            isPlaying={isPlaying}
            viewerStatus={playbackViewer.status}
            viewerError={playbackViewer.errorMessage}
            onTogglePlay={handleTogglePlay}
            onChangeTime={handleManualTimeChange}
          />
        </section>

        <aside className="side-column">
          <section className="panel">
            <div className="panel-heading">
              <h2>Model Information</h2>
            </div>

            <div className="model-row">
              <span>Checkpoint</span>
              <strong>{model?.checkpoint || 'Not available'}</strong>
            </div>

            <div className="model-row">
              <span>Model version</span>
              <strong>{modelInfoVersions.modelVersion}</strong>
            </div>

            <div className="model-row">
              <span>Backend version</span>
              <strong>{modelInfoVersions.backendVersion}</strong>
            </div>

            <div className="model-row">
              <span>Mesh vertices</span>
              <strong>
                {playbackViewer.vertexCount != null
                  ? playbackViewer.vertexCount.toLocaleString()
                  : '—'}
              </strong>
            </div>

            <div className="model-row">
              <span>Last inference</span>
              <strong>{formatLatencyMs(lastInferenceMs)}</strong>
            </div>

            <div className="model-row">
              <span>Time domain</span>
              <strong>0–10 s</strong>
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <h2>Temperature Legend</h2>
              {!legendState.available && (
                <span className="tag warning">Unavailable</span>
              )}
            </div>
            <div
              className="scale-toggle"
              role="group"
              aria-label="Thermal color scale mode"
            >
              <button
                type="button"
                className={`scale-toggle__btn${colorScaleMode === 'auto' ? ' scale-toggle__btn--active' : ''}`}
                aria-pressed={colorScaleMode === 'auto'}
                onClick={() => setColorScaleMode('auto')}
              >
                Auto-scale
              </button>
              <button
                type="button"
                className={`scale-toggle__btn${colorScaleMode === 'fixed' ? ' scale-toggle__btn--active' : ''}`}
                aria-pressed={colorScaleMode === 'fixed'}
                onClick={() => setColorScaleMode('fixed')}
              >
                Fixed ({TEMP_COLOR_SCALE_K.min}–{TEMP_COLOR_SCALE_K.max} K)
              </button>
            </div>
            <div
              className="legend-bar"
              style={{ background: TURBO_GRADIENT }}
            />
            {legendState.available ? (
              colorScaleMode === 'auto' ? (
                <div className="legend-ticks">
                  <span>{legendState.minText}</span>
                  <span>{legendState.maxText}</span>
                </div>
              ) : (
                <div className="legend-ticks">
                  <span>{TEMP_COLOR_SCALE_K.min} K</span>
                  <span>{TEMP_COLOR_SCALE_K.max} K</span>
                </div>
              )
            ) : (
              <div className="legend-ticks">
                <span>{legendState.label}</span>
              </div>
            )}
          </section>
        </aside>

        <section className="inference-workspace" aria-label="Point Inference Workspace">
          {import.meta.env.DEV && AnalyticsDevSwitcher && (
            <Suspense fallback={null}>
              <AnalyticsDevSwitcher
                status={devStatus}
                onStatusChange={setDevStatus}
                datasetKey={devDatasetKey}
                onDatasetChange={setDevDatasetKey}
              />
            </Suspense>
          )}
          <div className="inference-grid">
            <section className="panel inference-card">
              <div className="panel-heading">
                <h2>Run Prediction</h2>
              </div>

              <form onSubmit={runPrediction}>
                <label className="field field--label">
                  Label
                  <input
                    value={label}
                    onChange={(event) => setLabel(event.target.value)}
                    placeholder="e.g., Mid-span surface probe"
                    maxLength={100}
                  />
                </label>

                <div className="input-grid">
                  {Object.entries(input).map(([key, value]) => {
                    const bounds = INPUT_BOUNDS[key]
                    return (
                      <label className="field field--mono" key={key}>
                        <span>
                          {key.toUpperCase()} {key === 't' ? '(s)' : '(m)'}
                        </span>
                        <input
                          type="number"
                          step="any"
                          min={bounds?.min}
                          max={bounds?.max}
                          name={key}
                          value={value}
                          onChange={updateInput}
                          aria-describedby={`hint-${key}`}
                          required
                        />
                        {bounds?.hint && (
                          <span id={`hint-${key}`} className="field-hint">
                            {bounds.hint}
                          </span>
                        )}
                      </label>
                    )
                  })}
                </div>

                <div className="surface-controls">
                  <label className="surface-toggle">
                    <input
                      type="checkbox"
                      checked={snapToSurface}
                      onChange={(event) => setSnapToSurface(event.target.checked)}
                    />
                    <span>Snap to blade surface</span>
                  </label>

                  {inputSurfaceCheck && !inputSurfaceCheck.isOnSurface && (
                    <div className="surface-warning" role="status">
                      <span>
                        Off blade · {formatSurfaceDistanceMm(inputSurfaceCheck.distanceMm)}
                      </span>
                      <button
                        type="button"
                        className="surface-link-btn"
                        onClick={handleSnapInputToSurface}
                      >
                        Snap to surface
                      </button>
                    </div>
                  )}
                </div>

                <button
                  type="submit"
                  className="btn-primary"
                  disabled={loading || !health}
                >
                  {loading ? 'Running...' : 'Run Prediction'}
                </button>
              </form>

              {snapNotice && (
                <p role="status" className="surface-notice">
                  {snapNotice}
                </p>
              )}

              {error && (
                <p role="alert" className="feedback-error">
                  {error}
                </p>
              )}

              {saveMessage && (
                <p
                  role={saveMessage.startsWith('Could not') ? 'alert' : 'status'}
                  className={
                    saveMessage.startsWith('Prediction succeeded, but saving failed')
                      ? 'feedback-warning'
                      : saveMessage.startsWith('Could not')
                        ? 'feedback-error'
                        : 'feedback-success'
                  }
                >
                  {saveMessage}
                </p>
              )}

              {activePointResult && (
                <div className="result">
                  <div className="result-top">
                    <h3>Temperature Prediction</h3>
                    {resultSurfaceCheck && !resultSurfaceCheck.isOnSurface && (
                      <div className="result-surface-flag">
                        <span className="tag warning">
                          Off blade ({formatSurfaceDistanceMm(resultSurfaceCheck.distanceMm)})
                        </span>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={handleSnapAndRerunResult}
                          disabled={loading || !health}
                        >
                          Snap &amp; Re-run on blade
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="temperature">
                    {Number.isFinite(Number(activePointResult.temperatureK))
                      ? Number(activePointResult.temperatureK).toFixed(2)
                      : '—'}
                    <span>K</span>
                  </div>

                  {resultMetaParts.length > 0 && (
                    <div className="result-details">
                      {resultMetaParts.join(' · ')}
                    </div>
                  )}
                </div>
              )}
            </section>

            <div className="inference-chart-card">
              <TemperatureChart
                data={analyticsChartData}
                config={DEFAULT_CHART_CONFIG}
                status={analyticsStatus}
                subtitle={chartSubtitle}
                errorMessage={analyticsError}
                activeTimeS={playbackTime}
                dataSourceLabel={
                  analyticsDataSource === 'mock'
                    ? 'Mock data — not a PINN prediction'
                    : null
                }
                waitingTitle="Waiting for backend"
                waitingDescription="Connect the backend to load the 0–10 s temperature profile."
              />
            </div>
          </div>
        </section>

        <ComparisonChart
          datasets={comparisonDatasets}
          selectedKey={comparisonKey}
          onSelectKey={setComparisonKey}
          activeTimeS={playbackTime}
        />

        <section className="panel history-card">
          <div className="panel-heading">
            <h2>Run History</h2>
            <button
              type="button"
              className="btn-secondary"
              onClick={loadHistory}
              disabled={historyLoading}
            >
              {historyLoading ? 'Refreshing...' : 'Refresh'}
            </button>
          </div>

          {history.length === 0 ? (
            <div className="history-empty">
              No saved runs yet.
            </div>
          ) : (
            <div className="history-table-wrap">
              <div className="history-header" role="row">
                <span>ID</span>
                <span>Label</span>
                <span>Temp</span>
                <span>Coordinates (m)</span>
                <span>Time</span>
                <span>Latency</span>
                <span className="history-cell--action">Action</span>
              </div>
              {history.map((run) => {
                const firstPred = run.predictions?.[0]
                const firstCoord = run.coordinates?.[0]
                const isActive = activeRunId === run.id
                return (
                  <div
                    key={run.id}
                    className={`history-row${isActive ? ' history-row--active' : ''}`}
                    role="row"
                  >
                    <span className="history-cell--mono">#{run.id}</span>
                    <span className="history-cell--label">
                      {run.label || `Run ${run.id}`}
                    </span>
                    <span className="history-cell--mono">
                      {firstPred?.temperature_k != null
                        ? formatTemperatureK(firstPred.temperature_k, 2)
                        : '—'}
                    </span>
                    <span className="history-cell--coords">
                      {formatCoordSummary(firstCoord)}
                    </span>
                    <span className="history-cell--mono">
                      {firstCoord?.t != null ? `${firstCoord.t} s` : '—'}
                    </span>
                    <span className="history-cell--mono">
                      {run.duration_ms != null
                        ? formatLatencyMs(run.duration_ms)
                        : '—'}
                    </span>
                    <span className="history-cell--action">
                      <button
                        type="button"
                        className={`btn-secondary${isActive ? ' btn-secondary--active' : ''}`}
                        onClick={() => openRun(run.id)}
                      >
                        {isActive ? 'Active' : 'View'}
                      </button>
                    </span>
                  </div>
                )
              })}
            </div>
          )}
        </section>
      </main>

      <footer>
        AeroTwin · 0–10 s
      </footer>
    </div>
  )
}
