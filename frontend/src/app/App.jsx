
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import ModelStatusPanel from '../features/analytics/ModelStatusPanel'
import TemperatureChart from '../features/analytics/TemperatureChart'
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
import {
  MOCK_PLAYBACK_SAMPLES,
  buildMockPlaybackChartPoints,
  getExactMockSample,
  getMockHeatmapAvailability,
} from '../features/playback/mockPlaybackData.js'
import {
  buildLivePlaybackRequest,
  classifyPlaybackError,
  createRequestSequencer,
  extractLivePlaybackPoint,
} from '../features/playback/livePlaybackController.js'
import { getSensorMarkersState } from '../features/playback/predictionSummary.js'
import { TURBO_GRADIENT } from '../features/viewer/colormap'
import {
  TEMP_COLOR_SCALE_K,
  getLegendDisplayState,
} from '../features/viewer/temperatureMapping.js'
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

const VIEWER_STATUS_LABELS = {
  loading: 'Loading mesh',
  ready: 'Mesh loaded',
  error: 'Mesh error',
}

const API_URL = getApiBaseUrl()

const INITIAL_INPUT = {
  x: '-0.0330225',
  y: '0.0185015',
  z: '0.01',
  t: '5',
}

export default function App() {
  const [viewerStatus, setViewerStatus] = useState('loading')
  const [input, setInput] = useState(INITIAL_INPUT)
  const [health, setHealth] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [sweepPrediction, setSweepPrediction] = useState(null)
  const [history, setHistory] = useState([])
  const [selectedRun, setSelectedRun] = useState(null)
  const [devStatus, setDevStatus] = useState('waiting')
  const [devDatasetKey, setDevDatasetKey] = useState('empty')
  const [viewerTemperatureRange, setViewerTemperatureRange] = useState(null)
  const [playbackTime, setPlaybackTime] = useState(Number(INITIAL_INPUT.t))
  const [playbackSource, setPlaybackSource] = useState('live')
  const [playbackViewer, setPlaybackViewer] = useState({
    status: 'loading',
    loadedTimeS: null,
    errorMessage: '',
  })
  const playbackSeqRef = useRef(createRequestSequencer())
  const [livePlaybackProbe, setLivePlaybackProbe] = useState({
    status: 'waiting',
    displayedTimeS: null,
    point: null,
    errorMessage: '',
  })
  const mockPlaybackLookup =
    playbackSource === 'mock'
      ? getExactMockSample(MOCK_PLAYBACK_SAMPLES, playbackTime)
      : null
  const mockChartSync =
    playbackSource === 'mock'
      ? buildMockPlaybackChartPoints(MOCK_PLAYBACK_SAMPLES, playbackTime)
      : null
  const mockHeatmapState =
    playbackSource === 'mock'
      ? getMockHeatmapAvailability(mockPlaybackLookup)
      : null
  const [loading, setLoading] = useState(false)
  const [sweepLoading, setSweepLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [error, setError] = useState('')
  const [sweepError, setSweepError] = useState('')
  const [saveMessage, setSaveMessage] = useState('')
  const [mappingKey, setMappingKey] = useState(0)
  const [label, setLabel] = useState('AeroTwin Simulation')
  const legendState = getLegendDisplayState(viewerTemperatureRange)
  const modelInfoVersions = getModelInfoVersions(health, prediction)
  const liveAnalytics = getLiveAnalyticsState({ loading, error, prediction })
  const useDevMock = import.meta.env.DEV && devDatasetKey !== 'empty'
  const useMockPlayback = playbackSource === 'mock'
  const analyticsStatus = useMockPlayback
    ? mockChartSync.status === 'ok'
      ? 'available'
      : 'error'
    : useDevMock
      ? devStatus
      : liveAnalytics.status
  const analyticsDataSource = useMockPlayback
    ? 'mock'
    : useDevMock
      ? 'mock'
      : liveAnalytics.dataSource
  const analyticsError = useMockPlayback
    ? mockChartSync.reason || undefined
    : useDevMock
      ? undefined
      : liveAnalytics.errorMessage
  const analyticsChartData = useMockPlayback
    ? mockChartSync.points
    : useDevMock
      ? MOCK_DATASETS[devDatasetKey]
      : mapPredictionToChartPoints(sweepPrediction, DEFAULT_CHART_CONFIG.xField)

  useEffect(() => {
    if (playbackSource !== 'live' || !health) return undefined

    const controller = new AbortController()
    const requestId = playbackSeqRef.current.next()
    const x = Number(INITIAL_INPUT.x)
    const y = Number(INITIAL_INPUT.y)
    const z = Number(INITIAL_INPUT.z)

    let requestBody
    try {
      requestBody = buildLivePlaybackRequest({ x, y, z, t: playbackTime })
    } catch (err) {
      const classified = classifyPlaybackError(err)
      setLivePlaybackProbe((prev) => ({
        ...prev,
        status: 'error',
        errorMessage: classified.message,
      }))
      return undefined
    }

    setLivePlaybackProbe((prev) => ({
      ...prev,
      status: 'loading',
      errorMessage: '',
    }))

    requestPrediction({
      ...requestBody,
      signal: controller.signal,
    })
      .then((response) => {
        if (!playbackSeqRef.current.isCurrent(requestId)) return
        const extracted = extractLivePlaybackPoint(response, playbackTime)
        if (!extracted.ok) {
          setLivePlaybackProbe((prev) => ({
            ...prev,
            status: 'error',
            errorMessage: extracted.reason,
          }))
          return
        }
        setLivePlaybackProbe({
          status: 'ready',
          displayedTimeS: extracted.displayedTimeS,
          point: extracted.point,
          errorMessage: '',
        })
      })
      .catch((err) => {
        if (!playbackSeqRef.current.isCurrent(requestId)) return
        const classified = classifyPlaybackError(err)
        if (classified.kind === 'aborted') return
        setLivePlaybackProbe((prev) => ({
          ...prev,
          status: 'error',
          errorMessage: classified.message,
        }))
      })

    return () => {
      controller.abort()
    }
  }, [playbackSource, playbackTime, health])

  useEffect(() => {
    if (!saveMessage || !saveMessage.startsWith('Simulation saved')) return undefined
    const timer = setTimeout(() => setSaveMessage(''), 5000)
    return () => clearTimeout(timer)
  }, [saveMessage])

  const checkBackend = useCallback(async () => {
    try {
      setHealth(await fetchHealth())
    } catch {
      setHealth(null)
    }
  }, [])

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true)

    try {
      const response = await fetch(`${API_URL}/api/v1/runs?limit=50`)
      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error?.message || 'Could not load history.')
      }

      setHistory(Array.isArray(data.runs) ? data.runs : [])
    } catch (err) {
      setSaveMessage(err.message || 'Could not load simulation history.')
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => {
    checkBackend()
    loadHistory()

    const interval = setInterval(checkBackend, 10000)
    return () => clearInterval(interval)
  }, [checkBackend, loadHistory])

  function updateInput(event) {
    setInput((previous) => ({
      ...previous,
      [event.target.name]: event.target.value,
    }))
  }

  async function runPrediction(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSaveMessage('')
    setPrediction(null)
    setSelectedRun(null)

    const coordinates = {
      x: Number(input.x),
      y: Number(input.y),
      z: Number(input.z),
      t: Number(input.t),
    }

    if (Object.values(coordinates).some((value) => !Number.isFinite(value))) {
      setError('Enter valid numeric values for every coordinate.')
      setLoading(false)
      return
    }

    const timeCheck = validateSimulationTime(coordinates.t)
    if (!timeCheck.valid) {
      setError(timeCheck.error)
      setLoading(false)
      return
    }

    const startedAt = performance.now()

    try {
      const singleData = await requestPrediction({
        coordinates: [coordinates],
        allowMock: false,
      })

      if (!singleData.predictions.length) {
        throw new Error('The backend returned no predictions.')
      }

      setPrediction(singleData)
      setMappingKey((previous) => previous + 1)

      const duration = performance.now() - startedAt

      setSweepLoading(true)
      setSweepError('')
      const sweepCoordinates = buildTimeSweepCoordinates({
        x: coordinates.x,
        y: coordinates.y,
        z: coordinates.z,
      })
      requestPrediction({
        coordinates: sweepCoordinates,
        allowMock: false,
      })
        .then((sweepData) => {
          setSweepPrediction(sweepData)
        })
        .catch((sweepErr) => {
          setSweepError(sweepErr.message || 'Could not load time sweep.')
        })
        .finally(() => {
          setSweepLoading(false)
        })

      const runPayload = buildRunSavePayload({
        label,
        coordinates,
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
          throw new Error(saveData.error?.message || 'Could not save simulation.')
        }

        setSaveMessage(`Simulation saved successfully. Run ID: ${saveData.run?.id ?? 'Saved'}`)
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

  async function openRun(runId) {
    setError('')
    setSaveMessage('Loading simulation...')

    try {
      const response = await fetch(`${API_URL}/api/v1/runs/${runId}`)
      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error?.message || 'Could not retrieve simulation.')
      }

      setSelectedRun(data.run)
      setSaveMessage(`Loaded simulation run ${runId}.`)
    } catch (err) {
      setError(err.message)
      setSaveMessage('')
    }
  }

  const model = health?.model
  const temperature = prediction?.predictions?.[0]?.temperature_k
  const selectedTemperature = selectedRun?.predictions?.[0]?.temperature_k

  return (
    <div className="dashboard">
      <header className="header">
        <div>
          <div className="eyebrow">PHYSICS-INFORMED NEURAL NETWORK</div>
          <h1>AeroTwin</h1>
          <p>3D Transient Heat Conduction Prediction Dashboard</p>
        </div>

        <div className={`connection ${health ? 'online' : 'offline'}`}>
          <span className="status-dot" />
          {health ? 'Backend connected' : 'Backend disconnected'}
        </div>
      </header>

      <section className="overview">
        <div className="info-card">
          <span className="card-label">BACKEND</span>
          <strong className="kpi-value">
            <span
              className={`status-dot ${health ? 'status-dot--live' : 'status-dot--offline'}`}
            />
            {health ? 'Connected' : 'Offline'}
          </strong>
          <span className="card-detail">API connection status</span>
        </div>

        <div className="info-card">
          <span className="card-label">MODEL</span>
          <strong className="kpi-value">
            {model?.state || (model?.checkpoint ? 'Ready' : 'Unknown')}
          </strong>
          <span className="card-detail">Inference availability</span>
        </div>

        <div className="info-card">
          <span className="card-label">SAVED RUNS</span>
          <strong className="kpi-value kpi-value--mint">{history.length}</strong>
          <span className="card-detail">Simulation history records</span>
        </div>
      </section>

      <main className="dashboard-grid">
        <section className="panel viewer-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">3D VISUALIZATION</span>
              <h2>Turbine Blade Temperature Map</h2>
              <p>
                {useMockPlayback
                  ? 'Neutral turbine blade mesh — mock per-vertex heatmap unavailable'
                  : viewerTemperatureRange
                    ? 'Real PINN temperature predictions across mesh vertices'
                    : 'Turbine blade 3D viewer — no prediction displayed'}
              </p>
            </div>
            <span className="tag">3D Viewer</span>
          </div>

          <ThreeViewport
            timeSeconds={useMockPlayback ? Number(INITIAL_INPUT.t) : playbackTime}
            refreshKey={mappingKey}
            dataSource={playbackSource}
            mockHeatmapMessage={mockHeatmapState?.reason || ''}
            onTemperatureRangeChange={setViewerTemperatureRange}
            onPlaybackStateChange={setPlaybackViewer}
          />

          <TimePlaybackBar
            selectedTimeS={playbackTime}
            displayedTimeS={playbackViewer.loadedTimeS}
            viewerStatus={playbackViewer.status}
            viewerError={playbackViewer.errorMessage}
            dataSource={playbackSource}
            mockLookup={mockPlaybackLookup}
            onDataSourceChange={setPlaybackSource}
            onChangeTime={setPlaybackTime}
          />
        </section>

        <aside className="side-column">
          <section className="panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">MODEL INFORMATION</span>
                <h2>Active Checkpoint</h2>
              </div>
            </div>

            <div className="model-row">
              <span>Checkpoint</span>
              <strong>{model?.checkpoint || 'Not available'}</strong>
            </div>

            <div className="model-row">
              <span>Backend version</span>
              <strong>{modelInfoVersions.backendVersion}</strong>
            </div>

            <div className="model-row">
              <span>Model version</span>
              <strong>{modelInfoVersions.modelVersion}</strong>
            </div>

            <div className="model-row">
              <span>Environment</span>
              <strong>{health?.environment || 'Unknown'}</strong>
            </div>

            <div className="model-row">
              <span>Service</span>
              <strong>{health?.service || 'Unknown'}</strong>
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">TEMPERATURE LEGEND</span>
                <h2>Temperature Range</h2>
              </div>
              {!legendState.available && (
                <span className="tag warning">Unavailable</span>
              )}
            </div>
            <div
              className="legend-bar"
              style={{ background: TURBO_GRADIENT }}
            />
            {legendState.available ? (
              <>
                <div className="legend-ticks">
                  <span>{legendState.minText}</span>
                  <span>{legendState.maxText}</span>
                </div>
                <p className="legend-note">
                  Colour scale: standard operation range ({TEMP_COLOR_SCALE_K.min}–{TEMP_COLOR_SCALE_K.max} K)
                </p>
              </>
            ) : (
              <div className="legend-ticks">
                <span>{legendState.label}</span>
              </div>
            )}
            <div className="model-row">
              <span>Sensor markers</span>
              <strong>{getSensorMarkersState(null).label}</strong>
            </div>
          </section>
        </aside>

        <section className="analytics-section" aria-label="Analytics">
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
          <div className="analytics-row">
            <ModelStatusPanel
              status={analyticsStatus}
              errorMessage={analyticsError}
              modelName={prediction?.model?.checkpoint || model?.checkpoint}
              dataSource={analyticsDataSource}
            />
            <TemperatureChart
              data={analyticsChartData}
              config={DEFAULT_CHART_CONFIG}
              status={analyticsStatus}
              subtitle={`Temperature vs time at fixed point (${input.x}, ${input.y}, ${input.z})`}
              errorMessage={analyticsError}
              dataSourceLabel={
                analyticsDataSource === 'mock'
                  ? 'Mock data — not a PINN prediction'
                  : null
              }
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">POINT INFERENCE</span>
              <h2>Run Prediction</h2>
            </div>
          </div>

          <form onSubmit={runPrediction}>
            <label className="field field--label">
              Label
              <input
                value={label}
                onChange={(event) => setLabel(event.target.value)}
                maxLength={100}
              />
            </label>

            <div className="input-grid">
              {Object.entries(input).map(([key, value]) => (
                <label className="field field--mono" key={key}>
                  <span>
                    {key.toUpperCase()} {key === 't' ? '(s)' : '(m)'}
                  </span>
                  <input
                    type="number"
                    step="any"
                    min={key === 't' ? SIMULATION_TIME_MIN_S : undefined}
                    max={key === 't' ? SIMULATION_TIME_MAX_S : undefined}
                    name={key}
                    value={value}
                    onChange={updateInput}
                    required
                  />
                  <span className="field-hint">
                    {key === 'x'
                      ? '−0.067 to 0.001 m'
                      : key === 'y'
                        ? '−0.001 to 0.038 m'
                        : key === 'z'
                          ? '0 to 0.020 m'
                          : '0 to 10 s'}
                  </span>
                </label>
              ))}
            </div>

            <button
              type="submit"
              className="btn-primary"
              disabled={loading || !health}
            >
              {loading ? 'Running...' : 'Run Prediction'}
            </button>
          </form>

          {error && (
            <p role="alert" className="feedback-error">
              <span aria-hidden="true">✕ </span>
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
              <span aria-hidden="true">
                {saveMessage.startsWith('Prediction succeeded, but saving failed')
                  ? '⚠ '
                  : saveMessage.startsWith('Could not')
                    ? '✕ '
                    : '✓ '}
              </span>
              {saveMessage}
            </p>
          )}

          {prediction && (
            <div className="result">
              <div className="result-top">
                <div>
                  <span className="eyebrow">RESULT</span>
                  <h3>Temperature Prediction</h3>
                </div>
                <span className="tag success">Prediction</span>
              </div>

              <div className="temperature">
                {Number(temperature).toFixed(2)}
                <span>K</span>
              </div>

              <div className="result-details">
                <span>X: {input.x}</span>
                <span>Y: {input.y}</span>
                <span>Z: {input.z}</span>
                <span>Time: {input.t}s</span>
              </div>
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SAVED RUNS</span>
              <h2>Run History</h2>
            </div>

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
              No saved runs yet. Run a prediction to create your first record.
            </div>
          ) : (
            <div className="history-list">
              {history.map((run) => {
                const firstPred = run.predictions?.[0]
                const firstCoord = run.coordinates?.[0]
                return (
                  <div
                    key={run.id}
                    className="model-row"
                    style={{ alignItems: 'center', flexWrap: 'wrap' }}
                  >
                    <div>
                      <strong>{run.label || `Run ${run.id}`}</strong>
                      <div className="card-detail">
                        #{run.id}
                        {firstPred?.temperature_k != null
                          ? ` · ${Number(firstPred.temperature_k).toFixed(1)} K`
                          : ''}
                        {firstCoord?.t != null ? ` · t=${firstCoord.t} s` : ''}
                        {run.duration_ms != null
                          ? ` · ${Number(run.duration_ms).toFixed(1)} ms`
                          : ''}
                      </div>
                    </div>

                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => openRun(run.id)}
                    >
                      View
                    </button>
                  </div>
                )
              })}
            </div>
          )}

          {selectedRun && (
            <div className="result">
              <span className="eyebrow">SELECTED RUN</span>
              <h3>{selectedRun.label || `Run ${selectedRun.id}`}</h3>
              <p>Run #{selectedRun.id} · {selectedRun.status}</p>

              {Number.isFinite(Number(selectedTemperature)) && (
                <div className="temperature">
                  {Number(selectedTemperature).toFixed(2)}
                  <span>K</span>
                </div>
              )}
            </div>
          )}
        </section>
      </main>

      <footer>
        AeroTwin · 3D Thermal Digital Twin · 0–10 s
      </footer>
    </div>
  )
}
