
import { useEffect, useState } from 'react'
import EmptyState from '../components/EmptyState'
import SectionPanel from '../components/SectionPanel'
import HeatmapPanel from '../features/heatmap/HeatmapPanel'
import ModelInfoPanel from '../features/model-info/ModelInfoPanel'
import ThreeViewport from '../features/viewer/ThreeViewport'
import './App.css'

const VIEWER_STATUS_LABELS = {
  loading: 'Loading mesh',
  ready: 'Mesh loaded',
  error: 'Mesh error',
}

const INITIAL_INPUT = {
  x: '-0.0330225',
  y: '0.0185015',
  z: '0.01',
  t: '5',
}

const API_URL = 'http://localhost:8000'

export default function App() {
  const [viewerStatus, setViewerStatus] = useState('loading')
  const [input, setInput] = useState(INITIAL_INPUT)
  const [health, setHealth] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [mappingKey, setMappingKey] = useState(0)

  async function checkBackend() {
    try {
      const response = await fetch(`${API_URL}/health`)
      if (!response.ok) throw new Error('Health check failed')
      setHealth(await response.json())
    } catch {
      setHealth(null)
    }
  }

  useEffect(() => {
    checkBackend()
    const interval = setInterval(checkBackend, 10000)
    return () => clearInterval(interval)
  }, [])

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
    setPrediction(null)

    const coordinates = {
      x: Number(input.x),
      y: Number(input.y),
      z: Number(input.z),
      t: Number(input.t),
    }

    if (
      Object.values(coordinates).some(
        (value) => !Number.isFinite(value),
      )
    ) {
      setError('Enter valid numeric values for every coordinate.')
      setLoading(false)
      return
    }

    try {
      const response = await fetch(`${API_URL}/api/v1/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          coordinates: [coordinates],
          options: { allow_mock: false },
        }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error?.message || 'Prediction failed.')
      }

      if (data.is_mock) {
        throw new Error('Real model inference was expected, but mock mode was returned.')
      }

      setPrediction(data)
      setMappingKey((previous) => previous + 1)
    } catch (err) {
      setError(err.message || 'Could not connect to the AeroTwin backend.')
    } finally {
      setLoading(false)
      checkBackend()
    }
  }

  const model = health?.model
  const predictedTemperature =
    prediction?.predictions?.[0]?.temperature_k ?? null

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

      <main className="dashboard-grid">
        <SectionPanel
          id="viewer"
          title="3D Viewer"
          subtitle="Spatial field & geometry viewport"
          status={VIEWER_STATUS_LABELS[viewerStatus] || 'Scene ready'}
          statusTone={
            viewerStatus === 'ready'
              ? 'success'
              : viewerStatus === 'error'
                ? 'error'
                : 'neutral'
          }
          className="viewer-panel"
        >
          <ThreeViewport onStatusChange={setViewerStatus} />
        </SectionPanel>

        <aside className="side-column">
          <ModelInfoPanel />

          <HeatmapPanel />
        </aside>

        <SectionPanel
          id="analytics"
          title="Analytics"
          subtitle="Time-series & physics residual plots"
          status="Unavailable"
          className="analytics-panel"
        >
          <EmptyState
            title="Charts Unavailable"
            description="Plotly time-series and residual charts are not connected yet."
          />
        </SectionPanel>

        <section className="panel model-panel">
          <span className="eyebrow">CHECKPOINT INFORMATION</span>
          <h2>Active Model</h2>

          <div className="model-row">
            <span>Checkpoint</span>
            <strong>{model?.checkpoint || 'Not available'}</strong>
          </div>

          <div className="model-row">
            <span>Version</span>
            <strong>{model?.version || 'Not available'}</strong>
          </div>

          <div className="model-row">
            <span>Environment</span>
            <strong>{health?.environment || 'Unknown'}</strong>
          </div>

          <div className="model-row">
            <span>Service</span>
            <strong>{health?.service || 'Not connected'}</strong>
          </div>
        </section>
      </main>

      <footer>
        AeroTwin · Physics-informed temperature prediction · 0–10 seconds
      </footer>
    </div>
  )
}
