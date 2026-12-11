
import { useEffect, useState } from 'react'
import './App.css'
import ThreeViewport from '../features/viewer/ThreeViewport'

const INITIAL_INPUT = {
  x: '-0.0330225',
  y: '0.0185015',
  z: '0.01',
  t: '5',
}

const API_URL = 'http://localhost:8000'

export default function App() {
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

      <main>
        <section className="overview">
          <article className="info-card">
            <span className="card-label">MODEL STATE</span>
            <strong>{model?.state || 'Unknown'}</strong>
            <span className="card-detail">Backend model status</span>
          </article>

          <article className="info-card">
            <span className="card-label">INFERENCE MODE</span>
            <strong>{model?.mode || 'Unknown'}</strong>
            <span className="card-detail">Real model or mock fallback</span>
          </article>

          <article className="info-card">
            <span className="card-label">COMPUTE DEVICE</span>
            <strong>{model?.device || 'Unknown'}</strong>
            <span className="card-detail">Model execution device</span>
          </article>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">MODEL INFERENCE</span>
              <h2>Temperature Prediction</h2>
              <p>
                Enter a point in the 3D domain and a time between 0 and 10 seconds.
              </p>
            </div>
            <span className="tag">PINN</span>
          </div>

          <form onSubmit={runPrediction}>
            <div className="input-grid">
              {[
                ['x', 'X coordinate', '-0.0330225'],
                ['y', 'Y coordinate', '0.0185015'],
                ['z', 'Z coordinate', '0.01'],
                ['t', 'Time (seconds)', '5'],
              ].map(([name, label, placeholder]) => (
                <label className="field" key={name}>
                  <span>{label}</span>
                  <input
                    name={name}
                    type="number"
                    step="any"
                    min={name === 't' ? 0 : undefined}
                    max={name === 't' ? 10 : undefined}
                    value={input[name]}
                    onChange={updateInput}
                    placeholder={placeholder}
                    required
                  />
                </label>
              ))}
            </div>

            <button type="submit" disabled={loading || !health}>
              {loading
                ? 'Calculating prediction...'
                : 'Run temperature prediction'}
            </button>

            {!health && (
              <p className="hint">
                Start the backend server to enable predictions.
              </p>
            )}
          </form>

          {error && <div className="error">{error}</div>}

          {prediction && (
            <div className="result">
              <div className="result-top">
                <div>
                  <span className="eyebrow">PREDICTION RESULT</span>
                  <h3>Temperature at selected point</h3>
                </div>
                <span className="tag success">Real model</span>
              </div>

              <div className="temperature">
                {Number(predictedTemperature).toFixed(3)}
                <span>K</span>
              </div>

              <div className="result-details">
                <span>Time: {input.t} seconds</span>
                <span>Predictions: {prediction.count}</span>
                <span>Mode: {prediction.model?.mode || prediction.mode}</span>
              </div>
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">3D VISUALIZATION</span>
              <h2>Temperature Distribution Across Turbine Blade</h2>
              <p>
                Drag to rotate, scroll to zoom. The color map uses real
                checkpoint predictions at the selected time.
              </p>
            </div>
            <span className="tag">3D PINN</span>
          </div>

          <ThreeViewport
            timeSeconds={Number(input.t)}
            refreshKey={mappingKey}
          />
        </section>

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
