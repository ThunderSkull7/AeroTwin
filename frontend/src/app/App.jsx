import './App.css'

export default function App() {
  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div>
          <h1>AeroTwin Dashboard</h1>
          <p className="subtitle">
            3D Transient Heat Conduction &amp; Navier–Stokes with Heat Transfer (0–10 s)
          </p>
        </div>
        <span className="status-badge">Backend: Not connected</span>
      </header>

      <main className="dashboard-grid">
        <section className="panel viewer-panel" aria-labelledby="viewer-heading">
          <div className="panel-header">
            <h2 id="viewer-heading">3D Viewer</h2>
            <span className="panel-status">Unavailable</span>
          </div>
          <div className="placeholder-box viewer-placeholder">
            <p className="placeholder-title">3D Scene Placeholder</p>
            <p className="placeholder-note">
              Three.js viewport is not connected yet.
            </p>
          </div>
        </section>

        <aside className="side-column">
          <section className="panel" aria-labelledby="model-heading">
            <div className="panel-header">
              <h2 id="model-heading">Model &amp; Prediction Info</h2>
              <span className="panel-status">Not connected</span>
            </div>
            <p className="placeholder-note">
              PINN model metadata, run status, and prediction outputs are unavailable until backend integration is connected.
            </p>
          </section>

          <section className="panel" aria-labelledby="legend-heading">
            <div className="panel-header">
              <h2 id="legend-heading">Temperature &amp; Legend</h2>
              <span className="panel-status">Unavailable</span>
            </div>
            <div className="placeholder-box">
              <p className="placeholder-note">
                Color scale and temperature range are not connected.
              </p>
            </div>
          </section>
        </aside>

        <section className="panel analytics-panel" aria-labelledby="analytics-heading">
          <div className="panel-header">
            <h2 id="analytics-heading">Analytics</h2>
            <span className="panel-status">Unavailable</span>
          </div>
          <div className="placeholder-box">
            <p className="placeholder-note">
              Time-series and residual charts are not connected yet.
            </p>
          </div>
        </section>
      </main>
    </div>
  )
}
