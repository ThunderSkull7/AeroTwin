import { useState } from 'react'
import EmptyState from '../components/EmptyState'
import MetricItem from '../components/MetricItem'
import SectionPanel from '../components/SectionPanel'
import StatusBadge from '../components/StatusBadge'
import ThreeViewport from '../features/viewer/ThreeViewport'
import './App.css'

const NAV_ITEMS = [
  { href: '#viewer', label: '3D Viewer' },
  { href: '#model-info', label: 'Model Info' },
  { href: '#analytics', label: 'Analytics' },
]

const VIEWER_STATUS_LABELS = {
  loading: 'Loading mesh',
  ready: 'Mesh loaded',
  error: 'Mesh error',
}

export default function App() {
  const [viewerStatus, setViewerStatus] = useState('loading')

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div className="header-top">
          <div>
            <h1>AeroTwin Dashboard</h1>
            <p className="subtitle">
              3D Transient Heat Conduction &amp; Navier–Stokes with Heat Transfer (0–10 s)
            </p>
          </div>
          <StatusBadge label="Backend: Not connected" tone="muted" />
        </div>

        <nav className="dashboard-nav" aria-label="Dashboard sections">
          {NAV_ITEMS.map((item) => (
            <a key={item.href} href={item.href} className="nav-link">
              {item.label}
            </a>
          ))}
        </nav>
      </header>

      <main className="dashboard-grid">
        <SectionPanel
          id="viewer"
          title="3D Viewer"
          subtitle="Spatial field & geometry viewport"
          status={VIEWER_STATUS_LABELS[viewerStatus] || 'Scene ready'}
          className="viewer-panel"
        >
          <ThreeViewport onStatusChange={setViewerStatus} />
        </SectionPanel>

        <aside className="side-column">
          <SectionPanel
            id="model-info"
            title="Model & Prediction Info"
            subtitle="PINN run metadata & solver status"
            status="Not connected"
          >
            <dl className="metric-list">
              <MetricItem label="Simulation Window" value="0–10 s" />
              <MetricItem label="Run Status" value="Not connected" />
              <MetricItem label="Model Checkpoint" value="Not connected" />
              <MetricItem label="Prediction Output" value="Not connected" />
            </dl>
          </SectionPanel>

          <SectionPanel
            id="legend"
            title="Temperature & Legend"
            subtitle="Field color scale"
            status="Unavailable"
          >
            <EmptyState
              title="Color Scale Unavailable"
              description="Temperature range and legend are not connected."
            />
          </SectionPanel>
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
      </main>
    </div>
  )
}
