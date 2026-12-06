import './components.css'

export default function StatusBadge({ label = 'Unavailable', tone = 'neutral' }) {
  return <span className={`status-badge status-badge--${tone}`}>{label}</span>
}
