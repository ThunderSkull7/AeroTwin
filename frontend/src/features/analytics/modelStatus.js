const STATUS_METADATA = {
  waiting: {
    state: 'waiting',
    badgeTone: 'muted',
    icon: '○',
    badgeLabel: 'Waiting',
    label: 'Waiting for prediction — no model output yet.',
    description: 'Submit coordinates or connect a prediction run to view model status.',
  },
  loading: {
    state: 'loading',
    badgeTone: 'neutral',
    icon: '◔',
    badgeLabel: 'Loading',
    label: 'Loading prediction…',
    description: 'Fetching temperature prediction from the active model interface.',
  },
  available: {
    state: 'available',
    badgeTone: 'success',
    icon: '●',
    badgeLabel: 'Available',
    label: 'Prediction available.',
    description: 'Temperature prediction data is ready for display.',
  },
  error: {
    state: 'error',
    badgeTone: 'error',
    icon: '▲',
    badgeLabel: 'Error',
    label: 'Prediction unavailable — something went wrong.',
    description: 'Check the backend connection or input parameters and try again.',
  },
}

const UNKNOWN_STATUS_META = {
  state: 'unknown',
  badgeTone: 'neutral',
  icon: '?',
  badgeLabel: 'Unknown',
  label: 'Status unknown',
  description: 'Model status could not be determined.',
}

/**
 * Map a model status string to accessible label, icon, tone, and description.
 */
export function getModelStatusMeta(status, errorMessage) {
  const base = STATUS_METADATA[status] || UNKNOWN_STATUS_META
  if (base.state === 'error' && typeof errorMessage === 'string' && errorMessage.trim()) {
    return {
      ...base,
      description: errorMessage.trim(),
    }
  }
  return base
}
