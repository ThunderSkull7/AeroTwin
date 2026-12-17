export const TURBO_STOPS = [
  '#4662D7',
  '#36AAF9',
  '#1AE4B6',
  '#72FE5E',
  '#C7EF34',
  '#FABA39',
  '#F66B19',
  '#CB2A04',
  '#7A0403',
]

export const TURBO_GRADIENT = `linear-gradient(to right, ${TURBO_STOPS.join(', ')})`

function hexToRgb01(hex) {
  const clean = hex.replace('#', '')
  const num = parseInt(clean, 16)
  return [
    ((num >> 16) & 255) / 255,
    ((num >> 8) & 255) / 255,
    (num & 255) / 255,
  ]
}

const TURBO_RGB_STOPS = TURBO_STOPS.map(hexToRgb01)

export function sampleTurboRgb(value, min = 300, max = 1300) {
  const raw = (value - min) / (max - min)
  const t = Math.max(0, Math.min(1, raw))
  const scaled = t * (TURBO_RGB_STOPS.length - 1)
  const index = Math.min(Math.floor(scaled), TURBO_RGB_STOPS.length - 2)
  const localT = scaled - index

  const [r0, g0, b0] = TURBO_RGB_STOPS[index]
  const [r1, g1, b1] = TURBO_RGB_STOPS[index + 1]

  return [
    r0 + (r1 - r0) * localT,
    g0 + (g1 - g0) * localT,
    b0 + (b1 - b0) * localT,
  ]
}
