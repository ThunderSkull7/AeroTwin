// MOCK DATA — not PINN output

export const MOCK_TEMPERATURE_NORMAL = Object.freeze([
  { x: 0, y: 310 },
  { x: 2, y: 445 },
  { x: 4, y: 620 },
  { x: 6, y: 780 },
  { x: 8, y: 910 },
  { x: 10, y: 985 },
])

export const MOCK_TEMPERATURE_EMPTY = Object.freeze([])

export const MOCK_TEMPERATURE_PARTIAL_INVALID = Object.freeze([
  { x: 0, y: 310 },
  { x: 2, y: Number.NaN },
  { x: 4, y: 615 },
  { x: null, y: 700 },
  { x: 8, y: 'invalid' },
  { x: 10, y: 960 },
])

export const MOCK_TEMPERATURE_MALFORMED = Object.freeze({
  x: [0, 2, 4],
  y: [310, 445],
})
