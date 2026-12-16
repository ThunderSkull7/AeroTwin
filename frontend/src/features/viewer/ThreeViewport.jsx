
import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import { TURBO_GRADIENT } from './colormap'
import {
  DEFAULT_TEMP_MAX_K,
  DEFAULT_TEMP_MIN_K,
  buildVertexColorBuffer,
  getViewerUnavailableMessage,
} from './temperatureMapping'
import './ThreeViewport.css'

const API_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
const BATCH_SIZE = 1000

const BOUNDS = {
  x: [-0.067045, 0.001],
  y: [-0.000997, 0.038],
  z: [0, 0.02],
}

const TEMP_MIN = DEFAULT_TEMP_MIN_K
const TEMP_MAX = DEFAULT_TEMP_MAX_K

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

async function predictBatch(coordinates, signal) {
  const response = await fetch(`${API_URL}/api/v1/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      coordinates,
      options: { allow_mock: false },
    }),
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.error?.message || 'Temperature prediction failed.')
  }

  if (data.is_mock) {
    throw new Error('Real model inference is required for this visualization.')
  }

  if (!Array.isArray(data.predictions) ||
      data.predictions.length !== coordinates.length) {
    throw new Error('Prediction count does not match mesh vertices.')
  }

  return data.predictions.map((item) => {
    const temperature = Number(item.temperature_k)

    if (!Number.isFinite(temperature)) {
      throw new Error('The model returned an invalid temperature.')
    }

    return temperature
  })
}

export default function ThreeViewport({
  meshUrl = bladeMeshUrl,
  timeSeconds = 5,
  refreshKey = 0,
  onTemperatureRangeChange,
}) {
  const containerRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const defaultViewRef = useRef(null)

  const [status, setStatus] = useState('loading')
  const [hasMesh, setHasMesh] = useState(false)
  const [message, setMessage] = useState('Loading turbine blade...')
  const [progress, setProgress] = useState(0)
  const [temperatureRange, setTemperatureRange] = useState(null)

  const handleResetCamera = useCallback(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    const view = defaultViewRef.current

    if (!camera || !controls || !view) return

    camera.position.copy(view.position)
    controls.target.copy(view.target)
    camera.updateProjectionMatrix()
    controls.update()
  }, [])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return undefined

    const abortController = new AbortController()
    let disposed = false
    let animationFrame = 0
    let mesh = null
    let geometry = null
    let material = null

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x302D2A)

    const width = container.clientWidth || 1
    const height = container.clientHeight || 1

    const camera = new THREE.PerspectiveCamera(
      45,
      width / height,
      0.0001,
      100,
    )

    camera.position.set(0.1, 0.08, 0.12)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height)
    container.appendChild(renderer.domElement)

    scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 1.1))

    const light = new THREE.DirectionalLight(0xffffff, 1.3)
    light.position.set(5, 8, 6)
    scene.add(light)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controlsRef.current = controls

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth
      const h = container.clientHeight

      if (!w || !h) return

      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    })

    resizeObserver.observe(container)

    const animate = () => {
      animationFrame = requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }

    animate()

    async function loadAndPredict() {
      try {
        setStatus('loading')
        setHasMesh(false)
        setProgress(0)
        setTemperatureRange(null)
        setMessage('Loading turbine blade geometry...')

        const loader = new STLLoader()

        try {
          geometry = await new Promise((resolve, reject) => {
            loader.load(meshUrl, resolve, undefined, reject)
          })
        } catch {
          throw new Error('Failed to load turbine blade STL geometry.')
        }

        if (disposed) return

        geometry.computeVertexNormals()
        geometry.computeBoundingBox()

        const position = geometry.getAttribute('position')
        const count = position.count

        if (!count) {
          throw new Error('The STL file contains no vertices.')
        }

        const center = new THREE.Vector3()
        const size = new THREE.Vector3()
        geometry.boundingBox.getCenter(center)
        geometry.boundingBox.getSize(size)

        material = new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          roughness: 0.42,
          metalness: 0.15,
        })

        mesh = new THREE.Mesh(geometry, material)
        // Center only the displayed mesh. Predictions use original coordinates.
        mesh.position.sub(center)
        scene.add(mesh)

        const maxDimension = Math.max(size.x, size.y, size.z) || 1
        const distance = maxDimension * 2.5

        camera.near = Math.max(maxDimension / 1000, 0.0001)
        camera.far = maxDimension * 100
        camera.position.set(
          distance * 0.75,
          distance * 0.5,
          distance * 0.85,
        )
        camera.updateProjectionMatrix()

        controls.target.set(0, 0, 0)
        controls.minDistance = maxDimension * 0.4
        controls.maxDistance = maxDimension * 6
        controls.update()

        defaultViewRef.current = {
          position: camera.position.clone(),
          target: controls.target.clone(),
        }
        setHasMesh(true)

        const originalPositions = new Float32Array(position.array)
        const temperatures = new Float32Array(count)

        setMessage(`Preparing ${count.toLocaleString()} mesh vertices...`)

        const coordinates = []

        for (let i = 0; i < count; i++) {
          coordinates.push({
            x: clamp(originalPositions[i * 3], ...BOUNDS.x),
            y: clamp(originalPositions[i * 3 + 1], ...BOUNDS.y),
            z: clamp(originalPositions[i * 3 + 2], ...BOUNDS.z),
            t: clamp(Number(timeSeconds), 0, 10),
          })
        }

        const totalBatches = Math.ceil(count / BATCH_SIZE)
        let completed = 0

        for (let start = 0; start < count; start += BATCH_SIZE) {
          if (disposed) return

          const batch = coordinates.slice(start, start + BATCH_SIZE)

          setMessage(
            `Calculating temperatures: batch ${Math.floor(start / BATCH_SIZE) + 1} of ${totalBatches}`,
          )

          const values = await predictBatch(
            batch,
            abortController.signal,
          )

          for (let j = 0; j < values.length; j++) {
            temperatures[start + j] = values[j]
          }

          completed += values.length
          setProgress(Math.round((completed / count) * 100))
        }

        if (disposed) return

        const resetToNeutral = () => {
          if (geometry?.getAttribute('color')) {
            geometry.deleteAttribute('color')
          }
          if (material) {
            material.color.setHex(0x94a3b8)
            material.vertexColors = false
            material.needsUpdate = true
          }
          setTemperatureRange(null)
        }

        const { colors, min, max } = buildVertexColorBuffer(
          temperatures,
          count,
          TEMP_MIN,
          TEMP_MAX,
        )

        geometry.setAttribute(
          'color',
          new THREE.BufferAttribute(colors, 3),
        )
        material.color.setHex(0xffffff)
        material.vertexColors = true
        material.needsUpdate = true

        setTemperatureRange({ min, max })
        onTemperatureRangeChange?.({ min, max })
        setProgress(100)
        setStatus('ready')
        setMessage(
          `Real PINN temperature map loaded · ${count.toLocaleString()} vertices · ${timeSeconds} s`,
        )
      } catch (error) {
        if (disposed || error.name === 'AbortError') return

        console.error('AeroTwin visualization error:', error)

        if (geometry?.getAttribute('color')) {
          geometry.deleteAttribute('color')
        }
        if (material) {
          material.color.setHex(0x94a3b8)
          material.vertexColors = false
          material.needsUpdate = true
        }
        setTemperatureRange(null)
        onTemperatureRangeChange?.(null)
        setStatus('error')
        const detail = error.message || 'Failed to generate temperature map.'
        setMessage(getViewerUnavailableMessage(detail, Boolean(mesh)))
      }
    }

    loadAndPredict()

    return () => {
      disposed = true
      abortController.abort()

      cancelAnimationFrame(animationFrame)
      resizeObserver.disconnect()
      controls.dispose()

      cameraRef.current = null
      controlsRef.current = null
      defaultViewRef.current = null

      if (mesh) scene.remove(mesh)
      if (geometry) geometry.dispose()
      if (material) material.dispose()

      renderer.dispose()

      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [meshUrl, timeSeconds, refreshKey])

  return (
    <div className="three-viewport-wrapper">
      <div
        ref={containerRef}
        className="three-viewport-canvas"
        aria-label="Three-dimensional PINN temperature visualization"
      />

      <button
        type="button"
        className="three-viewport-reset"
        onClick={handleResetCamera}
        disabled={!hasMesh}
      >
        Reset view
      </button>

      {status === 'error' && !hasMesh && (
        <div className="three-viewport-empty" aria-hidden="true">
          <span className="three-viewport-empty-kicker">VIEWPORT STANDBY</span>
          <p className="three-viewport-empty-title">3D Thermal Field Unavailable</p>
          <p className="three-viewport-empty-desc">
            Backend is offline or unreachable. Connect the prediction service to view blade temperatures.
          </p>
        </div>
      )}

      <div
        className={`three-viewport-overlay three-viewport-overlay--${status}`}
        role="status"
        aria-live="polite"
      >
        {message}
        {status === 'loading' && (
          <div className="temperature-progress">
            <div
              className="temperature-progress-fill"
              style={{ width: `${progress}%` }}
            />
          </div>
        )}
      </div>

      {status === 'ready' && (
        <div className="temperature-legend">
          <div className="legend-heading">Temperature distribution</div>
          <div
            className="legend-gradient"
            style={{ background: TURBO_GRADIENT }}
          />
          <div className="legend-values">
            <span>{TEMP_MIN} K</span>
            <span>{TEMP_MAX} K</span>
          </div>
          {temperatureRange && (
            <div className="legend-range">
              Actual range: {temperatureRange.min.toFixed(1)}–
              {temperatureRange.max.toFixed(1)} K
            </div>
          )}
        </div>
      )}
    </div>
  )
}
