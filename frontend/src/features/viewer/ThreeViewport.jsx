import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import { predictMeshTemperaturesInBatches } from '../../services/predictionApi.js'
import {
  buildVertexColorBuffer,
  getViewerUnavailableMessage,
} from './temperatureMapping'
import {
  computeCameraFraming,
  computeColorScaleBounds,
  deduplicateMeshVertices,
  expandUniqueTemperatures,
  toSceneProbePosition,
} from './viewerHelpers.js'
import './ThreeViewport.css'

const BATCH_SIZE = 2500

const BOUNDS = {
  x: [-0.067045, 0.001],
  y: [-0.000997, 0.038],
  z: [0, 0.02],
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

function disposeProbeGroup(scene, groupRef) {
  const group = groupRef.current
  if (!group) return
  if (scene) scene.remove(group)
  group.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose()
    if (obj.material) obj.material.dispose()
  })
  groupRef.current = null
}

function applyVertexColors(geometry, material, prediction, mode) {
  if (!geometry || !material || !prediction) return
  const scale = computeColorScaleBounds(mode, {
    min: prediction.min,
    max: prediction.max,
  })
  const { colors } = buildVertexColorBuffer(
    prediction.temperatures,
    prediction.count,
    scale.min,
    scale.max,
  )
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  material.color.setHex(0xffffff)
  material.vertexColors = true
  material.needsUpdate = true
}

export default function ThreeViewport({
  meshUrl = bladeMeshUrl,
  timeSeconds = 5,
  refreshKey = 0,
  modelKey = '',
  dataSource = 'live',
  mockHeatmapMessage = '',
  colorScaleMode = 'auto',
  probePoint = null,
  onTemperatureRangeChange,
  onPlaybackStateChange,
}) {
  const containerRef = useRef(null)
  const sceneRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const defaultViewRef = useRef(null)
  const geometryRef = useRef(null)
  const materialRef = useRef(null)
  const lastPredictionRef = useRef(null)
  const timestepCacheRef = useRef(new Map())
  const cacheContextRef = useRef('')
  const meshCenterRef = useRef(null)
  const bladeDiagonalRef = useRef(null)
  const probeGroupRef = useRef(null)
  const colorScaleModeRef = useRef(colorScaleMode)

  const [status, setStatus] = useState('loading')
  const [hasMesh, setHasMesh] = useState(false)
  const [message, setMessage] = useState('Loading turbine blade...')
  const [progress, setProgress] = useState(0)

  useEffect(() => {
    colorScaleModeRef.current = colorScaleMode
  }, [colorScaleMode])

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

  // Instant recolor on Auto-scale <-> Fixed toggle without refetching
  useEffect(() => {
    const geometry = geometryRef.current
    const material = materialRef.current
    const lastPred = lastPredictionRef.current
    if (!geometry || !material || !lastPred) return
    applyVertexColors(geometry, material, lastPred, colorScaleMode)
  }, [colorScaleMode])

  // Sync 3D probe marker with active Point Inference coordinate
  useEffect(() => {
    const scene = sceneRef.current
    disposeProbeGroup(scene, probeGroupRef)

    if (!scene || !hasMesh || !probePoint || !meshCenterRef.current) return undefined

    const pos = toSceneProbePosition(probePoint, meshCenterRef.current)
    if (!pos) return undefined

    const diagonal = bladeDiagonalRef.current || 0.08
    const coreRadius = diagonal * 0.018

    const group = new THREE.Group()
    group.name = 'point-inference-probe'
    group.position.set(pos[0], pos[1], pos[2])

    // Crisp copper outer outline visible from every angle, including interior points
    const outlineGeo = new THREE.SphereGeometry(coreRadius * 1.32, 20, 20)
    const outlineMat = new THREE.MeshBasicMaterial({
      color: 0xb87550,
      side: THREE.BackSide,
      depthTest: false,
      transparent: true,
      opacity: 0.98,
    })
    const outlineMesh = new THREE.Mesh(outlineGeo, outlineMat)
    outlineMesh.renderOrder = 9

    // Warm ivory core dot (no neon glow)
    const coreGeo = new THREE.SphereGeometry(coreRadius, 20, 20)
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0xfffdf9,
      depthTest: false,
      transparent: true,
      opacity: 0.96,
    })
    const coreMesh = new THREE.Mesh(coreGeo, coreMat)
    coreMesh.renderOrder = 10

    group.add(outlineMesh)
    group.add(coreMesh)
    scene.add(group)
    probeGroupRef.current = group

    return () => {
      disposeProbeGroup(scene, probeGroupRef)
    }
  }, [probePoint, hasMesh])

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
    scene.background = new THREE.Color(0x302d2a)
    sceneRef.current = scene

    const width = container.clientWidth || 1
    const height = container.clientHeight || 1

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.0001, 100)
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
      let meshVertexCount = null
      try {
        setStatus('loading')
        setHasMesh(false)
        setProgress(0)
        lastPredictionRef.current = null
        meshCenterRef.current = null
        bladeDiagonalRef.current = null
        setMessage('Loading turbine blade geometry...')

        const requestedTime = clamp(
          Number.isFinite(Number(timeSeconds)) ? Number(timeSeconds) : 5,
          0,
          10,
        )
        onPlaybackStateChange?.({
          status: 'loading',
          loadedTimeS: null,
          errorMessage: '',
        })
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
        meshVertexCount = count

        if (!count) {
          throw new Error('The STL file contains no vertices.')
        }

        const center = new THREE.Vector3()
        const size = new THREE.Vector3()
        geometry.boundingBox.getCenter(center)
        geometry.boundingBox.getSize(size)

        meshCenterRef.current = { x: center.x, y: center.y, z: center.z }

        material = new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          roughness: 0.42,
          metalness: 0.15,
        })

        mesh = new THREE.Mesh(geometry, material)
        // Center only the displayed mesh. Predictions & probe marker use original coordinates.
        mesh.position.sub(center)
        scene.add(mesh)

        geometryRef.current = geometry
        materialRef.current = material

        const framing = computeCameraFraming({
          sizeX: size.x,
          sizeY: size.y,
          sizeZ: size.z,
          fovDeg: camera.fov,
          aspect: (container.clientWidth || 1) / (container.clientHeight || 1),
          fillFraction: 0.55,
        })
        bladeDiagonalRef.current = framing.diagonal

        camera.near = framing.near
        camera.far = framing.far
        camera.position.set(
          framing.position[0],
          framing.position[1],
          framing.position[2],
        )
        camera.updateProjectionMatrix()

        controls.target.set(
          framing.target[0],
          framing.target[1],
          framing.target[2],
        )
        controls.minDistance = framing.minDistance
        controls.maxDistance = framing.maxDistance
        controls.update()

        defaultViewRef.current = {
          position: camera.position.clone(),
          target: controls.target.clone(),
        }
        setHasMesh(true)

        if (dataSource === 'mock') {
          onTemperatureRangeChange?.(null)
          setProgress(0)
          setStatus('ready')
          onPlaybackStateChange?.({
            status: 'ready',
            loadedTimeS: null,
            vertexCount: count,
            errorMessage: '',
          })
          setMessage(
            mockHeatmapMessage ||
              'Mock per-vertex heatmap unavailable — mock samples contain aggregate/probe values only. Showing neutral blade mesh.',
          )
          return
        }

        const cacheContext = `${meshUrl}|${refreshKey}|${modelKey}`
        if (cacheContextRef.current !== cacheContext) {
          timestepCacheRef.current.clear()
          cacheContextRef.current = cacheContext
        }

        const cachedPrediction = timestepCacheRef.current.get(requestedTime)
        if (cachedPrediction && cachedPrediction.count === count) {
          lastPredictionRef.current = cachedPrediction
          applyVertexColors(
            geometry,
            material,
            cachedPrediction,
            colorScaleModeRef.current,
          )
          onTemperatureRangeChange?.({
            min: cachedPrediction.min,
            max: cachedPrediction.max,
          })
          setProgress(100)
          setStatus('ready')
          onPlaybackStateChange?.({
            status: 'ready',
            loadedTimeS: requestedTime,
            vertexCount: cachedPrediction.count,
            errorMessage: '',
          })
          setMessage(
            `PINN mesh loaded (cached) · ${cachedPrediction.uniqueCount.toLocaleString()} unique / ${cachedPrediction.count.toLocaleString()} vertices · ${requestedTime} s`,
          )
          return
        }

        const originalPositions = new Float32Array(position.array)
        const { uniquePositions, vertexToUniqueIndex, uniqueCount } =
          deduplicateMeshVertices(originalPositions)
        setMessage(
          `Preparing ${uniqueCount.toLocaleString()} unique vertices (${count.toLocaleString()} total)...`,
        )

        const coordinates = []
        for (let i = 0; i < uniqueCount; i++) {
          coordinates.push({
            x: clamp(uniquePositions[i * 3], ...BOUNDS.x),
            y: clamp(uniquePositions[i * 3 + 1], ...BOUNDS.y),
            z: clamp(uniquePositions[i * 3 + 2], ...BOUNDS.z),
            t: requestedTime,
          })
        }

        const totalBatches = Math.ceil(uniqueCount / BATCH_SIZE)
        setMessage(`Calculating temperatures (0/${totalBatches} batches)...`)

        const { temperatures: uniqueTemperatures } =
          await predictMeshTemperaturesInBatches({
            coordinates,
            batchSize: BATCH_SIZE,
            allowMock: false,
            signal: abortController.signal,
            onProgress: (pct) => {
              if (!disposed) setProgress(pct)
            },
          })

        if (disposed) return

        const temperatures = expandUniqueTemperatures(
          uniqueTemperatures,
          vertexToUniqueIndex,
        )
        const { min, max } = buildVertexColorBuffer(temperatures, count)
        const storedPrediction = {
          temperatures,
          count,
          uniqueCount,
          min,
          max,
        }
        timestepCacheRef.current.set(requestedTime, storedPrediction)
        lastPredictionRef.current = storedPrediction

        applyVertexColors(
          geometry,
          material,
          storedPrediction,
          colorScaleModeRef.current,
        )

        onTemperatureRangeChange?.({ min, max })
        setProgress(100)
        setStatus('ready')
        onPlaybackStateChange?.({
          status: 'ready',
          loadedTimeS: requestedTime,
          vertexCount: count,
          errorMessage: '',
        })
        setMessage(
          `PINN mesh loaded · ${uniqueCount.toLocaleString()} unique / ${count.toLocaleString()} vertices · ${requestedTime} s`,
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
        lastPredictionRef.current = null
        onTemperatureRangeChange?.(null)
        setStatus('error')
        const detail = error.message || 'Failed to generate temperature map.'
        onPlaybackStateChange?.({
          status: 'error',
          loadedTimeS: null,
          vertexCount: meshVertexCount,
          errorMessage: detail,
        })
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
      disposeProbeGroup(scene, probeGroupRef)

      sceneRef.current = null
      cameraRef.current = null
      controlsRef.current = null
      defaultViewRef.current = null
      geometryRef.current = null
      materialRef.current = null
      lastPredictionRef.current = null

      if (mesh) scene.remove(mesh)
      if (geometry) geometry.dispose()
      if (material) material.dispose()

      renderer.dispose()

      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [meshUrl, timeSeconds, refreshKey, modelKey, dataSource, mockHeatmapMessage])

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
    </div>
  )
}
