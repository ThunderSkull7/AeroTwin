import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import './ThreeViewport.css'

export default function ThreeViewport({ meshUrl = bladeMeshUrl, onStatusChange }) {
  const containerRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const defaultViewRef = useRef(null)

  const [loadState, setLoadState] = useState({
    status: 'loading',
    message: 'Loading turbine blade mesh...',
  })

  useEffect(() => {
    onStatusChange?.(loadState.status)
  }, [loadState.status, onStatusChange])

  const handleResetCamera = useCallback(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    const defaultView = defaultViewRef.current
    if (!camera || !controls || !defaultView) return

    camera.position.copy(defaultView.position)
    controls.target.copy(defaultView.target)
    camera.updateProjectionMatrix()
    controls.update()
  }, [])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return undefined

    let isDisposed = false
    const width = container.clientWidth || 1
    const height = container.clientHeight || 1

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0xe2e8f0)

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.001, 100)
    camera.position.set(0.1, 0.08, 0.12)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height)
    container.appendChild(renderer.domElement)

    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x94a3b8, 0.7)
    scene.add(hemiLight)

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.0)
    keyLight.position.set(5, 8, 6)
    scene.add(keyLight)

    const rimLight = new THREE.DirectionalLight(0xe2e8f0, 0.45)
    rimLight.position.set(-4, -3, -5)
    scene.add(rimLight)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableRotate = true
    controls.enableZoom = true
    controls.enablePan = true
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.target.set(0, 0, 0)
    controls.update()
    controlsRef.current = controls

    let bladeMesh = null
    let bladeGeometry = null
    let bladeMaterial = null

    const loader = new STLLoader()
    loader.load(
      meshUrl,
      (geometry) => {
        if (isDisposed) {
          geometry.dispose()
          return
        }

        geometry.computeVertexNormals()
        geometry.computeBoundingBox()

        const box = geometry.boundingBox
        const center = new THREE.Vector3()
        const size = new THREE.Vector3()
        box.getCenter(center)
        box.getSize(size)

        const material = new THREE.MeshStandardMaterial({
          color: 0x64748b,
          roughness: 0.35,
          metalness: 0.25,
        })

        const mesh = new THREE.Mesh(geometry, material)
        // Display-only centering around bounding-box center; source geometry is preserved
        mesh.position.sub(center)
        scene.add(mesh)

        bladeMesh = mesh
        bladeGeometry = geometry
        bladeMaterial = material

        const maxDim = Math.max(size.x, size.y, size.z) || 1
        const fovRad = THREE.MathUtils.degToRad(camera.fov)
        const minAspect = Math.min(camera.aspect || 1, 1)
        const fitDistance = (maxDim / (2 * Math.tan(fovRad / 2) * minAspect)) * 1.55

        camera.near = Math.max(maxDim / 1000, 0.0001)
        camera.far = maxDim * 100
        const initialPosition = new THREE.Vector3(
          fitDistance * 0.75,
          fitDistance * 0.5,
          fitDistance * 0.85,
        )
        const initialTarget = new THREE.Vector3(0, 0, 0)

        camera.position.copy(initialPosition)
        camera.updateProjectionMatrix()

        controls.target.copy(initialTarget)
        controls.minDistance = maxDim * 0.4
        controls.maxDistance = maxDim * 6
        controls.update()

        defaultViewRef.current = {
          position: initialPosition.clone(),
          target: initialTarget.clone(),
        }

        setLoadState({
          status: 'ready',
          message: 'Turbine blade mesh loaded (STL, 4,720 triangles).',
        })
      },
      undefined,
      () => {
        if (isDisposed) return
        defaultViewRef.current = null
        setLoadState({
          status: 'error',
          message: 'Failed to load turbine blade mesh.',
        })
      },
    )

    const handleResize = () => {
      const nextWidth = container.clientWidth
      const nextHeight = container.clientHeight
      if (!nextWidth || !nextHeight) return
      camera.aspect = nextWidth / nextHeight
      camera.updateProjectionMatrix()
      renderer.setSize(nextWidth, nextHeight)
    }

    const resizeObserver = new ResizeObserver(handleResize)
    resizeObserver.observe(container)

    let animationFrameId = 0
    const animate = () => {
      animationFrameId = window.requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      isDisposed = true
      cameraRef.current = null
      controlsRef.current = null
      defaultViewRef.current = null
      window.cancelAnimationFrame(animationFrameId)
      resizeObserver.disconnect()
      controls.dispose()
      if (bladeMesh) scene.remove(bladeMesh)
      if (bladeGeometry) bladeGeometry.dispose()
      if (bladeMaterial) bladeMaterial.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [meshUrl])

  return (
    <div className="three-viewport-wrapper">
      <div
        ref={containerRef}
        className="three-viewport-canvas"
        aria-label="3D scene viewport"
      />
      <button
        type="button"
        className="three-viewport-reset"
        onClick={handleResetCamera}
        disabled={loadState.status !== 'ready'}
        aria-label="Reset camera view"
      >
        Reset view
      </button>
      <div
        className={`three-viewport-overlay three-viewport-overlay--${loadState.status}`}
        role="status"
        aria-live="polite"
      >
        {loadState.message}
      </div>
    </div>
  )
}
