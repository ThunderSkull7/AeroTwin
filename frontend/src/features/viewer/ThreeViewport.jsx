import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import bladeMeshUrl from '../../../../data/meshes/turbine_blade.stl?url'
import './ThreeViewport.css'

export default function ThreeViewport({ onStatusChange }) {
  const containerRef = useRef(null)
  const [loadState, setLoadState] = useState({
    status: 'loading',
    message: 'Loading turbine blade mesh...',
  })

  useEffect(() => {
    onStatusChange?.(loadState.status)
  }, [loadState.status, onStatusChange])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return undefined

    let isDisposed = false
    const width = container.clientWidth || 1
    const height = container.clientHeight || 1

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0xf1f5f9)

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.001, 100)
    camera.position.set(0.1, 0.08, 0.12)

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height)
    container.appendChild(renderer.domElement)

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.75)
    scene.add(ambientLight)

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.9)
    directionalLight.position.set(5, 8, 6)
    scene.add(directionalLight)

    const fillLight = new THREE.DirectionalLight(0xffffff, 0.35)
    fillLight.position.set(-4, -3, -5)
    scene.add(fillLight)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableRotate = true
    controls.enableZoom = true
    controls.enableDamping = true
    controls.target.set(0, 0, 0)
    controls.update()

    let bladeMesh = null
    let bladeGeometry = null
    let bladeMaterial = null

    const loader = new STLLoader()
    loader.load(
      bladeMeshUrl,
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
          color: 0x94a3b8,
          roughness: 0.45,
          metalness: 0.15,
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
        const fitDistance = (maxDim / (2 * Math.tan(fovRad / 2) * minAspect)) * 1.6

        camera.near = Math.max(maxDim / 1000, 0.0001)
        camera.far = maxDim * 100
        camera.position.set(fitDistance * 0.75, fitDistance * 0.5, fitDistance * 0.85)
        camera.updateProjectionMatrix()

        controls.target.set(0, 0, 0)
        controls.minDistance = maxDim * 0.3
        controls.maxDistance = maxDim * 10
        controls.update()

        setLoadState({
          status: 'ready',
          message: 'Turbine blade mesh loaded (STL, 4,720 triangles).',
        })
      },
      undefined,
      () => {
        if (isDisposed) return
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
  }, [])

  return (
    <div className="three-viewport-wrapper">
      <div
        ref={containerRef}
        className="three-viewport-canvas"
        aria-label="3D scene viewport"
      />
      <div className={`three-viewport-overlay three-viewport-overlay--${loadState.status}`}>
        {loadState.message}
      </div>
    </div>
  )
}
